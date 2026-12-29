"""Exercise the real shared-memory client against a small stand-in for DeepStream."""
from contextlib import closing
from multiprocessing import shared_memory
import sys

import numpy as np
import pytest

from dinov3_cases.platforms.nvidia import nvdcf
from dinov3_cases.tracking.async_tracker import _Tracks


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    executable = tmp_path / 'bridge'
    monkeypatch.setattr(nvdcf, 'BRIDGE', executable)
    monkeypatch.setattr(nvdcf, 'LIBRARY', tmp_path / 'tracker.so')
    nvdcf.LIBRARY.touch()

    def install(body, handshake=True):
        executable.write_text(f'#!{sys.executable}\n' + '''
import struct, sys
read = sys.stdin.buffer.read

def send(fmt, *args):
    sys.stdout.buffer.write(struct.pack('<' + fmt, *args))
    sys.stdout.buffer.flush()
''' + ("send('I', 0x4e564443)\n" if handshake else '') + body)
        executable.chmod(0o755)
    return install


def test_multi_object_mapping_metadata_and_discarded_owners(bridge):
    bridge('''
assert sys.argv[3:5] == ['32', '32']
assert struct.unpack('<5I', read(20)) == (1, 1, 2, 64, 128)
with open('/dev/shm' + sys.argv[5], 'rb') as f:
    assert f.read(3) == bytes([2, 3, 4])
assert struct.unpack('<5f', read(20)) == (0, 2, 10, 5, 0.75)
assert struct.unpack('<5f', read(20)) == (15, 5, 10, 6, 1)
send('I', 2)
send('Q5fi', 42, 15, 5, 10, 6, .9, 1)
send('Q5fi', 7, 0, 2, 10, 5, .8, 0)
assert struct.unpack('<5I', read(20)) == (2, 0, 0, 64, 128)
send('I', 2)
send('Q5fi', 7, 2, 2, 10, 5, .7, -1)
send('Q5fi', 42, 15, 5, 10, 6, .9, -1)
''')
    pixels = np.zeros((128, 128, 3), np.uint8)[:, ::2]
    pixels[0, 0] = [2, 3, 4]
    with closing(nvdcf.NvDCF(width=32, height=32, timeout=2)) as tracker:
        name = tracker.input_shm.name
        rows = tracker.update(pixels, 1, [
            dict(bbox=[-20, 0, -2, 10]),
            dict(bbox=[-1, 8, 20, 28], label='a', detection_score=.75, track_id=101),
            dict(bbox=[30, 20, 50, 44], label='b', track_id=102),
        ])
        assert [(r['tracker_id'], r['label']) for r in rows] == [(42, 'b'), (7, 'a')]
        assert rows[1]['bbox'] == [0, 8, 20, 28] and rows[1]['bbox_source'] == 'sam3'
        assert tracker.update(pixels, 1) is rows
        del tracker.metadata[42]
        row, = tracker.update(pixels, 2)
        assert row['bbox'] == [4, 8, 24, 28] and row['area'] == 400
        assert row['track_id'] == 101 and row['bbox_source'] == 'nvdcf'
        assert row['tracker_confidence'] == pytest.approx(.7)
        assert row['track_status'] == 'coasting'
    tracker.close()
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name)
    with pytest.raises(RuntimeError, match='closed'):
        tracker.update(pixels, 3)


def test_shadow_recovers_same_owner_with_custom_threshold(bridge, tmp_path):
    bridge('''
for score in (.9, .1, float('nan'), None, .5):
    _, _, count, _, _ = struct.unpack('<5I', read(20))
    read(count * 20)
    send('I', int(score is not None))
    if score is not None:
        send('Q5fi', 7, 2, 3, 10, 12, score, 0 if count else -1)
''')
    config = tmp_path / 'nvdcf.yaml'
    config.write_text('%YAML:1.0\nTargetManagement:\n  minTrackerConfidence: 0.5\n')
    pixels = np.zeros((32, 32, 3), np.uint8)
    with closing(nvdcf.NvDCF(config, 32, 32, timeout=2)) as tracker:
        seed = dict(bbox=[2, 3, 12, 15], label='medicine', track_id=42)
        tracker.update(pixels, 1, [seed])
        tracks = _Tracks([tracker], now=1., max_missed_seconds=10.)
        for frame in (2, 3, 4):
            tracks.update(pixels, frame, now=float(frame))
            assert tracks.proposals == []
            assert tracks.hidden[0]['track_id'] == 42 and tracks.last_seen[42] == 1.
        tracks.update(pixels, 5, now=5.)
        assert tracks.proposals[0]['track_id'] == 42
        assert tracks.proposals[0]['label'] == 'medicine'
        assert not tracks.hidden


@pytest.mark.parametrize('kwargs', [dict(width=0), dict(height=True), dict(width=641), dict(height=4128)])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError, match='multiple of 32'):
        nvdcf.NvDCF(**kwargs)


@pytest.mark.parametrize('threshold', [-.1, 1.1, '.Nan', 'invalid'])
def test_invalid_threshold(bridge, tmp_path, threshold):
    bridge('')
    config = tmp_path / 'nvdcf.yaml'
    config.write_text(f'%YAML:1.0\nTargetManagement:\n  minTrackerConfidence: {threshold}\n')
    with pytest.raises(ValueError, match='minTrackerConfidence'):
        nvdcf.check_nvdcf(config)


def test_invalid_frame_and_boxes_rejected_before_sending(bridge):
    bridge("assert read(1) == b''")
    with closing(nvdcf.NvDCF(timeout=2)) as tracker:
        with pytest.raises(ValueError, match='RGB'):
            tracker.update(np.zeros((32, 32), np.uint8), 1)
        frame = np.zeros((32, 32, 3), np.uint8)
        with pytest.raises(ValueError, match='XYXY'):
            tracker.update(frame, 1, [dict(bbox=[1, 2, float('nan'), 5])])
        with pytest.raises(ValueError, match='150'):
            tracker.update(frame, 1, [{}] * 151)
        assert tracker.serial == 0


def test_missing_bridge_fails_at_startup(bridge):
    with pytest.raises(ValueError, match='dependency missing'):
        nvdcf.check_nvdcf()


def test_handshake_failure_releases_resources(bridge):
    bridge("sys.exit('NvMOT_Init failed')", handshake=False)
    tracker = nvdcf.NvDCF.__new__(nvdcf.NvDCF)
    with pytest.raises(RuntimeError, match=r'exited \(1\).*NvMOT_Init failed'):
        tracker.__init__(timeout=2)
    assert tracker.process is tracker.input_shm is tracker.stderr_log is None


def test_frame_failure_reports_bounded_stderr_and_releases_resources(bridge):
    bridge("read(20)\nsys.exit('x' * 200000 + ' RGB upload failed')")
    tracker = nvdcf.NvDCF(timeout=2)
    with pytest.raises(RuntimeError, match='RGB upload failed') as error:
        tracker.update(np.zeros((32, 32, 3), np.uint8), 0, [])
    assert len(str(error.value)) < 8300
    assert tracker.process is tracker.input_shm is tracker.stderr_log is None
    tracker.close()
