"""NanoTrack geometry, state ownership and scheduler integration without weights."""
from types import SimpleNamespace

import numpy as np
import pytest

from dinov3_cases.platforms.intel.nanotrack import Context, crop
from dinov3_cases.tracking.async_tracker import AsyncProposals, _Tracks
from dinov3_cases.timing import ModelTimings


class Engine:
    score_threshold = .5

    def __init__(self):
        self.calls = 0
        self.logit = 8.
        self.dx = 16.
        self.fail_template = False

    def template(self, *, input):
        if self.fail_template:
            raise RuntimeError('template failed')
        assert input.shape == (1, 3, 127, 127)
        return {'output': input.copy()}

    def search(self, *, input):
        self.calls += 1
        assert input.shape == (1, 3, 255, 255)
        return {'output': input}

    def head(self, **inputs):
        logits = np.zeros((1, 2, 15, 15), np.float32)
        logits[:, 1] = -10
        logits[0, 1, 7, 7] = self.logit
        # 40x40 object: context=80 and scale=127/80. Center displacement dx.
        radius = 40 * (127 / 80) / 2
        boxes = np.full((1, 4, 15, 15), radius, np.float32)
        boxes[:, 0] -= self.dx
        boxes[:, 2] += self.dx
        return dict(output1=logits, output2=boxes)

    def __call__(self):
        return Context(self)


def image():
    return np.full((200, 300, 3), [12, 34, 56], np.uint8)


def proposal():
    return dict(bbox=[80, 60, 120, 100], label='sample', track_id=7, detection_score=.9)


def test_crop_bgr_chw_padding_and_no_normalization():
    bgr = image()[:, :, ::-1]
    patch = crop(bgr, np.array([1., 1.]), 10, 10, [7, 8, 9])
    np.testing.assert_array_equal(patch[0, :, 0, 0], [7, 8, 9])
    np.testing.assert_array_equal(patch[0, :, 5, 5], [56, 34, 12])
    assert patch.dtype == np.float32 and patch.flags.c_contiguous


def test_motion_decode_cached_template_and_duplicate_frames():
    engine = Engine()
    context = engine()
    assert context.update(image(), 0, [proposal()])[0]['bbox_source'] == 'sam3'
    template = context.trackers[0].template.copy()
    rows = context.update(image(), 1)
    # 16 feature pixels / (127/80) moves the original box about 10 pixels.
    assert abs(rows[0]['bbox'][0] - 90) <= 1
    assert rows[0]['bbox_source'] == 'nanotrack'
    assert rows[0]['label'] == 'sample' and rows[0]['track_id'] == 7
    assert rows[0]['tracker_confidence'] > .99
    assert context.update(image(), 1) is rows and engine.calls == 1
    np.testing.assert_array_equal(template, context.trackers[0].template)
    del context.metadata[0]
    assert context.update(image(), 2) == [] and not context.trackers


def test_low_confidence_hides_without_drifting_then_recovers():
    engine = Engine()
    context = engine()
    context.update(image(), 0, [proposal()])
    tracks = _Tracks([context], now=1., max_missed_seconds=2.)
    center = context.trackers[0].center.copy()
    engine.logit = -8
    tracks.update(image(), 1, now=1.1)
    assert not tracks.proposals and tracks.hidden[0]['track_id'] == 7
    np.testing.assert_array_equal(context.trackers[0].center, center)
    engine.logit = 8
    tracks.update(image(), 2, now=1.2)
    assert tracks.proposals[0]['track_id'] == 7 and not tracks.hidden
    engine.logit = -8
    tracks.update(image(), 3, now=4.)
    assert tracks.expired == {7} and not tracks.owned


def test_context_isolation_failed_reseed_resize_and_close():
    engine = Engine()
    a, b = engine(), engine()
    for context in (a, b):
        context.update(image(), 0, [proposal()])
    a.update(image(), 1)
    assert a.trackers[0] is not b.trackers[0]
    assert not np.array_equal(a.trackers[0].center, b.trackers[0].center)
    original = a.trackers.copy()
    engine.fail_template = True
    with pytest.raises(RuntimeError, match='template failed'):
        a.update(image(), 2, [proposal()])
    assert a.trackers == original and a.frame_key == 1
    assert a.update(np.zeros((100, 100, 3), np.uint8), 3) == []
    assert not a.metadata and not a.trackers
    assert b.update(image(), 4, []) == []
    b.close(); b.close()
    with pytest.raises(RuntimeError, match='closed'):
        b.update(image(), 5)


def test_scheduler_reports_nanotrack_timing_and_backend():
    timings = ModelTimings(tracker='nanotrack')
    scheduler = AsyncProposals(factory=Engine(), backend='nanotrack', model_timings=timings)
    try:
        detect = lambda _: ([proposal()], {})
        scheduler.update(image(), (0, 1), 'camera', 100, detect, wait_for_initial_result=True)
        rows, source = scheduler.update(image(), (0, 2), 'camera', 100, detect)
        assert rows and source == 'nanotrack'
        assert scheduler.scheduler_metrics()['backend'] == 'nanotrack'
        assert timings.milliseconds()['nanotrack_ms'] is not None
        assert 'nvdcf_ms' not in timings.milliseconds()
    finally:
        scheduler.close()


def test_intel_validation_does_not_require_nvdcf(monkeypatch):
    from dinov3_cases.config import default_parameters, validate_parameters
    from dinov3_cases.platforms import load_pipeline
    def fail():
        raise AssertionError('Intel must not require NvDCF')
    monkeypatch.setattr('dinov3_cases.platforms.nvidia.nvdcf.check_nvdcf', fail)
    pipeline = load_pipeline('config/platforms/intel.yaml')
    values = {**default_parameters(), **pipeline.tracker_defaults}
    validate_parameters(values.__getitem__)
    pipeline.validate_tracker(values.__getitem__)
    values['nanotrack_score_threshold'] = float('nan')
    with pytest.raises(ValueError, match='nanotrack_score_threshold'):
        pipeline.validate_tracker(values.__getitem__)


def test_gpu_factory_forces_fp16_and_reuses_models(monkeypatch):
    import sys
    from dinov3_cases.platforms.intel.pipeline import Pipeline
    from dinov3_cases.platforms.intel import nanotrack
    from dinov3_cases.runtime import PROJECT
    calls = []
    def create_runtime(device, precision, cache):
        calls.append((device, precision))
        return SimpleNamespace()
    engine = Engine()
    monkeypatch.setitem(sys.modules, 'dinov3_cases.platforms.intel.runtime', SimpleNamespace(Runtime=create_runtime))
    monkeypatch.setattr(nanotrack, 'NanoTrack', lambda *args: engine)
    pipeline = Pipeline(PROJECT/'config/platforms/intel-gpu.yaml')
    pipeline.config['execution']['precision'] = 'f32'  # Recognition setting is independent.
    assert pipeline.tracker_factory(pipeline.tracker_defaults.__getitem__) is engine
    assert pipeline.tracker_factory(pipeline.tracker_defaults.__getitem__) is engine
    assert calls == [('GPU', 'f16')]
    pipeline.close()
    with pytest.raises(RuntimeError, match='closed'):
        pipeline.tracker_factory(pipeline.tracker_defaults.__getitem__)


@pytest.mark.parametrize('corrupt', [False, True])
def test_download_checks_pinned_source_hashes(tmp_path, monkeypatch, corrupt):
    import hashlib
    import importlib.util
    import io
    from urllib import request
    from dinov3_cases.runtime import PROJECT
    from dinov3_cases.platforms.intel import artifacts
    spec = importlib.util.spec_from_file_location('download_nanotrack_test', PROJECT/'download_models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = b'correct-source'
    monkeypatch.setattr(artifacts, 'NANOTRACK_SOURCES', {'model.onnx': hashlib.sha256(payload).hexdigest()})
    calls = []
    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(b'corrupt-source' if corrupt else payload)
    monkeypatch.setattr(request, 'urlopen', download)
    if corrupt:
        with pytest.raises(ValueError, match='checksum'):
            module.download_nanotrack(tmp_path)
        assert not (tmp_path/'model.onnx').exists()
    else:
        module.download_nanotrack(tmp_path)
        module.download_nanotrack(tmp_path)
        assert (tmp_path/'model.onnx').read_bytes() == payload
    assert len(calls) == 1 and artifacts.NANOTRACK_REVISION in calls[0]
