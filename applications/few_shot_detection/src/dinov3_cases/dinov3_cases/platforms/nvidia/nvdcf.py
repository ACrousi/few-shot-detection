"""DeepStream 9.1 NvDCF in a native process isolated from Torch/TensorRT libraries."""
from pathlib import Path
import math
import os
import select
import struct
import subprocess
import tempfile
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

from dinov3_cases.frame_pool import MAX_IMAGE_BYTES
from dinov3_cases.runtime import PROJECT

DEEPSTREAM = Path('/opt/nvidia/deepstream/deepstream-9.1')
BRIDGE = PROJECT / 'artifacts/nvdcf/nvdcf_bridge'
LIBRARY = DEEPSTREAM / 'lib/libnvds_nvmultiobjecttracker.so'
DEFAULT_CONFIG = 'config/nvdcf.yaml'
MAX_TARGETS = 150
_RECORD = struct.Struct('<Q5fi')  # context-local ID, XYWH, confidence, detector index


def validate_tracker_settings(width, height):
    for name, value in (('tracker_width', width), ('tracker_height', height)):
        if type(value) is not int or not 32 <= value <= 4096 or value % 32:
            raise ValueError(f'{name} must be a multiple of 32 in [32, 4096]')


def check_nvdcf(config=DEFAULT_CONFIG):
    """Check installation and use the same visibility threshold as the native tracker."""
    path = PROJECT / config
    for dependency in (BRIDGE, LIBRARY, path):
        if not dependency.is_file():
            raise ValueError(f'NvDCF dependency missing: {dependency}. Rebuild the NVIDIA image and run ./setup.sh nvidia.')
    if not os.access(BRIDGE, os.X_OK):
        raise ValueError(f'NvDCF bridge is not executable: {BRIDGE}')
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        node = storage.getNode('TargetManagement').getNode('minTrackerConfidence')
        if not (node.isReal() or node.isInt()) or not 0 <= node.real() <= 1:
            raise ValueError('NvDCF TargetManagement.minTrackerConfidence must be in [0, 1]')
        return node.real()
    finally:
        storage.release()


class NvDCF:
    """One chronological, whole-frame multi-object tracker context.

    Native IDs index classification metadata within a context; the scheduler
    assigns public IDs when a detector generation catches up to the live frame.
    """
    def __init__(self, config=DEFAULT_CONFIG, width=640, height=384, timeout=30):
        validate_tracker_settings(width, height)
        self.min_tracker_confidence = check_nvdcf(config)
        self.width, self.height, self.timeout = width, height, timeout
        self.process = self.input_shm = self.stderr_log = None
        self.metadata = {}
        self.proposals = []
        self.frame_key = None
        self.serial = 0
        env = os.environ.copy()
        # Keep the model venv's pip TensorRT libraries out of DeepStream.
        env['LD_LIBRARY_PATH'] = (f'{DEEPSTREAM}/lib:/usr/local/cuda/lib64:'
                                  '/usr/lib/aarch64-linux-gnu/nvidia:/usr/lib/aarch64-linux-gnu')
        env.pop('LD_PRELOAD', None)
        try:
            self.input_shm = shared_memory.SharedMemory(create=True, size=MAX_IMAGE_BYTES)
            self.stderr_log = tempfile.TemporaryFile()
            self.process = subprocess.Popen(
                [BRIDGE, LIBRARY, PROJECT / config, str(width), str(height), '/' + self.input_shm.name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_log, env=env, bufsize=0,
            )
            if struct.unpack('<I', self._read(4))[0] != 0x4e564443:
                raise RuntimeError('Invalid NvDCF bridge handshake')
        except BaseException:
            self.close()
            raise

    def _read(self, size):
        chunks = bytearray()
        deadline = time.monotonic() + self.timeout
        while len(chunks) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError('NvDCF bridge response timed out')
            chunk = os.read(self.process.stdout.fileno(), size - len(chunks))
            if not chunk:
                self._bridge_error()
            chunks.extend(chunk)
        return chunks

    def _bridge_error(self):
        # Native logs must never block on a full stderr pipe. Report only the tail.
        try:
            code = self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            code = self.process.poll()
        fd = self.stderr_log.fileno()
        tail = os.pread(fd, 8192, max(0, os.fstat(fd).st_size - 8192))
        raise RuntimeError(f'NvDCF bridge exited ({code}): {tail.decode(errors="replace").strip()}')

    def update(self, pixels, frame_key, detections=None):
        if self.process is None:
            raise RuntimeError('NvDCF context is closed')
        if self.serial and frame_key == self.frame_key:
            return self.proposals
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 2
                or pixels.nbytes > self.input_shm.size):
            raise ValueError('NvDCF expects nonempty uint8 HWC RGB within shared frame capacity')
        height, width = pixels.shape[:2]
        sx, sy = self.width / width, self.height / height
        items, boxes = [], bytearray()
        if detections is not None:
            if len(detections) > MAX_TARGETS:
                raise ValueError(f'NvDCF supports at most {MAX_TARGETS} detections per frame')
            for item in detections:
                box = np.asarray(item['bbox'], dtype=float)
                score = float(item.get('detection_score', 1.0))
                if box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(score):
                    raise ValueError('NvDCF expects finite XYXY and detection score')
                x0, y0, x1, y1 = np.clip(box, 0, (width, height, width, height))
                if x1 <= x0 or y1 <= y0:
                    continue
                items.append(item)
                boxes.extend(struct.pack('<5f', x0*sx, y0*sy, (x1-x0)*sx, (y1-y0)*sy, score))

        np.copyto(np.ndarray(pixels.shape, dtype=np.uint8, buffer=self.input_shm.buf), pixels)
        self.serial += 1
        header = struct.pack('<5I', self.serial, detections is not None, len(items), width, height)
        try:
            # One outstanding request. Header + 150 boxes fits in Linux PIPE_BUF.
            try:
                self.process.stdin.write(header + boxes)
            except BrokenPipeError:
                self._bridge_error()
            count = struct.unpack('<I', self._read(4))[0]
            if count > MAX_TARGETS:
                raise RuntimeError('Invalid NvDCF output count')
            records = self._read(count * _RECORD.size)
        except BaseException:
            self.close()
            raise

        output = []
        for native_id, x, y, w, h, confidence, index in _RECORD.iter_unpack(records):
            matched = 0 <= index < len(items)
            if matched:
                self.metadata[native_id] = dict(items[index])
            # Removed owners may still exist in the native multi-object context.
            if native_id not in self.metadata:
                continue
            if (not all(map(math.isfinite, (x, y, w, h, confidence)))
                    or confidence < self.min_tracker_confidence):
                continue
            box = [max(0, round(x/sx)), max(0, round(y/sy)),
                   min(width, round((x+w)/sx)), min(height, round((y+h)/sy))]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            row = dict(self.metadata[native_id], bbox=box, tracker_id=native_id,
                       area=(box[2]-box[0])*(box[3]-box[1]), tracker_confidence=confidence,
                       track_status='confirmed' if matched else 'coasting',
                       bbox_source='sam3' if matched else 'nvdcf')
            self.metadata[native_id] = dict(row)
            output.append(row)
        self.proposals, self.frame_key = output, frame_key
        return output

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
        if self.input_shm is not None:
            self.input_shm.close()
            self.input_shm.unlink()
            self.input_shm = None
        if self.stderr_log is not None:
            self.stderr_log.close()
            self.stderr_log = None
        self.metadata.clear()
        self.proposals = []
