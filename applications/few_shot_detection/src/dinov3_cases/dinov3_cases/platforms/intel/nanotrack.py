"""NanoTrack v3: shared OpenVINO sessions, independent per-object templates.

Crop/decoding follows SiamTrackers NanoTrack configv3 (stride 16, 15x15 grid).
Contexts implement the same scheduler contract as KCF: RGB in, source XYXY out.
"""
from pathlib import Path

import cv2
import numpy as np

from .artifacts import NANOTRACK_FILES, NANOTRACK_REVISION, read_manifest

_AXIS = (np.arange(15, dtype=np.float32) - 7) * 16
_POINTS = np.stack(np.meshgrid(_AXIS, _AXIS)).reshape(2, -1)
_WINDOW = np.outer(np.hanning(15), np.hanning(15)).ravel()


def crop(image, center, side, output_size, average):
    """Official integer crop and mean-color padding; unnormalized BGR NCHW."""
    side = max(2, round(side))
    x, y = np.floor(center - (side + 1) / 2 + .5).astype(int)
    height, width = image.shape[:2]
    patch = np.empty((side, side, 3), dtype=np.uint8)
    patch[:] = average
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + side), min(height, y + side)
    if x1 > x0 and y1 > y0:
        patch[y0-y:y1-y, x0-x:x1-x] = image[y0:y1, x0:x1]
    patch = cv2.resize(patch, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)


def context_size(size):
    return np.sqrt(np.prod(size + .5 * size.sum()))


def validate_score_threshold(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or not 0 < value <= 1):
        raise ValueError('nanotrack_score_threshold must be finite in (0, 1]')


class NanoTrack:
    """Callable context factory. Session locks serialize shared infer requests."""
    def __init__(self, directory, runtime, score_threshold=.5):
        validate_score_threshold(score_threshold)
        directory = Path(directory)
        manifest = read_manifest(directory / 'manifest.json', NANOTRACK_FILES)
        if manifest.get('interface') != 'nanotrack-v3' or manifest.get('revision') != NANOTRACK_REVISION:
            raise ValueError('Pinned NanoTrack v3 artifacts required')
        self.template = runtime.compile(directory / 'template.xml')
        self.search = runtime.compile(directory / 'search.xml')
        self.head = runtime.compile(directory / 'head.xml')
        self.score_threshold = score_threshold

    def __call__(self):
        return Context(self)


class _Target:
    def __init__(self, engine, image, box, average):
        self.engine = engine
        self.size = np.array(box[2:], dtype=float) - box[:2]
        self.center = np.array(box[:2]) + (self.size - 1) / 2
        self.average = average
        patch = crop(image, self.center, context_size(self.size), 127, average)
        self.template = engine.template(input=patch)['output']

    def update(self, image):
        scale = 127 / context_size(self.size)
        patch = crop(image, self.center, 255 / scale, 255, self.average)
        features = self.engine.search(input=patch)['output']
        outputs = self.engine.head(input1=self.template, input2=features)
        logits = outputs['output1'].reshape(2, -1)
        # Stable two-class softmax foreground probability.
        score = 1 / (1 + np.exp(np.clip(logits[0] - logits[1], -80, 80)))
        left, top, right, bottom = outputs['output2'].reshape(4, -1)
        sizes = np.maximum(np.stack((left + right, top + bottom)), 1e-6)
        centers = _POINTS + np.stack((right - left, bottom - top)) / 2
        def padded_size(size):
            return np.sqrt(np.prod(size + size.sum(axis=0) * .5, axis=0))
        def change(ratio):
            return np.maximum(ratio, 1 / ratio)
        scale_change = change(padded_size(sizes) / padded_size(self.size * scale))
        ratio_change = change((self.size[0] / self.size[1]) / (sizes[0] / sizes[1]))
        penalty = np.exp(-(scale_change * ratio_change - 1) * .138)
        best = np.argmax(penalty * score * (1 - .455) + _WINDOW * .455)
        confidence = float(score[best])
        if confidence < self.engine.score_threshold:
            return None
        rate = penalty[best] * confidence * .348
        center = self.center + centers[:, best] / scale
        size = self.size * (1 - rate) + sizes[:, best] / scale * rate
        bounds = np.array(image.shape[1::-1])
        center = np.clip(center, 0, bounds)
        size = np.clip(size, np.minimum(10, bounds), bounds)
        box = np.r_[np.maximum(0, center - size / 2), np.minimum(bounds, center + size / 2)]
        box = np.rint(box).astype(int).tolist()
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        self.center, self.size = center, size
        return box, confidence


class Context:
    """Scheduler owns metadata; low-confidence tracks stay hidden without drift."""
    def __init__(self, engine):
        self.engine = engine
        self.trackers, self.metadata = {}, {}
        self.proposals = []
        self.frame_key = self.source_size = None
        self.closed = False

    def update(self, pixels, frame_key, detections=None):
        if self.closed:
            raise RuntimeError('NanoTrack context is closed')
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 2):
            raise ValueError('NanoTrack expects nonempty uint8 HWC RGB')
        if self.source_size is not None and frame_key == self.frame_key and detections is None:
            return self.proposals
        height, width = pixels.shape[:2]
        if self.source_size not in (None, (width, height)) and detections is None:
            self.trackers.clear()
            self.metadata.clear()
        image = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        seeded = detections is not None
        if seeded:
            if len(detections) > 150:
                raise ValueError('NanoTrack supports at most 150 detections per context')
            trackers, metadata = {}, {}
            average = image.mean(axis=(0, 1))
            for key, item in enumerate(detections):
                box = np.asarray(item['bbox'], dtype=float)
                if box.shape != (4,) or not np.isfinite(box).all():
                    raise ValueError('NanoTrack detection bbox must be finite XYXY')
                box = np.clip(np.r_[np.floor(box[:2]), np.ceil(box[2:])], 0, [width, height, width, height]).astype(int).tolist()
                if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                    continue
                trackers[key] = _Target(self.engine, image, box, average)
                metadata[key] = dict(item, bbox=box)
            self.trackers, self.metadata = trackers, metadata
        self.trackers = {key: tracker for key, tracker in self.trackers.items() if key in self.metadata}
        output = []
        for key, tracker in self.trackers.items():
            item = self.metadata[key]
            confidence = {}
            if seeded:
                box = item['bbox']
            else:
                result = tracker.update(image)
                if result is None:
                    continue
                box, score = result
                confidence['tracker_confidence'] = score
            row = dict(item, bbox=list(box), tracker_id=key, area=(box[2]-box[0])*(box[3]-box[1]),
                       track_status='confirmed' if seeded else 'coasting',
                       bbox_source='sam3' if seeded else 'nanotrack', **confidence)
            output.append(row)
            self.metadata[key] = dict(row)
        self.proposals, self.frame_key, self.source_size = output, frame_key, (width, height)
        return output

    def close(self):
        self.trackers.clear()
        self.metadata.clear()
        self.proposals = []
        self.closed = True
