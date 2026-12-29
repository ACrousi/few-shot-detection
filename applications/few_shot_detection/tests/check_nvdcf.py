"""Real GPU smoke test: tracking motion, metadata, IDs, and TensorRT isolation."""
import json
import time

import numpy as np

from dinov3_cases.platforms.nvidia.nvdcf import NvDCF


def check_stationary_shared_input():
    """A fixed image must not drift, including after source-size reallocation."""
    texture = np.random.default_rng(42).integers(30, 255, (100, 80, 3), dtype=np.uint8)
    tracker = NvDCF()
    errors = []
    try:
        for index in range(80):
            # RGBA tracker resolution remains fixed while the RGB surface changes.
            shape = (480, 640, 3) if index < 40 else (540, 960, 3)
            image = np.full(shape, 25, dtype=np.uint8)
            image[160:260, 250:330] = texture
            detections = [dict(bbox=[250, 160, 330, 260], detection_score=.95)] if index in (0, 40) else None
            output = tracker.update(image, index, detections)
            assert len(output) == 1, (index, output)
            x0, y0, x1, y1 = output[0]['bbox']
            error = float(np.hypot((x0+x1)/2-290, (y0+y1)/2-210))
            errors.append(error)
            assert error < 25, (index, output[0]['bbox'], error)
        print(json.dumps(dict(stationary_frames=80, max_center_error_px=max(errors))))
    finally:
        tracker.close()


def check_multiple_objects():
    """Dropping one scheduler owner must leave the other native track alive."""
    image = np.full((384, 640, 3), 25, dtype=np.uint8)
    rng = np.random.default_rng(11)
    seeds = []
    for x, label in [(80, 'left'), (440, 'right')]:
        image[120:220, x:x+80] = rng.integers(30, 255, (100, 80, 3), dtype=np.uint8)
        seeds.append(dict(bbox=[x, 120, x+80, 220], label=label, detection_score=.95))
    tracker = NvDCF()
    try:
        tracks = {p['label']: p for p in tracker.update(image, 0, seeds)}
        assert set(tracks) == {'left', 'right'}
        assert tracks['left']['bbox'][0] < tracks['right']['bbox'][0]
        del tracker.metadata[tracks['left']['tracker_id']]
        remaining, = tracker.update(image, 1)
        assert remaining['tracker_id'] == tracks['right']['tracker_id']
        assert remaining['label'] == 'right'
    finally:
        tracker.close()


def main():
    texture = np.random.default_rng(42).integers(30, 255, (100, 80, 3), dtype=np.uint8)
    tracker = NvDCF()
    latencies, errors, ids = [], [], set()
    try:
        for index in range(40):
            image = np.full((540, 960, 3), 25, dtype=np.uint8)
            x, y = 100 + index * 2, 160
            image[y:y+100, x:x+80] = texture
            detections = [dict(bbox=[x,y,x+80,y+100], detection_score=.95,
                               label='synthetic-medicine', track_id=77)] if index == 0 else None
            started = time.monotonic()
            output = tracker.update(image, index, detections)
            latencies.append((time.monotonic()-started)*1000)
            assert len(output) == 1, (index, output)
            item = output[0]
            assert item['label'] == 'synthetic-medicine' and item['track_id'] == 77
            assert item['detection_score'] == .95
            assert item['tracker_confidence'] >= tracker.min_tracker_confidence
            assert item['bbox_source'] == ('sam3' if index == 0 else 'nvdcf')
            ids.add(item['tracker_id'])
            errors.append(abs((item['bbox'][0]+item['bbox'][2])/2 - (x+40)))
            assert errors[-1] < 25, (index, item['bbox'], x)
        assert len(ids) == 1
        # A repeated admitted frame does not advance native state.
        serial = tracker.serial
        assert tracker.update(image, 39) is tracker.proposals
        assert tracker.serial == serial
        # A full occlusion must hide the box while retaining the last known owner.
        image.fill(25)
        assert tracker.update(image, 40) == []
        assert tracker.metadata[item['tracker_id']]['track_id'] == 77
        print(json.dumps(dict(frames=40, native_ids=list(ids), max_center_error_px=max(errors),
                              median_update_ms=float(np.median(latencies[5:])),
                              first_update_ms=latencies[0]), indent=2))
    finally:
        tracker.close()
    # Empty detector input must be valid too.
    tracker = NvDCF()
    try:
        assert tracker.update(image, 0, []) == []
        assert tracker.update(image, 1) == []
    finally:
        tracker.close()


if __name__ == '__main__':
    main()
    check_multiple_objects()
    check_stationary_shared_input()
