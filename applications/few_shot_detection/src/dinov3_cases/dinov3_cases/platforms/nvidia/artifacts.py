"""NVIDIA-only artifact defaults for model build and diagnostic tools."""
from pathlib import Path
import sys
import json
from dinov3_cases.runtime import ARTIFACTS

from ..dinov3 import CAT_ID as MODEL_ID, PINS, check_grid, digest, supported_precisions

CAT_REVISION = PINS[MODEL_ID]
GROUNDING_MODEL_ID = 'facebook/sam3'
SAM3_REVISION = '3c879f39826c281e95690f02c7821c4de09afae7'
INPUT_SIZE = 384

DINO_ENGINE_SINGLE = ARTIFACTS / 'cat2real-dinov3-384/cat2real-fp32-trt.ts'
DINO_ENGINE_BATCH = ARTIFACTS / 'cat2real-dinov3-384/cat2real-fp32-batch8-trt.ts'
DINO_ENGINE = DINO_ENGINE_BATCH if DINO_ENGINE_BATCH.with_suffix('.json').is_file() else DINO_ENGINE_SINGLE
DINO_MODEL = ARTIFACTS / 'cat2real-dinov3-384/source'
SAM3_ASSETS = ARTIFACTS / 'sam3'
SAM3_MODEL = SAM3_ASSETS / 'source'
GROUNDING_ENGINE_SINGLE = SAM3_ASSETS / 'vision-fp16.ts'
GROUNDING_ENGINE_NATIVE = SAM3_ASSETS / 'vision-fp16-native.ts'
GROUNDING_ENGINE = GROUNDING_ENGINE_NATIVE if GROUNDING_ENGINE_NATIVE.with_suffix('.json').is_file() else GROUNDING_ENGINE_SINGLE
GROUNDING_PYTHON = Path(sys.executable)


def read_dino_metadata(path, options=None):
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_text())
    if options is not None:
        options.check(info)
    shape = info['input_shape']
    size = info.get('input_size', shape[-1])
    maximum = info.get('max_shape', shape)
    if (info['dtype'] not in supported_precisions('nvidia', info['model_id'])
            or info.get('conversion', {}).get('precision', info['dtype']) != info['dtype']
            or shape != [1, 3, size, size]
            or info.get('min_shape', shape) != shape or maximum[1:] != shape[1:]
            or not 1 <= maximum[0] <= 8 or info['hidden_size'] <= 0):
        raise ValueError('Invalid DINOv3 TensorRT profile')
    tokens = check_grid(size, info['patch_size'], info['num_register_tokens'])
    if info.get('tokens', tokens) != tokens or info['artifact_sha256'] != digest(path):
        raise ValueError('DINOv3 TensorRT shape or checksum mismatch')
    return info
