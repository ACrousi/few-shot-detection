"""Versioned, hashed OpenVINO artifacts; no vendor runtime imported for checks."""
from ..dinov3 import META_ID as DINO_ID, PINS, digest, check_grid
import json
from pathlib import Path

SCHEMA = 'few-shot-openvino-v1'
EFFICIENT_ID = 'rajeshgangireddy/EfficientSAM3_OpenVINO'
EFFICIENT_REVISION = '2a72d6d4ee7cc17b126d1c84c6926c62b4720283'
EFFICIENT_VARIANT = 'efficientvit_b1/openvino-int8_ptq_gpu'
EFFICIENT_FILES = [f'{name}.{ext}' for name in ('vision-encoder', 'text-encoder', 'prompt-decoder')
                   for ext in ('xml', 'bin')] + ['tokenizer.json']
NANOTRACK_ID = 'HonglinChu/SiamTrackers/NanoTrack/models/nanotrackv3'
NANOTRACK_REVISION = '248663fde6bf7c40190cf10ee396d5662919ecd3'
NANOTRACK_SOURCES = {
    'nanotrack_backbone.onnx': '50be1320abf9384fd3479ea829f95e244cf3f3838190c5ab60c750fb8c1ce828',
    'nanotrack_head.onnx': '75357903be3f4817c965af16cb5a11fd32b1467f597a408405a98635ac63f61d',
}
NANOTRACK_FILES = [f'{name}.{ext}' for name in ('template', 'search', 'head') for ext in ('xml', 'bin')]
INPUT_SIZE = 512
DINO_REVISION = PINS[DINO_ID]


def read_manifest(path, required, precision='fp16'):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'Missing OpenVINO metadata: {path}. Run ./build_intel_models.sh --download')
    data = json.loads(path.read_text())
    if data.get('schema') != SCHEMA or data.get('weight_precision') != precision:
        raise ValueError(f'Unsupported OpenVINO artifact schema/precision: {path}')
    hashes = data.get('sha256', {})
    if not isinstance(hashes, dict) or not set(required) <= set(hashes):
        raise ValueError(f'Incomplete artifact manifest: {path}')
    for name, expected in hashes.items():
        candidate = (path.parent / name).resolve()
        if not candidate.is_relative_to(path.parent.resolve()) or not candidate.is_file():
            raise ValueError(f'Missing or invalid artifact: {name}')
        if digest(candidate) != expected:
            raise ValueError(f'Artifact checksum mismatch: {candidate}')
    return data


def validate_efficient(directory):
    manifest = Path(directory) / 'manifest.json'
    if not manifest.is_file():
        raise ValueError(f'Missing EfficientSAM3 manifest: {manifest}. Run ./build_intel_models.sh '
                         '--target efficient-sam3 --download or ./build_nvidia_models.sh '
                         '--profile efficient --target efficient-sam3 --download')
    detector_meta = read_manifest(manifest, EFFICIENT_FILES, 'int8_ptq_gpu')
    if (detector_meta.get('interface') != 'efficient-sam3'
            or detector_meta.get('model_id') != EFFICIENT_ID
            or detector_meta.get('revision') != EFFICIENT_REVISION
            or detector_meta.get('variant') != EFFICIENT_VARIANT):
        raise ValueError('Pinned EfficientSAM3 INT8 PTQ GPU artifact required')


def validate_bundle(models, options=None):
    validate_efficient(models['efficient_sam3']['directory'])
    dino = Path(models['dinov3']['artifact'])
    dino_meta = read_manifest(dino.with_suffix('.json'), [dino.name, dino.with_suffix('.bin').name], 'fp16')
    if dino_meta.get('interface') not in ('dinov3-s-grid-cls', 'dinov3-grid-cls'):
        raise ValueError('Expected a DINOv3 grid and CLS descriptor')
    if options:
        options.check(dino_meta)
    check_grid(dino_meta['input_size'], dino_meta['patch_size'], dino_meta['num_register_tokens'])
    tracker = read_manifest(Path(models['nanotrack']['directory']) / 'manifest.json', NANOTRACK_FILES)
    if tracker.get('interface') != 'nanotrack-v3' or tracker.get('revision') != NANOTRACK_REVISION:
        raise ValueError('Pinned NanoTrack v3 artifacts required')
