"""Real OpenVINO inference with small random official HF models, offline."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip('openvino')
from dinov3_cases.platforms.intel.runtime import Runtime, Cosine


def test_real_dinov3_ir_roi_and_gallery(tmp_path):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    from dinov3_cases.platforms.intel.encoder import Encoder
    from dinov3_cases.recognition.gallery_matching import ObjectGallery, recognize_objects
    from dinov3_cases.platforms.intel.feature_ops import NumpyFeatureOps
    model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, patch_size=16, num_register_tokens=4)).eval()
    model.set_attn_implementation('eager')
    processor = SimpleNamespace(do_rescale=True, rescale_factor=1/255, do_normalize=True,
                                image_mean=[.485, .456, .406], image_std=[.229, .224, .225])
    artifact = tmp_path / 'dinov3.xml'
    from dinov3_cases.platforms.intel.export import export_dino
    export_dino(model, artifact)
    artifact.with_suffix('.json').write_text(json.dumps(dict(
        input_size=512, patch_size=16, num_register_tokens=4, model_id='tiny-random-dinov3',
        image_mean=processor.image_mean, image_std=processor.image_std)))
    runtime = Runtime('CPU', 'f32')
    encoder = Encoder(artifact, runtime)
    image = Image.new('RGB', (40, 30), 'red')
    gallery_dir = tmp_path / 'gallery'
    (gallery_dir / 'red').mkdir(parents=True)
    image.save(gallery_dir / 'red/ref.png')
    gallery = ObjectGallery(NumpyFeatureOps(Cosine(runtime)))
    gallery.refresh(gallery_dir, encoder, encoder.size, 16)
    diagnostics = []
    result = recognize_objects(image, [dict(bbox=[0, 0, 40, 30], detection_score=.9)],
                               encoder, gallery, encoder.size, 16, .9, diagnostics=diagnostics)
    assert result[0]['label'] == 'red'
    assert result[0]['score'] == pytest.approx(1., abs=1e-5)
    assert 'heatmap' in diagnostics[0]['views']


def test_device_selection_has_no_fallback():
    with pytest.raises(RuntimeError, match='No fallback'):
        Runtime('GPU.999', 'f16')


def test_intel_runtime_modules_do_not_import_torch():
    from dinov3_cases.runtime import PROJECT
    code = '''
import sys
sys.path[:0] = sys.argv[1:]
from dinov3_cases.platforms import load_pipeline
from dinov3_cases.platforms.intel import encoder, efficient_sam3, nanotrack, feature_ops
from dinov3_cases.recognition import gallery_matching, diagnostics
p = load_pipeline('config/platforms/intel.yaml')
assert p.status()['inference_backend'] == 'openvino'
from dinov3_cases.config import default_parameters, validate_parameters
from dinov3_cases import live_state
parameters = {**default_parameters(), **p.tracker_defaults}
validate_parameters(parameters.__getitem__)
p.validate_tracker(parameters.__getitem__)
assert 'dinov3_cases.platforms.nvidia.nvdcf' not in sys.modules
assert 'torch' not in sys.modules
assert not any(n.startswith('dinov3_cases.platforms.nvidia') for n in sys.modules)
'''
    subprocess.run([sys.executable, '-I', '-c', code,
                    str(PROJECT / 'src/dinov3_cases'),
                    str(PROJECT.parents[1] / 'packages/robotic_inference_sdk/src')], check=True)


def test_manifest_rejects_modified_artifact(tmp_path):
    from dinov3_cases.platforms.intel.artifacts import SCHEMA, digest, read_manifest
    artifact = tmp_path / 'model.bin'
    artifact.write_bytes(b'original')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema=SCHEMA, weight_precision='fp16',
                                       sha256={'model.bin': digest(artifact)})))
    read_manifest(manifest, ['model.bin'])
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        read_manifest(manifest, ['model.bin'])


def test_manifest_rejects_fp32(tmp_path):
    from dinov3_cases.platforms.intel.artifacts import SCHEMA, read_manifest
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema=SCHEMA, weight_precision='fp32')))
    with pytest.raises(ValueError, match='precision'):
        read_manifest(manifest, [])


def test_smoke_validation_records_compression_error_separately():
    from dinov3_cases.platforms.intel.export import output_report
    reference = np.zeros(3, dtype=np.float32)
    report = output_report(reference, np.full(3, .05, dtype=np.float32))
    assert report['passed']
    assert not report['reference_allclose']
    assert report['max_absolute_error'] == pytest.approx(.05)


@pytest.mark.parametrize('result', [np.array([np.nan]), np.array([np.inf]),
                                   np.zeros((1, 1)), np.zeros(1, dtype=np.float16)])
def test_smoke_validation_rejects_invalid_outputs(result):
    from dinov3_cases.platforms.intel.export import output_report
    assert not output_report(np.zeros(1, dtype=np.float64), result)['passed']
