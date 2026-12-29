"""Offline DINOv3 model changes, cache invalidation and platform compatibility."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from dinov3_cases.platforms import NVIDIA_PROFILES, load_pipeline
from dinov3_cases.platforms.dinov3 import CAT_ID, META_ID, settings, digest, inspect_source
from dinov3_cases.platforms.dino_build import reusable, resolve_source


def test_deployment_defaults_and_new_model_selection(tmp_path):
    intel = settings('intel', root=tmp_path)
    nvidia = settings('nvidia', root=tmp_path)
    assert (intel.model_id, intel.input_size, intel.max_batch_size) == (META_ID, 512, 1)
    assert (nvidia.model_id, nvidia.input_size, nvidia.max_batch_size) == (CAT_ID, 384, 8)
    assert intel.artifact == tmp_path / 'intel/dinov3/dinov3.xml'
    assert nvidia.artifact.name == 'cat2real-fp32-batch8-trt.ts'
    other = settings('nvidia', models={'dinov3': {'model_id': META_ID}}, root=tmp_path)
    assert other.input_size == 'auto' and other.revision == intel.revision
    assert other.source != nvidia.source and other.artifact != nvidia.artifact
    legacy = settings('nvidia', tmp_path/'config.yaml', models={'cat2real': {'artifact': 'old.ts'}})
    assert legacy.artifact == tmp_path / 'old.ts' and legacy.max_batch_size == 1


def test_efficient_selects_fp16_without_changing_standard():
    with load_pipeline(NVIDIA_PROFILES['efficient']) as efficient, load_pipeline(NVIDIA_PROFILES['standard']) as standard:
        assert (efficient.dino.model_id, efficient.dino.input_size, efficient.dino.precision) == (META_ID, 512, 'fp16')
        assert efficient.dino.artifact.name == 'dinov3-fp16-batch8-trt.ts'
        assert standard.dino.precision == 'fp32'
        assert efficient.detector_path == standard.detector_path


@pytest.mark.parametrize('option', [{'input_size': 0}, {'precision': 'fp16'}, {'max_batch_size': 9},
                                    {'revision': 'main'}, {'input_size': True}, {'unknown': 3}])
def test_invalid_settings(option):
    with pytest.raises(ValueError):
        settings('nvidia', models={'dinov3': option})


@pytest.mark.parametrize('precision', ['fp32', 'fp16'])
def test_nvidia_nondefault_metadata_cpu_roi_and_cache(tmp_path, monkeypatch, precision):
    import torch
    from dinov3_cases.platforms.nvidia import encoder
    from dinov3_cases.platforms.nvidia.artifacts import read_dino_metadata

    options = settings('nvidia', models={'dinov3': {'model_id': META_ID, 'precision': precision}}, root=tmp_path)
    path = options.artifact
    path.parent.mkdir(parents=True)
    path.write_bytes(b'test')
    spec = dict(model_id=META_ID, revision=options.revision, input_size=224, processor_size=224,
                hidden_size=384, patch_size=16, num_register_tokens=4, tokens=201,
                conversion=dict(platform='nvidia', precision=precision, max_batch_size=8, gpu='A'),
                source_sha256={'model.safetensors': 'original'})
    info = dict(**spec, validated=True, artifact_sha256=digest(path), dtype=precision,
                input_shape=[1, 3, 224, 224], max_shape=[8, 3, 224, 224],
                rescale_factor=1/255, image_mean=[.5]*3, image_std=[.25]*3)
    wrong_dtype = 'fp32' if precision == 'fp16' else 'fp16'
    path.with_suffix('.json').write_text(json.dumps(dict(info, dtype=wrong_dtype)))
    assert not reusable(path, spec)
    with pytest.raises(ValueError, match='settings mismatch'):
        read_dino_metadata(path, options)
    path.with_suffix('.json').write_text(json.dumps(info))
    assert reusable(path, spec)
    assert not reusable(path, dict(spec, conversion=dict(spec['conversion'], gpu='B')))
    assert not reusable(path, dict(spec, source_sha256={'model.safetensors': 'changed'}))
    assert options.display_size == 224

    class Backbone:
        metadata = read_dino_metadata(path, options)
        minimum = metadata['input_shape']
        maximum = metadata['max_shape']
        config = SimpleNamespace(**metadata)
        device = 'cpu'
        description = 'test'

        def __call__(self, pixel_values):
            assert tuple(pixel_values.shape) == (1, 3, 224, 224)
            assert pixel_values[0, 0, 0, 0].item() == pytest.approx(2.)
            return SimpleNamespace(last_hidden_state=torch.ones(1, 201, 384),
                                   pooler_output=torch.ones(1, 384))

    monkeypatch.setattr(encoder, 'TRTBackbone', lambda *a, **kw: Backbone())
    model = encoder.Encoder(path, options=options, roi_backend='cpu')
    preview, patches, descriptor = model.encode_regions(Image.new('RGB', (15, 35)), [[0, 0, 15, 35]])[0]
    assert preview.size == (224, 224) and patches.shape == (196, 384) and descriptor.shape == (384,)
    path.write_bytes(b'corrupt')
    assert not reusable(path, spec)
    with pytest.raises(ValueError, match='checksum'):
        read_dino_metadata(path, options)


def test_local_dino_conversion_and_cache(tmp_path, monkeypatch):
    pytest.importorskip('openvino')
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    from dinov3_cases.runtime import PROJECT
    from dinov3_cases.platforms.intel import export
    from dinov3_cases.platforms.intel.encoder import Encoder
    from dinov3_cases.platforms.intel.runtime import Runtime
    monkeypatch.syspath_prepend(str(PROJECT))
    from build_intel_models import build_dino
    source = tmp_path / 'source'
    model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, patch_size=8, num_register_tokens=2))
    model.save_pretrained(source)
    processor = dict(image_processor_type='DINOv3ViTImageProcessorFast', size=dict(height=64, width=64),
                     do_normalize=True, image_mean=[.1]*3, image_std=[.25]*3, rescale_factor=1/127)
    (source / 'preprocessor_config.json').write_text(json.dumps(processor))
    opts = settings('intel', models={'dinov3': {'model_id': 'example/tiny'}}, root=tmp_path)
    build_dino(opts, source)
    assert opts.display_size == 64
    enc = Encoder(opts.artifact, Runtime('CPU', 'f32'))
    assert enc.metadata['tokens'] == 67 and enc.stride == 8
    assert enc.metadata['rescale_factor'] == pytest.approx(1/127)
    _, grid, cls = enc.encode_regions(Image.new('RGB', (32, 32)), [[0, 0, 32, 32]])[0]
    assert grid.shape == (64, 32) and cls.shape == (32,)
    def fail(*args):
        raise RuntimeError('export attempted')
    monkeypatch.setattr(export, 'export_dino', fail)
    build_dino(opts, source)
    with pytest.raises(RuntimeError, match='export attempted'):
        build_dino(opts, source, force=True)
    assert opts.artifact.is_file()
    processor['size'] = dict(height=72, width=72)
    (source / 'preprocessor_config.json').write_text(json.dumps(processor))
    with pytest.raises(RuntimeError, match='export attempted'):
        build_dino(opts, source)
    invalid = settings('intel', models={'dinov3': {'input_size': 70}})
    with pytest.raises(ValueError, match='divisible'):
        inspect_source(invalid, source)
    (source / 'download-source.json').write_text(json.dumps(dict(model_id='other/id', revision=None)))
    with pytest.raises(ValueError, match='does not match'):
        resolve_source(opts, source)
