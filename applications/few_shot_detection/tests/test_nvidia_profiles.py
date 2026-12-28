"""NVIDIA build, ROS and single-image profile agreement without GPUs or downloads."""
import sys
from unittest.mock import Mock

import pytest
from PIL import Image
from robotic_inference.configuration import read_yaml

from dinov3_cases.platforms import NVIDIA_PROFILES, load_pipeline
from dinov3_cases.platforms.dinov3 import CAT_ID, META_ID, settings
from dinov3_cases.platforms.intel.artifacts import EFFICIENT_ID
from dinov3_cases.platforms.nvidia.pipeline import Pipeline
from dinov3_cases.runtime import PROJECT


@pytest.mark.parametrize('profile,detector,model_id', [
    ('standard', 'sam3', CAT_ID), ('efficient', 'efficient-sam3', META_ID),
])
@pytest.mark.parametrize('selection', ['profile', 'config'])
def test_build_matches_runtime(tmp_path, monkeypatch, profile, detector, model_id, selection):
    monkeypatch.syspath_prepend(str(PROJECT))
    import build_models
    config = PROJECT / NVIDIA_PROFILES[profile]
    value = profile if selection == 'profile' else str(config)
    monkeypatch.setattr(sys, 'argv', ['build', '--' + selection, value, '--download',
                                      '--artifacts', str(tmp_path)])
    build = Mock()
    monkeypatch.setattr(build_models, 'build', build)
    build_models.main()
    assert [call.args[0] for call in build.call_args_list] == ['dinov3', detector]
    args = build.call_args.args[1]
    assert args.config == config and args.download
    with load_pipeline(config) as pipeline:
        assert args.detector_path == tmp_path / pipeline.detector_path.relative_to(PROJECT / 'artifacts')
        assert pipeline.dino == settings('nvidia', args.config)
        assert pipeline.dino.model_id == model_id
        assert pipeline.tracker_backend == 'kcf'


def test_efficient_uses_intel_detector_and_separate_tensorrt_encoder(monkeypatch):
    with load_pipeline(NVIDIA_PROFILES['efficient']) as pipeline:
        status = pipeline.status()
        assert status['grounding_model_id'] == EFFICIENT_ID
        assert status['grounding_backend'] == 'openvino'
        assert status['grounding_devices'] == {'encoders': 'CPU', 'decoder': 'CPU'}
        assert status['inference_backend'] == 'trt'
        assert pipeline.dino.source == settings('intel').source
        assert pipeline.dino.input_size == settings('intel').input_size == 512
        assert pipeline.dino.artifact not in (settings('intel').artifact, settings('nvidia').artifact)
        encoder, detector = Mock(), Mock()
        monkeypatch.setattr('dinov3_cases.platforms.nvidia.encoder.Encoder', encoder)
        monkeypatch.setattr('dinov3_cases.platforms.nvidia.pipeline.load_efficient', detector)
        pipeline.load_models()
        encoder.assert_called_once_with(pipeline.dino.artifact, options=pipeline.dino, roi_backend='cuda')
        detector.assert_called_once_with(pipeline.detector_path)
    detector.return_value.close.assert_called_once()


def test_efficient_config_rejects_mixed_detectors_and_unsupported_gpu():
    path = PROJECT / NVIDIA_PROFILES['efficient']
    data = read_yaml(path)
    data['models']['sam3'] = {'artifact': 'sam3.ts'}
    with pytest.raises(ValueError, match='exactly one'):
        Pipeline(path, config=data)
    del data['models']['sam3']
    data['execution']['device'] = 'GPU'
    with pytest.raises(ValueError, match='CPU'):
        Pipeline(path, config=data)


@pytest.mark.parametrize('argv', [
    ['--profile', 'efficient', '--target', 'sam3'],
    ['--target', 'efficient-sam3'],
    ['--profile', 'efficient', '--config', 'nvidia.yaml'],
])
def test_incompatible_build_options_fail_before_download(monkeypatch, argv):
    monkeypatch.syspath_prepend(str(PROJECT))
    import build_models
    monkeypatch.setattr(sys, 'argv', ['build', '--download', *argv])
    monkeypatch.setattr(build_models, 'build', Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        build_models.main()
    assert error.value.code == 2


def test_ros_and_standalone_select_efficient(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.setenv('APP_PLATFORM', 'nvidia')
    import launch_pipeline
    from few_shot_detection.__main__ import main
    config = NVIDIA_PROFILES['efficient']
    execute = Mock()
    monkeypatch.setattr(launch_pipeline.os, 'execv', execute)
    monkeypatch.setattr(sys, 'argv', ['run', '--profile', 'efficient', '--ros-args', '-p', 'port:=0'])
    launch_pipeline.main()
    assert execute.call_args.args[1][-4:] == ['-p', f'platform_config:={config}', '-p', 'port:=0']
    image = tmp_path / 'image.png'
    Image.new('RGB', (16, 16)).save(image)
    monkeypatch.setattr(sys, 'argv', ['infer', '--profile', 'efficient', '--image', str(image)])
    monkeypatch.setattr('few_shot_detection.standalone.read_settings', lambda path: {})
    seen = []
    def infer(pipeline, image):
        seen.append(pipeline.config_path)
        return []
    monkeypatch.setattr(Pipeline, 'infer', infer)
    main()
    assert seen == [PROJECT / config]
