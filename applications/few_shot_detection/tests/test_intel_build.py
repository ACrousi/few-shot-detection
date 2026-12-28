"""Intel download/build orchestration without network, model weights or GPU."""
import sys
from unittest.mock import Mock

import pytest
import yaml

from dinov3_cases.platforms import deployment_configs
from dinov3_cases.platforms.dinov3 import settings
from dinov3_cases.runtime import PROJECT


@pytest.fixture
def builder(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PROJECT))
    import build_intel_models as module
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('APP_PLATFORM', 'intel')
    calls = Mock()
    for name in ('download_efficient', 'validate_efficient', 'download_nanotrack',
                 'build_nanotrack', 'download', 'build_dino'):
        monkeypatch.setattr(module, name, getattr(calls, name))

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['build_intel_models.py', *args])
        module.main()
        return calls
    return run


def test_intel_build_matches_deployment(builder):
    calls = builder('--profile', 'efficient', '--download')
    _, config = deployment_configs('efficient')
    assert config == 'config/platforms/intel-gpu.yaml'
    dino = settings('intel', PROJECT / config)
    calls.download.assert_called_once_with(dino)
    calls.build_dino.assert_called_once_with(dino, None, None, False)
    detector = PROJECT / 'artifacts/intel/efficient-sam3'
    calls.download_efficient.assert_called_once_with(detector)
    calls.validate_efficient.assert_called_once_with(detector)
    tracker = PROJECT / 'artifacts/intel/nanotrack'
    calls.download_nanotrack.assert_called_once_with(tracker / 'source')
    calls.build_nanotrack.assert_called_once_with(tracker / 'source', tracker)


@pytest.mark.parametrize('target,expected', [
    ('efficient-sam3', ['download_efficient', 'validate_efficient']),
    ('nanotrack', ['download_nanotrack', 'build_nanotrack']),
    ('dinov3', ['download', 'build_dino']),
])
def test_single_target_only_downloads_its_inputs(builder, target, expected):
    calls = builder('--target', target, '--download')
    assert [call[0] for call in calls.mock_calls] == expected


def test_offline_build_resolves_directories_relative_to_yaml(builder, tmp_path):
    data = yaml.safe_load((PROJECT / 'config/platforms/intel.yaml').read_text())
    data['models']['efficient_sam3']['directory'] = '../ir/detector'
    data['models']['nanotrack']['directory'] = '../ir/tracker'
    data['models']['dinov3']['artifact'] = '../ir/encoder.xml'
    config = tmp_path / 'config/custom.yaml'
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(data))
    calls = builder('--config', 'config/custom.yaml')
    assert [call[0] for call in calls.mock_calls] == ['validate_efficient', 'build_nanotrack', 'build_dino']
    calls.validate_efficient.assert_called_once_with(tmp_path / 'ir/detector')
    calls.build_nanotrack.assert_called_once_with(tmp_path / 'ir/tracker/source', tmp_path / 'ir/tracker')
    assert calls.build_dino.call_args.args[0].artifact == tmp_path / 'ir/encoder.xml'


def test_explicit_sources_are_never_download_destinations(builder, tmp_path):
    calls = builder('--download', '--dinov3-source', str(tmp_path / 'hf'),
                    '--nanotrack-source', str(tmp_path / 'onnx'), '--output', str(tmp_path / 'out'))
    calls.download.assert_not_called()
    calls.download_nanotrack.assert_not_called()
    calls.download_efficient.assert_called_once_with(tmp_path / 'out/efficient-sam3')
    calls.build_nanotrack.assert_called_once_with(tmp_path / 'onnx', tmp_path / 'out/nanotrack')
    assert calls.build_dino.call_args.args[1:3] == (tmp_path / 'hf', tmp_path / 'out')
