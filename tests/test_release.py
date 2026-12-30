"""部署版離線測試。使用暫存權重和模擬指令，不建置映像或載入 GPU。"""
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import urlopen

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'applications/few_shot_detection'


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'deployment/scripts'))
    import release_start
    return release_start


def test_release_compose_has_no_host_files():
    config = yaml.safe_load((ROOT / 'compose.release.yaml').read_text())
    service = config['services']['detection']
    assert service['runtime'] == 'nvidia'
    assert 'build' not in service and service['pull_policy'] == 'never'
    assert set(config['volumes']) == {'engines', 'gallery'}
    assert set(service['volumes']) == {
        'engines:/opt/few-shot/applications/few_shot_detection/artifacts',
        'gallery:/opt/few-shot/applications/few_shot_detection/data',
    }


@pytest.mark.parametrize('profile,directory', [('standard', 'cat2real-dinov3-384'), ('efficient', 'dinov3-s')])
def test_prepare_offline_twice(release, monkeypatch, tmp_path, profile, directory):
    run = Mock()
    monkeypatch.setattr(release.subprocess, 'run', run)
    weights = tmp_path / 'weights'
    for name in ('sam3', directory):
        source = weights / name / 'source'
        source.mkdir(parents=True)
        (source / 'model.safetensors').write_bytes(b'weights')
    progress = SimpleNamespace()
    release.prepare(profile, progress, tmp_path, weights)
    cached = tmp_path / 'artifacts/sam3/vision-fp16-native.ts'
    cached.write_bytes(b'cached')
    release.prepare(profile, progress, tmp_path, weights)
    assert cached.read_bytes() == b'cached'
    for name in ('sam3', directory):
        assert (tmp_path / 'artifacts' / name / 'source').resolve() == weights / name / 'source'
    calls = [call.args[0] for call in run.call_args_list if call.args[0][0] != 'cmake']
    assert calls == [['./build_nvidia_models.sh', '--profile', profile,
                      '--target', target, '--reuse-sam3'] for target in ('dinov3', 'sam3')] * 2
    assert all(call.kwargs['check'] for call in run.call_args_list)


def test_prepare_missing_weight_stops_before_build(release, monkeypatch, tmp_path):
    run = Mock()
    monkeypatch.setattr(release.subprocess, 'run', run)
    with pytest.raises(FileNotFoundError):
        release.prepare('efficient', SimpleNamespace(), tmp_path, tmp_path / 'weights')
    run.assert_not_called()


def test_progress_page_and_port_handoff(release):
    with release.progress_page(0) as progress:
        progress.stage = '正在準備模型'
        url = f'http://127.0.0.1:{progress.server_port}'
        with urlopen(url, timeout=3) as response:
            assert 'location.reload()' in response.read().decode()
        with urlopen(url + '/api/status', timeout=3) as response:
            assert json.load(response) == {'startup': progress.stage}
    with release.progress_page(progress.server_port):
        pass


def test_entrypoint_runs_only_after_success(release, monkeypatch):
    monkeypatch.setenv('MODEL_PROFILE', 'standard')
    monkeypatch.setattr(release, 'progress_page', nullcontext)
    monkeypatch.setattr(release.os, 'chdir', Mock())
    launch = Mock()
    monkeypatch.setattr(release.os, 'execl', launch)
    prepare = Mock(side_effect=subprocess.CalledProcessError(1, 'compile'))
    monkeypatch.setattr(release, 'prepare', prepare)
    with pytest.raises(subprocess.CalledProcessError):
        release.main()
    launch.assert_not_called()
    prepare.side_effect = None
    release.main()
    prepare.assert_called_with('standard', None)
    launch.assert_called_once_with('./run.sh', './run.sh', '--profile', 'standard')


def test_sam3_cache_requires_matching_backend_source_and_validated_artifact(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(APP))
    monkeypatch.syspath_prepend(str(ROOT / 'packages/robotic_inference_sdk/src'))
    from build_models import digest, reusable_sam3, sam3_details
    source = tmp_path / 'source'
    source.mkdir()
    weights = source / 'model.safetensors'
    weights.write_bytes(b'weights')
    (source / 'config.json').write_text('{}')
    engine = tmp_path / 'vision.ts'
    backend = dict(gpu='Thor', tensorrt='11', capability=[11, 0], cuda='13')
    details = sam3_details(source, backend)
    assert not reusable_sam3(engine, details)
    engine.write_bytes(b'engine')
    metadata = engine.with_suffix('.json')
    data = dict(details, validated=True, artifact_sha256=digest(engine))
    metadata.write_text(json.dumps(data))
    assert reusable_sam3(engine, details)
    for change in (dict(gpu='other'), dict(tensorrt='12'), dict(capability=[10, 0]), dict(cuda='14')):
        assert not reusable_sam3(engine, sam3_details(source, {**backend, **change}))
    weights.write_bytes(b'updated')
    assert not reusable_sam3(engine, sam3_details(source, backend))
    metadata.write_text(json.dumps(dict(data, validated=False)))
    assert not reusable_sam3(engine, details)
    metadata.write_text('{')
    assert not reusable_sam3(engine, details)
    metadata.write_text(json.dumps(data))
    engine.write_bytes(b'damaged')
    assert not reusable_sam3(engine, details)


def test_preflight_needs_local_weights_and_never_invokes_docker(tmp_path):
    script = tmp_path / 'build_release.sh'
    shutil.copy(ROOT / script.name, script)
    docker = tmp_path / 'docker'
    docker.write_text('#!/bin/bash\nexit 99\n')
    docker.chmod(0o755)
    def check(profile):
        return subprocess.run([script, '--profile', profile, '--check'],
                              env={'PATH': f'{tmp_path}:/usr/bin'}, capture_output=True)
    assert check('efficient').returncode == 1
    assert check('unknown').returncode == 2
    for name, files in (
        ('sam3', ['vocab.json', 'merges.txt', 'tokenizer_config.json']),
        ('dinov3-s', ['preprocessor_config.json']),
    ):
        source = tmp_path / APP.relative_to(ROOT) / 'artifacts' / name / 'source'
        source.mkdir(parents=True)
        for filename in [*files, 'config.json', 'model.safetensors']:
            (source / filename).write_bytes(b'placeholder')
    assert check('efficient').returncode == 0
    assert check('standard').returncode == 1
    assert not (tmp_path / 'dist').exists()
