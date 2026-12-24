"""Host orchestration and complete application setup without a Docker daemon."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'applications/few_shot_detection'


def run_start(*args, env=None):
    return subprocess.run(['bash', str(ROOT / 'start.sh'), *args], cwd='/tmp',
                          env=env, capture_output=True, text=True)


@pytest.mark.parametrize('app,alias', [('intel', 'linux'), ('nvidia', 'jetson')])
def test_compose_configuration(app, alias):
    if not shutil.which('docker') or subprocess.run(['docker', 'compose', 'version'], capture_output=True).returncode:
        pytest.skip('Docker Compose CLI required')
    env = dict(os.environ, HOST_WORKSPACE=str(ROOT), HOST_USER_UID='1000', HOST_USER_GID='1000',
               COMPOSE_PROJECT_NAME='script-test', APP_PLATFORM=app)
    result = run_start('--platform', app, '--config', env=env)
    assert result.returncode == 0, result.stderr
    legacy = run_start('--platform', alias, '--config', env=env)
    assert legacy.returncode == 0, legacy.stderr
    config = yaml.safe_load(result.stdout)
    assert yaml.safe_load(legacy.stdout) == config
    service = config['services']['isaac-ros']
    assert config['name'] == 'script-test'
    assert service['environment']['APP_PLATFORM'] == app
    assert service['volumes'][0]['source'] == str(ROOT)
    assert service['environment']['ROS_AUTOMATIC_DISCOVERY_RANGE'] == 'LOCALHOST'
    assert service['network_mode'] == service['ipc'] == 'host'
    assert service['healthcheck']['test'][0] == 'CMD-SHELL'
    build = service['build']
    assert (Path(build['context']) / build['dockerfile']).is_file()
    if app == 'intel':
        assert build['dockerfile'] == 'Dockerfile.intel'
        assert service['image'] == 'script-test:local'
        assert service['environment']['DINOV3_VENV'] == '/workspaces/few-shot-detection/.venv'
        assert 'runtime' not in service and 'privileged' not in service
    else:
        assert build['dockerfile'] == 'Dockerfile.isaac-ros'
        assert service['runtime'] == 'nvidia'
        assert service['healthcheck']['start_period'] == '5s'
        assert 'device_cgroup_rules' not in service


@pytest.mark.parametrize('platform,app', [
    ('intel', 'intel'), ('nvidia', 'nvidia'), ('linux', 'intel'), ('jetson', 'nvidia'),
    ('auto', 'nvidia' if Path('/etc/nv_tegra_release').is_file() else 'intel'),
])
def test_setup_executes_inside_container(tmp_path, platform, app):
    docker = tmp_path / 'docker'
    docker.write_text("#!/usr/bin/env python3\nimport os, sys, json\n"
                      "with open(os.environ['CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    docker.chmod(0o755)
    calls = tmp_path / 'calls'
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", HOST_WORKSPACE=str(ROOT),
               HOST_USER_UID='1000', HOST_USER_GID='1000', CALLS=str(calls))
    env.pop('APP_PLATFORM', None)
    result = run_start('--platform', platform, '--setup', env=env)
    assert result.returncode == 0, result.stderr
    invocations = [json.loads(line) for line in calls.read_text().splitlines()]
    for invocation in invocations[-2:]:
        files = [Path(invocation[i+1]).name for i, arg in enumerate(invocation) if arg == '-f']
        assert files[:2] == ['compose.yaml', f'compose.{app}.yaml']
    assert 'up' in invocations[-2]
    assert '--build' in invocations[-2]
    assert invocations[-1][-7:] == ['-T', '--user', 'admin', 'isaac-ros', 'bash', './setup.sh', app]


@pytest.mark.parametrize('args', [('--platform',), ('--platform', 'invalid'), ('--platform', 'qualcomm'), ('--down', '--setup')])
def test_invalid_options(args):
    assert run_start(*args).returncode == 2


def test_linux_rejects_pytorch_cpu():
    result = run_start('--platform', 'linux', '--setup',
                       env=dict(os.environ, APP_PLATFORM='cpu'))
    assert result.returncode == 2
    assert 'OpenVINO' in result.stderr


@pytest.mark.parametrize('script', ['setup.sh',
                                  'applications/few_shot_detection/scripts/setup.sh'])
def test_setup_rejects_pytorch_cpu(script):
    result = subprocess.run(['bash', str(ROOT / script), 'cpu'],
                            capture_output=True, text=True)
    assert result.returncode == 2


def test_runtime_rejects_old_cpu_environment(tmp_path):
    (tmp_path / 'few-shot-platform').write_text('cpu\n')
    env = dict(os.environ, DINOV3_VENV=str(tmp_path))
    env.pop('APP_PLATFORM', None)
    result = subprocess.run(['bash', '-c', 'source "$1"', 'bash',
                             str(APP / 'scripts/runtime_env.sh')],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert 'OpenVINO' in result.stderr


@pytest.mark.parametrize('platform,relative', [
    ('intel', '.venv'), ('nvidia', 'applications/few_shot_detection/.venv'),
])
def test_runtime_default_venv(platform, relative):
    env = dict(os.environ, APP_PLATFORM=platform)
    env.pop('DINOV3_VENV', None)
    result = subprocess.run(['bash', '-ec', 'source "$1"; echo "$VIRTUAL_ENV"', 'bash',
                             str(APP / 'scripts/runtime_env.sh')], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == ROOT / relative


def test_setup_and_runtime_reject_mismatched_venv(tmp_path):
    (tmp_path / 'few-shot-platform').write_text('intel\n')
    env = dict(os.environ, APP_PLATFORM='nvidia', DINOV3_VENV=str(tmp_path), PYTHON_BIN='unused')
    for cmd in (['bash', str(ROOT / 'setup.sh')], ['bash', '-c', 'source "$1"', 'bash', str(APP / 'scripts/runtime_env.sh')]):
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert result.returncode != 0
        assert 'DINOV3_VENV' in result.stderr


@pytest.mark.parametrize('app,env_only', [('intel', False), ('nvidia', False), ('nvidia', True)])
def test_setup_installs_application_recipe(tmp_path, app, env_only):
    python = tmp_path / 'python'
    calls = tmp_path / 'calls'
    venv = tmp_path / 'venv'
    python.write_text("#!/usr/bin/env python3\nimport json, os, pathlib, sys\n"
        "with open(os.environ['CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if 'venv' in sys.argv:\n"
        "    p = pathlib.Path(sys.argv[-1]) / 'bin'; p.mkdir(parents=True, exist_ok=True)\n"
        "    (p / 'python').symlink_to(pathlib.Path(__file__).resolve())\n")
    python.chmod(0o755)
    env = dict(os.environ, PYTHON_BIN=str(python), DINOV3_VENV=str(venv), CALLS=str(calls))
    result = subprocess.run(['bash', str(ROOT / 'setup.sh'), *(['--env-only'] if env_only else []), app],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    invocations = [json.loads(line) for line in calls.read_text().splitlines()]
    install = next(c for c in invocations if '-r' in c)
    requirements = 'requirements-intel.txt' if app == 'intel' else 'requirements.txt'
    assert Path(install[install.index('-r') + 1]) == APP / requirements
    assert any(str(APP) in args for args in invocations)
    if app == 'intel':
        assert all(c[0] == '-I' for c in invocations)
        assert 'check_kcf' not in calls.read_text()
        assert (venv / 'few-shot-platform').read_text().strip() == 'intel'
    elif env_only:
        assert 'check_kcf' not in calls.read_text()
    else:
        assert 'check_kcf' in invocations[-1][-1]


@pytest.mark.skipif(not Path('/opt/ros/jazzy/setup.bash').is_file(), reason='ROS Jazzy required')
@pytest.mark.parametrize('script', ['run.sh', 'run_camera.sh'])
@pytest.mark.parametrize('profile', [None, 'FASTDDS_DEFAULT_PROFILES_FILE', 'FASTRTPS_DEFAULT_PROFILES_FILE'])
def test_ros_launch_environment(tmp_path, script, profile):
    # Use ROS setup, but capture the final command before it accesses any hardware.
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name in ('python', 'ros2'):
        command = bin_dir / name
        command.write_text("""#!/usr/bin/python3
import json, os, sys
if sys.argv[1] != 'pkg':
    keys = ('FASTDDS_DEFAULT_PROFILES_FILE', 'FASTRTPS_DEFAULT_PROFILES_FILE',
            'ROS_AUTOMATIC_DISCOVERY_RANGE', 'ROS_STATIC_PEERS', 'ROS_DISCOVERY_SERVER', 'ROS_LOCALHOST_ONLY')
    print(json.dumps([sys.argv[1:], {k: os.environ[k] for k in keys if k in os.environ}]))
""")
        command.chmod(0o755)
    overlay = tmp_path / 'setup.bash'
    overlay.write_text('export PATH="$DINOV3_VENV/bin:$PATH"\nexport ROS_STATIC_PEERS=remote\n')
    env = dict(os.environ, APP_PLATFORM='intel', DINOV3_VENV=str(tmp_path), ORBBEC_SETUP=str(overlay),
               ROS_AUTOMATIC_DISCOVERY_RANGE='SUBNET', ROS_DISCOVERY_SERVER='remote', ROS_LOCALHOST_ONLY='1')
    env.pop('FASTDDS_DEFAULT_PROFILES_FILE', None)
    env.pop('FASTRTPS_DEFAULT_PROFILES_FILE', None)
    if profile:
        env[profile] = 'custom.xml'
    result = subprocess.run([str(ROOT / script), 'one argument'], cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args, settings = json.loads(result.stdout)
    assert args[-1] == 'one argument'
    if script == 'run.sh':
        assert args[0] == str(APP / 'launch_pipeline.py')
    else:
        assert args[:2] == ['launch', 'orbbec_camera']
    assert settings == {
        'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST',
        profile or 'FASTRTPS_DEFAULT_PROFILES_FILE': 'custom.xml' if profile else str(APP / 'config/fastdds_rgbd.xml'),
    }
