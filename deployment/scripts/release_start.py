"""Jetson 離線部署的容器入口。只在目標機器上準備 GPU 產物。"""
from contextlib import contextmanager
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
from threading import Thread


ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / 'applications/few_shot_detection'
DINO_DIRS = {'efficient': 'dinov3-s', 'standard': 'cat2real-dinov3-384'}

PAGE = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>正在準備辨識服務</title>
<style>body{font:18px/1.7 system-ui;background:#121923;color:#eef5ff;margin:12vh auto;
max-width:34rem;padding:1rem}progress{width:100%;accent-color:#57ccb9}p{color:#b7c8de}</style>
<h2>正在準備辨識服務</h2><progress></progress>
<h3 id="step">正在檢查執行環境…</h3>
<p>首次啟動或快取不相容時，會在這台裝置上建置模型。完成後此頁會自動切換。</p>
<script>
async function refresh() {
  try {
    const response = await fetch('/api/status', {cache:'no-store'});
    if (response.ok) {
      const state = await response.json();
      if (!state.startup) return location.reload();
      document.getElementById('step').textContent = state.startup;
    }
  } catch {
    document.getElementById('step').textContent = '等候辨識服務連線…';
  }
  setTimeout(refresh, 2000);
}
refresh();
</script></html>""".encode()


class ProgressHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/status':
            body = json.dumps({'startup': self.server.stage}).encode()
            content_type = 'application/json'
        elif self.path == '/':
            body = PAGE
            content_type = 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextmanager
def progress_page(port=8090):
    with ThreadingHTTPServer(('127.0.0.1', port), ProgressHandler) as server:
        server.stage = '正在檢查執行環境…'
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def prepare(profile, progress, app=APP, weights=Path('/opt/weights')):
    artifacts = app / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    with (artifacts / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # 讓原有載入器在引擎旁找到 source，權重永遠來自本次映像。
        for name in ('sam3', DINO_DIRS[profile]):
            source = weights / name / 'source'
            if not (source / 'model.safetensors').is_file():
                raise FileNotFoundError(f'映像缺少 {profile} 所需權重：{source}')
            link = artifacts / name / 'source'
            link.parent.mkdir(exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(source, target_is_directory=True)
            if link.readlink() != source:
                raise RuntimeError(f'引擎快取內有非預期的權重連結：{link}')

        # JetPack 的 NvBuf 函式庫可能在啟動容器時才由主機提供。
        progress.stage = '1/3　準備 DeepStream NvDCF 追蹤器'
        build = app / 'build/nvdcf'
        subprocess.run(['cmake', '-S', app / 'native', '-B', build,
                        '-DCMAKE_BUILD_TYPE=Release'], check=True)
        subprocess.run(['cmake', '--build', build, '--parallel'], check=True)
        for step, target in enumerate(('dinov3', 'sam3'), 2):
            progress.stage = f'{step}/3　檢查 {target.upper()} 快取，必要時建置並驗證模型'
            print(progress.stage, flush=True)
            subprocess.run(['./build_nvidia_models.sh', '--profile', profile,
                            '--target', target, '--reuse-sam3'], cwd=ROOT, check=True)


def main():
    profile = os.environ['MODEL_PROFILE']
    if profile not in DINO_DIRS:
        raise ValueError(f'無效的部署模型組合：{profile}')
    os.chdir(ROOT)
    with progress_page() as progress:
        prepare(profile, progress)
    print(f'模型準備完成，正在啟動 {profile} 辨識服務。', flush=True)
    os.execl('./run.sh', './run.sh', '--profile', profile)


if __name__ == '__main__':
    main()
