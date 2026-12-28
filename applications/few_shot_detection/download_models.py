"""Download Intel EfficientSAM3 IRs and pinned DINOv3 and NanoTrack v3 weights."""
import argparse
import json
from pathlib import Path
import shutil

from dinov3_cases.runtime import ARTIFACTS
from dinov3_cases.platforms.intel.artifacts import (
    SCHEMA, EFFICIENT_ID, EFFICIENT_REVISION,
    EFFICIENT_VARIANT, EFFICIENT_FILES, digest, validate_efficient,
)


def download_efficient(destination):
    """Fetch pre-calibrated IRs without requantization or a Torch export."""
    from huggingface_hub import hf_hub_download
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / 'manifest.json'
    if manifest.is_file():
        try:
            validate_efficient(destination)
        except (OSError, ValueError):
            pass
        else:
            print(f'EfficientSAM3 cache hit: {destination}')
            return
    # Finish all network requests before replacing any files shared by both platforms.
    files = {name: hf_hub_download(EFFICIENT_ID, f'{EFFICIENT_VARIANT}/{name}', revision=EFFICIENT_REVISION)
             for name in EFFICIENT_FILES}
    manifest.unlink(missing_ok=True)
    for name, cached in files.items():
        shutil.copy2(cached, destination / name)
    data = dict(schema=SCHEMA, interface='efficient-sam3', weight_precision='int8_ptq_gpu',
                model_id=EFFICIENT_ID, revision=EFFICIENT_REVISION, variant=EFFICIENT_VARIANT,
                validation_kind='download-checksum', production_accuracy_verified=False,
                sha256={name: digest(destination / name) for name in EFFICIENT_FILES})
    temporary = manifest.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(manifest)
    print(f'efficient-sam3: {destination}')


def download_nanotrack(destination):
    from urllib.request import urlopen
    from dinov3_cases.platforms.intel.artifacts import NANOTRACK_REVISION, NANOTRACK_SOURCES
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in NANOTRACK_SOURCES.items():
        path = destination / name
        if not path.is_file() or digest(path) != expected:
            url = f'https://raw.githubusercontent.com/HonglinChu/SiamTrackers/{NANOTRACK_REVISION}/NanoTrack/models/nanotrackv3/{name}'
            temporary = path.with_suffix('.tmp')
            with urlopen(url, timeout=60) as response:
                temporary.write_bytes(response.read())
            if digest(temporary) != expected:
                temporary.unlink()
                raise ValueError(f'NanoTrack source checksum mismatch: {name}')
            temporary.replace(path)
    print(f'nanotrack: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['all', 'efficient-sam3', 'dinov3', 'nanotrack'], default='all')
    parser.add_argument('--destination', type=Path, default=ARTIFACTS)
    parser.add_argument('--config', type=Path, help='Intel platform YAML (default intel-gpu.yaml)')
    args = parser.parse_args()
    if args.target in ('all', 'nanotrack'):
        download_nanotrack(args.destination / 'intel/nanotrack/source')
    if args.target in ('all', 'efficient-sam3'):
        download_efficient(args.destination / 'intel/efficient-sam3')
    if args.target in ('all', 'dinov3'):
        from dinov3_cases.platforms.dinov3 import settings
        from dinov3_cases.platforms.dino_build import download
        options = settings('intel', args.config, root=args.destination)
        download(options)
        print(f'dinov3: {options.source}')


if __name__ == '__main__':
    main()
