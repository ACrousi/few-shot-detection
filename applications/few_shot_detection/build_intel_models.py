"""Prepare EfficientSAM3 INT8 and export NanoTrack v3 and DINOv3 OpenVINO FP16 models."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dinov3_cases.runtime import PROJECT
from dinov3_cases.platforms import INTEL_PROFILES
from dinov3_cases.platforms.intel.artifacts import SCHEMA, digest, validate_efficient
from dinov3_cases.platforms.intel.pipeline import Pipeline
from dinov3_cases.platforms.dino_build import describe, download, resolve_source, reusable
from download_models import download_efficient, download_nanotrack


def write_manifest(path, data, precision, *, validation_kind='inference-smoke'):
    directory = path.parent
    files = [p for p in directory.iterdir() if p.suffix in ('.xml', '.bin')]
    data.update(schema=SCHEMA, weight_precision=precision,
                validation_kind=validation_kind,
                sha256={p.name: digest(p) for p in files})
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def build_dino(options, directory=None, output=None, force=False):
    import openvino as ov
    import torch
    from transformers import AutoModel
    from dinov3_cases.platforms.intel.export import export_dino

    source, revision = resolve_source(options, directory)
    path = output / 'dinov3/dinov3.xml' if output else options.artifact
    spec = describe(options, source, revision, dict(openvino=ov.__version__, schema=SCHEMA))
    if not force and reusable(path, spec):
        print(f'DINOv3 cache hit: {path}')
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = AutoModel.from_pretrained(str(source), local_files_only=True, dtype=torch.float32,
                                      attn_implementation='eager').eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        artifact = Path(staging) / path.name
        report = export_dino(model, artifact, spec['input_size'])
        write_manifest(artifact.with_suffix('.json'), dict(**spec, interface='dinov3-grid-cls',
            validation=report, validated=True, validation_device='CPU',
            production_accuracy_verified=False), 'fp16', validation_kind='pytorch-comparison')
        for suffix in ('.bin', '.xml', '.json'):
            artifact.with_suffix(suffix).replace(path.with_suffix(suffix))
    print(f'DINOv3 FP16: {path}')


def build_nanotrack(source, destination):
    import openvino as ov
    from dinov3_cases.platforms.intel.artifacts import NANOTRACK_ID, NANOTRACK_REVISION, NANOTRACK_SOURCES
    for name, expected in NANOTRACK_SOURCES.items():
        if digest(source / name) != expected:
            raise ValueError(f'NanoTrack source checksum mismatch: {name}')
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / 'manifest.json'
    manifest.unlink(missing_ok=True)
    core = ov.Core()
    for name, size in (('template', 127), ('search', 255), ('head', None)):
        graph = core.read_model(source / ('nanotrack_head.onnx' if size is None else 'nanotrack_backbone.onnx'))
        if size:
            graph.reshape({graph.input(0): [1, 3, size, size]})
        ov.save_model(graph, destination / f'{name}.xml', compress_to_fp16=True)
    write_manifest(manifest, dict(model_id=NANOTRACK_ID, revision=NANOTRACK_REVISION,
        interface='nanotrack-v3', source_sha256=NANOTRACK_SOURCES,
        production_accuracy_verified=False), 'fp16', validation_kind='conversion-checksum')
    print(f'nanotrack FP16: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['all', 'efficient-sam3', 'dinov3', 'nanotrack'], default='all')
    parser.add_argument('--download', action='store_true', help='Download selected models before building')
    parser.add_argument('--dinov3-source', type=Path, help='Use local HF weights instead of downloading DINOv3')
    parser.add_argument('--nanotrack-source', type=Path, help='Use local ONNX files instead of downloading NanoTrack')
    parser.add_argument('--output', type=Path, help='Override the Intel model output directory')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--profile', choices=INTEL_PROFILES, default='efficient')
    selection.add_argument('--config', type=Path, help='Intel platform YAML (default intel-gpu.yaml)')
    parser.add_argument('--force', action='store_true', help='Rebuild DINOv3 even on a cache hit')
    args = parser.parse_args()
    # Resolve model directories against the same YAML used by ROS and single-image inference.
    with Pipeline(args.config or PROJECT / INTEL_PROFILES[args.profile]) as pipeline:
        models = pipeline.config['models']
        if args.target in ('all', 'efficient-sam3'):
            detector = (args.output / 'efficient-sam3' if args.output
                        else Path(models['efficient_sam3']['directory']))
            if args.download:
                download_efficient(detector)
            validate_efficient(detector)
            print(f'EfficientSAM3 INT8 verified: {detector}')
        if args.target in ('all', 'nanotrack'):
            tracker = Path(models['nanotrack']['directory'])
            destination = args.output / 'nanotrack' if args.output else tracker
            source = args.nanotrack_source or tracker / 'source'
            if args.download and not args.nanotrack_source:
                download_nanotrack(source)
            build_nanotrack(source, destination)
        if args.target in ('all', 'dinov3'):
            if args.download and not args.dinov3_source:
                download(pipeline.dino)
            build_dino(pipeline.dino, args.dinov3_source, args.output, args.force)


if __name__ == '__main__':
    main()
