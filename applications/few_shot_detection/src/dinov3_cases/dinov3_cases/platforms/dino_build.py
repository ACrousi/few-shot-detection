"""Download and cache validated DINOv3 conversions without loading weights on a cache hit."""
import json
import re
from pathlib import Path
from .dinov3 import digest, inspect_source


def download(options):
    from huggingface_hub import HfApi, snapshot_download
    revision = options.revision or HfApi().model_info(options.model_id).sha
    # Separate moving upstream commits so removed weight shards cannot survive an update.
    target = options.source if options.revision else options.source / revision
    snapshot_download(options.model_id, revision=revision, local_dir=target,
                      allow_patterns=['*.json', '*.safetensors'])
    receipt = options.source / 'download-source.json'
    receipt.write_text(json.dumps(dict(model_id=options.model_id, revision=revision), indent=2) + '\n')


def resolve_source(options, directory=None):
    source = Path(directory or options.source)
    receipt = source / 'download-source.json'
    revision = options.revision
    if receipt.is_file():
        identity = json.loads(receipt.read_text())
        if identity['model_id'] != options.model_id or (revision and identity['revision'] != revision):
            raise ValueError(f'DINOv3 download does not match configuration: {source}')
        revision = identity['revision']
        if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
            raise ValueError('Expected a full commit SHA in the DINOv3 download receipt')
        if not options.revision and (source / revision).is_dir():
            source = source / revision
    elif not revision and directory is None:
        raise FileNotFoundError(f'Download {options.model_id} before building')
    if not list(source.glob('*.safetensors')):
        raise FileNotFoundError(f'Missing DINOv3 weights in {source}, download first')
    return source, revision


def describe(options, source, revision, backend):
    import torch
    import transformers
    spec = inspect_source(options, source)
    files = sorted(p for p in source.iterdir() if p.suffix in ('.json', '.safetensors')
                   and p.name != 'download-source.json')
    return dict(**spec, model_id=options.model_id, revision=revision,
                source_sha256={p.name: digest(p) for p in files},
                conversion=dict(version=1, platform=options.platform, precision=options.precision,
                                max_batch_size=options.max_batch_size, torch=str(torch.__version__),
                                transformers=transformers.__version__, **backend))


def reusable(path, expected):
    try:
        data = json.loads(path.with_suffix('.json').read_text())
        if not data.get('validated') or any(data.get(k) != v for k, v in expected.items()):
            return False
        if path.suffix == '.xml':
            return (data['schema'] == expected['conversion']['schema']
                    and data['interface'] == 'dinov3-grid-cls' and data['weight_precision'] == 'fp16'
                    and all(data['sha256'][p.name] == digest(p) for p in (path, path.with_suffix('.bin'))))
        size = expected['input_size']
        shape = [1, 3, size, size]
        return (data['dtype'] == expected['conversion']['precision'] and data['input_shape'] == shape
                and data.get('min_shape', shape) == shape
                and data.get('max_shape', shape) == [expected['conversion']['max_batch_size'], *shape[1:]]
                and data['artifact_sha256'] == digest(path))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
