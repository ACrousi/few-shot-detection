"""DINOv3 ViT settings shared by the exporters and offline platform loaders."""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
import re

from dinov3_cases.runtime import ARTIFACTS, PROJECT

CAT_ID = 'zhanganyi88/Cat2Real-DINOv3-384'
META_ID = 'facebook/dinov3-vits16-pretrain-lvd1689m'
PINS = {
    CAT_ID: 'a763964f2041722ffcc5bc4c72e3cb241530727e',
    META_ID: '114c1379950215c8b35dfcd4e90a5c251dde0d32',
}
DEFAULTS = {'nvidia': (CAT_ID, 384, 'fp32', 8), 'intel': (META_ID, 512, 'fp16', 1)}


def supported_precisions(platform, model_id):
    if platform == 'nvidia' and model_id == META_ID:
        return ('fp32', 'fp16')
    return (DEFAULTS[platform][2],)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass(frozen=True)
class Settings:
    platform: str
    model_id: str
    revision: str | None
    input_size: int | str
    precision: str
    max_batch_size: int
    source: Path
    artifact: Path

    def check(self, info):
        size = info.get('input_size') or info['input_shape'][-1]
        if (info['model_id'] != self.model_id or
                (self.revision and self.revision != info.get('revision')) or
                (self.input_size != 'auto' and self.input_size != size) or
                (self.input_size == 'auto' and info.get('processor_size') != size) or
                info.get('weight_precision', info.get('dtype')) != self.precision or
                info.get('max_shape', [1])[0] != self.max_batch_size):
            raise ValueError(f'DINOv3 settings mismatch, rebuild {self.artifact}')
        tokens = check_grid(size, info['patch_size'], info['num_register_tokens'])
        if 'conversion' in info and (not info.get('validated') or info.get('tokens') != tokens
                                     or info['conversion']['platform'] != self.platform
                                     or info['conversion']['max_batch_size'] != self.max_batch_size):
            raise ValueError(f'Invalid DINOv3 conversion metadata: {self.artifact}')
        return size

    @cached_property
    def display_size(self):
        if self.input_size != 'auto':
            return self.input_size
        return self.check(json.loads(self.artifact.with_suffix('.json').read_text()))


def settings(platform, config_path=None, *, models=None, root=ARTIFACTS, batch=None):
    default_id, default_size, default_precision, default_batch = DEFAULTS[platform]
    profile = 'intel-gpu' if platform == 'intel' else 'nvidia'
    path = Path(config_path or PROJECT / f'config/platforms/{profile}.yaml').resolve()
    if models is None:
        import yaml
        data = yaml.safe_load(path.read_text())
        if data.get('platform') != platform:
            raise ValueError(f'Expected {platform} platform configuration')
        models = data['models']
    item = models.get('dinov3', models.get('cat2real'))
    allowed = {'model_id', 'revision', 'input_size', 'precision', 'max_batch_size', 'artifact'}
    if not isinstance(item, dict) or not item or set(item) - allowed:
        raise ValueError('Invalid models.dinov3 settings')
    model_id = item.get('model_id', default_id)
    if not isinstance(model_id, str) or not re.fullmatch(r'[\w.-]+/[\w.-]+', model_id):
        raise ValueError('Expected a Hugging Face owner/model ID')
    revision = item.get('revision', PINS.get(model_id))
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision)):
        raise ValueError('revision must be a full Hugging Face commit SHA')
    size = item.get('input_size', default_size if model_id == default_id else 'auto')
    if size != 'auto' and (type(size) is not int or size <= 0):
        raise ValueError('input_size must be auto or a positive integer')
    precision = item.get('precision', default_precision)
    allowed_precisions = supported_precisions(platform, model_id)
    if precision not in allowed_precisions:
        raise ValueError(f'{platform} {model_id} requires {" or ".join(allowed_precisions)} weights')
    if 'artifact' in item and (not isinstance(item['artifact'], str) or not item['artifact']):
        raise ValueError('Invalid DINOv3 artifact path')
    legacy = set(item) == {'artifact'}
    if batch is None:
        batch = item.get('max_batch_size', default_batch)
        if legacy and platform == 'nvidia':
            match = re.search(r'-batch(\d+)-', item['artifact'])
            batch = int(match[1]) if match else 1
    if type(batch) is not int or not 1 <= batch <= default_batch:
        raise ValueError(f'max_batch_size must be 1..{default_batch}')
    key = hashlib.sha256(f'{model_id}@{revision}'.encode()).hexdigest()[:16]
    base = Path(root) / 'dinov3-models' / key
    source = base / 'source'
    output = base / platform / str(size)
    if model_id in PINS and revision == PINS[model_id]:
        source = Path(root) / ('dinov3-s' if model_id == META_ID else 'cat2real-dinov3-384') / 'source'
        if model_id == default_id and size == default_size:
            output = Path(root) / 'intel/dinov3' if platform == 'intel' else source.parent
    suffix = f'-batch{batch}' if batch > 1 else ''
    prefix = 'cat2real' if model_id == CAT_ID else 'dinov3'
    artifact = output / ('dinov3.xml' if platform == 'intel' else f'{prefix}-{precision}{suffix}-trt.ts')
    if 'artifact' in item:
        artifact = (path.parent / item['artifact']).resolve()
        if artifact.suffix != ('.xml' if platform == 'intel' else '.ts'):
            raise ValueError('Expected a .xml (Intel) or .ts (NVIDIA) DINOv3 artifact')
    return Settings(platform, model_id, revision, size, precision, batch, source, artifact)


def check_grid(size, patch, registers):
    if (type(size) is not int or size <= 0 or type(patch) is not int or patch <= 0 or size % patch
            or type(registers) is not int or registers < 0):
        raise ValueError('DINOv3 needs a square input divisible by patch_size and valid register tokens')
    return 1 + registers + (size // patch) ** 2


def inspect_source(options, source):
    from transformers import AutoConfig, AutoImageProcessor
    config = AutoConfig.from_pretrained(str(source), local_files_only=True)
    if config.model_type != 'dinov3_vit' or config.num_channels != 3:
        raise ValueError('Only RGB dinov3_vit checkpoints are supported')
    processor = AutoImageProcessor.from_pretrained(str(source), local_files_only=True)
    dims = processor.crop_size if getattr(processor, 'do_center_crop', False) else processor.size
    if isinstance(dims, dict):
        if 'height' in dims and dims.get('width') != dims['height']:
            raise ValueError('Only square DINOv3 inputs are supported')
        dims = dims.get('height', dims.get('shortest_edge'))
    size = dims if options.input_size == 'auto' else options.input_size
    tokens = check_grid(size, config.patch_size, config.num_register_tokens)
    scale = processor.rescale_factor if processor.do_rescale else 1.
    mean = processor.image_mean if processor.do_normalize else [0.] * 3
    std = processor.image_std if processor.do_normalize else [1.] * 3
    if (len(mean) != 3 or len(std) != 3 or not all(map(math.isfinite, [scale, *mean, *std]))
            or scale <= 0 or min(std) <= 0):
        raise ValueError('Invalid DINOv3 RGB normalization')
    return dict(input_size=size, processor_size=dims, patch_size=config.patch_size,
                num_register_tokens=config.num_register_tokens, hidden_size=config.hidden_size,
                tokens=tokens, image_mean=mean, image_std=std, rescale_factor=scale)
