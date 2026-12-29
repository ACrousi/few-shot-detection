"""Load the official Torch-TensorRT DINOv3 artifact."""
from pathlib import Path
import threading
from types import SimpleNamespace

import torch
from .artifacts import DINO_ENGINE, MODEL_ID, read_dino_metadata


def validate_shape(shape, minimum, maximum):
    if len(shape) != 4 or shape[0] < 1 or shape[1] != 3:
        raise ValueError(f'TRT requires a positive batch and RGB NCHW; received {shape}.')
    if any(n < low or n > high for n, low, high in zip(shape, minimum, maximum)):
        raise ValueError(f'TRT input {shape} is outside {minimum} .. {maximum}.')


class TRTBackbone:
    def __init__(self, engine_path=DINO_ENGINE, model_id=None, *, options=None):
        path = Path(engine_path).expanduser().resolve()
        if model_id is not None and (not isinstance(model_id, str) or '/' not in model_id):
            raise ValueError('Expected a Hugging Face model_id')
        if not path.is_file():
            raise FileNotFoundError(f'TRT engine not found: {path}. Run build_models.py --target dinov3.')
        info = read_dino_metadata(path, options)
        if model_id and info['model_id'] != model_id:
            raise ValueError('DINOv3 model ID mismatch')
        self.metadata = info
        self.input_dtype = {'fp16': torch.float16, 'fp32': torch.float32}[info['dtype']]
        size = info['input_shape'][-1]
        if not torch.cuda.is_available():
            raise RuntimeError('TensorRT requires a CUDA GPU; no CPU fallback is performed.')
        import torch_tensorrt  # Registers official serialized TensorRT operators.

        self.device = torch.device('cuda', torch.cuda.current_device())
        self.config = SimpleNamespace(model_type='dinov3_vit', patch_size=info['patch_size'],
                                      num_register_tokens=info['num_register_tokens'], hidden_size=info['hidden_size'])
        self.tokens = 1 + self.config.num_register_tokens + (size // self.config.patch_size) ** 2
        self.lock = threading.Lock()
        self.scripted = torch.jit.load(str(path), map_location=self.device).eval()
        self.minimum = tuple(info.get('min_shape', info['input_shape']))
        self.maximum = tuple(info.get('max_shape', info['input_shape']))
        self.description = f"{info['model_id']} TensorRT {info['dtype'].upper()} ({size}×{size}, batch≤{self.maximum[0]})"

    @torch.inference_mode()
    def __call__(self, pixel_values):
        validate_shape(tuple(pixel_values.shape), self.minimum, self.maximum)
        if pixel_values.device != self.device:
            raise ValueError(f'TRT input must be on {self.device}, got {pixel_values.device}.')
        with self.lock, torch.cuda.device(self.device):
            y = self.scripted(pixel_values.to(self.input_dtype).contiguous())
            if tuple(y.shape) != (pixel_values.shape[0], self.tokens, self.config.hidden_size):
                raise RuntimeError(f'Unexpected DINOv3 output shape: {tuple(y.shape)}')
            if not torch.isfinite(y).all():
                raise RuntimeError('Non-finite DINOv3 features')
            return SimpleNamespace(last_hidden_state=y, pooler_output=y[:, 0])
