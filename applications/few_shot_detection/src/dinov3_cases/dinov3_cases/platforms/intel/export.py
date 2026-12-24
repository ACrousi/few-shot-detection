"""Export DINOv3 patch tokens and CLS descriptors to OpenVINO FP16 IR."""
import numpy as np
import torch


class Dino(torch.nn.Module):
    """Notebook patch grid plus the CLS descriptor used by the application gallery."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.prefix = 1 + model.config.num_register_tokens
        self.patch = model.config.patch_size

    def forward(self, pixel_values):
        hidden = self.model(pixel_values=pixel_values).last_hidden_state
        patches = hidden[:, self.prefix:].transpose(1, 2)
        grid = patches.reshape(hidden.shape[0], hidden.shape[-1],
                               pixel_values.shape[2] // self.patch, pixel_values.shape[3] // self.patch)
        return grid, hidden[:, 0]


def export_dino(model, destination, size=512):
    import openvino as ov
    wrapper = Dino(model).eval()
    example = torch.randn(1, 3, size, size)
    graph = ov.convert_model(wrapper, example_input=example, input=list(example.shape))
    graph.input().get_tensor().set_names({'pixel_values'})
    names = ('patch_grid', 'descriptors')
    for port, name in zip(graph.outputs, names, strict=True):
        port.get_tensor().set_names({name})
    destination.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(graph, destination, compress_to_fp16=True)
    compiled = ov.Core().compile_model(destination, 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'})
    actual = compiled(example.numpy())
    with torch.no_grad():
        expected = wrapper(example)
    checks = {name: output_report(ref.numpy(), actual[name]) for name, ref in zip(names, expected)}
    for name, ref in zip(names, expected):
        a, b = ref.numpy().astype(np.float64), actual[name].astype(np.float64)
        if not checks[name]['passed']:
            raise RuntimeError(f'Invalid DINOv3 output: {checks}')
        relative = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
        checks[name].update(relative_l2=relative, passed=relative <= .025)
    if not all(item['passed'] for item in checks.values()):
        raise RuntimeError(f'DINOv3 FP16 validation failed: {checks}')
    return checks


def output_report(reference, result):
    shape_matches = reference.shape == result.shape
    dtype_matches = reference.dtype == result.dtype
    finite = bool(np.isfinite(result).all())
    passed = shape_matches and dtype_matches and finite
    report = dict(passed=bool(passed), shape=list(result.shape), finite=finite,
                  shape_matches=shape_matches, dtype_matches=dtype_matches)
    if shape_matches and finite and np.isfinite(reference).all():
        report['max_absolute_error'] = float(np.max(np.abs(reference - result)))
        report['reference_allclose'] = bool(np.allclose(reference, result, atol=.025, rtol=.025))
    return report
