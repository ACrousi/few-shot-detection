"""Explicit-device OpenVINO execution, reusable requests, and feature matching."""
import os
from pathlib import Path
import threading
import time

import numpy as np
import openvino as ov
from openvino import opset13 as ops


class Runtime:
    def __init__(self, device, precision, cache_dir=None):
        self.core = ov.Core()
        available = self.core.available_devices
        if device not in available and not (device == 'GPU' and any(d.startswith('GPU.') for d in available)):
            detail = ''
            if device.startswith('GPU') and not any(d.startswith('GPU') for d in available):
                render_nodes = list(Path('/dev/dri').glob('renderD*'))
                if not render_nodes:
                    detail = ' No /dev/dri/renderD* in this environment. Start the container from the GPU host using ./start.sh.'
                elif not any(os.access(node, os.R_OK | os.W_OK) for node in render_nodes):
                    detail = ' No read/write access to the render device. Check the container user’s render group with id and ls -ln /dev/dri.'
                else:
                    detail = ' Render device is visible. Run clinfo -l in the container to check the Intel OpenCL driver.'
            raise RuntimeError(f'OpenVINO device {device} unavailable; available: {available}. No fallback.{detail}')
        if device == 'CPU' and precision != 'f32':
            raise ValueError('CPU profile uses explicit f32 compute; FP16 IR weights remain compressed')
        self.device = device
        self.properties = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': precision}
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.properties['CACHE_DIR'] = str(cache_dir)

    def compile(self, model):
        graph = self.core.read_model(model) if isinstance(model, (str, Path)) else model
        input_names = [port.get_any_name() for port in graph.inputs]
        output_names = [port.get_any_name() for port in graph.outputs]
        try:
            compiled = self.core.compile_model(graph, self.device, self.properties)
        except RuntimeError as error:
            name = str(model) if isinstance(model, (str, Path)) else graph.get_friendly_name()
            inputs = ', '.join(f'{port.get_any_name()}={port.partial_shape}' for port in graph.inputs)
            raise RuntimeError(f'Cannot compile {name} on {self.device} ({inputs}): {error}') from error
        return Session(compiled, input_names, output_names)


class Session:
    def __init__(self, compiled, input_names, output_names):
        self.compiled = compiled
        self.request = compiled.create_infer_request()
        self.lock = threading.RLock()
        self.inputs = {name: compiled.input(name) for name in input_names}
        self.outputs = output_names

    def __call__(self, *, timings=None, **inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f'OpenVINO input mismatch: expected {sorted(self.inputs)}, got {sorted(inputs)}')
        with self.lock:
            values = {}
            for name, port in self.inputs.items():
                value = np.ascontiguousarray(inputs[name], dtype=port.get_element_type().to_dtype())
                if not port.partial_shape.compatible(ov.PartialShape(value.shape)):
                    raise ValueError(f'{name}: unexpected shape {value.shape}, expected {port.partial_shape}')
                if value.dtype.kind == 'f' and not np.isfinite(value).all():
                    raise ValueError(f'{name}: non-finite input')
                values[name] = value
            if timings is None:
                self.request.infer(values)
            else:
                started = time.perf_counter()
                self.request.infer(values)
                timings['openvino_infer_ms'] = (time.perf_counter() - started) * 1000
            # Own output storage: later requests must not mutate cached text/gallery data.
            result = {name: np.array(self.request.get_tensor(name).data, copy=True) for name in self.outputs}
            if any(v.dtype.kind == 'f' and not np.isfinite(v).all() for v in result.values()):
                raise RuntimeError('Non-finite OpenVINO outputs')
            return result


def cosine_model():
    query = ops.parameter([-1, -1], np.float32, name='query')
    references = ops.parameter([-1, -1], np.float32, name='references')
    product = ops.matmul(query, references, False, True)
    output = ops.clamp(product, -1, 1)
    output.output(0).get_tensor().set_names({'scores'})
    return ov.Model([output], [query, references], 'gallery_cosine')


class Cosine:
    def __init__(self, runtime):
        self.session = runtime.compile(cosine_model())

    def __call__(self, query, references):
        return self.session(query=query, references=references)['scores']
