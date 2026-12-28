"""Pinned EfficientSAM3 W8A8 IR adapter for text-conditioned boxes.

The published INT8 GPU variant needs f32 hints on encoders and a CPU decoder.
Mask branches are pruned because this pipeline only consumes bounding boxes.
"""
from collections import OrderedDict
import html
from pathlib import Path
import threading
import time

import ftfy
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from dinov3_cases.recognition.settings import clean_proposals


def box_graph(core, path, outputs):
    """Retain requested outputs and their reachable parameters, without re-export."""
    import openvino as ov
    graph = core.read_model(str(path))
    selected = [graph.output(name) for name in outputs]
    pending = [port.get_node() for port in selected]
    reachable = set()
    while pending:
        node = pending.pop()
        if node.get_name() in reachable:
            continue
        reachable.add(node.get_name())
        pending.extend(port.get_source_output().get_node() for port in node.inputs())
    parameters = [p for p in graph.get_parameters() if p.get_name() in reachable]
    return ov.Model(selected, parameters, path.stem + '_boxes')


def parse_prompts(prompt):
    if not isinstance(prompt, str):
        raise ValueError('SAM3 prompt must be text')
    labels = [s.strip() for s in prompt.strip().rstrip('.').split(',') if s.strip()]
    if not 1 <= len(labels) <= 4 or any(len(s) > 1000 for s in labels):
        raise ValueError('SAM3 requires one to four class names of at most 1000 characters')
    return labels


class EfficientSam3Detector:
    def __init__(self, directory, runtime):
        from .runtime import Runtime
        directory = Path(directory)
        encoders = Runtime(runtime.device, 'f32', runtime.properties.get('CACHE_DIR'))
        decoder = Runtime('CPU', 'f32', runtime.properties.get('CACHE_DIR'))
        self.vision = encoders.compile(box_graph(encoders.core, directory / 'vision-encoder.xml',
                                                ['fpn_feat_2', 'fpn_pos_2']))
        self.text = encoders.compile(directory / 'text-encoder.xml')
        self.decoder = decoder.compile(box_graph(decoder.core, directory / 'prompt-decoder.xml',
                                                 ['pred_boxes', 'pred_logits']))
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=32)
        self.tokenizer.enable_padding(length=32, pad_id=0, pad_token='!')
        self.resolution = 1008
        self.precision = f'EfficientSAM3 OpenVINO {runtime.device} encoders / CPU decoder / INT8 PTQ (f32 hint)'
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.closed = False
        self.last_metrics = {}

    validate_prompt = staticmethod(parse_prompts)

    def _text(self, label):
        text = ' '.join(html.unescape(html.unescape(ftfy.fix_text(label))).strip().split()).lower()
        if text not in self.cache:
            tokens = self.tokenizer.encode_batch([text])
            mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
            # SAM3 uses zero-padded tokens; CLIP normally pads with EOS.
            ids = np.where(mask, np.asarray([t.ids for t in tokens]), 0).astype(np.int64)
            self.cache[text] = self.text(input_ids=ids, attention_mask=mask)
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(text)
        return self.cache[text]

    def detect(self, image, prompt, box_threshold, limit, *, min_width=0, min_height=0,
               min_area=0, containment_threshold=.95):
        with self.lock:
            if self.closed:
                raise RuntimeError('EfficientSAM3 detector is closed')
            labels = self.validate_prompt(prompt)
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image.pixels)
            image = image.convert('RGB')
            if image.width * image.height > 25_000_000:
                raise ValueError('Input exceeds 25 megapixels')
            started = time.perf_counter()
            rgb = np.asarray(image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR),
                             dtype=np.float32)
            pixels = (rgb.transpose(2, 0, 1)[None] / 127.5 - 1)
            timings = {}
            vision = self.vision(pixel_values=pixels, timings=timings)
            infer_ms = timings['openvino_infer_ms']
            boxes, scores, names = [], [], []
            for label in labels:
                text = self._text(label)
                inputs = dict(vision, prompt_features=text['text_features'], prompt_mask=text['text_mask'],
                              text_features=text['text_features'], text_mask=text['text_mask'])
                # Pruning removes the separate text inputs when only the mask head uses them.
                result = self.decoder(timings=timings, **{k: v for k, v in inputs.items() if k in self.decoder.inputs})
                infer_ms += timings['openvino_infer_ms']
                # EfficientSAM3 disables the presence head (its IR output is a zero
                # placeholder). Score only object logits; multiplying by sigmoid(0)
                # would halve every score. Boxes are already normalized xyxy.
                sigmoid = lambda x: np.exp(-np.logaddexp(0, -x))
                confidence = sigmoid(result['pred_logits'])[0].reshape(-1)
                selected = confidence >= box_threshold
                boxes.extend((np.clip(result['pred_boxes'][0, selected], 0, 1) * [*image.size, *image.size]).tolist())
                scores.extend(confidence[selected].tolist())
                names.extend([label] * int(selected.sum()))
            proposals = clean_proposals(boxes, scores, names, image.size, limit,
                min_width=min_width, min_height=min_height, min_area=min_area,
                containment_threshold=containment_threshold)
            self.last_metrics = dict(worker_detect_ms=(time.perf_counter() - started) * 1000,
                openvino_infer_ms=infer_ms, transport='inprocess', backend='openvino',
                model='efficient-sam3', variant='int8_ptq_gpu', decoder_device='CPU')
            return proposals

    def close(self):
        with self.lock:
            self.closed = True
            self.vision = self.text = self.decoder = self.tokenizer = None
            self.cache.clear()
