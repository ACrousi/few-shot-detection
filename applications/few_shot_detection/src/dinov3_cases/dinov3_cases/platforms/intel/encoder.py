"""DINOv3 OpenVINO encoder with square center crops and normalized descriptors."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


class Encoder:
    def __init__(self, model_path, runtime):
        path = Path(model_path)
        self.metadata = json.loads(path.with_suffix('.json').read_text())
        self.size = self.metadata['input_size']
        self.stride = self.metadata['patch_size']
        self.session = runtime.compile(str(path))
        self.device = runtime.device
        self.description = f"DINOv3 OpenVINO {runtime.device} ({self.metadata['model_id']})"

    def prepare_image(self, image, max_side, stride):
        prepared = ImageOps.fit(image.convert('RGB'), (self.size, self.size), method=Image.Resampling.BICUBIC)
        # The center crop fills the input, without the Cat2Real padding.
        prepared.info['content_box'] = (0, 0, self.size, self.size)
        return prepared

    def encode_with_descriptor(self, image):
        rgb = np.asarray(image, dtype=np.float32) * self.metadata.get('rescale_factor', 1 / 255)
        pixels = (rgb - np.asarray(self.metadata['image_mean'], np.float32)) / np.asarray(self.metadata['image_std'], np.float32)
        result = self.session(pixel_values=pixels.transpose(2, 0, 1)[None])
        grid = result['patch_grid'][0]
        patches = grid.reshape(grid.shape[0], -1).T
        descriptor = result['descriptors'][0]
        return (patches / np.maximum(np.linalg.norm(patches, axis=-1, keepdims=True), 1e-12),
                descriptor / max(np.linalg.norm(descriptor), 1e-12))

    def encode_regions(self, image, boxes):
        rows = []
        for box in boxes:
            prepared = self.prepare_image(image.crop(box), self.size, self.stride)
            rows.append((prepared, *self.encode_with_descriptor(prepared)))
        return rows
