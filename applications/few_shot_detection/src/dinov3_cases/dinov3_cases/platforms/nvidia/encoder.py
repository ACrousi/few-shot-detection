"""DINOv3 pooler descriptor and spatial features from one TRT forward."""
import numpy as np
import torch
from types import SimpleNamespace

from .artifacts import DINO_ENGINE, MODEL_ID, INPUT_SIZE
from .patches import feature_stride, preprocess_image, patch_features
from .preprocessing import prepare_cat2real_image
from .trt_backend import TRTBackbone


class Encoder:
    size = INPUT_SIZE

    def __init__(self, engine_path=DINO_ENGINE, *, options=None, roi_backend="cuda"):
        if roi_backend not in ("cuda", "cpu"):
            raise ValueError("roi_backend must be cuda or cpu")
        self.roi_backend = roi_backend
        self.model = TRTBackbone(engine_path, options=options)
        self.size = self.model.minimum[-1]
        self.device = str(self.model.device)
        self.stride = feature_stride(self.model)
        self.description = self.model.description
        info = self.model.metadata
        if 'rescale_factor' in info:
            self.processor = SimpleNamespace(do_rescale=True, do_normalize=True,
                rescale_factor=info['rescale_factor'], image_mean=info['image_mean'], image_std=info['image_std'])
        else:
            from pathlib import Path
            from transformers import AutoImageProcessor
            self.processor = AutoImageProcessor.from_pretrained(str(Path(engine_path).parent / 'source'),
                                                                local_files_only=True)

    def prepare_image(self, image, max_side, stride):
        return prepare_cat2real_image(image, self.size)

    @torch.inference_mode()
    def encode_with_descriptor(self, image):
        pixels = torch.from_numpy(np.array(image.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1).to(self.device)
        outputs = self.model(pixel_values=preprocess_image(pixels, self.processor))
        features = patch_features(outputs, self.model, image.height, image.width)
        features = features[0].reshape(-1, features.shape[-1])
        descriptor = outputs.pooler_output[0].float()
        if not torch.isfinite(features).all() or not torch.isfinite(descriptor).all():
            raise ValueError('Non-finite DINOv3 image features')
        return features, descriptor

    @torch.inference_mode()
    def encode_regions(self, image, boxes):
        """Prepare ROIs on the configured device and infer current microbatches."""
        from PIL import Image
        if not boxes:
            return []
        cpu_roi = getattr(self, "roi_backend", "cuda") == "cpu"
        if cpu_roi:
            from dinov3_cases.platforms.nvidia.cpu_roi import prepare_rois as cpu_prepare, normalize
            prepared = cpu_prepare(np.asarray(image.convert('RGB')), boxes, self.size)
        else:
            from dinov3_cases.platforms.nvidia.geometry import prepare_rois
            rgb = torch.from_numpy(np.array(image.convert('RGB'), dtype=np.uint8)).to(self.device)
            prepared = prepare_rois(rgb, boxes, self.size)
        maximum = self.model.maximum[0]
        rows = []
        for start in range(0, len(boxes), maximum):
            crops = prepared[start:start+maximum]
            if cpu_roi:
                pixels = torch.from_numpy(normalize(crops, self.processor)).to(self.device)
            else:
                pixels = crops.permute(0,3,1,2).contiguous().float()
                if self.processor.do_rescale:
                    pixels.mul_(self.processor.rescale_factor)
                if self.processor.do_normalize:
                    mean = pixels.new_tensor(self.processor.image_mean).view(1,3,1,1)
                    std = pixels.new_tensor(self.processor.image_std).view(1,3,1,1)
                    pixels.sub_(mean).div_(std)
            outputs = self.model(pixel_values=pixels)
            features = patch_features(outputs, self.model, self.size, self.size).flatten(1,2)
            descriptors = outputs.pooler_output.float()
            valid = (torch.isfinite(features).all() & torch.isfinite(descriptors).all()
                     & (descriptors.norm(dim=1) > 1e-8).all())
            if not bool(valid):
                raise ValueError('Non-finite or empty DINOv3 batch features')
            descriptors = torch.nn.functional.normalize(descriptors, dim=1)
            previews = crops if cpu_roi else crops.cpu().numpy()  # One batch transfer; these are actual model pixels.
            for offset, preview in enumerate(previews):
                box = boxes[start+offset]
                width,height = box[2]-box[0],box[3]-box[1]
                side=max(width,height);left,top=(side-width)//2,(side-height)//2
                scale=self.size/side
                x0,y0=round(left*scale),round(top*scale)
                x1,y1=round((left+width)*scale),round((top+height)*scale)
                diagnostic = Image.fromarray(preview)
                diagnostic.info['content_box']=(x0,y0,max(x0+1,min(self.size,x1)),max(y0+1,min(self.size,y1)))
                rows.append((diagnostic, features[offset], descriptors[offset]))
        return rows
