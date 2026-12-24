"""Intel-owned OpenVINO lifecycle for text detection and official DINOv3."""
import argparse
import copy
import json
from pathlib import Path

from robotic_inference.configuration import read_yaml

from .artifacts import EFFICIENT_ID
from ..dinov3 import settings


class Pipeline:
    tracker_backend = 'nanotrack'
    tracker_defaults = dict(nanotrack_score_threshold=0.5)

    def __init__(self, config_path, *, config=None):
        self.config_path = Path(config_path).resolve()
        self.config = copy.deepcopy(read_yaml(self.config_path) if config is None else config)
        p = self.config
        if set(p) != {'platform', 'pipeline', 'models', 'execution'} or p['platform'] != 'intel' or p['pipeline'] != 'dinov3_cases.platforms.intel.pipeline':
            raise ValueError('Incorrect Intel OpenVINO pipeline selection')
        if not isinstance(p['models'], dict) or set(p['models']) != {'efficient_sam3', 'dinov3', 'nanotrack'}:
            raise ValueError('Intel models require efficient_sam3, dinov3 and nanotrack')
        self.dino = settings('intel', self.config_path, models=p['models'])
        p['models']['dinov3'] = {'artifact': str(self.dino.artifact)}
        self.weight_precision = {'efficient_sam3': 'int8_ptq_gpu', 'dinov3': 'fp16', 'nanotrack': 'fp16'}
        for name, model in p['models'].items():
            key = 'directory' if name != 'dinov3' else 'artifact'
            if not isinstance(model, dict) or set(model) != {key} or not isinstance(model[key], str) or not model[key]:
                raise ValueError(f'{name} requires {key}')
            model[key] = str((self.config_path.parent / model[key]).resolve())
        e = p['execution']
        if not isinstance(e, dict) or set(e) != {'device', 'precision', 'cache_dir'}:
            raise ValueError('Intel execution requires device, precision and cache_dir')
        if e['device'] not in ('CPU', 'GPU', 'GPU.0', 'GPU.1'):
            raise ValueError('Select an explicit OpenVINO CPU/GPU device; AUTO/NPU are not validated')
        if e['precision'] not in ('f16', 'f32') or (e['device'] == 'CPU' and e['precision'] != 'f32'):
            raise ValueError('CPU requires f32 compute; GPU supports f16/f32 for DINOv3; EfficientSAM3 uses f32 hints')
        if not isinstance(e['cache_dir'], str):
            raise ValueError('cache_dir must be a path or empty string')
        if e['cache_dir']:
            e['cache_dir'] = str((self.config_path.parent / e['cache_dir']).resolve())
        self.tracker = self.runtime = None
        self.encoder = self.detector = self.gallery = None
        self.settings = None
        self.closed = False

    def validate(self, require_runtime=False):
        if require_runtime:
            self.load_models()
            self.tracker_factory(self.tracker_defaults.__getitem__)
        else:
            from .artifacts import validate_bundle
            validate_bundle(self.config['models'], self.dino)
        return dict(platform='intel', backend='openvino', device=self.config['execution']['device'],
                    weight_precision=self.weight_precision, compute_precision=self.config['execution']['precision'],
                    artifacts='verified', models_loaded=require_runtime, inference_verified=False)

    def load_models(self):
        if self.closed:
            raise RuntimeError('Pipeline is closed')
        if self.encoder is not None and self.detector is not None:
            return
        try:
            from .artifacts import validate_bundle
            validate_bundle(self.config['models'], self.dino)
            from .runtime import Runtime, Cosine
            from .encoder import Encoder
            from .efficient_sam3 import EfficientSam3Detector
            from .feature_ops import NumpyFeatureOps
            from dinov3_cases.recognition.gallery_matching import ObjectGallery
            e = self.config['execution']
            self.runtime = Runtime(e['device'], e['precision'], e['cache_dir'])
            self.encoder = Encoder(self.config['models']['dinov3']['artifact'], self.runtime)
            self.detector = EfficientSam3Detector(self.config['models']['efficient_sam3']['directory'], self.runtime)
            self.gallery = ObjectGallery(NumpyFeatureOps(Cosine(self.runtime)))
        except BaseException:
            self.close()
            raise

    def configure(self, settings):
        self.settings = dict(settings)
        return self

    def infer(self, image):
        if self.closed:
            raise RuntimeError('Pipeline is closed')
        if self.settings is None:
            raise RuntimeError('Configure application settings before inference')
        if image.width * image.height > 25_000_000:
            raise ValueError('Input exceeds 25 megapixels')
        self.load_models()
        from dinov3_cases.recognition.gallery_matching import recognize_image
        return recognize_image(image, self.settings, self.detector, self.encoder, self.gallery)

    def validate_tracker(self, param):
        from .nanotrack import validate_score_threshold
        validate_score_threshold(param('nanotrack_score_threshold'))

    def tracker_factory(self, param):
        if self.closed:
            raise RuntimeError('Pipeline is closed')
        if self.tracker is None:
            from .runtime import Runtime
            from .nanotrack import NanoTrack
            e = self.config['execution']
            runtime = Runtime(e['device'], 'f32' if e['device'] == 'CPU' else 'f16', e['cache_dir'])
            self.tracker = NanoTrack(self.config['models']['nanotrack']['directory'], runtime,
                                     param('nanotrack_score_threshold'))
        return self.tracker

    def run_live(self, node):
        from dinov3_cases.ros.live_inference import run_live_inference
        run_live_inference(node, self)

    def reference_preview(self, image, stride=None):
        from PIL import Image, ImageOps
        size = self.dino.display_size
        reference = ImageOps.fit(image.convert('RGB'), (size, size), method=Image.Resampling.BICUBIC)
        if stride is not None:
            from dinov3_cases.recognition.reference_grid import reference_grid_image
            reference = reference_grid_image(reference, stride)
        return reference

    def status(self):
        return dict(platform='intel', device=self.config['execution']['device'],
                    grounding_backend='openvino', inference_backend='openvino',
                    weight_precision=self.weight_precision, compute_precision=self.config['execution']['precision'],
                    grounding_execution='inprocess', platform_operations={'roi': 'cpu', 'cosine': 'openvino'},
                    model_id=self.dino.model_id, grounding_model_id=EFFICIENT_ID, object_max_side=self.dino.display_size, object_square_input=True,
                    tracker_backend=self.tracker_backend, tracker_device=self.config['execution']['device'],
                    tracker_compute_precision='f32' if self.config['execution']['device'] == 'CPU' else 'f16',
                    grounding_model='efficient_sam3',
                    grounding_devices={'encoders': self.config['execution']['device'], 'decoder': 'CPU'},
                    grounding_compute_precision='f32',
                    grounding_engine_path=self.config['models']['efficient_sam3']['directory'])

    def close(self):
        self.closed = True
        try:
            if self.detector is not None:
                self.detector.close()
        finally:
            self.encoder = self.detector = self.gallery = self.runtime = self.tracker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description='Text detection + DINOv3 OpenVINO inference')
    parser.add_argument('--config', required=True)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--require-runtime', action='store_true')
    parser.add_argument('--image')
    parser.add_argument('--gallery')
    parser.add_argument('--prompt', default='box, can.')
    args = parser.parse_args()
    try:
        with Pipeline(args.config) as pipeline:
            if args.check:
                result = pipeline.validate(args.require_runtime)
            else:
                if not args.image or not args.gallery:
                    parser.error('--image and --gallery are required')
                from PIL import Image, ImageOps
                pipeline.configure(dict(gallery=Path(args.gallery), prompt=args.prompt,
                    box_threshold=.6, recognition_threshold=.6, max_detections=20))
                with Image.open(args.image) as image:
                    result = pipeline.infer(ImageOps.exif_transpose(image))
            print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
