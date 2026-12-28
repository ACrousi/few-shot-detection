"""Complete NVIDIA pipeline. No shared backend, tensor schema or stage factory."""
from pathlib import Path
import copy
import math
import sys
from robotic_inference.configuration import read_yaml

from .artifacts import GROUNDING_MODEL_ID
from ..dinov3 import settings
from ..intel.artifacts import EFFICIENT_ID, validate_efficient


def load_efficient(directory):
    validate_efficient(directory)
    from ..intel.efficient_sam3 import EfficientSam3Detector
    from ..intel.runtime import Runtime
    return EfficientSam3Detector(directory, Runtime('CPU', 'f32'))


class Pipeline:
    tracker_backend = 'kcf'
    tracker_defaults = dict(tracker_width=640, tracker_height=384, kcf_detect_threshold=0.5)

    def __init__(self, config_path, *, config=None):
        self.config_path = Path(config_path).resolve()
        self.config = copy.deepcopy(read_yaml(self.config_path) if config is None else config)
        p = self.config
        if set(p) != {'platform', 'pipeline', 'models', 'operations', 'execution'}:
            raise ValueError('NVIDIA config requires platform, pipeline, models, operations, execution')
        if p['platform'] != 'nvidia' or p['pipeline'] != 'dinov3_cases.platforms.nvidia.pipeline':
            raise ValueError('Incorrect NVIDIA pipeline selection')
        models = p['models']
        if not isinstance(models, dict) or set(models) not in (
                {'sam3', 'dinov3'}, {'sam3', 'cat2real'}, {'efficient_sam3', 'dinov3'}):
            raise ValueError('NVIDIA models require dinov3 and exactly one of sam3 or efficient_sam3')
        self.efficient = 'efficient_sam3' in models
        self.dino = settings('nvidia', self.config_path, models=models)
        models.pop('cat2real', None)
        models['dinov3'] = {'artifact': str(self.dino.artifact)}
        name, key = ('efficient_sam3', 'directory') if self.efficient else ('sam3', 'artifact')
        model = models[name]
        if not isinstance(model, dict) or set(model) != {key} or not isinstance(model[key], str) or not model[key]:
            raise ValueError(f'{name} requires {key}')
        self.detector_path = (self.config_path.parent / model[key]).resolve()
        model[key] = str(self.detector_path)
        operations = p['operations']
        if (not isinstance(operations, dict) or set(operations) - {'roi', 'plane'}
                or operations.get('roi') not in ('cpu', 'cuda')
                or operations.get('plane', 'cpu') not in ('cpu', 'cuda')):
            raise ValueError('NVIDIA operations.roi must be cpu or cuda')
        # Older deployment files can still contain the RANSAC backend setting.
        operations.pop('plane', None)
        e=p['execution']
        if self.efficient:
            if e != {'sam3': 'inprocess', 'device': 'CPU'}:
                raise ValueError('NVIDIA EfficientSAM3 requires inprocess execution on CPU')
        elif not isinstance(e, dict) or set(e)-{'sam3','timeout','python'} or e.get('sam3') not in ('subprocess','inprocess'):
            raise ValueError('NVIDIA execution.sam3 must be subprocess or inprocess')
        timeout=e.get('timeout',60.)
        if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:
            raise ValueError('NVIDIA timeout must be finite positive seconds')
        if 'python' in e and (not isinstance(e['python'],str) or not e['python']):
            raise ValueError('execution.python must be an executable path')
        self.encoder=self.detector=self.gallery=None
        self.closed=False
        self.settings=None

    def load_models(self):
        if self.closed:
            raise RuntimeError('Pipeline is closed')
        if self.encoder is not None and self.detector is not None:
            return
        try:
            from .encoder import Encoder
            from dinov3_cases.recognition.gallery_matching import ObjectGallery
            from .feature_ops import TorchFeatureOps
            self.encoder=Encoder(self.dino.artifact, options=self.dino, roi_backend=self.config['operations']['roi'])
            e=self.config['execution']
            if self.efficient:
                self.detector = load_efficient(self.detector_path)
            elif e['sam3']=='subprocess':
                from .sam3_worker import SharedMemoryGroundingDetector
                self.detector=SharedMemoryGroundingDetector(self.config['models']['sam3']['artifact'],self.encoder.device,
                    python=e.get('python',sys.executable),timeout=e.get('timeout',60.))
            else:
                from .sam3 import Sam3Detector
                self.detector=Sam3Detector(self.config['models']['sam3']['artifact'],self.encoder.device)
            self.gallery = ObjectGallery(TorchFeatureOps())
        except BaseException:
            self.close()
            raise

    def validate_tracker(self, param):
        from dinov3_cases.tracking.kcf import check_kcf, validate_tracker_settings
        check_kcf()
        validate_tracker_settings(param('tracker_width'), param('tracker_height'),
                                  param('kcf_detect_threshold'))

    def tracker_factory(self, param):
        if self.closed:
            raise RuntimeError('Pipeline is closed')
        from functools import partial
        from dinov3_cases.tracking.kcf import KCF
        return partial(KCF, param('tracker_width'), param('tracker_height'),
                       param('kcf_detect_threshold'))

    def run_live(self, node):
        if not self.efficient and self.config['execution']['sam3'] != 'subprocess':
            raise ValueError('NVIDIA live frame leases currently require subprocess transport')
        from dinov3_cases.ros.live_inference import run_live_inference
        run_live_inference(node, self)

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

    def validate(self, require_runtime=False):
        for name,model in self.config['models'].items():
            if name == 'efficient_sam3':
                if not require_runtime:
                    validate_efficient(self.detector_path)
                continue
            p=Path(model['artifact'])
            if not p.is_file() or not p.with_suffix('.json').is_file():
                raise ValueError(f'{name}: missing model artifact or metadata: {p}')
        if require_runtime:
            self.load_models()
        else:
            from .artifacts import read_dino_metadata
            read_dino_metadata(self.dino.artifact, self.dino)
        return dict(platform='nvidia',artifacts='present',models_loaded=require_runtime,inference_verified=False)

    def reference_preview(self, image, stride=None):
        from .preprocessing import prepare_cat2real_image
        reference = prepare_cat2real_image(image, self.dino.display_size)
        if stride is not None:
            from dinov3_cases.recognition.reference_grid import reference_grid_image
            reference = reference_grid_image(reference, stride)
        return reference

    def status(self):
        status = dict(platform='nvidia',grounding_backend='openvino' if self.efficient else 'trt',inference_backend='trt',
            tracker_backend=self.tracker_backend, object_max_side=self.dino.display_size, object_square_input=True,
            model_id=self.dino.model_id, grounding_model_id=EFFICIENT_ID if self.efficient else GROUNDING_MODEL_ID,
            grounding_execution=self.config['execution']['sam3'],grounding_engine_path=str(self.detector_path),
            platform_operations=dict(self.config['operations']))
        if self.efficient:
            status.update(grounding_model='efficient_sam3', grounding_devices=dict(encoders='CPU', decoder='CPU'),
                          grounding_compute_precision='f32')
        return status

    def close(self):
        self.closed=True
        try:
            close=getattr(self.detector,'close',None)
            if close: close()
        finally:
            self.detector=self.encoder=self.gallery=None

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()


def main():
    import argparse,json
    from PIL import Image
    parser=argparse.ArgumentParser(description='NVIDIA-owned few-shot pipeline')
    parser.add_argument('--config',required=True)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--require-runtime',action='store_true')
    parser.add_argument('--image')
    parser.add_argument('--gallery')
    parser.add_argument('--prompt',default='box, can.')
    args=parser.parse_args()
    try:
        with Pipeline(args.config) as pipeline:
            if args.check:
                print(json.dumps(pipeline.validate(args.require_runtime),indent=2))
            else:
                if not args.image or not args.gallery: parser.error('--image and --gallery are required')
                pipeline.configure(dict(gallery=Path(args.gallery),prompt=args.prompt,box_threshold=.6,recognition_threshold=.6,max_detections=20))
                with Image.open(args.image) as image:
                    print(json.dumps(pipeline.infer(image),indent=2))
    except (ValueError,RuntimeError,OSError) as error:
        parser.exit(2,f'{error}\n')

if __name__=='__main__': main()
