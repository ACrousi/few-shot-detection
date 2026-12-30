"""Build and validate NVIDIA SAM3 and DINOv3 with Torch-TensorRT."""
import argparse
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src/dinov3_cases'))
from dinov3_cases.platforms.nvidia.artifacts import GROUNDING_MODEL_ID, SAM3_REVISION
from dinov3_cases.platforms import NVIDIA_PROFILES
from dinov3_cases.runtime import PROJECT, ARTIFACTS
from dinov3_cases.platforms.dinov3 import CAT_ID, settings, digest
from dinov3_cases.platforms.dino_build import describe, download, resolve_source, reusable


def sam3_details(source, backend):
    return dict(model_id=GROUNDING_MODEL_ID, revision=SAM3_REVISION, dtype='fp16',
                input_shape=[1, 3, 1008, 1008], require_full_compilation=True,
                checkpoint_sha256=digest(source / 'model.safetensors'),
                config_sha256=digest(source / 'config.json'),
                conversion=dict(version=1, **backend))


def reusable_sam3(path, expected):
    try:
        data = json.loads(path.with_suffix('.json').read_text())
        return (data.get('validated') is True
                and all(data.get(k) == v for k, v in expected.items())
                and data['artifact_sha256'] == digest(path))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def metrics(reference, actual):
    import torch
    a,b=reference.float(),actual.float()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:return dict(finite=False,passed=False)
    relative=float((a-b).norm()/a.norm().clamp_min(1e-12))
    cosine=float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0))
    return dict(finite=True,relative_l2=relative,cosine=cosine)


def build(target, args, staging):
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    import torch
    import torch_tensorrt
    import tensorrt as trt
    import transformers
    from transformers import AutoModel, Sam3Model
    from PIL import Image
    import numpy as np
    from dinov3_cases.platforms.nvidia.model_modules import Cat2RealFeatures, Sam3VisionFeatures
    from dinov3_cases.platforms.nvidia.preprocessing import prepare_cat2real_image
    from dinov3_cases.platforms.nvidia.sam3 import prepare_sam3_pixels
    from dinov3_cases.platforms.nvidia.patches import preprocess_image
    dino = target == 'dinov3'
    backend = dict(torch_tensorrt=str(torch_tensorrt.__version__), tensorrt=str(trt.__version__),
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   capability=list(torch.cuda.get_device_capability()),
                   multi_processor_count=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    if dino:
        options = settings('nvidia', args.config, root=args.artifacts, batch=args.max_batch_size)
        if args.download:
            download(options)
        source, revision = resolve_source(options, args.dinov3_source)
        max_batch = options.max_batch_size
        path = options.artifact
        details = describe(options, source, revision, backend)
        spec = dict(size=details['input_size'], model_id=options.model_id, revision=revision, dtype=options.precision)
    else:
        spec = dict(size=1008, model_id=GROUNDING_MODEL_ID, revision=SAM3_REVISION, dtype='fp16')
        max_batch = 1
        path = args.detector_path
        source = path.parent / 'source'
        if args.download:
            from huggingface_hub import snapshot_download
            snapshot_download(spec['model_id'], revision=spec['revision'], local_dir=source,
                              allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
        if not (source/'model.safetensors').is_file():
            raise FileNotFoundError(f'Missing {source}; use --download after HF access is configured.')
        details = sam3_details(source, dict(backend, torch=str(torch.__version__),
                                           transformers=transformers.__version__))
    if args.artifact_suffix and not path.stem.endswith('-' + args.artifact_suffix):
        path = path.with_stem(path.stem + '-' + args.artifact_suffix)
    out = path.parent
    out.mkdir(parents=True, exist_ok=True)
    if not args.force and not args.validate_only:
        if (reusable(path, details) if dino else args.reuse_sam3 and reusable_sam3(path, details)):
            print(f'{target} 快取驗證通過，沿用 {path}', flush=True)
            return
        print(f'正在建置並驗證 {target}：{path}', flush=True)
    destination = path
    if not args.validate_only:
        path = Path(staging.enter_context(TemporaryDirectory(dir=out))) / destination.name
    torch.manual_seed(0);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dtype=torch.float32 if spec['dtype']=='fp32' else torch.float16
    def load(dtype):
        cls=AutoModel if dino else Sam3Model
        model=cls.from_pretrained(str(source),local_files_only=True,dtype=dtype).eval()
        return (Cat2RealFeatures(model) if dino else Sam3VisionFeatures(model.vision_encoder)).cuda().eval()
    compile_seconds=None
    if not args.validate_only:
        model=load(dtype)
        example=torch.zeros((1,3,spec['size'],spec['size']),device='cuda',dtype=dtype)
        start=time.perf_counter()
        profile=(torch_tensorrt.Input(min_shape=(1,3,spec['size'],spec['size']),
            opt_shape=(min(4,max_batch),3,spec['size'],spec['size']),
            max_shape=(max_batch,3,spec['size'],spec['size']),dtype=dtype) if max_batch>1 else example)
        compiled=torch_tensorrt.compile(model,ir='dynamo',inputs=[profile],require_full_compilation=True)
        compile_seconds=time.perf_counter()-start
        torch_tensorrt.save(compiled,str(path),output_format='torchscript',inputs=[example])
        del compiled,model
        torch.cuda.empty_cache()
    compiled=torch.jit.load(str(path)).eval().cuda()
    reference=load(torch.float32)
    if dino:
        processor = SimpleNamespace(do_rescale=True, do_normalize=True, **details)
    images=[('black',Image.new('RGB',(73,151),'black')),('white',Image.new('RGB',(151,73),'white')),
            ('noise',Image.fromarray(np.random.default_rng(0).integers(0,256,(231,317,3),dtype=np.uint8)))]
    for p in sorted((ROOT/'data/gallery').rglob('*.png'))[:4]:
        with Image.open(p) as image:images.append((p.name,image.convert('RGB')))
    sample=ROOT/'artifacts/validation/person.jpg'
    if sample.is_file():
        with Image.open(sample) as image:images.append(('person.jpg',image.convert('RGB')))
    checks=[]
    with torch.inference_mode():
        for name,image in images:
            if dino:
                crop = prepare_cat2real_image(image, spec['size'])
                pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1).cuda()
                x = preprocess_image(pixels, processor)
            else:x=torch.from_numpy(prepare_sam3_pixels(image)).cuda()
            a,b=reference(x),compiled(x.to(dtype))
            if dino:
                if tuple(a.shape) != (1, details['tokens'], details['hidden_size']) or a.shape != b.shape:
                    raise RuntimeError(f'Unexpected DINOv3 output shapes: {a.shape}, {b.shape}')
                values=[metrics(a,b),metrics(a[:,0],b[:,0])]
                passed=all(v['finite'] and v['cosine']>=.999 and v['relative_l2']<=.01 for v in values)
            else:
                # Compare the FPN features used by bbox and segmentation; positions are deterministic.
                values=[metrics(a[i],b[i]) for i in (1,2,3)]
                passed=all(v['finite'] and v['cosine']>=.99 and v['relative_l2']<=.15 for v in values)
            checks.append(dict(image=name,passed=passed,outputs=values))
            print(target, name, 'PASS' if passed else 'FAIL',flush=True)
        if max_batch>1:
            for batch in sorted({1,2,min(4,max_batch),max_batch}):
                if batch>max_batch:continue
                bx=x.expand(batch,-1,-1,-1).contiguous()
                a,b=reference(bx),compiled(bx.to(dtype))
                value=metrics(a,b)
                passed=value['finite'] and value['cosine']>=.999 and value['relative_l2']<=.01
                checks.append(dict(batch=batch,passed=passed,outputs=[value]))
                print(target,'batch',batch,'PASS' if passed else 'FAIL',flush=True)
        for _ in range(10):compiled(x.to(dtype))
        torch.cuda.synchronize();times=[]
        for _ in range(50):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();compiled(x.to(dtype));end.record();end.synchronize();times.append(start.elapsed_time(end))
    metadata=dict(model_id=spec['model_id'],revision=spec['revision'],dtype=spec['dtype'],
        input_shape=[1,3,spec['size'],spec['size']],checkpoint_sha256=details['checkpoint_sha256'] if not dino else details['source_sha256'].get('model.safetensors'),
        artifact_sha256=digest(path),torch=torch.__version__,torch_tensorrt=torch_tensorrt.__version__,
        tensorrt=trt.__version__,gpu=torch.cuda.get_device_name(),
        multi_processor_count=torch.cuda.get_device_properties(0).multi_processor_count,
        require_full_compilation=True)
    if max_batch>1:metadata.update(min_shape=[1,3,spec['size'],spec['size']],max_shape=[max_batch,3,spec['size'],spec['size']])
    metadata.update(details, validated=all(v['passed'] for v in checks))
    if dino:
        metadata['descriptor'] = 'normalized CLS'
    report=dict(passed=all(v['passed'] for v in checks),checks=checks,metadata=metadata,compile_seconds=compile_seconds,
        benchmark=dict(mean_ms=float(np.mean(times)),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),warmup=10,iterations=50),
        scope='Reloaded TRT vs fresh original FP32; model-only GPU timing; no AP claim')
    validation_path=out/(path.stem+'.validation.json' if max_batch>1 or args.artifact_suffix else 'validation.json')
    validation_path.write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError(f'{target} validation failed; see {validation_path}')
    if args.validate_only:
        return
    path.replace(destination)
    destination.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(target=target,passed=True,benchmark=report['benchmark'])),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['all','sam3','cat2real','dinov3'],default='all')
    p.add_argument('--artifacts',type=Path,default=ARTIFACTS)
    p.add_argument('--max-batch-size',type=int,choices=range(1,9),help='DINOv3 dynamic batch profile; preserves the original batch-1 artifact')
    p.add_argument('--artifact-suffix',default='',help='Build a separately named artifact without replacing the original')
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--profile', choices=NVIDIA_PROFILES, default='standard',
                           help='standard: SAM3 + Cat2Real (default), efficient: SAM3 + Meta ViT-S/16')
    selection.add_argument('--config', type=Path, help='NVIDIA platform YAML')
    p.add_argument('--dinov3-source', type=Path, help='Local HF checkpoint directory')
    p.add_argument('--reuse-sam3', action='store_true', help='沿用通過相容性與校驗檢查的 SAM3 引擎')
    p.add_argument('--force', action='store_true', help='忽略現有模型快取')
    p.add_argument('--download',action='store_true',help='Download pinned official checkpoints/tokenizers')
    p.add_argument('--validate-only',action='store_true',help='Validate existing artifacts without recompiling')
    args=p.parse_args();args.artifacts=args.artifacts.resolve()
    if args.artifact_suffix and not all(c.isalnum() or c in "-_" for c in args.artifact_suffix):
        p.error("artifact suffix must contain only letters, digits, dash or underscore")
    from contextlib import ExitStack
    from dinov3_cases.platforms.nvidia.pipeline import Pipeline
    args.config = (args.config or PROJECT / NVIDIA_PROFILES[args.profile]).resolve()
    with Pipeline(args.config) as pipeline:
        args.detector_path = pipeline.detector_path
        if args.detector_path.is_relative_to(ARTIFACTS):
            args.detector_path = args.artifacts / args.detector_path.relative_to(ARTIFACTS)
        if args.target == 'cat2real' and pipeline.dino.model_id != CAT_ID:
            p.error('Use --target dinov3 for the selected model')
        print(f'{args.config.name}: sam3 + {pipeline.dino.model_id}', flush=True)
    if args.download and sys.stdin.isatty():
        from huggingface_hub import get_token
        if not get_token():
            import subprocess
            print("Please log in to Hugging Face to download the models.", flush=True)
            try:
                result = subprocess.run([Path(sys.executable).with_name("hf"), "auth", "login"])
            except KeyboardInterrupt:
                raise SystemExit(130) from None
            if result.returncode:
                raise SystemExit(result.returncode)
    targets = ['dinov3', 'sam3'] if args.target == 'all' else [args.target]
    for target in targets:
        with ExitStack() as staging:
            build('dinov3' if target == 'cat2real' else target, args, staging)


if __name__=='__main__':main()
