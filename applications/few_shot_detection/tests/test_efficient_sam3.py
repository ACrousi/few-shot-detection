"""EfficientSAM3 graph pruning and published-IR adapter contracts, offline."""
from collections import OrderedDict
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

ov = pytest.importorskip('openvino')
from openvino import opset13 as ops
from dinov3_cases.platforms.intel.efficient_sam3 import EfficientSam3Detector, box_graph
from dinov3_cases.platforms.intel.runtime import Runtime
from dinov3_cases.platforms.intel.pipeline import Pipeline
from dinov3_cases.runtime import PROJECT


def test_pruning_removes_mask_inputs_and_runs(tmp_path):
    boxes = ops.parameter([1, 2, 4], np.float32, name='boxes')
    masks = ops.parameter([1, 200, 288, 288], np.float32, name='masks')
    out = ops.relu(boxes)
    out.output(0).get_tensor().set_names({'pred_boxes'})
    mask = ops.relu(masks)
    mask.output(0).get_tensor().set_names({'pred_masks'})
    path = tmp_path / 'decoder.xml'
    ov.save_model(ov.Model([out, mask], [boxes, masks]), path)
    runtime = Runtime('CPU', 'f32')
    graph = box_graph(runtime.core, path, ['pred_boxes'])
    assert [p.get_friendly_name() for p in graph.get_parameters()] == ['boxes']
    session = runtime.compile(graph)
    values = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    np.testing.assert_array_equal(session(boxes=values)['pred_boxes'], values)


def test_adapter_preprocessing_scoring_cache_and_lifecycle():
    detector = EfficientSam3Detector.__new__(EfficientSam3Detector)
    detector.lock = threading.RLock()
    detector.closed = False
    detector.cache = OrderedDict()
    detector.resolution = 1008
    detector.last_metrics = {}
    class Tokens:
        def encode_batch(self, labels):
            return [SimpleNamespace(ids=[49406, 300, 49407] + [49407] * 29,
                                    attention_mask=[1]*3 + [0]*29)]
    detector.tokenizer = Tokens()
    text_calls = []
    def text(**inputs):
        text_calls.append(inputs)
        assert inputs['input_ids'][0, 3:].tolist() == [0]*29
        return dict(text_features=np.zeros((1,32,256),np.float32), text_mask=np.zeros((1,32),bool))
    detector.text = text
    def vision(*, pixel_values, timings):
        assert pixel_values.shape == (1,3,1008,1008)
        np.testing.assert_array_equal(pixel_values[0,:,0,0], [1,-1,-1])
        timings['openvino_infer_ms'] = 1.
        return dict(fpn_feat_2=np.zeros((1,256,1,1)), fpn_pos_2=np.zeros((1,256,1,1)))
    detector.vision = vision
    class Decoder:
        inputs = dict.fromkeys(['fpn_feat_2','fpn_pos_2','prompt_features','prompt_mask','text_features','text_mask'])
        def __call__(self, timings, **inputs):
            assert set(inputs) == set(self.inputs)
            timings['openvino_infer_ms'] = 2.
            return dict(pred_boxes=np.array([[[.1,.2,.8,.9],[0,0,1,1]]]),
                        pred_logits=np.array([[2.,10.]]), presence_logits=np.array([[0.]]))
    detector.decoder = Decoder()
    image = Image.new('RGB',(200,100),'red')
    result = detector.detect(image,'truck.',.4,1,containment_threshold=0)
    assert result[0]['bbox'] == [0,0,200,100]
    assert result[0]['detection_score'] == pytest.approx(1.,abs=.0001)
    assert result[0]['detection_label'] == 'truck'
    # The published presence head is a zero placeholder and must not halve scores.
    assert detector.detect(image,'truck.',.6,20)
    result = detector.detect(image,'truck.',.4,20,containment_threshold=0)
    assert result[1]['bbox'] == [20,20,160,90]
    assert len(text_calls) == 1
    detector.close()
    assert not detector.cache
    with pytest.raises(RuntimeError,match='closed'):
        detector.detect(image,'truck.',.4,1)


@pytest.mark.parametrize('profile,device',[('intel.yaml','CPU'),('intel-gpu.yaml','GPU')])
def test_default_profiles_select_int8_and_report_hybrid_devices(profile,device):
    pipeline = Pipeline(PROJECT/'config/platforms'/profile)
    status = pipeline.status()
    assert status['grounding_model'] == 'efficient_sam3'
    assert status['weight_precision']['efficient_sam3'] == 'int8_ptq_gpu'
    assert status['grounding_devices'] == dict(encoders=device, decoder='CPU')
    assert status['grounding_compute_precision'] == 'f32'


def test_intel_default_download_fetches_ir_and_dinov3_offline(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    import huggingface_hub
    from dinov3_cases.platforms.intel.artifacts import (
        EFFICIENT_FILES, EFFICIENT_ID, EFFICIENT_REVISION, EFFICIENT_VARIANT,
        DINO_ID, DINO_REVISION, read_manifest,
    )
    spec = importlib.util.spec_from_file_location('download_models_test', PROJECT/'download_models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    downloaded = []
    cached = tmp_path/'cached.bin'
    cached.write_bytes(b'test-artifact')
    def download(model_id, filename, *, revision):
        downloaded.append((model_id, filename, revision))
        return str(cached)
    snapshots = []
    def snapshot(model_id, *, revision, local_dir, allow_patterns):
        snapshots.append((model_id, revision))
        Path(local_dir).mkdir(parents=True)
    from pathlib import Path
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    trackers = []
    monkeypatch.setattr(module, 'download_nanotrack', lambda path: trackers.append(path))
    monkeypatch.setenv('APP_PLATFORM','intel')
    monkeypatch.setattr(sys, 'argv',['download_models.py','--destination',str(tmp_path/'models')])
    module.main()
    assert trackers == [tmp_path/'models/intel/nanotrack/source']
    assert snapshots == [(DINO_ID,DINO_REVISION)]
    assert downloaded == [(EFFICIENT_ID,f'{EFFICIENT_VARIANT}/{name}',EFFICIENT_REVISION)
                          for name in EFFICIENT_FILES]
    manifest = tmp_path/'models/intel/efficient-sam3/manifest.json'
    read_manifest(manifest,EFFICIENT_FILES,'int8_ptq_gpu')
    downloaded.clear()
    module.download_efficient(manifest.parent)
    assert not downloaded
    receipt = json.loads((tmp_path/'models/dinov3-s/source/download-source.json').read_text())
    assert receipt == dict(model_id=DINO_ID,revision=DINO_REVISION)
