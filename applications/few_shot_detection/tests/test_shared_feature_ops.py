"""Shared gallery decisions and diagnostics agree across native feature types."""
import numpy as np
import pytest


def test_feature_backends_produce_same_gallery_decisions():
    torch = pytest.importorskip('torch')
    from dinov3_cases.platforms.nvidia.feature_ops import TorchFeatureOps
    from dinov3_cases.platforms.intel.feature_ops import NumpyFeatureOps
    from dinov3_cases.recognition.gallery_matching import ObjectGallery

    features = np.array([[1., 0.], [0.8, 0.6], [0., 1.]], dtype=np.float32)
    histograms = np.array([[1., 0.], [0., 1.], [0., 1.]], dtype=np.float32)
    outcomes, maps = [], []
    for ops, convert in [(TorchFeatureOps(), torch.tensor),
                         (NumpyFeatureOps(lambda q, r: (q @ r.T).clip(-1, 1)), np.asarray)]:
        gallery = ObjectGallery(ops)
        gallery.features = convert(features)
        gallery.lab_histograms = histograms
        gallery.labels = ['a', 'b', 'c']
        gallery.paths = ['a/ref.png', 'b/ref.png', 'c/ref.png']
        outcomes.append(gallery.classify_batch(convert(features[:1]), .7,
                                               lab_histograms=histograms[1:2]))
        maps.append(ops.similarity_maps(convert(features.reshape(1, 1, 3, 2)), convert(features)))
        with pytest.raises(ValueError, match='Invalid object descriptor'):
            ops.normalize(convert(np.zeros(2, dtype=np.float32)))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0]['label'] == 'b'
    np.testing.assert_allclose(maps[0], maps[1])


def test_pipeline_result_contract_and_gallery_operations(tmp_path):
    """Exercise both native feature types with the same boxes and image."""
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from PIL import Image
    torch = pytest.importorskip("torch")
    from dinov3_cases.platforms import load_pipeline
    from dinov3_cases.platforms.intel.feature_ops import NumpyFeatureOps
    from dinov3_cases.platforms.nvidia.feature_ops import TorchFeatureOps
    from dinov3_cases.recognition import GalleryDetection
    from dinov3_cases.recognition.gallery_matching import ObjectGallery
    from dinov3_cases.recognition.settings import clean_proposals

    image = Image.new("RGB", (16, 16), "red")
    settings = dict(prompt="box.", box_threshold=.3,
                    max_detections=5, recognition_threshold=.7)
    proposals = clean_proposals([[0, 0, 16, 16]], [.9], ["box"], image.size)
    results = []
    for profile, ops, convert in [
        ("intel", NumpyFeatureOps(lambda q, r: q @ r.T), np.asarray),
        ("nvidia", TorchFeatureOps(), torch.tensor),
    ]:
        with load_pipeline(f"config/platforms/{profile}.yaml") as pipeline:
            features = convert([[1., 0.]])
            pipeline.encoder = SimpleNamespace(
                size=16, stride=16, prepare_image=lambda image, *args: image,
                encode_with_descriptor=lambda image: (features, features[0]),
                encode_regions=lambda image, boxes: [(image, features, features[0])],
            )
            pipeline.detector = Mock()
            pipeline.detector.detect.return_value = proposals
            injected = Mock(wraps=ops)
            pipeline.gallery = ObjectGallery(injected)
            gallery_dir = tmp_path / profile
            gallery_dir.mkdir()
            pipeline.configure(dict(settings, gallery=gallery_dir))
            empty, = pipeline.infer(image)
            assert empty["reason"] == "empty_gallery"
            assert empty["score"] is empty["reference"] is None
            reference = gallery_dir / "red/ref.png"
            reference.parent.mkdir()
            image.save(reference)
            match, = pipeline.infer(image)
            assert match["label"] == "red"
            assert GalleryDetection.__required_keys__ <= empty.keys()
            assert empty.keys() == match.keys()
            assert injected.normalize.called and injected.stack.call_count == 3
            assert injected.cosine.call_count == 1
            results.append(json.dumps([empty, match], sort_keys=True, allow_nan=False))
    assert results[0] == results[1]
