"""Exercise the current pages and gallery/source controls without models or a camera."""

import io
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from dinov3_cases.api.routes import create_app


def picture(color="red"):
    stream = io.BytesIO()
    Image.new("RGBA", (20, 12), color).save(stream, format="PNG")
    stream.seek(0)
    return stream


@pytest.fixture
def service(tmp_path):
    node = SimpleNamespace(
        gallery_dir=tmp_path, capture_camera=Mock(), lock=threading.Lock(), reference_stride=16,
        grounding_settings={"box_threshold": 0.3},
        bbox_visualization_mode="3d", generation=0, selected_class="", source="camera",
        frame=None, frame_seq=0, detections=[], video_at=None,
        image_stream=Mock(), clear_object_debug=Mock(),
        image_changed=threading.Event(), render_changed=threading.Event(),
    )
    from dinov3_cases.platforms import load_pipeline
    node.platform_pipeline=load_pipeline("config/platforms/nvidia.yaml")
    app = create_app(node)
    app.config["TESTING"] = True
    return app.test_client(), node


def test_current_pages_upload_reference_grid_and_source_switch(service):
    client, node = service
    home = client.get("/")
    manager = client.get("/images")
    assert home.status_code == manager.status_code == 200
    assert b'href="/images"' in home.data
    assert b'href="/"' in manager.data
    assert b'/image_annotated.mjpg' in home.data
    assert b'/image_annotated.mjpg' in manager.data

    response = client.post("/api/cases", data={
        "case": "medicine", "images": (picture(), "reference.png"),
    })
    assert response.json == {"ok": True, "count": 1}
    assert node.selected_class == "medicine" and node.generation == 1
    node.image_stream.reset.assert_called_once()
    assert node.image_changed.is_set() and node.render_changed.is_set()
    listing = client.get("/api/images?case=medicine").json
    assert listing["cases"] == ["medicine"]
    name = listing["images"][0]["name"]
    with Image.open(node.gallery_dir / "medicine" / name) as saved:
        assert saved.mode == "RGB"  # Homepage upload contract.
    assert client.get("/api/references?case=medicine").json["images"][0]["name"] == name
    assert client.get(f"/api/references/grid/medicine/{name}").mimetype == "image/png"

    assert client.post("/api/select", json={"case": "medicine"}).json == {"ok": True}
    assert node.generation == 1  # Viewing a gallery does not invalidate inference.
    assert client.post("/api/source", data={
        "source": "upload", "image": (picture("blue"), "target.png"),
    }).json == {"ok": True}
    assert node.source == "upload" and node.frame.mode == "RGB"
    assert node.frame.getpixel((0, 0)) == (0, 0, 255)
    assert (node.generation, node.frame_seq) == (2, 1)
    assert client.post("/api/source", data={"source": "camera"}).json == {"ok": True}
    assert node.source == "camera" and node.frame is None
    assert (node.generation, node.frame_seq) == (3, 2)
    detections = client.get("/api/detections")
    assert detections.json == {"detections": []}
    assert detections.headers["X-Detection-Schema-Version"] == "1"


def test_invalid_upload_batch_does_not_publish_partial_gallery(service):
    client, node = service
    response = client.post("/api/cases", data={
        "case": "medicine",
        "images": [(picture(), "valid.png"), (io.BytesIO(b"broken"), "broken.png")],
    })
    assert response.status_code == 400
    assert not (node.gallery_dir / "medicine").exists()
    assert node.generation == 0 and node.selected_class == ""
    node.image_stream.reset.assert_not_called()


@pytest.mark.parametrize("profile, size, tracker, model, detector", [
    ("intel", 512, "nanotrack", "facebook/dinov3-vits16-pretrain-lvd1689m",
     "rajeshgangireddy/EfficientSAM3_OpenVINO"),
    ("nvidia", 384, "kcf", "zhanganyi88/Cat2Real-DINOv3-384", "facebook/sam3"),
])
def test_web_reports_selected_models(service, profile, size, tracker, model, detector):
    from dinov3_cases.platforms import load_pipeline
    from dinov3_cases.timing import ModelTimings
    client, node = service
    node.platform_pipeline = load_pipeline(f"config/platforms/{profile}.yaml")
    node.status, node.performance = "loading", {}
    node.camera_received_at = node.video_error = node.backend_description = None
    node.param = lambda key: "/camera"
    node.model_timings = ModelTimings(tracker=node.platform_pipeline.tracker_backend)
    status = client.get("/api/status").get_json()
    assert status["model_id"] == model
    assert status["grounding_model_id"] == detector
    assert status["tracker_backend"] == tracker
    assert f"{tracker}_ms" in status["model_timings"]
    assert status["object_max_side"] == size
    assert f"{size}×{size}" in client.get("/").get_data(as_text=True)
