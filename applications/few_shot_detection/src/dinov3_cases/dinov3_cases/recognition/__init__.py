"""Recognition results use original-image XYXY coordinates and JSON values."""
from typing import TypedDict


class Detection(TypedDict):
    bbox: list[int]
    detection_score: float
    label: str
    score: float | None


class GalleryDetection(Detection):
    candidate: str | None
    margin: float | None
    reason: str
    dino_score: float | None
    lab_score: float | None
    reference: dict[str, str] | None
    gallery_version: str | None
