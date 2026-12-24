"""Select an application implementation; all execution stays inside that platform."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from robotic_inference.configuration import read_yaml
from dinov3_cases.recognition import Detection
from dinov3_cases.runtime import PROJECT

if TYPE_CHECKING:
    from PIL.Image import Image


DEFAULT_PLATFORM_CONFIG = "config/platforms/nvidia.yaml"


def deployment_configs():
    """Return the standalone settings and optional ROS override for this deployment."""
    platform = os.environ.get("APP_PLATFORM", "nvidia")
    if platform == "nvidia":
        return PROJECT / "config/native.yaml", None
    if platform == "intel":
        return PROJECT / "config/native-intel.yaml", "config/platforms/intel-gpu.yaml"
    raise ValueError(f"Unknown APP_PLATFORM: {platform}")


class Pipeline(Protocol):
    """Single-image API. Model layout, devices and intermediate data stay private."""

    config: dict

    def configure(self, settings: dict) -> Pipeline: ...
    def infer(self, image: Image) -> list[Detection]: ...
    def validate(self, require_runtime: bool = False) -> dict: ...
    def status(self) -> dict: ...
    def close(self) -> None: ...
    def __enter__(self) -> Pipeline: ...
    def __exit__(self, *exc) -> None: ...


@runtime_checkable
class LivePipeline(Pipeline, Protocol):
    """Additional hooks for the ROS and Web application."""

    tracker_backend: str
    tracker_defaults: dict

    def validate_tracker(self, param) -> None: ...
    def run_live(self, node) -> None: ...
    def reference_preview(self, image: Image, stride: int | None = None) -> Image: ...


def load_pipeline(path) -> Pipeline:
    path = Path(path)
    path = path if path.is_absolute() else PROJECT / path
    data = read_yaml(path)
    platform = data.get('platform')
    if platform == 'nvidia':
        from .nvidia.pipeline import Pipeline as NvidiaPipeline
        return NvidiaPipeline(path, config=data)
    if platform == 'intel':
        from .intel.pipeline import Pipeline as IntelPipeline
        return IntelPipeline(path, config=data)
    raise ValueError(f"{platform}: few-shot pipeline is not implemented; no fallback")
