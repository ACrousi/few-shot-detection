"""Tracking components for the recognition application."""
import math


def validate_detection_interval(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("detection_interval must be finite seconds >= 0")
