"""2D rectangles and projected 3D box wireframes on a matching RGB frame."""

from types import SimpleNamespace

import cv2
import numpy as np
from dinov3_cases.geometry.depth_bbox import bbox_vertices, project_box_points


def _project_tracked_box(points, info, bbox):
    """Translate a private set of vertices in camera X/Y to center the wireframe."""
    x0, y0, x1, y1 = bbox
    target = np.array([x0 + x1 - 1, y0 + y1 - 1]) * .5
    # Perspective and distortion can shift the silhouette center away from
    # the projected 3D center. Use the derivatives of the four extreme pixels.
    # Bound the work per track and fall back to 2D if alignment fails.
    axes = np.arange(2)
    for _ in range(4):
        pixels, jac = project_box_points(points, info, with_jacobian=True)
        if not np.isfinite(pixels).all():
            return None
        left_top, right_bottom = pixels.argmin(axis=0), pixels.argmax(axis=0)
        center = (pixels[left_top, axes] + pixels[right_bottom, axes]) * .5
        error = target - center
        if np.max(np.abs(error)) <= .25:
            return pixels
        derivative = (jac[left_top, axes, :2] + jac[right_bottom, axes, :2]) * .5
        points[:, :2] += np.linalg.solve(derivative, error)
    return None


def draw_bbox3d(image, data, info, color, *, bbox=None):
    points = bbox_vertices(data)
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 1e-6):
        return False
    try:
        pixels = (project_box_points(points, info) if bbox is None
                  else _project_tracked_box(points, info, bbox))
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return False
    if pixels is None or not np.isfinite(pixels).all() or np.max(np.abs(pixels)) > 1e7:
        return False
    pixels = np.rint(pixels).astype(int)
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
             (0,4), (1,5), (2,6), (3,7)]
    h, w = image.shape[:2]
    drawn = False
    for start, end in edges:
        visible, p0, p1 = cv2.clipLine((0, 0, w, h), tuple(pixels[start]), tuple(pixels[end]))
        if visible:
            cv2.line(image, p0, p1, color, 2, cv2.LINE_AA)
            drawn = True
    return drawn


def render_bbox_overlay(image, detections, info=None, mode="2d"):
    if mode not in ("2d", "3d"):
        raise ValueError("Invalid bbox visualization mode.")
    overlay = image.copy()
    for item in detections:
        if not item["bbox_visible"]:
            continue
        x0, y0, x1, y1 = item["bbox"]
        color = (0, 190, 255) if item["label"] == "unknown" else (60, 220, 80)
        drawn = (mode == "3d" and info is not None and item.get("bbox3d") is not None
                 and draw_bbox3d(overlay, item["bbox3d"], info, color, bbox=item["bbox"]))
        if not drawn:
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        name = item['label']
        label = (item['detection_label'] if name == 'unknown'
                 else f"{name} | {item['detection_label']}")
        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        origin = (
            max(4, min(x0, overlay.shape[1] - text_width - 4)),
            max(text_height + 6, min(y0 - 8, overlay.shape[0] - baseline - 6)),
        )
        cv2.putText(
            overlay, label, origin, font, font_scale, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            overlay, label, origin, font, font_scale, color, thickness, cv2.LINE_AA
        )
    return overlay


def render_display_overlay(rgb, detections, info=None, mode="3d"):
    """Render browser pixels without changing source boxes or metric 3D data."""
    height, width = rgb.shape[:2]
    sx, sy = 960 / width, 540 / height
    pixels = (cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
              if (width, height) != (960, 540) else rgb)
    bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    # Scale the inclusive drawn endpoints, then restore exclusive bbox maxima.
    scaled_detections = [
        dict(item, bbox=[round((value - (1 if i >= 2 else 0)) *
                              (sx if i % 2 == 0 else sy)) + (1 if i >= 2 else 0)
                         for i, value in enumerate(item["bbox"])])
        for item in detections
    ]
    scaled_info = None
    if info is not None:
        k = np.asarray(info.k, dtype=np.float64).reshape(3, 3).copy()
        k[0, :] *= sx
        k[1, :] *= sy
        # Distortion and metric geometry do not change when resizing the image.
        scaled_info = SimpleNamespace(k=k.reshape(-1).tolist(), d=info.d,
                                      distortion_model=info.distortion_model)
    return render_bbox_overlay(bgr, scaled_detections, scaled_info, mode)
