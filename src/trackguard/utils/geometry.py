"""Bounding-box and rigid-transform helpers.

Box formats used throughout the project:
  * ``xyxy``  — (x1, y1, x2, y2) pixel corners. Used for IoU and drawing.
  * ``xyah``  — (center_x, center_y, aspect = w/h, height). Used by the Kalman
    filter, following ByteTrack/DeepSORT, because aspect ratio is roughly
    constant for an object while its height changes with distance.
"""

from __future__ import annotations

import numpy as np


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    box = np.asarray(box, dtype=float)
    width = box[..., 2] - box[..., 0]
    height = np.maximum(box[..., 3] - box[..., 1], 1e-6)
    return np.stack(
        [box[..., 0] + width / 2, box[..., 1] + height / 2, width / height, height], axis=-1
    )


def xyah_to_xyxy(box: np.ndarray) -> np.ndarray:
    box = np.asarray(box, dtype=float)
    height = box[..., 3]
    width = box[..., 2] * height
    return np.stack(
        [box[..., 0] - width / 2, box[..., 1] - height / 2, box[..., 0] + width / 2, box[..., 1] + height / 2],
        axis=-1,
    )


def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float)
    return np.clip(boxes[..., 2] - boxes[..., 0], 0, None) * np.clip(boxes[..., 3] - boxes[..., 1], 0, None)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of ``xyxy`` boxes -> (len(a), len(b))."""
    boxes_a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    boxes_b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    union = box_area(boxes_a)[:, None] + box_area(boxes_b)[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def clip_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    box = np.asarray(box, dtype=float).copy()
    box[..., [0, 2]] = np.clip(box[..., [0, 2]], 0, width)
    box[..., [1, 3]] = np.clip(box[..., [1, 3]], 0, height)
    return box


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def yaw_rotation(yaw: float) -> np.ndarray:
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    return np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation, translation = transform[:3, :3], transform[:3, 3]
    return make_transform(rotation.T, -rotation.T @ translation)


def apply_transform(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N, 3) points."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points @ transform[:3, :3].T + transform[:3, 3]
