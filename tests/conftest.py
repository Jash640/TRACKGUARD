"""Shared fixtures: tiny hand-built scenes with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from trackguard.data.frame import CameraCalibration, SensorFrame
from trackguard.data.synthetic import SyntheticConfig, generate_sequence, make_front_camera
from trackguard.detection.detector import Detections


@pytest.fixture(scope="session")
def camera() -> CameraCalibration:
    return make_front_camera(SyntheticConfig())


@pytest.fixture(scope="session")
def short_sequence():
    return generate_sequence(7, SyntheticConfig(num_frames=60))


def static_frames(n: int) -> list[SensorFrame]:
    """Frames with a stationary ego vehicle (identity pose)."""
    return [SensorFrame(frame_index=i, timestamp_s=i / 10.0, world_from_vehicle=np.eye(4)) for i in range(n)]


def box_at(cx: float, cy: float, w: float = 60.0, h: float = 120.0) -> list[float]:
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def make_detections(boxes: list[list[float]], score: float = 0.9, object_class: int = 2) -> Detections:
    if not boxes:
        return Detections.empty()
    return Detections(np.array(boxes), np.full(len(boxes), score), np.full(len(boxes), object_class))
