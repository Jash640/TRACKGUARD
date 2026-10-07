"""Object classes and ground-truth annotation containers.

Class integer values intentionally match Waymo's ``BoxType`` enum
(``waymo_open_dataset/v2/perception/box.py``) so Waymo labels need no remapping.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np


class ObjectClass(enum.IntEnum):
    UNKNOWN = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    SIGN = 3
    CYCLIST = 4


@dataclass
class GroundTruthFrame:
    """Ground-truth 2D boxes for one camera frame.

    GROUND TRUTH — may only be consumed by evaluation, training-label
    generation and the simulated detector (a sensor model). Never by the tracker.
    """

    frame_index: int
    object_ids: list[str]
    boxes: np.ndarray  # (N, 4) xyxy pixels
    classes: np.ndarray  # (N,) ObjectClass values
    # Fraction of the box that is not hidden by nearer objects. Only known for
    # synthetic data; used for analysis and by the simulated detector.
    visibility: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=float).reshape(-1, 4)
        self.classes = np.asarray(self.classes, dtype=int).reshape(-1)
        if len(self.object_ids) != len(self.boxes) or len(self.classes) != len(self.boxes):
            raise ValueError("object_ids, boxes and classes must have equal length")

    def __len__(self) -> int:
        return len(self.object_ids)
