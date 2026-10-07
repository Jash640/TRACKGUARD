"""Detection interface.

Detection answers "what objects are visible in this frame?"; tracking (the
subject of this project) answers "which detection is the same object as
before?". The detector is a supporting component, not our contribution.

A ``Detections`` object intentionally contains NO identity information: the
tracker must establish identities itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from trackguard.data.frame import SensorFrame


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) xyxy pixels
    scores: np.ndarray  # (N,) confidence in [0, 1]
    classes: np.ndarray  # (N,) ObjectClass values

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=float).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=float).reshape(-1)
        self.classes = np.asarray(self.classes, dtype=int).reshape(-1)
        if not len(self.boxes) == len(self.scores) == len(self.classes):
            raise ValueError("boxes, scores and classes must have equal length")

    def __len__(self) -> int:
        return len(self.boxes)

    def subset(self, mask_or_indices) -> Detections:
        return Detections(self.boxes[mask_or_indices], self.scores[mask_or_indices], self.classes[mask_or_indices])

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))


class Detector(Protocol):
    """Anything that turns a sensor frame into detections."""

    def detect(self, frame: SensorFrame) -> Detections: ...


def filter_detections(
    detections: Detections, min_score: float, min_height_px: float, allowed_classes: list[int] | None = None
) -> Detections:
    """Drop detections that are too weak/small or of classes we do not track."""
    heights = detections.boxes[:, 3] - detections.boxes[:, 1]
    keep = (detections.scores >= min_score) & (heights >= min_height_px)
    if allowed_classes:
        keep &= np.isin(detections.classes, allowed_classes)
    return detections.subset(keep)
