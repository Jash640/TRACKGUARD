"""Track object and its life-cycle states."""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.utils.geometry import xyah_to_xyxy


class TrackState(enum.Enum):
    TENTATIVE = "tentative"  # seen once, not yet output (ByteTrack: not activated)
    CONFIRMED = "confirmed"  # being tracked and output
    GHOST = "ghost"  # not observed recently; identity kept, position predicted (ByteTrack: lost)
    REMOVED = "removed"


@dataclass
class AssociationInfo:
    """Tracker-internal signals from the most recent association of this track.

    These are the legitimate (non-GT) inputs used by PreMortem and SwapRadar.
    """

    cost: float = float("nan")  # final association cost of the accepted match
    iou: float = float("nan")
    mahalanobis_sq: float = float("nan")  # normalised innovation squared (NIS)
    margin: float = float("nan")  # runner-up cost minus accepted cost (ambiguity)
    num_candidates: int = 0  # detections that passed the cost threshold for this track
    stage: str = ""


@dataclass
class Track:
    track_id: int  # positive once confirmed; negative temporary id while tentative
    mean: np.ndarray
    covariance: np.ndarray
    score: float
    object_class: int
    start_frame: int
    state: TrackState = TrackState.TENTATIVE
    last_update_frame: int = 0
    hits: int = 1
    ghost_since: int | None = None
    association: AssociationInfo = field(default_factory=AssociationInfo)
    score_history: deque = field(default_factory=lambda: deque(maxlen=10))
    height_history: deque = field(default_factory=lambda: deque(maxlen=10))
    nis_history: deque = field(default_factory=lambda: deque(maxlen=10))
    margin_history: deque = field(default_factory=lambda: deque(maxlen=10))
    ego_shift_px: float = 0.0  # magnitude of the last MotionGuard correction

    @property
    def box_xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean[:4])

    def frames_since_update(self, frame_index: int) -> int:
        return frame_index - self.last_update_frame

    def age(self, frame_index: int) -> int:
        return frame_index - self.start_frame + 1

    def predict(self, kalman: KalmanFilterXYAH, noise_scale: float = 1.0) -> None:
        mean = self.mean.copy()
        if self.state == TrackState.GHOST:
            mean[7] = 0.0  # ByteTrack: freeze height velocity for lost (unobserved) tracks
        self.mean, self.covariance = kalman.predict(mean, self.covariance, noise_scale)

    def update(self, kalman: KalmanFilterXYAH, measurement_xyah: np.ndarray, score: float, object_class: int,
               frame_index: int, info: AssociationInfo) -> None:
        self.mean, self.covariance = kalman.update(self.mean, self.covariance, measurement_xyah)
        self.score = score
        self.object_class = object_class
        self.last_update_frame = frame_index
        self.hits += 1
        self.association = info
        self.score_history.append(score)
        self.height_history.append(float(measurement_xyah[3]))
        self.nis_history.append(info.mahalanobis_sq)
        self.margin_history.append(info.margin)
