"""SwapRadar — early warning of possible identity mix-ups between two tracks.

This is a transparent HEURISTIC risk score (not a learned model):

    geometric = max(predicted_overlap, ambiguity)
    risk      = geometric * (0.5 + 0.5 * size_similarity)

i.e. a pair is risky when the two objects are predicted to overlap soon OR the
tracker's own cost matrix was nearly ambiguous between them, and the risk is
higher when the objects look alike to the association cues (similar size).
Risk >= ``warning_threshold`` raises a warning (MEDIUM), >= ``high_threshold``
a HIGH warning. Because ``predicted_overlap`` looks ``horizon_frames`` ahead,
warnings can be raised before the objects actually meet — i.e. before a
switch would occur. Evaluation (failure_analysis) checks whether warnings
precede real identity switches.

Only pairs of the same class are assessed: the tracker's class gate makes
cross-class identity swaps impossible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trackguard.swapradar.pair_analysis import (
    association_ambiguity,
    center_distance_ratio,
    predicted_boxes,
    predicted_overlap,
    size_similarity,
)
from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.tracking.tracker import FrameOutput


@dataclass
class SwapRadarConfig:
    enabled: bool = True
    horizon_frames: int = 10
    candidate_distance_factor: float = 3.0  # only pairs closer than this many box heights
    warning_threshold: float = 0.5
    high_threshold: float = 0.7
    ambiguity_temperature: float = 0.1

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SwapRadarConfig:
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


@dataclass
class PairAssessment:
    frame_index: int
    track_a: int
    track_b: int
    risk: float
    level: str  # LOW / MEDIUM / HIGH
    predicted_overlap: float
    frames_to_overlap: int
    size_similarity: float
    ambiguity: float
    distance_ratio: float

    @property
    def is_warning(self) -> bool:
        return self.level != "LOW"

    @property
    def pair(self) -> tuple[int, int]:
        return (min(self.track_a, self.track_b), max(self.track_a, self.track_b))

    def explain(self) -> str:
        reasons = []
        if self.predicted_overlap >= 0.3:
            when = "now" if self.frames_to_overlap == 0 else f"in {self.frames_to_overlap} frames"
            reasons.append(f"predicted boxes overlap {self.predicted_overlap:.0%} {when}")
        if self.ambiguity >= 0.3:
            reasons.append(f"association nearly ambiguous ({self.ambiguity:.2f})")
        if self.size_similarity >= 0.7:
            reasons.append(f"similar size ({self.size_similarity:.2f})")
        return f"Tracks {self.track_a} & {self.track_b}: swap risk {self.level} {self.risk:.2f}" + (
            " — " + "; ".join(reasons) if reasons else "")


class SwapRadar:
    def __init__(self, config: SwapRadarConfig | None = None):
        self.config = config or SwapRadarConfig()
        self.kalman = KalmanFilterXYAH()

    def score(self, overlap: float, ambiguity: float, similarity: float) -> float:
        return max(overlap, ambiguity) * (0.5 + 0.5 * similarity)

    def level(self, risk: float) -> str:
        if risk >= self.config.high_threshold:
            return "HIGH"
        return "MEDIUM" if risk >= self.config.warning_threshold else "LOW"

    def assess(self, output: FrameOutput) -> list[PairAssessment]:
        if not self.config.enabled:
            return []
        snapshots = output.snapshots
        horizon = self.config.horizon_frames
        boxes_cache: dict[int, Any] = {}
        assessments = []
        for i, a in enumerate(snapshots):
            for b in snapshots[i + 1:]:
                if a.object_class != b.object_class:
                    continue
                distance = center_distance_ratio(a.box, b.box)
                if distance > self.config.candidate_distance_factor:
                    continue
                for snapshot in (a, b):
                    if snapshot.track_id not in boxes_cache:
                        boxes_cache[snapshot.track_id] = predicted_boxes(snapshot, self.kalman, horizon)
                overlap, step = predicted_overlap(boxes_cache[a.track_id], boxes_cache[b.track_id])
                ambiguity = association_ambiguity(output.records, a.track_id, b.track_id,
                                                  self.config.ambiguity_temperature)
                similarity = size_similarity(a.box, b.box)
                risk = self.score(overlap, ambiguity, similarity)
                assessments.append(PairAssessment(
                    frame_index=output.frame_index, track_a=a.track_id, track_b=b.track_id, risk=risk,
                    level=self.level(risk), predicted_overlap=overlap, frames_to_overlap=step,
                    size_similarity=similarity, ambiguity=ambiguity, distance_ratio=distance,
                ))
        return assessments
