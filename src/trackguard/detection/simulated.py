"""Simulated detector: a noisy *sensor model* built from ground-truth boxes.

PURPOSE AND HONESTY NOTE
------------------------
This is the "public detections" protocol used in tracking research (e.g. the
MOT Challenge provides fixed detections so trackers can be compared without a
detector). It lets us study the TRACKER under controlled detection quality.
It is used for synthetic data, and optionally for Waymo when no image detector
is run ("GT-derived detections" — always labelled as such in reports).

How it uses ground truth: only box geometry, class and (synthetic) visibility
are used to produce boxes with realistic errors. Object identities are NEVER
passed on — the output is shuffled and carries no IDs, so the tracker cannot
learn identities from it.

Error model:
  * misses: detection probability falls with occlusion (visibility) and small
    size; misses are temporally correlated (a missed object is more likely to
    be missed again), as with real detectors under occlusion;
  * confidence: higher for well-visible objects, so partially occluded objects
    produce the low-score detections ByteTrack's second stage is designed for;
  * localisation noise: Gaussian centre jitter and log-normal size jitter
    proportional to box size;
  * false positives: Poisson-distributed clutter boxes with low scores.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from trackguard.data.annotations import GroundTruthFrame, ObjectClass
from trackguard.data.frame import SensorFrame
from trackguard.detection.detector import Detections


@dataclass
class SimulatedDetectorConfig:
    max_recall: float = 0.95
    visibility_midpoint: float = 0.35  # visibility at which detection probability halves
    visibility_slope: float = 0.07
    min_height_px: float = 12.0
    repeat_miss_factor: float = 0.6  # P(detect) multiplier if missed in the previous frame
    score_base: float = 0.25
    score_visibility_gain: float = 0.65
    score_noise_std: float = 0.07
    center_noise_rel: float = 0.03
    size_noise_rel: float = 0.05
    false_positives_per_frame: float = 0.4
    seed: int = 0

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SimulatedDetectorConfig:
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


class SimulatedDetector:
    """Produces detections for one sequence. Holds the GT internally as a sensor model."""

    def __init__(self, ground_truth: list[GroundTruthFrame], image_size: tuple[int, int],
                 config: SimulatedDetectorConfig | None = None, sequence_name: str = ""):
        self._ground_truth = {gt.frame_index: gt for gt in ground_truth}
        self._width, self._height = image_size
        self.config = config or SimulatedDetectorConfig()
        seed = (self.config.seed * 1_000_003 + zlib.crc32(sequence_name.encode())) % (2**32)
        self._rng = np.random.default_rng(seed)
        self._missed_last_frame: set[str] = set()

    def _detection_probability(self, visibility: float, height: float) -> float:
        cfg = self.config
        p_visible = 1.0 / (1.0 + np.exp(-(visibility - cfg.visibility_midpoint) / cfg.visibility_slope))
        p_size = float(np.clip((height - cfg.min_height_px) / 20.0, 0.0, 1.0))
        return cfg.max_recall * p_visible * p_size

    def detect(self, frame: SensorFrame) -> Detections:
        gt = self._ground_truth.get(frame.frame_index)
        cfg, rng = self.config, self._rng
        boxes, scores, classes = [], [], []
        missed_now: set[str] = set()
        if gt is not None:
            visibility = gt.visibility if gt.visibility is not None else np.ones(len(gt))
            for object_id, box, object_class, visible in zip(gt.object_ids, gt.boxes, gt.classes, visibility):
                width, height = box[2] - box[0], box[3] - box[1]
                probability = self._detection_probability(float(visible), float(height))
                if object_id in self._missed_last_frame:
                    probability *= cfg.repeat_miss_factor
                if rng.random() > probability:
                    missed_now.add(object_id)
                    continue
                cx = (box[0] + box[2]) / 2 + rng.normal(0, cfg.center_noise_rel * width)
                cy = (box[1] + box[3]) / 2 + rng.normal(0, cfg.center_noise_rel * height)
                new_w = width * np.exp(rng.normal(0, cfg.size_noise_rel))
                new_h = height * np.exp(rng.normal(0, cfg.size_noise_rel))
                boxes.append([cx - new_w / 2, cy - new_h / 2, cx + new_w / 2, cy + new_h / 2])
                score = cfg.score_base + cfg.score_visibility_gain * float(visible) + rng.normal(0, cfg.score_noise_std)
                scores.append(float(np.clip(score, 0.05, 0.99)))
                classes.append(int(object_class))
        self._missed_last_frame = missed_now

        for _ in range(rng.poisson(cfg.false_positives_per_frame)):
            height = rng.uniform(20, 150)
            width = height * rng.uniform(0.4, 2.0)
            cx = rng.uniform(width / 2, self._width - width / 2)
            cy = rng.uniform(self._height * 0.45, self._height * 0.75)
            boxes.append([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])
            scores.append(float(rng.uniform(0.1, 0.55)))
            classes.append(int(rng.choice([ObjectClass.VEHICLE, ObjectClass.PEDESTRIAN])))

        # Shuffle so the order of detections carries no information about GT ordering.
        order = rng.permutation(len(boxes))
        return Detections(
            np.asarray(boxes, dtype=float).reshape(-1, 4)[order],
            np.asarray(scores, dtype=float)[order],
            np.asarray(classes, dtype=int)[order],
        )
