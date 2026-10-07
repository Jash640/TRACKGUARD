"""PreMortem input features — computed ONLY from tracker-internal information.

The same ``FeatureBuilder`` code runs at training time (over stored inference
outputs) and at inference time (online, frame by frame), so the features the
model is trained on are exactly those it sees when deployed. It never imports
ground-truth or evaluation code; it only reads ``FrameOutput`` (track
snapshots, association records, ego motion) and SwapRadar assessments of the
current and past frames.

One feature vector is produced per CONFIRMED track per frame.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np

from trackguard.tracking.tracker import FrameOutput, TrackSnapshot

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_age": "log(1 + frames since the track started)",
    "hit_ratio": "matched frames / age — how consistently the track has been observed",
    "ghost_frames_recent": "frames spent as a ghost (unobserved) in the last 10 frames",
    "score": "confidence of the detection matched this frame",
    "score_mean_5": "mean matched detection confidence over the last 5 matches",
    "score_drop": "score_mean_5 - score (positive = confidence falling, e.g. becoming occluded)",
    "assoc_cost": "final association cost of this frame's match",
    "matched_low_score_stage": "1 if matched in ByteTrack's low-score stage (often partial occlusion)",
    "matched_by_reid": "1 if matched by GhostTrack re-identification (just reconnected)",
    "nis": "normalised innovation squared: Mahalanobis^2 of the detection vs the prediction",
    "nis_mean_5": "mean NIS over the last 5 matches (motion model consistency)",
    "margin": "runner-up cost minus chosen cost (small = ambiguous association)",
    "margin_min_5": "smallest margin over the last 5 matches",
    "num_candidates": "detections that passed the cost threshold for this track",
    "position_uncertainty": "sqrt(trace of centre covariance) / box height",
    "log_height": "log box height in pixels (small = far away)",
    "aspect": "box width / height",
    "height_change": "|h_t - h_(t-3)| / h_t (size consistency)",
    "speed_rel": "image speed (px/frame) / box height",
    "border_distance": "distance to nearest image border / box height",
    "neighbours": "other same-class tracks within 2 box heights",
    "nearest_ratio": "distance to nearest same-class track / box height (capped at 5)",
    "nearby_ghosts": "ghost tracks within 2 box heights (could reclaim detections)",
    "swap_risk_max": "highest SwapRadar risk of any pair containing this track",
    "ego_shift_rel": "MotionGuard correction this frame / box height",
    "ego_speed": "ego vehicle speed from the pose change (m/s)",
    "ego_yaw_rate": "ego yaw rate from the pose change (rad/s)",
    "num_detections": "number of detections in the frame (scene density)",
}
FEATURE_NAMES: list[str] = list(FEATURE_DESCRIPTIONS)


def _distance_ratio(a: TrackSnapshot, b: TrackSnapshot) -> float:
    ca, cb = (a.box[:2] + a.box[2:]) / 2, (b.box[:2] + b.box[2:]) / 2
    return float(np.linalg.norm(ca - cb) / max(a.box[3] - a.box[1], 1e-6))


class FeatureBuilder:
    """Stateful per-sequence feature extractor (keeps a short history of past frames only)."""

    def __init__(self, image_size: tuple[int, int], frame_rate_hz: float, history: int = 10):
        self.image_width, self.image_height = image_size
        self.frame_rate_hz = frame_rate_hz
        self.history = history
        self._states: dict[int, deque] = defaultdict(lambda: deque(maxlen=history))

    def reset(self) -> None:
        self._states.clear()

    def _ego_motion(self, output: FrameOutput) -> tuple[float, float]:
        if output.ego_relative_pose is None:
            return 0.0, 0.0
        translation = float(np.linalg.norm(output.ego_relative_pose[:3, 3]))
        yaw = float(np.arctan2(output.ego_relative_pose[1, 0], output.ego_relative_pose[0, 0]))
        return translation * self.frame_rate_hz, abs(yaw) * self.frame_rate_hz

    def step(self, output: FrameOutput, pair_assessments: list[Any]) -> dict[int, np.ndarray]:
        """Features for every confirmed track of this frame: {track_id: vector in FEATURE_NAMES order}."""
        for snapshot in output.snapshots:
            self._states[snapshot.track_id].append(snapshot.state)
        swap_risk: dict[int, float] = defaultdict(float)
        for assessment in pair_assessments:
            for track_id in (assessment.track_a, assessment.track_b):
                swap_risk[track_id] = max(swap_risk[track_id], assessment.risk)
        ego_speed, ego_yaw_rate = self._ego_motion(output)

        features: dict[int, np.ndarray] = {}
        confirmed = [s for s in output.snapshots if s.state == "confirmed"]
        for snapshot in confirmed:
            features[snapshot.track_id] = self._vector(snapshot, output, swap_risk[snapshot.track_id],
                                                       ego_speed, ego_yaw_rate)
        return features

    def _vector(self, s: TrackSnapshot, output: FrameOutput, swap_risk: float, ego_speed: float,
                ego_yaw_rate: float) -> np.ndarray:
        height = max(float(s.box[3] - s.box[1]), 1.0)
        width = float(s.box[2] - s.box[0])
        scores = s.score_history[-5:] or [s.score]
        nis = [v for v in s.nis_history[-5:] if np.isfinite(v)]
        margins = [v for v in s.margin_history[-5:] if np.isfinite(v)]
        heights = s.height_history
        height_change = abs(heights[-1] - heights[-4]) / max(heights[-1], 1.0) if len(heights) >= 4 else 0.0
        center = (s.box[:2] + s.box[2:]) / 2
        border = min(center[0], self.image_width - center[0], center[1], self.image_height - center[1])

        same_class = [o for o in output.snapshots if o.track_id != s.track_id and o.object_class == s.object_class]
        distances = [_distance_ratio(s, o) for o in same_class if o.state == "confirmed"]
        ghost_distances = [_distance_ratio(s, o) for o in same_class if o.state == "ghost"]
        info = s.association
        values = {
            "log_age": np.log1p(s.age),
            "hit_ratio": s.hits / max(s.age, 1),
            "ghost_frames_recent": sum(state == "ghost" for state in self._states[s.track_id]),
            "score": s.score,
            "score_mean_5": float(np.mean(scores)),
            "score_drop": float(np.mean(scores)) - s.score,
            "assoc_cost": info.cost if np.isfinite(info.cost) else 1.0,
            "matched_low_score_stage": float(info.stage == "stage2_low"),
            "matched_by_reid": float(info.stage == "ghost_reid"),
            "nis": min(info.mahalanobis_sq, 50.0) if np.isfinite(info.mahalanobis_sq) else 0.0,
            "nis_mean_5": min(float(np.mean(nis)), 50.0) if nis else 0.0,
            "margin": info.margin if np.isfinite(info.margin) else 1.0,
            "margin_min_5": min(margins) if margins else 1.0,
            "num_candidates": info.num_candidates,
            "position_uncertainty": float(np.sqrt(np.trace(s.projected_covariance[:2, :2]))) / height,
            "log_height": np.log(height),
            "aspect": width / height,
            "height_change": height_change,
            "speed_rel": float(np.hypot(s.mean[4], s.mean[5])) / height,
            "border_distance": min(border / height, 10.0),
            "neighbours": sum(d < 2.0 for d in distances),
            "nearest_ratio": min(min(distances, default=5.0), 5.0),
            "nearby_ghosts": sum(d < 2.0 for d in ghost_distances),
            "swap_risk_max": swap_risk,
            "ego_shift_rel": s.ego_shift_px / height,
            "ego_speed": ego_speed,
            "ego_yaw_rate": ego_yaw_rate,
            "num_detections": output.num_detections,
        }
        return np.array([values[name] for name in FEATURE_NAMES], dtype=float)


def sequence_features(outputs: list[FrameOutput], swap_assessments: list[list[Any]], image_size: tuple[int, int],
                      frame_rate_hz: float) -> list[dict[int, np.ndarray]]:
    """Run the FeatureBuilder over a stored inference result (identical to the online computation)."""
    builder = FeatureBuilder(image_size, frame_rate_hz)
    assessments = swap_assessments or [[] for _ in outputs]
    return [builder.step(output, pairs) for output, pairs in zip(outputs, assessments)]
