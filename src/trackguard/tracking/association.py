"""Data association: cue computation, cost composition and assignment.

The association cost between track i and detection j is built from explicit
*cues* so that it can be explained (LinkLens) and ablated:

  * ``iou``    : 1 - IoU(predicted track box, detection box)          (ByteTrack)
  * ``motion`` : Kalman squared Mahalanobis distance of the detection to the
                 predicted state, divided by a chi-square gate and capped at 1.
                 Accounts for the track's uncertainty (DeepSORT-style).
  * ``size``   : |log(w_det/w_trk)| + |log(h_det/h_trk)|, scaled so that a 2x
                 change of both dimensions gives cost 1.

  base_cost = sum_c w_c * cue_c / sum_c w_c
  cost      = 1 - (1 - base_cost) * detection_score     if fuse_score (ByteTrack)

A pair is forbidden (cost = INFEASIBLE) when the classes differ (if class
gating is on) or the motion Mahalanobis distance exceeds the gate (if motion
gating is on). The assignment is the minimum-cost bipartite matching
(Hungarian algorithm) among pairs whose cost is below the stage threshold.

With weights (iou=1, motion=0, size=0), fuse_score=True and no gating this is
exactly ByteTrack's association.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.tracking.motion_model import KalmanFilterXYAH, chi2_gate
from trackguard.utils.geometry import iou_matrix, xyah_to_xyxy, xyxy_to_xyah

CUE_NAMES = ("iou", "motion", "size")
INFEASIBLE = 1e6


@dataclass
class CueWeights:
    iou: float = 1.0
    motion: float = 0.0
    size: float = 0.0
    fuse_score: bool = True
    motion_gate: bool = False
    class_gate: bool = True
    gate_probability: float = 0.99

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in CUE_NAMES}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> CueWeights:
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


@dataclass
class AssociationRecord:
    """Everything needed to reproduce (and explain) one association stage.

    Contains only tracker-internal quantities — no ground truth.
    """

    frame_index: int
    stage: str
    track_ids: list[int]
    detection_indices: list[int]  # indices into the frame's full detection list
    cues: dict[str, np.ndarray]  # cue name -> (n_tracks, n_dets) matrix in [0, 1]
    mahalanobis_sq: np.ndarray  # raw squared Mahalanobis distances (n_tracks, n_dets)
    weights: CueWeights
    detection_scores: np.ndarray
    feasible: np.ndarray  # bool mask of pairs allowed by the gates
    cost: np.ndarray  # final cost matrix
    threshold: float
    matches: list[tuple[int, int]] = field(default_factory=list)  # (row, col) into this record's matrices


def compute_cues(
    kalman: KalmanFilterXYAH,
    track_means: list[np.ndarray],
    track_covariances: list[np.ndarray],
    detection_boxes: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return cue matrices and the raw squared Mahalanobis matrix for tracks x detections."""
    n_tracks, n_dets = len(track_means), len(detection_boxes)
    track_xyah = np.array([mean[:4] for mean in track_means]).reshape(-1, 4)
    det_xyah = xyxy_to_xyah(detection_boxes).reshape(-1, 4)
    if n_tracks == 0 or n_dets == 0:
        empty = np.zeros((n_tracks, n_dets))
        return {name: empty.copy() for name in CUE_NAMES}, empty.copy()

    iou_cost = 1.0 - iou_matrix(xyah_to_xyxy(track_xyah), detection_boxes)
    mahalanobis_sq = np.stack([
        kalman.mahalanobis_squared(mean, cov, det_xyah) for mean, cov in zip(track_means, track_covariances)
    ])
    motion_cost = np.minimum(mahalanobis_sq / chi2_gate(0.99, 4), 1.0)

    track_w = track_xyah[:, 2] * track_xyah[:, 3]
    det_w = det_xyah[:, 2] * det_xyah[:, 3]
    log_w = np.abs(np.log(np.maximum(det_w[None, :], 1e-6) / np.maximum(track_w[:, None], 1e-6)))
    log_h = np.abs(np.log(np.maximum(det_xyah[None, :, 3], 1e-6) / np.maximum(track_xyah[:, None, 3], 1e-6)))
    size_cost = np.minimum((log_w + log_h) / (2 * np.log(2.0)), 1.0)
    return {"iou": iou_cost, "motion": motion_cost, "size": size_cost}, mahalanobis_sq


def feasibility_mask(
    weights: CueWeights, mahalanobis_sq: np.ndarray, track_classes: np.ndarray, det_classes: np.ndarray
) -> np.ndarray:
    feasible = np.ones(mahalanobis_sq.shape, dtype=bool)
    if weights.class_gate and feasible.size:
        feasible &= np.asarray(track_classes)[:, None] == np.asarray(det_classes)[None, :]
    if weights.motion_gate and feasible.size:
        feasible &= mahalanobis_sq <= chi2_gate(weights.gate_probability, 4)
    return feasible


def combine_cues(
    cues: dict[str, np.ndarray],
    weights: CueWeights,
    detection_scores: np.ndarray,
    feasible: np.ndarray,
    disabled_cues: tuple[str, ...] = (),
    fuse_score: bool | None = None,
) -> np.ndarray:
    """Weighted cue combination -> final cost matrix.

    ``disabled_cues`` and ``fuse_score`` let LinkLens build counterfactual costs
    with the *same* function the tracker uses, so explanations cannot drift from
    the real decision logic.
    """
    weight_values = {name: (0.0 if name in disabled_cues else w) for name, w in weights.as_dict().items()}
    total_weight = sum(weight_values.values())
    shape = feasible.shape
    base = np.zeros(shape)
    if total_weight > 0:
        for name in CUE_NAMES:
            base = base + weight_values[name] * cues[name] / total_weight
    use_score = weights.fuse_score if fuse_score is None else fuse_score
    cost = 1.0 - (1.0 - base) * np.asarray(detection_scores)[None, :] if use_score else np.asarray(base, dtype=float)
    cost = np.array(cost, dtype=float).reshape(shape)
    cost[~feasible] = INFEASIBLE
    return cost


def linear_assignment(cost: np.ndarray, threshold: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost matching keeping only pairs with cost <= threshold.

    Returns (matches, unmatched_rows, unmatched_cols).
    """
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    # Pairs above the threshold are made prohibitively expensive so the solver avoids them.
    bounded = np.where(cost <= threshold, cost, INFEASIBLE)
    rows, cols = linear_sum_assignment(bounded)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= threshold]
    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}
    return (
        matches,
        [r for r in range(n_rows) if r not in matched_rows],
        [c for c in range(n_cols) if c not in matched_cols],
    )


def match_margin(cost: np.ndarray, row: int, col: int) -> float:
    """How much worse the best alternative is than the chosen pair (capped at 1).

    Alternatives are other detections for this track and other tracks for this
    detection. A small margin means the decision was ambiguous.
    """
    chosen = cost[row, col]
    alternatives = np.concatenate([np.delete(cost[row, :], col), np.delete(cost[:, col], row)])
    alternatives = alternatives[alternatives < INFEASIBLE]
    if alternatives.size == 0:
        return 1.0
    return float(min(alternatives.min() - chosen, 1.0))
