"""Pair-level signals that indicate two tracks are becoming hard to tell apart.

All inputs are tracker-internal (snapshots and association records); no GT.

  predicted_overlap  Max IoU, over the next H frames, between the two tracks'
                     Kalman-predicted boxes, each enlarged by its 1-sigma
                     position uncertainty. High = the objects are about to occupy
                     the same image region, so detections may merge, occlude each
                     other or be assigned crosswise.
  frames_to_overlap  Frame offset of that maximum (time to closest approach).
  size_similarity    min/max ratio of widths times that of heights. The
                     association cues (IoU, size, motion) cannot separate two
                     objects of the same size at the same place.
  ambiguity          From the actual cost matrix of this frame: for the detection
                     each track received, how close was the other track's cost?
                     exp(-(cost_other - cost_own) / tau). 1 = the tracker almost
                     gave the detection to the other track.
"""

from __future__ import annotations

import numpy as np

from trackguard.tracking.association import INFEASIBLE, AssociationRecord
from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.tracking.tracker import TrackSnapshot
from trackguard.utils.geometry import iou_matrix, xyah_to_xyxy


def predicted_boxes(snapshot: TrackSnapshot, kalman: KalmanFilterXYAH, horizon: int) -> np.ndarray:
    """(horizon+1, 4) xyxy boxes for offsets 0..horizon, enlarged by 1-sigma position uncertainty."""
    mean, covariance = snapshot.mean.copy(), snapshot.covariance.copy()
    if snapshot.state == "ghost":
        mean[7] = 0.0
    boxes = []
    for step in range(horizon + 1):
        if step > 0:
            mean, covariance = kalman.predict(mean, covariance)
        _, projected = kalman.project(mean, covariance)
        sigma_x, sigma_y = np.sqrt(max(projected[0, 0], 0.0)), np.sqrt(max(projected[1, 1], 0.0))
        box = xyah_to_xyxy(mean[:4])
        boxes.append(box + np.array([-sigma_x, -sigma_y, sigma_x, sigma_y]))
    return np.array(boxes)


def predicted_overlap(boxes_a: np.ndarray, boxes_b: np.ndarray) -> tuple[float, int]:
    overlaps = np.array([iou_matrix(a[None], b[None])[0, 0] for a, b in zip(boxes_a, boxes_b)])
    step = int(np.argmax(overlaps))
    return float(overlaps[step]), step


def size_similarity(box_a: np.ndarray, box_b: np.ndarray) -> float:
    wa, ha = box_a[2] - box_a[0], box_a[3] - box_a[1]
    wb, hb = box_b[2] - box_b[0], box_b[3] - box_b[1]
    return float((min(wa, wb) / max(wa, wb, 1e-6)) * (min(ha, hb) / max(ha, hb, 1e-6)))


def center_distance_ratio(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Centre distance divided by the mean box height (scale-free proximity)."""
    ca, cb = (box_a[:2] + box_a[2:]) / 2, (box_b[:2] + box_b[2:]) / 2
    mean_height = ((box_a[3] - box_a[1]) + (box_b[3] - box_b[1])) / 2
    return float(np.linalg.norm(ca - cb) / max(mean_height, 1e-6))


def association_ambiguity(records: list[AssociationRecord], track_a: int, track_b: int, tau: float) -> float:
    """How nearly the tracker assigned one track's detection to the other track in this frame."""
    ambiguity = 0.0
    for record in records:
        if track_a not in record.track_ids or track_b not in record.track_ids:
            continue
        row = {tid: i for i, tid in enumerate(record.track_ids)}
        for own, other in ((track_a, track_b), (track_b, track_a)):
            for r, c in record.matches:
                if r != row[own]:
                    continue
                cost_own, cost_other = record.cost[r, c], record.cost[row[other], c]
                if cost_other < INFEASIBLE:
                    ambiguity = max(ambiguity, float(np.exp(-max(cost_other - cost_own, 0.0) / tau)))
    return ambiguity
