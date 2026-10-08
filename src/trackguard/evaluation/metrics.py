"""Multi-object tracking metrics.

All metrics are computed from raw counts so that several sequences can be
aggregated correctly (sum counts first, then form ratios).

CLEAR-MOT (Bernardin & Stiefelhagen, 2008)
  MOTA  = 1 - (FN + FP + IDSW) / #GT boxes       — overall detection+identity accuracy
  MOTP  = mean IoU of matched pairs               — localisation quality (higher = better here)
  IDSW  = identity switches; Frag = times a GT trajectory is interrupted and resumed
Identity metrics (Ristani et al., 2016)
  IDF1  = 2 IDTP / (2 IDTP + IDFP + IDFN) with a single global one-to-one
          assignment of GT trajectories to predicted trajectories — measures how
          long the *same* ID follows the same object.
HOTA (Luiten et al., 2021), averaged over IoU thresholds alpha = 0.05..0.95
  DetA  = TP / (TP + FN + FP)                       — detection accuracy
  AssA  = mean over TPs of TPA / (TPA + FNA + FPA)  — association accuracy
  HOTA  = sqrt(DetA * AssA)
Trajectory-level
  MT / PT / ML: GT objects tracked for >= 80% / 20-80% / <= 20% of their lifetime.
  Identity continuity: for each GT object, share of its matched frames that carry
  its most frequent track ID (1.0 = never changed identity); averaged.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.evaluation.ground_truth import SequenceMatching
from trackguard.utils.geometry import iou_matrix

HOTA_ALPHAS = np.arange(0.05, 0.96, 0.05)


@dataclass
class TrackingCounts:
    """Raw counts for one or more sequences."""

    num_gt: int = 0
    num_pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    idsw: int = 0
    idsw_swap_type: int = 0
    frag: int = 0
    iou_sum: float = 0.0
    idtp: int = 0
    num_gt_trajectories: int = 0
    mostly_tracked: int = 0
    partially_tracked: int = 0
    mostly_lost: int = 0
    continuity_sum: float = 0.0
    continuity_count: int = 0
    ids_per_gt_sum: float = 0.0
    hota_tp: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    hota_fn: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    hota_fp: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    hota_assa_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))
    hota_loca_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(HOTA_ALPHAS)))

    def __add__(self, other: TrackingCounts) -> TrackingCounts:
        result = TrackingCounts()
        for name in self.__dataclass_fields__:
            setattr(result, name, getattr(self, name) + getattr(other, name))
        return result

    def summary(self) -> dict[str, float]:
        def ratio(a: float, b: float) -> float:
            return float(a / b) if b else float("nan")

        idfp, idfn = self.num_pred - self.idtp, self.num_gt - self.idtp
        det_a = self.hota_tp / np.maximum(self.hota_tp + self.hota_fn + self.hota_fp, 1)
        ass_a = self.hota_assa_sum / np.maximum(self.hota_tp, 1)
        return {
            "MOTA": 1.0 - ratio(self.fn + self.fp + self.idsw, self.num_gt),
            "MOTP_IoU": ratio(self.iou_sum, self.tp),
            "IDF1": ratio(2 * self.idtp, 2 * self.idtp + idfp + idfn),
            "IDP": ratio(self.idtp, self.idtp + idfp),
            "IDR": ratio(self.idtp, self.idtp + idfn),
            "HOTA": float(np.mean(np.sqrt(det_a * ass_a))),
            "DetA": float(np.mean(det_a)),
            "AssA": float(np.mean(ass_a)),
            "LocA": float(np.mean(self.hota_loca_sum / np.maximum(self.hota_tp, 1))),
            "Precision": ratio(self.tp, self.tp + self.fp),
            "Recall": ratio(self.tp, self.tp + self.fn),
            "IDSW": float(self.idsw),
            "IDSW_swap_type": float(self.idsw_swap_type),
            "Frag": float(self.frag),
            "FP": float(self.fp),
            "FN": float(self.fn),
            "GT_boxes": float(self.num_gt),
            "GT_trajectories": float(self.num_gt_trajectories),
            "MT": float(self.mostly_tracked),
            "PT": float(self.partially_tracked),
            "ML": float(self.mostly_lost),
            "IdentityContinuity": ratio(self.continuity_sum, self.continuity_count),
            "IDsPerGTObject": ratio(self.ids_per_gt_sum, self.continuity_count),
        }


def _clear_counts(matching: SequenceMatching, counts: TrackingCounts) -> None:
    for frame in matching.frames:
        counts.tp += len(frame.pairs)
        counts.fp += len(frame.unmatched_tracks)
        counts.fn += len(frame.unmatched_gt)
        counts.iou_sum += sum(iou for _, _, iou in frame.pairs)
        counts.idsw += len(frame.switches)
        counts.idsw_swap_type += sum(s.swap_type for s in frame.switches)
    counts.num_gt = counts.tp + counts.fn
    counts.num_pred = counts.tp + counts.fp


def _trajectory_counts(matching: SequenceMatching, counts: TrackingCounts) -> None:
    status: dict[str, list[bool]] = defaultdict(list)
    ids_used: dict[str, Counter] = defaultdict(Counter)
    for frame in matching.frames:
        gt_to_track = frame.gt_to_track()
        for gt_id in list(gt_to_track) + frame.unmatched_gt:
            status[gt_id].append(gt_id in gt_to_track)
            if gt_id in gt_to_track:
                ids_used[gt_id][gt_to_track[gt_id]] += 1
    counts.num_gt_trajectories = len(status)
    for gt_id, tracked in status.items():
        ratio = float(np.mean(tracked))
        counts.mostly_tracked += ratio >= 0.8
        counts.mostly_lost += ratio <= 0.2
        counts.partially_tracked += 0.2 < ratio < 0.8
        # fragmentation: tracked -> not tracked -> tracked again
        was_tracked, interrupted = False, False
        for value in tracked:
            if value and was_tracked and interrupted:
                counts.frag += 1
                interrupted = False
            if value:
                was_tracked = True
            elif was_tracked:
                interrupted = True
        if ids_used[gt_id]:
            total = sum(ids_used[gt_id].values())
            counts.continuity_sum += max(ids_used[gt_id].values()) / total
            counts.ids_per_gt_sum += len(ids_used[gt_id])
            counts.continuity_count += 1


def _identity_counts(matching: SequenceMatching, counts: TrackingCounts) -> None:
    """IDTP from the optimal global one-to-one GT-trajectory <-> track assignment."""
    co_occurrence: Counter = Counter()
    for gt, output in zip(matching.gt_frames, matching.outputs):
        if len(gt) == 0 or not output.tracks:
            continue
        ious = iou_matrix(gt.boxes, np.array([t.box for t in output.tracks]))
        for gi, ti in zip(*np.where(ious >= matching.iou_threshold)):
            co_occurrence[(gt.object_ids[gi], output.tracks[ti].track_id)] += 1
    if not co_occurrence:
        return
    gt_ids = sorted({g for g, _ in co_occurrence})
    track_ids = sorted({t for _, t in co_occurrence})
    matrix = np.zeros((len(gt_ids), len(track_ids)))
    gt_index = {g: i for i, g in enumerate(gt_ids)}
    track_index = {t: j for j, t in enumerate(track_ids)}
    for (g, t), value in co_occurrence.items():
        matrix[gt_index[g], track_index[t]] = value
    rows, cols = linear_sum_assignment(-matrix)
    counts.idtp = int(matrix[rows, cols].sum())


def _hota_counts(matching: SequenceMatching, counts: TrackingCounts) -> None:
    """HOTA components following the TrackEval reference implementation."""
    gt_index: dict[str, int] = {}
    tr_index: dict[int, int] = {}
    for gt, output in zip(matching.gt_frames, matching.outputs):
        for g in gt.object_ids:
            gt_index.setdefault(g, len(gt_index))
        for t in output.tracks:
            tr_index.setdefault(t.track_id, len(tr_index))
    n_gt, n_tr = len(gt_index), len(tr_index)
    if n_gt == 0 or n_tr == 0:
        total_gt = sum(len(g) for g in matching.gt_frames)
        total_tr = sum(len(o.tracks) for o in matching.outputs)
        counts.hota_fn += total_gt
        counts.hota_fp += total_tr
        return

    frames = []
    potential = np.zeros((n_gt, n_tr))
    gt_count = np.zeros((n_gt, 1))
    tr_count = np.zeros((1, n_tr))
    for gt, output in zip(matching.gt_frames, matching.outputs):
        g_ids = np.array([gt_index[g] for g in gt.object_ids], dtype=int)
        t_ids = np.array([tr_index[t.track_id] for t in output.tracks], dtype=int)
        boxes = np.array([t.box for t in output.tracks]).reshape(-1, 4)
        similarity = iou_matrix(gt.boxes, boxes)
        frames.append((g_ids, t_ids, similarity))
        if len(g_ids) and len(t_ids):
            denominator = similarity.sum(0)[None, :] + similarity.sum(1)[:, None] - similarity
            potential[g_ids[:, None], t_ids[None, :]] += similarity / np.maximum(denominator, np.finfo(float).eps)
        gt_count[g_ids] += 1
        tr_count[0, t_ids] += 1
    global_alignment = potential / np.maximum(gt_count + tr_count - potential, np.finfo(float).eps)

    match_counts = [np.zeros((n_gt, n_tr)) for _ in HOTA_ALPHAS]
    for g_ids, t_ids, similarity in frames:
        if len(g_ids) == 0 or len(t_ids) == 0:
            counts.hota_fn += len(g_ids)
            counts.hota_fp += len(t_ids)
            continue
        score = global_alignment[g_ids[:, None], t_ids[None, :]] * similarity
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(HOTA_ALPHAS):
            keep = similarity[rows, cols] >= alpha - np.finfo(float).eps
            tp = int(keep.sum())
            counts.hota_tp[a] += tp
            counts.hota_fn[a] += len(g_ids) - tp
            counts.hota_fp[a] += len(t_ids) - tp
            counts.hota_loca_sum[a] += similarity[rows[keep], cols[keep]].sum()
            match_counts[a][g_ids[rows[keep]], t_ids[cols[keep]]] += 1

    for a in range(len(HOTA_ALPHAS)):
        matches = match_counts[a]
        association = matches / np.maximum(gt_count + tr_count - matches, 1)
        counts.hota_assa_sum[a] += float((matches * association).sum())


def compute_counts(matching: SequenceMatching) -> TrackingCounts:
    counts = TrackingCounts()
    _clear_counts(matching, counts)
    _trajectory_counts(matching, counts)
    _identity_counts(matching, counts)
    _hota_counts(matching, counts)
    return counts


def detection_quality(gt_frames: list, detections: list, iou_threshold: float = 0.5) -> dict[str, object]:
    """How good were the detector's boxes (before tracking)? One-to-one Hungarian matching per frame.

    Recall is also broken down by GT box height so far/small-object misses are visible.
    """
    tp = fp = fn = 0
    by_height: dict[str, list[int]] = {}
    bands = [(0, 12), (12, 25), (25, 50), (50, 100), (100, 10_000)]
    tp_scores, fp_scores = [], []
    for gt, dets in zip(gt_frames, detections):
        ious = iou_matrix(gt.boxes, dets.boxes)
        matched_gt, matched_det = set(), set()
        if ious.size:
            rows, cols = linear_sum_assignment(-ious)
            for r, c in zip(rows, cols):
                if ious[r, c] >= iou_threshold:
                    matched_gt.add(r)
                    matched_det.add(c)
        tp += len(matched_gt)
        fn += len(gt) - len(matched_gt)
        fp += len(dets) - len(matched_det)
        tp_scores += [float(dets.scores[c]) for c in matched_det]
        fp_scores += [float(dets.scores[c]) for c in range(len(dets)) if c not in matched_det]
        heights = gt.boxes[:, 3] - gt.boxes[:, 1]
        for i, h in enumerate(heights):
            for low, high in bands:
                if low <= h < high:
                    entry = by_height.setdefault(f"{low}-{high if high < 10_000 else 'inf'}px", [0, 0])
                    entry[0] += i in matched_gt
                    entry[1] += 1
    return {
        "gt_boxes": tp + fn, "detections": tp + fp, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "recall_by_gt_height": {k: {"recall": v[0] / v[1], "gt_boxes": v[1]} for k, v in by_height.items()},
        "median_score_true_positive": float(np.median(tp_scores)) if tp_scores else float("nan"),
        "median_score_false_positive": float(np.median(fp_scores)) if fp_scores else float("nan"),
    }
