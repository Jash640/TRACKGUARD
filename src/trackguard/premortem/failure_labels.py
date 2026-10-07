"""PreMortem training labels — the ONLY part of PreMortem that uses ground truth.

Labels are created offline from the GT matching (``evaluation.ground_truth``)
and are used for training, validation and evaluation; they are never available
to the model at inference time.

Definition. A sample is (confirmed track T, frame t) where T is correctly
following GT object g at t (CLEAR-MOT match). The sample is POSITIVE if within
the next ``horizon`` frames (t+1 .. t+horizon) one of these tracking failures
starts:

  * IDENTITY_SWITCH — g becomes matched to a different track, or T becomes
    matched to a different GT object;
  * TRACK_LOSS      — g is still labelled (visible) for ``loss_min_frames``
    consecutive frames but is not matched to T (track dropped / became a ghost
    while the object is visible).

Samples whose look-ahead window runs past the end of the sequence are dropped
(their label is unknown), and samples where T matches no GT object (false
tracks) are excluded because "failure" is undefined for them.
"""

from __future__ import annotations

from dataclasses import dataclass

from trackguard.evaluation.ground_truth import SequenceMatching


@dataclass
class FailureLabel:
    frame_index: int
    track_id: int
    gt_id: str
    failure: bool
    failure_type: str  # "none", "identity_switch", "track_loss"
    failure_frame: int | None  # frame at which the failure starts
    sequence: str = ""


def build_failure_labels(matching: SequenceMatching, horizon: int, loss_min_frames: int = 3,
                         sequence: str = "") -> list[FailureLabel]:
    track_to_gt = [frame.track_to_gt() for frame in matching.frames]
    gt_to_track = [frame.gt_to_track() for frame in matching.frames]
    present = [set(gt.object_ids) for gt in matching.gt_frames]
    n_frames = len(matching.frames)
    labels: list[FailureLabel] = []

    for t in range(n_frames - horizon):
        for track_id, gt_id in track_to_gt[t].items():
            failure_type, failure_frame = "none", None
            for future in range(t + 1, t + horizon + 1):
                other_track = gt_to_track[future].get(gt_id)
                other_gt = track_to_gt[future].get(track_id)
                switched = other_track is not None and other_track != track_id
                drifted = other_gt is not None and other_gt != gt_id
                if switched or drifted:
                    failure_type, failure_frame = "identity_switch", future
                    break
                if _lost_from(future, gt_id, track_id, gt_to_track, present, loss_min_frames):
                    failure_type, failure_frame = "track_loss", future
                    break
            labels.append(FailureLabel(t, track_id, gt_id, failure_type != "none", failure_type, failure_frame,
                                       sequence))
    return labels


def _lost_from(start: int, gt_id: str, track_id: int, gt_to_track: list[dict[str, int]], present: list[set[str]],
               loss_min_frames: int) -> bool:
    """g visible but not followed by T for ``loss_min_frames`` consecutive frames starting at ``start``."""
    end = start + loss_min_frames
    if end > len(present):
        return False
    return all(gt_id in present[f] and gt_to_track[f].get(gt_id) != track_id for f in range(start, end))


def assemble_training_set(features_per_frame, labels: list[FailureLabel]):
    """Join tracker-internal features (X) with GT-derived labels (y). Returns (X, y, kept_labels)."""
    import numpy as np

    rows, targets, kept = [], [], []
    for label in labels:
        vector = features_per_frame[label.frame_index].get(label.track_id)
        if vector is None:
            continue
        rows.append(vector)
        targets.append(int(label.failure))
        kept.append(label)
    width = len(rows[0]) if rows else 0
    return np.array(rows).reshape(-1, width), np.array(targets, dtype=int), kept
