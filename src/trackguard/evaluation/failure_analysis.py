"""Evaluation of the TRACKGUARD features against ground truth.

GhostTrack
  * Identity recovery across disappearance gaps: for every GT object that is
    tracked, then not tracked for >= 1 frame (occluded / missed), then tracked
    again, did it come back with the SAME track ID? Reported per gap length.
    This is computed from the GT matching, so it applies equally to the
    baseline and to GhostTrack.
  * Reconnection precision: of the ghost recoveries the tracker performed, how
    many reconnected the ghost to the same GT object it was following before.

SwapRadar and PreMortem evaluation functions are added below.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from trackguard.evaluation.ground_truth import SequenceMatching
from trackguard.ghosttrack.ghost_manager import GhostEvent

GAP_BUCKETS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 30), (31, 10_000))


@dataclass
class DisappearanceGap:
    gt_id: str
    last_seen_frame: int
    reappear_frame: int
    track_before: int
    track_after: int

    @property
    def length(self) -> int:
        return self.reappear_frame - self.last_seen_frame - 1

    @property
    def recovered(self) -> bool:
        return self.track_before == self.track_after


def find_disappearance_gaps(matching: SequenceMatching) -> list[DisappearanceGap]:
    last: dict[str, tuple[int, int]] = {}  # gt -> (frame, track) of last match
    gaps = []
    for frame in matching.frames:
        for gt_id, track_id, _ in frame.pairs:
            if gt_id in last:
                previous_frame, previous_track = last[gt_id]
                if frame.frame_index - previous_frame > 1:
                    gaps.append(DisappearanceGap(gt_id, previous_frame, frame.frame_index, previous_track, track_id))
            last[gt_id] = (frame.frame_index, track_id)
    return gaps


def gap_recovery_table(gaps: list[DisappearanceGap]) -> dict[str, dict[str, float]]:
    table = {}
    for low, high in GAP_BUCKETS:
        selected = [g for g in gaps if low <= g.length <= high]
        label = f"{low}-{high}" if high < 10_000 else f">{low - 1}"
        table[label] = {
            "gaps": len(selected),
            "recovered": sum(g.recovered for g in selected),
            "recovery_rate": float(np.mean([g.recovered for g in selected])) if selected else float("nan"),
        }
    table["all"] = {
        "gaps": len(gaps), "recovered": sum(g.recovered for g in gaps),
        "recovery_rate": float(np.mean([g.recovered for g in gaps])) if gaps else float("nan"),
    }
    return table


def ghost_reconnection_quality(matching: SequenceMatching, events: list[GhostEvent]) -> dict[str, float]:
    """Correctness of the tracker's own ghost recoveries (GT used for evaluation only)."""
    track_to_gt = [frame.track_to_gt() for frame in matching.frames]
    counts: dict[str, int] = defaultdict(int)
    for event in events:
        counts[f"events_{event.outcome}"] += 1
        if event.outcome != "recovered" or event.start_frame == 0:
            continue
        before = track_to_gt[event.start_frame - 1].get(event.track_id)
        after = track_to_gt[event.end_frame].get(event.track_id)
        if before is None or after is None:
            counts["recovered_unverifiable"] += 1
        elif before == after:
            counts["recovered_correct"] += 1
        else:
            counts["recovered_wrong_object"] += 1
    verified = counts["recovered_correct"] + counts["recovered_wrong_object"]
    result: dict[str, float] = {key: float(value) for key, value in counts.items()}
    result["reconnection_precision"] = counts["recovered_correct"] / verified if verified else float("nan")
    return result
