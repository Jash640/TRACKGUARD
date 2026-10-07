"""LinkLens counterfactuals: "would the decision change without this cue?"

For one association stage we rebuild the cost matrix with one cue switched off
(its weight set to zero; remaining weights renormalised) — or without the
detection-confidence fusion — using ``combine_cues``, the very function the
tracker uses, and re-run the same thresholded Hungarian assignment.

This is a LOCAL counterfactual: it re-decides only this stage of this frame,
with the same candidate tracks and detections; it does not replay the rest of
the sequence. Cues with zero weight are not offered (they did not influence
the decision), and removing the only active cue is reported as not applicable.
"""

from __future__ import annotations

from dataclasses import dataclass

from trackguard.tracking.association import CUE_NAMES, AssociationRecord, combine_cues, linear_assignment

CONFIDENCE = "detection_confidence"


@dataclass
class CounterfactualResult:
    removed: str
    outcome: str  # "same" | "changed_track" | "unmatched" | "not_applicable"
    new_track_id: int | None
    new_cost: float | None

    @property
    def changed(self) -> bool:
        return self.outcome in ("changed_track", "unmatched")


def available_removals(record: AssociationRecord) -> list[str]:
    removals = [cue for cue in CUE_NAMES if getattr(record.weights, cue) > 0]
    if record.weights.fuse_score:
        removals.append(CONFIDENCE)
    return removals


def counterfactual_assignment(record: AssociationRecord, removed: str) -> dict[int, int] | None:
    """Detection column -> track row after removing a cue; None if the removal is degenerate."""
    if removed == CONFIDENCE:
        cost = combine_cues(record.cues, record.weights, record.detection_scores, record.feasible, fuse_score=False)
    else:
        remaining = sum(getattr(record.weights, cue) for cue in CUE_NAMES if cue != removed)
        if remaining <= 0:
            return None
        cost = combine_cues(record.cues, record.weights, record.detection_scores, record.feasible,
                            disabled_cues=(removed,))
    matches, _, _ = linear_assignment(cost, record.threshold)
    return {col: row for row, col in matches}


def counterfactuals_for_record(record: AssociationRecord) -> dict[int, list[CounterfactualResult]]:
    """For every matched detection column of the record: one result per removable cue."""
    original = {col: row for row, col in record.matches}
    results: dict[int, list[CounterfactualResult]] = {col: [] for col in original}
    for removed in available_removals(record):
        new_assignment = counterfactual_assignment(record, removed)
        for col, row in original.items():
            if new_assignment is None:
                results[col].append(CounterfactualResult(removed, "not_applicable", None, None))
                continue
            new_row = new_assignment.get(col)
            if new_row is None:
                results[col].append(CounterfactualResult(removed, "unmatched", None, None))
            else:
                outcome = "same" if new_row == row else "changed_track"
                results[col].append(CounterfactualResult(removed, outcome, record.track_ids[new_row], None))
    return results


def replay_matches(record: AssociationRecord) -> list[tuple[int, int]]:
    """Recompute the stage decision from the stored cues with nothing removed (consistency check)."""
    cost = combine_cues(record.cues, record.weights, record.detection_scores, record.feasible)
    matches, _, _ = linear_assignment(cost, record.threshold)
    return sorted(matches)
