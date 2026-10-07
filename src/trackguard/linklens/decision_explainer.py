"""LinkLens — explaining why a detection was linked to a track.

Every association stage stores an ``AssociationRecord`` (the cue matrices,
weights, gates, final cost and decisions). LinkLens reads ONLY that record,
so an explanation reflects exactly what the tracker computed:

  cost = sum_c (w_c / sum w) * cue_c                    <- one term per active cue
         + (1 - base_cost) * (1 - detection_score)      <- confidence fusion (if on)

The terms add up to the recorded cost exactly; ``fidelity_error`` checks this.
An explanation lists the active cues (raw value and cost contribution), the
gates that were satisfied, the runner-up track and the margin, and the
counterfactual outcomes from ``counterfactual.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from trackguard.linklens.counterfactual import CONFIDENCE, CounterfactualResult, counterfactuals_for_record
from trackguard.tracking.association import CUE_NAMES, INFEASIBLE, AssociationRecord

_CUE_LABELS = {"iou": "box overlap (1-IoU)", "motion": "motion consistency (Mahalanobis)",
               "size": "size consistency"}


@dataclass
class CueContribution:
    cue: str
    cue_cost: float  # the cue's own value in [0, 1]; lower = better agreement
    weight: float  # normalised weight
    contribution: float  # weight * cue_cost: this cue's share of the final cost

    def describe(self) -> str:
        label = _CUE_LABELS.get(self.cue, self.cue)
        return f"{label}: {self.cue_cost:.2f} x w{self.weight:.2f} = +{self.contribution:.3f}"


@dataclass
class AssociationExplanation:
    frame_index: int
    stage: str
    track_id: int
    detection_index: int
    cost: float
    threshold: float
    detection_score: float
    iou: float
    mahalanobis_sq: float
    contributions: list[CueContribution]
    confidence_contribution: float
    runner_up_track: int | None
    runner_up_cost: float | None
    counterfactuals: list[CounterfactualResult] = field(default_factory=list)
    gates: list[str] = field(default_factory=list)

    @property
    def margin(self) -> float | None:
        return None if self.runner_up_cost is None else self.runner_up_cost - self.cost

    @property
    def fidelity_error(self) -> float:
        return abs(sum(c.contribution for c in self.contributions) + self.confidence_contribution - self.cost)

    @property
    def decisive_cues(self) -> list[str]:
        return [c.removed for c in self.counterfactuals if c.changed]

    def summary_lines(self) -> list[str]:
        lines = [f"Detection -> Track {self.track_id}  [{self.stage}]",
                 f"cost {self.cost:.3f} (accept <= {self.threshold:.2f})"]
        lines += [c.describe() for c in self.contributions]
        if self.confidence_contribution:
            lines.append(f"detection confidence {self.detection_score:.2f}: +{self.confidence_contribution:.3f}")
        if self.runner_up_track is not None and self.margin is not None and self.margin < 0:
            lines.append(f"Track {self.runner_up_track} had a lower cost ({self.runner_up_cost:.3f}) but was "
                         "given another detection: the Hungarian assignment minimises the total cost of all links")
        elif self.runner_up_track is not None:
            lines.append(f"runner-up: Track {self.runner_up_track} cost {self.runner_up_cost:.3f} "
                         f"(margin {self.margin:.3f})")
        else:
            lines.append("no competing track")
        for result in self.counterfactuals:
            if result.outcome == "not_applicable":
                continue
            effect = {"same": "same decision", "unmatched": "would stay UNMATCHED",
                      "changed_track": f"would go to Track {result.new_track_id}"}[result.outcome]
            label = "confidence" if result.removed == CONFIDENCE else result.removed
            lines.append(f"without {label}: {effect}")
        return lines


def explain_record(record: AssociationRecord, with_counterfactuals: bool = True) -> list[AssociationExplanation]:
    total_weight = sum(getattr(record.weights, cue) for cue in CUE_NAMES)
    counterfactuals = counterfactuals_for_record(record) if with_counterfactuals and record.matches else {}
    explanations = []
    for row, col in record.matches:
        contributions = []
        base = 0.0
        for cue in CUE_NAMES:
            weight = getattr(record.weights, cue) / total_weight if total_weight > 0 else 0.0
            if weight <= 0:
                continue  # inactive cue: did not influence the decision, so it is not shown
            value = float(record.cues[cue][row, col])
            contributions.append(CueContribution(cue, value, weight, weight * value))
            base += weight * value
        score = float(record.detection_scores[col])
        confidence = (1.0 - base) * (1.0 - score) if record.weights.fuse_score else 0.0

        alternatives = record.cost[:, col].copy()
        alternatives[row] = np.inf
        alternatives[alternatives >= INFEASIBLE] = np.inf
        best_other = int(np.argmin(alternatives)) if np.isfinite(alternatives).any() else None
        gates = []
        if record.weights.class_gate:
            gates.append("same object class")
        if record.weights.motion_gate:
            gates.append(f"inside motion gate (Mahalanobis^2 {record.mahalanobis_sq[row, col]:.1f})")
        explanations.append(AssociationExplanation(
            frame_index=record.frame_index, stage=record.stage, track_id=record.track_ids[row],
            detection_index=record.detection_indices[col], cost=float(record.cost[row, col]),
            threshold=record.threshold, detection_score=score, iou=float(1.0 - record.cues["iou"][row, col]),
            mahalanobis_sq=float(record.mahalanobis_sq[row, col]), contributions=contributions,
            confidence_contribution=confidence,
            runner_up_track=record.track_ids[best_other] if best_other is not None else None,
            runner_up_cost=float(alternatives[best_other]) if best_other is not None else None,
            counterfactuals=counterfactuals.get(col, []), gates=gates,
        ))
    return explanations


def explain_frame(records: list[AssociationRecord], with_counterfactuals: bool = True) -> list[AssociationExplanation]:
    return [e for record in records for e in explain_record(record, with_counterfactuals)]
