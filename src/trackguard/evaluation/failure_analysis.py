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


# ---------------------------------------------------------------------------- SwapRadar
def identity_switch_pairs(matching: SequenceMatching) -> list[tuple[int, tuple[int, int], bool]]:
    """(frame, (track_x, track_y), swap_type) for every identity switch: the GT object moved from x to y."""
    return [
        (s.frame_index, (min(s.previous_track_id, s.new_track_id), max(s.previous_track_id, s.new_track_id)),
         s.swap_type)
        for s in matching.switches
    ]


def _ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if labels.size == 0 or labels.min() == labels.max():
        positive_rate = float(labels.mean()) if labels.size else 0.0
        return {"auroc": float("nan"), "pr_auc": float("nan"), "positive_rate": positive_rate}
    return {"auroc": float(roc_auc_score(labels, scores)), "pr_auc": float(average_precision_score(labels, scores)),
            "positive_rate": float(labels.mean())}


def evaluate_swapradar(matchings: list[SequenceMatching], assessments: list[list[list]], window: int,
                       episode_gap: int = 2) -> dict[str, object]:
    """Compare SwapRadar warnings with identity switches that happen AFTER the warning.

    ``assessments[s][t]`` is the list of PairAssessment of sequence s, frame t.
    A warning on pair (x, y) at frame t "predicts" a switch between x and y in frames t+1 .. t+window.
    """
    labels, risks, proximity = [], [], []
    events_total = events_warned = 0
    swap_type_total = swap_type_warned = 0
    lead_times: list[int] = []
    episodes_total = episodes_true = 0

    for matching, sequence_assessments in zip(matchings, assessments):
        events = identity_switch_pairs(matching)
        event_frames: dict[tuple[int, int], list[int]] = defaultdict(list)
        for frame, pair, _ in events:
            event_frames[pair].append(frame)
        warning_frames: dict[tuple[int, int], list[int]] = defaultdict(list)

        for frame_assessments in sequence_assessments:
            for a in frame_assessments:
                future = event_frames.get(a.pair, [])
                labels.append(any(a.frame_index < f <= a.frame_index + window for f in future))
                risks.append(a.risk)
                proximity.append(float(np.exp(-a.distance_ratio)))
                if a.is_warning:
                    warning_frames[a.pair].append(a.frame_index)

        for frame, pair, swap_type in events:
            earlier = [w for w in warning_frames.get(pair, []) if frame - window <= w < frame]
            events_total += 1
            swap_type_total += swap_type
            if earlier:
                events_warned += 1
                swap_type_warned += swap_type
                lead_times.append(frame - min(earlier))

        for pair, frames in warning_frames.items():
            frames = sorted(frames)
            start = previous = frames[0]
            for f in [*frames[1:], None]:
                if f is not None and f - previous <= episode_gap:
                    previous = f
                    continue
                episodes_total += 1
                episodes_true += any(start < e <= previous + window for e in event_frames.get(pair, []))
                if f is not None:
                    start = previous = f

    label_array = np.array(labels, dtype=int)
    return {
        "pair_frames_assessed": len(labels),
        "risk_score": _ranking_metrics(label_array, np.array(risks)),
        "proximity_only_baseline": _ranking_metrics(label_array, np.array(proximity)),
        "identity_switches": events_total,
        "switches_warned_before": events_warned,
        "event_recall": events_warned / events_total if events_total else float("nan"),
        "swap_type_switches": swap_type_total,
        "swap_type_recall": swap_type_warned / swap_type_total if swap_type_total else float("nan"),
        "warning_episodes": episodes_total,
        "episode_precision": episodes_true / episodes_total if episodes_total else float("nan"),
        "lead_time_frames_median": float(np.median(lead_times)) if lead_times else float("nan"),
        "lead_time_frames_mean": float(np.mean(lead_times)) if lead_times else float("nan"),
        "lead_times": lead_times,
    }


# ---------------------------------------------------------------------------- PreMortem
def evaluate_premortem(y_true: np.ndarray, probabilities: np.ndarray, threshold: float,
                       labels: list, baselines: dict[str, np.ndarray] | None = None,
                       calibration_bins: int = 10) -> dict[str, object]:
    """Sample-level and event-level evaluation of failure predictions.

    ``labels`` are the FailureLabel objects aligned with ``y_true``. An event is
    a distinct (track, failure_frame); it is "warned" if some sample of that track
    in the H frames before the failure had probability >= threshold.
    """
    from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = probabilities >= threshold
    result: dict[str, object] = {
        "samples": int(len(y_true)), "positives": int(y_true.sum()),
        **_ranking_metrics(y_true, probabilities),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "brier_constant_baseline": float(brier_score_loss(y_true, np.full(len(y_true), y_true.mean()))),
    }
    edges = np.linspace(0, 1, calibration_bins + 1)
    bins = np.clip(np.digitize(probabilities, edges) - 1, 0, calibration_bins - 1)
    result["calibration"] = [
        {"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "count": int((bins == b).sum()),
         "mean_predicted": float(probabilities[bins == b].mean()), "observed_rate": float(y_true[bins == b].mean())}
        for b in range(calibration_bins) if (bins == b).any()
    ]

    warned_frames: dict[tuple, list[int]] = defaultdict(list)
    for label, probability in zip(labels, probabilities):
        if probability >= threshold:
            warned_frames[(label.sequence, label.track_id)].append(label.frame_index)
    events = {(lab.sequence, lab.track_id, lab.failure_frame, lab.failure_type) for lab in labels if lab.failure}
    lead_times: list[int] = []
    warned_by_type: dict[str, int] = defaultdict(int)
    total_by_type: dict[str, int] = defaultdict(int)
    horizon = max((lab.failure_frame - lab.frame_index for lab in labels if lab.failure), default=0)
    for sequence, track_id, failure_frame, failure_type in events:
        total_by_type[failure_type] += 1
        warned = warned_frames.get((sequence, track_id), [])
        earlier = [f for f in warned if failure_frame - horizon <= f < failure_frame]
        if earlier:
            warned_by_type[failure_type] += 1
            lead_times.append(failure_frame - min(earlier))
    result["failure_events"] = len(events)
    result["events_warned_before"] = len(lead_times)
    result["event_recall"] = len(lead_times) / len(events) if events else float("nan")
    result["event_recall_by_type"] = {k: warned_by_type[k] / v for k, v in total_by_type.items()}
    result["events_by_type"] = dict(total_by_type)
    result["lead_time_frames_median"] = float(np.median(lead_times)) if lead_times else float("nan")
    result["lead_time_frames_mean"] = float(np.mean(lead_times)) if lead_times else float("nan")
    result["lead_times"] = lead_times
    if baselines:
        result["baselines"] = {name: _ranking_metrics(y_true, scores) for name, scores in baselines.items()}
    return result


# ---------------------------------------------------------------------------- LinkLens
def evaluate_linklens(outputs_per_sequence: list[list], matchings: list[SequenceMatching]) -> dict[str, object]:
    """Statistics of LinkLens explanations.

    * fidelity: do the explained contributions add up to the recorded cost, and does
      recomputing the stage from the stored cues reproduce the tracker's decision?
    * counterfactual flip rate per cue: how often removing that cue changes a decision;
    * fragility: share of decisions that at least one cue removal would change;
    * GT check (evaluation only): are decisions at identity-switch events more fragile
      than decisions in general?
    """
    from trackguard.linklens.counterfactual import replay_matches
    from trackguard.linklens.decision_explainer import explain_record

    total = 0
    max_fidelity_error = 0.0
    replay_ok = replay_total = 0
    flips: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    stage_counts: dict[str, int] = defaultdict(int)
    fragile = 0
    small_margin = 0
    switch_fragile = switch_total = 0

    for outputs, matching in zip(outputs_per_sequence, matchings):
        switch_keys = {(s.frame_index, s.new_track_id) for s in matching.switches}
        for output in outputs:
            for record in output.records:
                if not record.matches:
                    continue
                replay_total += 1
                replay_ok += replay_matches(record) == sorted(record.matches)
                for explanation in explain_record(record):
                    total += 1
                    stage_counts[record.stage] += 1
                    max_fidelity_error = max(max_fidelity_error, explanation.fidelity_error)
                    is_fragile = bool(explanation.decisive_cues)
                    fragile += is_fragile
                    small_margin += explanation.margin is not None and explanation.margin < 0.1
                    for result in explanation.counterfactuals:
                        if result.outcome != "not_applicable":
                            flips[f"{record.stage}/{result.removed}"][0] += result.changed
                            flips[f"{record.stage}/{result.removed}"][1] += 1
                    if (output.frame_index, explanation.track_id) in switch_keys:
                        switch_total += 1
                        switch_fragile += is_fragile

    return {
        "decisions_explained": total,
        "decisions_by_stage": dict(stage_counts),
        "max_fidelity_error": max_fidelity_error,
        "replay_consistency": replay_ok / replay_total if replay_total else float("nan"),
        "counterfactual_flip_rate": {key: changed / n for key, (changed, n) in sorted(flips.items()) if n},
        "fragile_decision_rate": fragile / total if total else float("nan"),
        "small_margin_rate": small_margin / total if total else float("nan"),
        "identity_switch_decisions": switch_total,
        "fragile_rate_at_identity_switches": switch_fragile / switch_total if switch_total else float("nan"),
    }
