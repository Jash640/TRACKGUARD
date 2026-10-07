"""LinkLens: faithful decomposition, counterfactual analysis and no access to ground truth."""

from __future__ import annotations

import ast
import inspect

import numpy as np

from trackguard.linklens import counterfactual, decision_explainer
from trackguard.linklens.counterfactual import counterfactuals_for_record, replay_matches
from trackguard.linklens.decision_explainer import explain_record
from trackguard.tracking.association import AssociationRecord, CueWeights, combine_cues, linear_assignment


def _record(weights: CueWeights, cues: dict[str, np.ndarray], scores: np.ndarray, threshold=0.8) -> AssociationRecord:
    feasible = np.ones(cues["iou"].shape, dtype=bool)
    cost = combine_cues(cues, weights, scores, feasible)
    matches, _, _ = linear_assignment(cost, threshold)
    return AssociationRecord(3, "stage1_high", [17, 12], [0], cues, np.zeros(cost.shape), weights, scores,
                             feasible, cost, threshold, matches)


def _ambiguous_record() -> AssociationRecord:
    """One detection, two tracks: IoU slightly prefers track 12, motion clearly prefers track 17."""
    cues = {"iou": np.array([[0.40], [0.30]]), "motion": np.array([[0.05], [0.90]]), "size": np.array([[0.1], [0.1]])}
    return _record(CueWeights(iou=0.6, motion=0.25, size=0.15, fuse_score=True), cues, np.array([0.9]))


def test_contributions_add_up_to_the_recorded_cost():
    explanation = explain_record(_ambiguous_record())[0]
    assert explanation.track_id == 17
    assert explanation.fidelity_error < 1e-12
    assert [c.cue for c in explanation.contributions] == ["iou", "motion", "size"]
    assert explanation.runner_up_track == 12 and explanation.margin > 0


def test_counterfactual_detects_decisive_cue():
    explanation = explain_record(_ambiguous_record())[0]
    outcomes = {c.removed: c for c in explanation.counterfactuals}
    assert outcomes["motion"].outcome == "changed_track" and outcomes["motion"].new_track_id == 12
    assert outcomes["iou"].outcome == "same"
    assert explanation.decisive_cues == ["motion"]
    assert any("without motion: would go to Track 12" in line for line in explanation.summary_lines())


def test_counterfactual_can_leave_detection_unmatched():
    cues = {"iou": np.array([[0.2]]), "motion": np.array([[1.0]]), "size": np.array([[0.0]])}
    record = _record(CueWeights(iou=0.5, motion=0.5, size=0.0, fuse_score=False), cues, np.array([0.9]), 0.65)
    assert record.matches == [(0, 0)]  # cost 0.6 <= 0.65
    results = counterfactuals_for_record(record)[0]
    assert {r.removed: r.outcome for r in results} == {"iou": "unmatched", "motion": "same"}


def test_inactive_cues_are_not_shown_and_single_cue_removal_is_not_applicable():
    cues = {"iou": np.array([[0.2], [0.9]]), "motion": np.zeros((2, 1)), "size": np.zeros((2, 1))}
    record = _record(CueWeights(iou=1.0, motion=0.0, size=0.0, fuse_score=True), cues, np.array([0.8]))
    explanation = explain_record(record)[0]
    assert [c.cue for c in explanation.contributions] == ["iou"]  # ByteTrack baseline: IoU only
    outcomes = {c.removed: c.outcome for c in explanation.counterfactuals}
    assert outcomes == {"iou": "not_applicable", "detection_confidence": "same"}


def test_replay_reproduces_tracker_decision_on_real_run(short_sequence):
    from trackguard.pipeline import compute_detections, run_inference
    from trackguard.tracking.tracker import TrackerConfig
    from trackguard.utils.config import load_config

    detections = compute_detections(short_sequence, {"type": "simulated"})
    result = run_inference(short_sequence.inputs, short_sequence.camera, 10.0, detections,
                           TrackerConfig.from_dict(load_config("tracker")))
    records = [r for o in result.outputs for r in o.records if r.matches]
    assert records and all(replay_matches(r) == sorted(r.matches) for r in records)
    assert max(e.fidelity_error for r in records for e in explain_record(r)) < 1e-9


def test_linklens_reads_only_tracker_records():
    for module in (decision_explainer, counterfactual):
        imports = {node.module for node in ast.walk(ast.parse(inspect.getsource(module)))
                   if isinstance(node, ast.ImportFrom)}
        assert not any(m and m.startswith(("trackguard.evaluation", "trackguard.data")) for m in imports)
