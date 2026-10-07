"""SwapRadar: pair analysis, early warnings and evaluation that only credits warnings issued BEFORE a switch."""

from __future__ import annotations

import numpy as np

from trackguard.evaluation.failure_analysis import evaluate_swapradar
from trackguard.evaluation.ground_truth import IdentitySwitch, SequenceMatching
from trackguard.swapradar.pair_analysis import association_ambiguity, size_similarity
from trackguard.swapradar.swap_detector import PairAssessment, SwapRadar
from trackguard.tracking.association import AssociationRecord, CueWeights
from trackguard.tracking.tracker import TrackerConfig, TrackGuardTracker

from conftest import box_at, make_detections, static_frames


def _crossing_run(camera, classes=(2, 2), separation_y=0.0):
    """Two pedestrians walking towards each other; they meet around frame 25."""
    tracker = TrackGuardTracker(TrackerConfig(), camera, 10.0)
    radar = SwapRadar()
    per_frame = []
    for frame in static_frames(25):
        t = frame.frame_index
        dets = make_detections([box_at(400 + 10 * t, 700), box_at(900 - 10 * t, 700 + separation_y)])
        dets.classes = np.array(classes)
        per_frame.append(radar.assess(tracker.update(frame, dets)))
    return per_frame


def test_warning_is_raised_before_objects_meet(camera):
    per_frame = _crossing_run(camera)
    first_warning = next(a for frame in per_frame for a in frame if a.is_warning)
    assert first_warning.frames_to_overlap > 0  # warned about a FUTURE overlap
    current_iou_at_warning = first_warning.predicted_overlap
    assert current_iou_at_warning > 0
    risks = [max((a.risk for a in frame), default=0.0) for frame in per_frame]
    assert risks[-1] > risks[5]
    assert "swap risk" in first_warning.explain()


def test_distant_or_cross_class_pairs_are_not_flagged(camera):
    assert all(not frame for frame in _crossing_run(camera, classes=(1, 2)))
    far = _crossing_run(camera, separation_y=600.0)
    assert all(not a.is_warning for frame in far for a in frame)


def test_size_similarity_and_ambiguity():
    assert size_similarity(np.array(box_at(0, 0)), np.array(box_at(50, 0))) == 1.0
    assert size_similarity(np.array(box_at(0, 0, 60, 120)), np.array(box_at(0, 0, 30, 60))) == 0.25
    cost = np.array([[0.20, 0.90], [0.22, 0.30]])  # det 0 is almost as good for track 2
    record = AssociationRecord(0, "stage1_high", [1, 2], [0, 1], {}, np.zeros((2, 2)), CueWeights(),
                               np.ones(2), np.ones((2, 2), bool), cost, 0.8, matches=[(0, 0), (1, 1)])
    assert association_ambiguity([record], 1, 2, tau=0.1) > 0.8
    record.cost = np.array([[0.20, 0.90], [0.95, 0.30]])
    assert association_ambiguity([record], 1, 2, tau=0.1) < 0.01


def _assessment(frame, risk):
    level = "HIGH" if risk >= 0.7 else ("MEDIUM" if risk >= 0.5 else "LOW")
    return PairAssessment(frame, 1, 2, risk, level, risk, 0, 1.0, 0.0, 1.0)


def _matching_with_switch_at(frame):
    switch = IdentitySwitch(frame, "a", 1, 2, True)
    frames = [type("F", (), {"switches": [switch] if f == frame else []})() for f in range(20)]
    return SequenceMatching(frames, [], [], 0.5)  # type: ignore[arg-type]


def test_evaluation_credits_only_warnings_before_the_switch():
    early = [[_assessment(f, 0.8 if 5 <= f <= 8 else 0.1)] for f in range(20)]
    result = evaluate_swapradar([_matching_with_switch_at(12)], [early], window=10)
    assert result["switches_warned_before"] == 1 and result["lead_time_frames_median"] == 7
    assert result["episode_precision"] == 1.0

    post_event = [[_assessment(f, 0.8 if f >= 12 else 0.1)] for f in range(20)]
    result = evaluate_swapradar([_matching_with_switch_at(12)], [post_event], window=10)
    assert result["switches_warned_before"] == 0  # a warning at/after the switch is not an early warning
