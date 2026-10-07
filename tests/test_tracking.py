"""Baseline tracker: Kalman filter, association, track life-cycle."""

from __future__ import annotations

import inspect

import numpy as np

from trackguard.tracking.association import (
    CueWeights,
    combine_cues,
    compute_cues,
    feasibility_mask,
    linear_assignment,
)
from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.tracking.track import TrackState
from trackguard.tracking.tracker import TrackerConfig, TrackGuardTracker
from trackguard.utils.geometry import iou_matrix, xyah_to_xyxy, xyxy_to_xyah

from conftest import box_at, make_detections, static_frames


def baseline_config(**overrides) -> TrackerConfig:
    return TrackerConfig.from_dict({"association": {"iou": 1.0, "motion": 0.0, "size": 0.0},
                                    "ghosttrack": {"enabled": False}, "motionguard": {"enabled": False},
                                    **overrides})


def test_box_conversions_roundtrip():
    box = np.array([10.0, 20.0, 70.0, 140.0])
    np.testing.assert_allclose(xyah_to_xyxy(xyxy_to_xyah(box)), box)
    assert iou_matrix(box[None], box[None])[0, 0] == 1.0
    assert iou_matrix(box[None], (box + 500)[None])[0, 0] == 0.0


def test_kalman_uncertainty_grows_without_measurements_and_shrinks_with_them():
    kalman = KalmanFilterXYAH()
    mean, cov = kalman.initiate(np.array([100.0, 100.0, 0.5, 100.0]))
    predicted_mean, predicted_cov = kalman.predict(mean, cov)
    assert np.trace(predicted_cov[:2, :2]) > np.trace(cov[:2, :2])
    _, updated_cov = kalman.update(predicted_mean, predicted_cov, np.array([101.0, 100.0, 0.5, 100.0]))
    assert np.trace(updated_cov[:2, :2]) < np.trace(predicted_cov[:2, :2])


def test_kalman_learns_constant_velocity():
    kalman = KalmanFilterXYAH()
    mean, cov = kalman.initiate(np.array([100.0, 300.0, 0.5, 100.0]))
    for step in range(1, 15):
        mean, cov = kalman.predict(mean, cov)
        mean, cov = kalman.update(mean, cov, np.array([100.0 + 5 * step, 300.0, 0.5, 100.0]))
    assert abs(mean[4] - 5.0) < 0.5


def test_iou_only_cost_equals_bytetrack_fused_iou():
    kalman = KalmanFilterXYAH()
    means = [kalman.initiate(xyxy_to_xyah(np.array(box_at(100, 100))))[0]]
    covs = [kalman.initiate(xyxy_to_xyah(np.array(box_at(100, 100))))[1]]
    det_boxes = np.array([box_at(105, 100), box_at(400, 100)])
    cues, maha = compute_cues(kalman, means, covs, det_boxes)
    weights = CueWeights(iou=1.0, motion=0.0, size=0.0, fuse_score=True)
    feasible = feasibility_mask(weights, maha, np.array([2]), np.array([2, 2]))
    scores = np.array([0.9, 0.8])
    cost = combine_cues(cues, weights, scores, feasible)
    expected = 1 - iou_matrix(xyah_to_xyxy(means[0][:4])[None], det_boxes) * scores
    np.testing.assert_allclose(cost, expected)


def test_class_gate_forbids_cross_class_matches():
    cost = np.array([[0.1]])
    weights = CueWeights(class_gate=True)
    feasible = feasibility_mask(weights, np.zeros((1, 1)), np.array([1]), np.array([2]))
    assert not feasible[0, 0]
    matches, unmatched_rows, unmatched_cols = linear_assignment(np.where(feasible, cost, 1e6), 0.8)
    assert matches == [] and unmatched_rows == [0] and unmatched_cols == [0]


def test_linear_assignment_is_globally_optimal_and_thresholded():
    cost = np.array([[0.1, 0.2], [0.15, 0.9]])
    matches, _, _ = linear_assignment(cost, 0.8)
    assert sorted(matches) == [(0, 1), (1, 0)]  # total 0.35 beats greedy 0.1 + 0.9
    matches, rows, cols = linear_assignment(cost, 0.12)
    assert matches == [(0, 0)] and rows == [1] and cols == [1]


def test_two_objects_keep_distinct_ids(camera):
    tracker = TrackGuardTracker(baseline_config(), camera, 10.0)
    ids_per_frame = []
    for frame in static_frames(20):
        step = frame.frame_index
        dets = make_detections([box_at(300 + 4 * step, 700), box_at(900 - 4 * step, 700)])
        ids_per_frame.append(sorted(t.track_id for t in tracker.update(frame, dets).tracks))
    assert ids_per_frame[0] == [1, 2]  # ByteTrack confirms immediately in the first frame
    assert all(ids == [1, 2] for ids in ids_per_frame)


def test_new_object_needs_two_hits_before_output(camera):
    tracker = TrackGuardTracker(baseline_config(), camera, 10.0)
    frames = static_frames(4)
    tracker.update(frames[0], make_detections([]))
    assert tracker.update(frames[1], make_detections([box_at(500, 700)])).tracks == []
    assert [t.track_id for t in tracker.update(frames[2], make_detections([box_at(502, 700)])).tracks] == [1]


def test_low_score_detection_keeps_track_alive(camera):
    tracker = TrackGuardTracker(baseline_config(), camera, 10.0)
    frames = static_frames(6)
    for frame in frames[:4]:
        tracker.update(frame, make_detections([box_at(500, 700)]))
    output = tracker.update(frames[4], make_detections([box_at(500, 700)], score=0.3))  # occluded -> low score
    assert [t.track_id for t in output.tracks] == [1]
    assert output.snapshots[0].association.stage == "stage2_low"


def test_baseline_deletes_lost_track_after_buffer(camera):
    tracker = TrackGuardTracker(baseline_config(), camera, 10.0)
    frames = static_frames(30)
    for frame in frames[:5]:
        tracker.update(frame, make_detections([box_at(500, 700)]))
    output = tracker.update(frames[5], make_detections([]))
    assert output.tracks == [] and output.snapshots[0].state == TrackState.GHOST.value
    for frame in frames[6:18]:
        output = tracker.update(frame, make_detections([]))
    assert output.snapshots == []  # ByteTrack buffer = 10 frames at 10 Hz
    events = tracker.finalize()
    assert [e.outcome for e in events] == ["expired"]


def test_tracker_api_has_no_ground_truth_parameter():
    parameters = inspect.signature(TrackGuardTracker.update).parameters
    assert list(parameters) == ["self", "frame", "detections"]
    source = inspect.getsource(inspect.getmodule(TrackGuardTracker))
    assert "GroundTruthFrame" not in source and "ground_truth" not in source
