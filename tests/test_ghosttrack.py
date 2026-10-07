"""GhostTrack: identity maintained through disappearance, uncertainty growth, reconnection and its evaluation."""

from __future__ import annotations

import numpy as np

from trackguard.data.annotations import GroundTruthFrame
from trackguard.evaluation.failure_analysis import find_disappearance_gaps, gap_recovery_table
from trackguard.evaluation.ground_truth import match_sequence
from trackguard.ghosttrack.uncertainty import confidence_ellipse, position_covariance
from trackguard.tracking.tracker import FrameOutput, TrackerConfig, TrackGuardTracker, TrackOutput

from conftest import box_at, make_detections, static_frames


def ghost_config(enabled: bool = True) -> TrackerConfig:
    return TrackerConfig.from_dict({"ghosttrack": {"enabled": enabled}, "motionguard": {"enabled": False}})


def run_occlusion(config: TrackerConfig, camera, hidden=range(8, 23), speed=6.0, reappear_offset=0.0):
    """One pedestrian walking right; no detections during ``hidden`` frames."""
    tracker = TrackGuardTracker(config, camera, 10.0)
    outputs = []
    for frame in static_frames(30):
        x = 400 + speed * frame.frame_index
        if frame.frame_index >= hidden.stop:
            x += reappear_offset
        dets = make_detections([] if frame.frame_index in hidden else [box_at(x, 700)])
        outputs.append(tracker.update(frame, dets))
    return outputs, tracker.finalize()


def test_identity_recovered_after_15_frame_disappearance(camera):
    outputs, events = run_occlusion(ghost_config(True), camera)
    ids_before = {t.track_id for o in outputs[:8] for t in o.tracks}
    ids_after = {t.track_id for o in outputs[24:] for t in o.tracks}
    assert ids_before == ids_after == {1}
    ghost_frames = [o for o in outputs[8:23]]
    assert all(o.tracks == [] and o.snapshots[0].state == "ghost" for o in ghost_frames)
    recovered = [e for e in events if e.outcome == "recovered"]
    assert len(recovered) == 1 and recovered[0].gap_frames == 15


def test_baseline_bytetrack_loses_identity_after_its_buffer(camera):
    outputs, events = run_occlusion(ghost_config(False), camera)
    ids_after = {t.track_id for o in outputs[25:] for t in o.tracks}
    assert ids_after and 1 not in ids_after
    assert "expired" in [e.outcome for e in events]


def test_ghost_prediction_follows_motion_and_uncertainty_grows(camera):
    outputs, _ = run_occlusion(ghost_config(True), camera)
    snapshots = [o.snapshots[0] for o in outputs[8:23]]
    centers = [(s.box[0] + s.box[2]) / 2 for s in snapshots]
    assert np.all(np.diff(centers) > 3.0)  # still moving right at ~6 px/frame while unseen
    areas = [np.prod(confidence_ellipse(position_covariance(s.projected_covariance))[:2]) for s in snapshots]
    assert np.all(np.diff(areas) > 0)


def test_far_away_reappearance_is_not_reconnected(camera):
    outputs, events = run_occlusion(ghost_config(True), camera, reappear_offset=400.0)
    assert not [e for e in events if e.outcome == "recovered"]
    assert all(1 not in {t.track_id for t in o.tracks} for o in outputs[24:])


def test_ghost_leaving_image_is_removed(camera):
    tracker = TrackGuardTracker(ghost_config(True), camera, 10.0)
    for frame in static_frames(25):
        x = 1700 + 25 * frame.frame_index
        tracker.update(frame, make_detections([box_at(x, 700)] if frame.frame_index < 6 else []))
    assert [e.outcome for e in tracker.finalize()] == ["left_view"]


def test_ghost_does_not_steal_detection_from_visible_track(camera):
    tracker = TrackGuardTracker(ghost_config(True), camera, 10.0)
    frames = static_frames(12)
    for frame in frames[:5]:
        tracker.update(frame, make_detections([box_at(500, 700), box_at(560, 700)]))
    for frame in frames[5:8]:  # object 2 vanishes; object 1 keeps its detection
        output = tracker.update(frame, make_detections([box_at(500, 700)]))
        assert [t.track_id for t in output.tracks] == [1]


def _gt(frame, ids):
    return GroundTruthFrame(frame, ids, np.array([[0, 0, 10, 10]] * len(ids)).reshape(-1, 4), np.full(len(ids), 2))


def _out(frame, track_ids):
    return FrameOutput(frame, [TrackOutput(t, np.array([0, 0, 10, 10.0]), 0.9, 2) for t in track_ids], [], [], 0, None)


def test_gap_recovery_evaluation():
    gts = [_gt(f, ["a"]) for f in range(10)]
    track_ids = [[1], [1], [], [], [1], [1], [], [2], [2], [2]]  # gap 2 recovered, gap 1 not
    gaps = find_disappearance_gaps(match_sequence(gts, [_out(f, t) for f, t in enumerate(track_ids)]))
    assert [(g.length, g.recovered) for g in gaps] == [(2, True), (1, False)]
    table = gap_recovery_table(gaps)
    assert table["1-2"]["gaps"] == 2 and table["1-2"]["recovery_rate"] == 0.5
