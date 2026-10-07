"""Tracking metrics on hand-computable cases, plus a cross-check against py-motmetrics."""

from __future__ import annotations

import numpy as np
import pytest

from trackguard.data.annotations import GroundTruthFrame
from trackguard.evaluation.ground_truth import match_sequence
from trackguard.evaluation.metrics import compute_counts
from trackguard.tracking.tracker import FrameOutput, TrackOutput
from trackguard.utils.geometry import iou_matrix


def _gt(frame, items):
    return GroundTruthFrame(frame, [i for i, _ in items], np.array([b for _, b in items]).reshape(-1, 4),
                            np.full(len(items), 2))


def _out(frame, items):
    return FrameOutput(frame, [TrackOutput(t, np.array(b, float), 0.9, 2) for t, b in items], [], [], 0, None)


A = [0, 0, 10, 10]
B = [100, 0, 110, 10]


def test_perfect_tracking():
    gts = [_gt(f, [("a", A), ("b", B)]) for f in range(5)]
    outs = [_out(f, [(1, A), (2, B)]) for f in range(5)]
    summary = compute_counts(match_sequence(gts, outs)).summary()
    assert summary["MOTA"] == 1.0 and summary["IDF1"] == 1.0 and summary["IDSW"] == 0
    assert summary["HOTA"] == pytest.approx(1.0) and summary["IdentityContinuity"] == 1.0


def test_identity_swap_is_counted():
    gts = [_gt(f, [("a", A), ("b", B)]) for f in range(4)]
    outs = [_out(0, [(1, A), (2, B)]), _out(1, [(1, A), (2, B)]), _out(2, [(2, A), (1, B)]), _out(3, [(2, A), (1, B)])]
    matching = match_sequence(gts, outs)
    summary = compute_counts(matching).summary()
    assert summary["IDSW"] == 2 and summary["IDSW_swap_type"] == 2
    assert summary["MOTA"] == pytest.approx(1 - 2 / 8)
    assert summary["IDF1"] == pytest.approx(0.5)
    assert [s.frame_index for s in matching.switches] == [2, 2]


def test_fragmentation_and_misses():
    gts = [_gt(f, [("a", A)]) for f in range(5)]
    outs = [_out(0, [(1, A)]), _out(1, []), _out(2, [(3, A)]), _out(3, [(3, A)]), _out(4, [(3, A)])]
    summary = compute_counts(match_sequence(gts, outs)).summary()
    assert summary["FN"] == 1 and summary["IDSW"] == 1 and summary["Frag"] == 1
    assert summary["IDSW_swap_type"] == 0  # new track, not an exchange
    assert summary["IDsPerGTObject"] == 2


def test_matches_motmetrics_on_tracker_output(short_sequence):
    mm = pytest.importorskip("motmetrics")
    from trackguard.detection.simulated import SimulatedDetector
    from trackguard.tracking.tracker import TrackerConfig, TrackGuardTracker

    seq = short_sequence
    detector = SimulatedDetector(seq.ground_truth, (seq.camera.width, seq.camera.height), sequence_name=seq.name)
    tracker = TrackGuardTracker(TrackerConfig(), seq.camera, seq.frame_rate_hz)
    outputs = [tracker.update(f, detector.detect(f)) for f in seq.inputs]
    ours = compute_counts(match_sequence(seq.ground_truth, outputs)).summary()

    accumulator = mm.MOTAccumulator(auto_id=True)
    numeric_ids: dict[str, int] = {}
    for gt, out in zip(seq.ground_truth, outputs):
        distances = 1 - iou_matrix(gt.boxes, np.array([t.box for t in out.tracks]).reshape(-1, 4))
        distances[distances > 0.5] = np.nan
        accumulator.update([numeric_ids.setdefault(o, len(numeric_ids)) for o in gt.object_ids],
                           [t.track_id for t in out.tracks], distances)
    theirs = mm.metrics.create().compute(
        accumulator, metrics=["mota", "idf1", "num_switches", "num_fragmentations", "mostly_tracked"]
    ).iloc[0]
    assert ours["MOTA"] == pytest.approx(theirs["mota"])
    assert ours["IDF1"] == pytest.approx(theirs["idf1"])
    assert ours["IDSW"] == theirs["num_switches"]
    assert ours["Frag"] == theirs["num_fragmentations"]
    assert ours["MT"] == theirs["mostly_tracked"]
