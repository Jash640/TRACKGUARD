"""PreMortem: tracker-only features, GT-only labels, and strict training/inference separation."""

from __future__ import annotations

import ast
import copy
import inspect

import numpy as np
import pytest

from trackguard.data.annotations import GroundTruthFrame
from trackguard.data.synthetic import SyntheticConfig, generate_sequence
from trackguard.evaluation.ground_truth import match_sequence
from trackguard.pipeline import compute_detections, run_inference
from trackguard.premortem import feature_builder
from trackguard.premortem.failure_labels import assemble_training_set, build_failure_labels
from trackguard.premortem.failure_model import PreMortemModel, PreMortemPredictor
from trackguard.premortem.feature_builder import FEATURE_NAMES, sequence_features
from trackguard.swapradar.swap_detector import SwapRadar
from trackguard.tracking.tracker import FrameOutput, TrackerConfig, TrackOutput
from trackguard.utils.config import load_config

DETECTOR = {"type": "simulated", "min_score": 0.1, "min_height_px": 12.0}


@pytest.fixture(scope="module")
def tracked():
    """A few short synthetic sequences tracked with the full configuration."""
    config = TrackerConfig.from_dict(load_config("tracker"))
    runs = []
    for seed in range(4):
        sequence = generate_sequence(500 + seed, SyntheticConfig(num_frames=80))
        detections = compute_detections(sequence, DETECTOR)
        result = run_inference(sequence.inputs, sequence.camera, 10.0, detections, config, swap_radar=SwapRadar())
        runs.append((sequence, detections, result))
    return config, runs


def _dataset(runs):
    xs, ys, labels = [], [], []
    for sequence, _, result in runs:
        features = sequence_features(result.outputs, result.swap_assessments, (1920, 1280), 10.0)
        x, y, kept = assemble_training_set(features, build_failure_labels(
            match_sequence(sequence.ground_truth, result.outputs), horizon=10, sequence=sequence.name))
        xs.append(x)
        ys.append(y)
        labels += kept
    return np.vstack(xs), np.concatenate(ys), labels


def _code_identifiers(module) -> tuple[set[str], set[str]]:
    """Imported modules and every name/attribute used in a module's code (docstrings ignored)."""
    tree = ast.parse(inspect.getsource(module))
    imports, identifiers = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Name):
            identifiers.add(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
    return imports, identifiers


def test_feature_builder_never_touches_ground_truth():
    imports, identifiers = _code_identifiers(feature_builder)
    assert not any(m.startswith(("trackguard.evaluation", "trackguard.data")) for m in imports)
    assert not identifiers & {"ground_truth", "GroundTruthFrame", "object_ids", "visibility", "gt_id"}
    assert "ground_truth" not in inspect.signature(run_inference).parameters


def test_features_are_finite_and_complete(tracked):
    _, runs = tracked
    x, y, _ = _dataset(runs)
    assert x.shape[1] == len(FEATURE_NAMES) and len(x) > 500
    assert np.all(np.isfinite(x))
    assert 0 < y.mean() < 0.6  # failures exist but are the minority


def _gt(frame, ids):
    return GroundTruthFrame(frame, ids, np.array([[i * 100, 0, i * 100 + 10, 10] for i in range(len(ids))]),
                            np.full(len(ids), 2))


def _out(frame, tracks):
    boxes = {"a": [0, 0, 10, 10], "b": [100, 0, 110, 10]}
    return FrameOutput(frame, [TrackOutput(t, np.array(boxes[g], float), 0.9, 2) for t, g in tracks], [], [], 0, None)


def test_failure_labels_identity_switch_track_loss_and_horizon():
    n = 20
    gts = [_gt(f, ["a", "b"]) for f in range(n)]
    outs = []
    for f in range(n):
        tracks = [(1, "a") if f < 8 else (2, "a")]  # identity switch for object a at frame 8
        if f < 12:
            tracks.append((3, "b"))  # object b stays visible but is dropped from frame 12 (track loss)
        outs.append(_out(f, tracks))
    labels = build_failure_labels(match_sequence(gts, outs), horizon=5, loss_min_frames=3)
    by_key = {(lab.track_id, lab.frame_index): lab for lab in labels}
    assert by_key[(1, 2)].failure is False  # switch at 8 is beyond 2+5
    assert by_key[(1, 3)].failure and by_key[(1, 3)].failure_type == "identity_switch"
    assert by_key[(1, 3)].failure_frame == 8
    assert by_key[(3, 7)].failure and by_key[(3, 7)].failure_type == "track_loss"
    assert by_key[(3, 6)].failure is False
    assert max(lab.frame_index for lab in labels) == n - 5 - 1  # incomplete windows dropped


def test_inference_is_unaffected_by_ground_truth_corruption(tracked):
    config, runs = tracked
    x, y, _ = _dataset(runs)
    model = PreMortemModel.train(x, y, x, y, horizon_frames=10)
    sequence, detections, _ = runs[0]
    corrupted = copy.deepcopy(sequence)
    corrupted.ground_truth = [GroundTruthFrame(g.frame_index, [], np.zeros((0, 4)), np.zeros(0, dtype=int))
                              for g in corrupted.ground_truth]

    def infer(seq):
        predictor = PreMortemPredictor(model, (1920, 1280), 10.0)
        return run_inference(seq.inputs, seq.camera, 10.0, detections, config, SwapRadar(), predictor)

    clean, dirty = infer(sequence), infer(corrupted)
    assert clean.premortem_scores == dirty.premortem_scores
    for a, b in zip(clean.outputs, dirty.outputs):
        assert [(t.track_id, tuple(t.box)) for t in a.tracks] == [(t.track_id, tuple(t.box)) for t in b.tracks]


def test_online_scores_equal_offline_training_features(tracked):
    config, runs = tracked
    x, y, _ = _dataset(runs)
    model = PreMortemModel.train(x, y, x, y, horizon_frames=10)
    sequence, detections, _ = runs[1]
    online = run_inference(sequence.inputs, sequence.camera, 10.0, detections, config, SwapRadar(),
                           PreMortemPredictor(model, (1920, 1280), 10.0))
    offline_features = sequence_features(online.outputs, online.swap_assessments, (1920, 1280), 10.0)
    for frame_scores, frame_features in zip(online.premortem_scores, offline_features):
        assert set(frame_scores) == set(frame_features)
        for track_id, probability in frame_scores.items():
            assert probability == pytest.approx(model.predict_proba(frame_features[track_id][None])[0])


def test_model_training_threshold_and_persistence(tracked, tmp_path):
    _, runs = tracked
    x, y, _ = _dataset(runs)
    half = len(x) // 2
    model = PreMortemModel.train(x[:half], y[:half], x[half:], y[half:], horizon_frames=10)
    assert model.kind in ("logistic_regression", "gradient_boosting")
    probabilities = model.predict_proba(x[half:])
    assert np.all((probabilities >= 0) & (probabilities <= 1)) and 0 < model.threshold < 1
    loaded = PreMortemModel.load(model.save(tmp_path / "premortem.joblib"))
    np.testing.assert_allclose(loaded.predict_proba(x[:50]), model.predict_proba(x[:50]))
