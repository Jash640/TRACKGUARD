"""Integrated pipeline: detection -> tracking + SwapRadar + PreMortem -> evaluation -> rendering."""

from __future__ import annotations

import numpy as np

from trackguard.evaluation.ground_truth import match_sequence
from trackguard.evaluation.metrics import compute_counts
from trackguard.experiment import ExperimentContext
from trackguard.pipeline import compute_detections, run_inference
from trackguard.swapradar.swap_detector import SwapRadar
from trackguard.tracking.tracker import TrackerConfig
from trackguard.utils.config import load_config, resolve_path
from trackguard.visualization.renderer import DemoRenderer, RenderStyle


def test_end_to_end_on_synthetic_sequence(short_sequence):
    detections = compute_detections(short_sequence, {"type": "simulated"})
    assert all(len(d.boxes) == len(d.scores) for d in detections)
    result = run_inference(short_sequence.inputs, short_sequence.camera, short_sequence.frame_rate_hz, detections,
                           TrackerConfig.from_dict(load_config("tracker")), swap_radar=SwapRadar(),
                           sequence_name=short_sequence.name, source=short_sequence.source)
    assert len(result.outputs) == len(short_sequence) and len(result.swap_assessments) == len(short_sequence)
    summary = compute_counts(match_sequence(short_sequence.ground_truth, result.outputs)).summary()
    assert 0.3 < summary["MOTA"] <= 1.0 and 0.3 < summary["IDF1"] <= 1.0
    ids = [t.track_id for o in result.outputs for t in o.tracks]
    assert ids and min(ids) >= 1  # only confirmed (positive) identities are output


def test_full_variant_beats_default_bytetrack_on_identity(short_sequence):
    context = ExperimentContext.load()
    detections = compute_detections(short_sequence, {"type": "simulated"})

    def idf1(variant):
        result = run_inference(short_sequence.inputs, short_sequence.camera, 10.0, detections,
                               context.tracker_config(variant))
        return compute_counts(match_sequence(short_sequence.ground_truth, result.outputs)).summary()["IDF1"]

    assert idf1("trackguard_full") >= idf1("bytetrack_baseline")


def test_renderer_produces_labelled_frame(short_sequence):
    detections = compute_detections(short_sequence, {"type": "simulated"})
    result = run_inference(short_sequence.inputs, short_sequence.camera, 10.0, detections,
                           TrackerConfig.from_dict(load_config("tracker")), swap_radar=SwapRadar())
    style = RenderStyle(view_width=624, view_height=416, panel_width=320)
    renderer = DemoRenderer((1920, 1280), "synthetic", "simulated", 10.0, style)
    image = short_sequence.inputs[20].load_image()
    frame = renderer.render(image, result.outputs[20], result.swap_assessments[20], {}, result.ghost_events)
    assert frame.shape == (416, 624 + 320, 3) and frame.dtype == np.uint8
    assert frame[:, 624:].mean() > 200  # light side panel with text


def test_config_paths_resolve_to_project_root():
    assert resolve_path("data/waymo").is_absolute()
    assert resolve_path("data/waymo").parent.name == "data"


def test_labels_use_inference_class_and_rendering_does_not_touch_tracker_state(short_sequence):
    import copy

    from trackguard.visualization.renderer import track_label

    assert track_label(1, 17) == "VEHICLE #17" and track_label(2, 8) == "PEDESTRIAN #8"
    assert track_label(4, 4) == "CYCLIST #4" and track_label(0, 3) == "OBJECT #3"
    detections = compute_detections(short_sequence, {"type": "simulated"})
    result = run_inference(short_sequence.inputs, short_sequence.camera, 10.0, detections,
                           TrackerConfig.from_dict(load_config("tracker")), swap_radar=SwapRadar())
    renderer = DemoRenderer((1920, 1280), "synthetic", "simulated", 10.0,
                            RenderStyle(view_width=624, view_height=416, panel_width=320))
    output = result.outputs[30]
    before = copy.deepcopy([(t.track_id, t.object_class, tuple(t.box)) for t in output.tracks])
    snapshots_before = copy.deepcopy([(s.track_id, s.state, s.object_class) for s in output.snapshots])
    renderer.render(short_sequence.inputs[30].load_image(), output, result.swap_assessments[30], {},
                    result.ghost_events)
    assert [(t.track_id, t.object_class, tuple(t.box)) for t in output.tracks] == before
    assert [(s.track_id, s.state, s.object_class) for s in output.snapshots] == snapshots_before
