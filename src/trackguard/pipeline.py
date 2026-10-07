"""End-to-end pipeline: detection -> tracking (+ SwapRadar, PreMortem) -> evaluation.

The pipeline is split into two functions with different inputs on purpose:

  run_inference(inputs, camera, frame_rate, detections, ...)   # NO ground truth
  evaluate_sequence(result, ground_truth, ...)                  # ground truth only here

``run_inference`` cannot receive ground truth through its signature, which is
how the project prevents GT from leaking into GhostTrack, SwapRadar, PreMortem
or LinkLens at inference time. Detections are produced before inference; for
the simulated detector this is the documented GT-derived sensor model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from trackguard.data.frame import CameraCalibration, SensorFrame, SequenceData
from trackguard.detection.detector import Detections, filter_detections
from trackguard.detection.simulated import SimulatedDetector, SimulatedDetectorConfig
from trackguard.ghosttrack.ghost_manager import GhostEvent
from trackguard.tracking.tracker import FrameOutput, TrackerConfig, TrackGuardTracker
from trackguard.utils.config import deep_merge


@dataclass
class InferenceResult:
    """Everything produced at inference time (tracker-internal; contains no ground truth)."""

    sequence_name: str
    source: str
    frame_rate_hz: float
    outputs: list[FrameOutput]
    ghost_events: list[GhostEvent]
    swap_assessments: list[list[Any]] = field(default_factory=list)  # per frame: list[PairAssessment]
    premortem_scores: list[dict[int, float]] = field(default_factory=list)  # per frame: track_id -> P(failure)
    premortem_threshold: float | None = None
    detection_source: str = ""


def describe_detection_source(detector_config: dict[str, Any]) -> str:
    kind = detector_config.get("type", "simulated")
    return "simulated (GT-derived noisy detections)" if kind == "simulated" else f"{kind} image detector"


def compute_detections(sequence: SequenceData, detector_config: dict[str, Any]) -> list[Detections]:
    """Run the configured detector over a sequence (detection is a supporting component)."""
    kind = detector_config.get("type", "simulated")
    if kind == "simulated":
        if sequence.ground_truth is None:
            raise ValueError("The simulated detector needs ground-truth boxes to simulate a sensor.")
        detector: Any = SimulatedDetector(
            sequence.ground_truth, (sequence.camera.width, sequence.camera.height),
            SimulatedDetectorConfig.from_dict(detector_config.get("simulated", {})), sequence_name=sequence.name,
        )
    elif kind == "yolo":
        from trackguard.detection.yolo import YoloDetector

        yolo = detector_config.get("yolo", {})
        detector = YoloDetector(yolo.get("weights", "yolov8n.pt"), detector_config.get("min_score", 0.1),
                                image_size=yolo.get("image_size", 1280))
    else:
        raise ValueError(f"Unknown detector type {kind!r}")
    min_score = detector_config.get("min_score", 0.1)
    min_height = detector_config.get("min_height_px", 12.0)
    return [filter_detections(detector.detect(frame), min_score, min_height) for frame in sequence.inputs]


def run_inference(
    inputs: list[SensorFrame],
    camera: CameraCalibration,
    frame_rate_hz: float,
    detections: list[Detections],
    tracker_config: TrackerConfig,
    swap_radar: Any | None = None,
    premortem: Any | None = None,
    sequence_name: str = "",
    source: str = "",
) -> InferenceResult:
    """Track a sequence. Receives sensor inputs and detections only — never ground truth."""
    tracker = TrackGuardTracker(tracker_config, camera, frame_rate_hz)
    outputs: list[FrameOutput] = []
    swap_assessments: list[list[Any]] = []
    premortem_scores: list[dict[int, float]] = []
    if premortem is not None:
        premortem.reset()
    for frame, frame_detections in zip(inputs, detections):
        output = tracker.update(frame, frame_detections)
        outputs.append(output)
        pairs = swap_radar.assess(output) if swap_radar is not None else []
        swap_assessments.append(pairs)
        if premortem is not None:
            premortem_scores.append(premortem.step(output, pairs))
    return InferenceResult(
        sequence_name=sequence_name, source=source, frame_rate_hz=frame_rate_hz, outputs=outputs,
        ghost_events=tracker.finalize(), swap_assessments=swap_assessments, premortem_scores=premortem_scores,
        premortem_threshold=getattr(premortem, "threshold", None),
    )


def tracker_config_for_variant(base: dict[str, Any], variants: dict[str, Any], name: str) -> TrackerConfig:
    return TrackerConfig.from_dict(deep_merge(base, variants.get(name) or {}))
