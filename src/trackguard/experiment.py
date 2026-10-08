"""Shared experiment plumbing for the scripts: configs, data splits, cached detections, variant runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trackguard.data.frame import SequenceData
from trackguard.data.synthetic import SyntheticConfig, generate_sequence
from trackguard.detection.detector import Detections
from trackguard.pipeline import (
    InferenceResult,
    compute_detections,
    describe_detection_source,
    run_inference,
    tracker_config_for_variant,
)
from trackguard.swapradar.swap_detector import SwapRadar, SwapRadarConfig
from trackguard.utils.config import PROJECT_ROOT, load_config, resolve_path
from trackguard.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExperimentContext:
    dataset: dict[str, Any]
    tracker: dict[str, Any]
    experiment: dict[str, Any]
    _detections: dict[str, list[Detections]] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset: str = "dataset", tracker: str = "tracker", experiment: str = "experiment",
             source: str | None = None) -> ExperimentContext:
        context = cls(load_config(dataset), load_config(tracker), load_config(experiment))
        if source:
            context.dataset["source"] = source
        if context.dataset.get("source") == "sample":
            context.dataset["detector"]["type"] = context.dataset["sample"].get("detector", "yolo")
        return context

    @property
    def source(self) -> str:
        return self.dataset.get("source", "synthetic")

    @property
    def output_dir(self) -> Path:
        path = Path(self.experiment.get("output_dir", "outputs"))
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def detection_source(self) -> str:
        return describe_detection_source(self.dataset["detector"])

    # ------------------------------------------------------------------ data
    def split_indices(self, split: str) -> range:
        start, stop = self.experiment["split"][split]
        return range(start, stop)

    def sequences(self, split: str | None = None) -> list[SequenceData]:
        if self.source == "synthetic":
            cfg = self.dataset["synthetic"]
            synthetic = SyntheticConfig.from_dict(cfg)
            indices = self.split_indices(split) if split else range(cfg["num_sequences"])
            return [generate_sequence(cfg["base_seed"] + i, synthetic) for i in indices]
        if self.source == "waymo":
            from trackguard.data import waymo_loader

            cfg = self.dataset["waymo"]
            cfg["data_root"] = str(resolve_path(cfg["data_root"]))
            segments = cfg.get("segments") or waymo_loader.find_segments(cfg["data_root"], cfg["split"])
            if not segments:
                raise FileNotFoundError(
                    f"No Waymo segments under {cfg['data_root']}/{cfg['split']}/camera_box. "
                    "See data/README.md for the expected layout.")
            return [waymo_loader.load_segment(cfg["data_root"], cfg["split"], s, cfg.get("camera", "FRONT"),
                                              cfg.get("object_types"), cfg.get("load_images", True),
                                              cfg.get("max_frames"), cfg.get("gt_min_box_height_px", 0.0))
                    for s in segments]
        if self.source == "sample":
            from trackguard.data.video import load_video_sequence

            cfg = self.dataset["sample"]
            if not cfg.get("video_path"):
                raise FileNotFoundError("Set TRACKGUARD_SAMPLE_VIDEO or sample.video_path in configs/dataset.yaml")
            return [load_video_sequence(resolve_path(cfg["video_path"]), cfg.get("target_rate_hz", 10.0))]
        raise ValueError(f"Unknown data source {self.source!r}")

    def detections(self, sequence: SequenceData) -> list[Detections]:
        if sequence.name not in self._detections:
            self._detections[sequence.name] = compute_detections(sequence, self.dataset["detector"])
        return self._detections[sequence.name]

    # ------------------------------------------------------------------ running
    def tracker_config(self, variant: str | None = None):
        variant = variant or self.experiment.get("main_variant", "trackguard_full")
        return tracker_config_for_variant(self.tracker, self.experiment["variants"], variant)

    def swap_radar(self) -> SwapRadar:
        return SwapRadar(SwapRadarConfig.from_dict(self.tracker.get("swapradar", {})))

    def run(self, sequence: SequenceData, variant: str | None = None, with_swapradar: bool = True,
            premortem: Any | None = None) -> InferenceResult:
        result = run_inference(
            sequence.inputs, sequence.camera, sequence.frame_rate_hz, self.detections(sequence),
            self.tracker_config(variant), swap_radar=self.swap_radar() if with_swapradar else None,
            premortem=premortem, sequence_name=sequence.name, source=sequence.source,
        )
        result.detection_source = self.detection_source
        return result
