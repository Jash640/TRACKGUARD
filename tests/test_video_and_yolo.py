"""SAMPLE video loading and the optional YOLO detector (skipped when ultralytics/weights are absent)."""

from __future__ import annotations

import importlib.util

import imageio.v2 as imageio
import numpy as np
import pytest

from trackguard.data.video import load_video_sequence
from trackguard.utils.config import resolve_path


def test_video_is_loaded_as_unlabelled_sample(tmp_path):
    path = tmp_path / "clip.mp4"
    with imageio.get_writer(str(path), fps=30, codec="libx264", macro_block_size=16) as writer:
        for i in range(30):
            frame = np.zeros((96, 160, 3), np.uint8)
            frame[:, i * 4:(i * 4) + 20] = 255
            writer.append_data(frame)
    sequence = load_video_sequence(path, target_rate_hz=10.0)
    assert sequence.source == "sample" and sequence.ground_truth is None
    assert len(sequence) == 10 and sequence.frame_rate_hz == pytest.approx(10.0, rel=0.05)
    assert sequence.inputs[0].world_from_vehicle is None  # no ego pose -> MotionGuard inactive
    assert sequence.inputs[3].load_image().shape == (96, 160, 3)


@pytest.mark.skipif(importlib.util.find_spec("ultralytics") is None
                    or not resolve_path("outputs/models/yolov8n.pt").exists(),
                    reason="optional: needs ultralytics and outputs/models/yolov8n.pt")
def test_yolo_detector_returns_detections_without_identities():
    from trackguard.data.frame import SensorFrame
    from trackguard.detection.yolo import YoloDetector

    image = np.full((480, 640, 3), 128, np.uint8)
    detections = YoloDetector("yolov8n.pt").detect(SensorFrame(0, 0.0, None, lambda: image))
    assert detections.boxes.shape[1] == 4 and len(detections.scores) == len(detections.classes)
