"""Load an ordinary driving video as a SAMPLE sequence (no labels, no ego pose).

Used to exercise the real-image path (YOLO detector -> tracker -> SwapRadar /
PreMortem / LinkLens -> rendering) on real footage. Such a sequence has no
ground truth, so no accuracy metrics can be computed, and no ego pose, so
MotionGuard is inactive. Results are labelled SAMPLE, never WAYMO.

The camera calibration is NOMINAL (focal length = image width, principal point
at the centre): the tracker only needs the image size when MotionGuard is off.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from trackguard.data.frame import CameraCalibration, SensorFrame, SequenceData
from trackguard.utils.geometry import make_transform


def load_video_sequence(path: str | Path, target_rate_hz: float = 10.0, max_frames: int | None = None) -> SequenceData:
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    native_rate = capture.get(cv2.CAP_PROP_FPS) or target_rate_hz
    stride = max(1, int(round(native_rate / target_rate_hz)))
    images: list[np.ndarray] = []
    index = 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if index % stride == 0:
            images.append(bgr[:, :, ::-1].copy())
            if max_frames is not None and len(images) >= max_frames:
                break
        index += 1
    capture.release()
    if not images:
        raise ValueError(f"No frames decoded from {path}")
    height, width = images[0].shape[:2]
    frame_rate = native_rate / stride
    camera = CameraCalibration(f_u=float(width), f_v=float(width), c_u=width / 2, c_v=height / 2,
                               vehicle_from_camera=make_transform(np.eye(3), np.zeros(3)), width=width,
                               height=height, name="VIDEO (nominal calibration)")
    inputs = [SensorFrame(frame_index=i, timestamp_s=i / frame_rate, world_from_vehicle=None,
                          image_loader=_constant(img)) for i, img in enumerate(images)]
    return SequenceData(name=f"sample_{path.stem.replace(' ', '_')}", source="sample", frame_rate_hz=frame_rate,
                        camera=camera, inputs=inputs, ground_truth=None,
                        metadata={"video": path.name, "native_fps": native_rate, "stride": stride,
                                  "note": "SAMPLE video: no labels, no ego pose (MotionGuard inactive)."})


def _constant(image: np.ndarray):
    def load() -> np.ndarray:
        return image

    return load
