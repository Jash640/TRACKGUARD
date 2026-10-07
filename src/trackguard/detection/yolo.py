"""Optional image detector based on a pretrained Ultralytics YOLO model.

This is the detection component for real camera images (it is not part of our
tracking contribution). It requires ``pip install ultralytics`` and model
weights (downloaded by Ultralytics on first use). COCO classes are mapped to the
Waymo object classes we track.
"""

from __future__ import annotations

import numpy as np

from trackguard.data.annotations import ObjectClass
from trackguard.data.frame import SensorFrame
from trackguard.detection.detector import Detections

COCO_TO_WAYMO = {
    0: ObjectClass.PEDESTRIAN,  # person
    1: ObjectClass.CYCLIST,  # bicycle
    2: ObjectClass.VEHICLE,  # car
    3: ObjectClass.VEHICLE,  # motorcycle (Waymo labels motorcycles as vehicles)
    5: ObjectClass.VEHICLE,  # bus
    7: ObjectClass.VEHICLE,  # truck
}


class YoloDetector:
    def __init__(self, weights: str = "yolov8n.pt", min_score: float = 0.1, device: str | None = None,
                 image_size: int = 1280):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError("YoloDetector needs `pip install ultralytics` (optional dependency).") from error
        self._model = YOLO(weights)
        self._min_score = min_score
        self._device = device
        self._image_size = image_size

    def detect(self, frame: SensorFrame) -> Detections:
        image = frame.load_image()
        if image is None:
            raise ValueError(f"Frame {frame.frame_index} has no image; YoloDetector needs camera images.")
        result = self._model.predict(image[:, :, ::-1], conf=self._min_score, verbose=False,
                                     device=self._device, imgsz=self._image_size)[0]
        coco_classes = result.boxes.cls.cpu().numpy().astype(int)
        keep = np.isin(coco_classes, list(COCO_TO_WAYMO))
        return Detections(
            result.boxes.xyxy.cpu().numpy()[keep],
            result.boxes.conf.cpu().numpy()[keep],
            np.array([int(COCO_TO_WAYMO[c]) for c in coco_classes[keep]], dtype=int),
        )
