"""Input-data containers: camera calibration, sensor frames and sequences.

``SensorFrame`` is the only per-frame object the tracker receives. It
deliberately has no field that could hold ground-truth identities.

Coordinate conventions follow the Waymo Open Dataset:
  * vehicle frame: x forward, y left, z up (origin on the vehicle).
  * camera frame : x along the optical axis (forward), y left, z up.
  * world frame  : fixed per segment; ``world_from_vehicle`` maps vehicle -> world.
Projection of a camera-frame point (x, y, z) with x > 0:
  u = c_u - f_u * y / x,   v = c_v - f_v * z / x
Lens distortion is ignored (documented limitation).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from trackguard.data.annotations import GroundTruthFrame
from trackguard.utils.geometry import apply_transform, invert_transform

DataSource = Literal["synthetic", "sample", "waymo"]


@dataclass
class CameraCalibration:
    f_u: float
    f_v: float
    c_u: float
    c_v: float
    vehicle_from_camera: np.ndarray  # 4x4 extrinsic (camera -> vehicle)
    width: int
    height: int
    name: str = "FRONT"

    @property
    def camera_from_vehicle(self) -> np.ndarray:
        return invert_transform(self.vehicle_from_camera)

    def project_vehicle_points(self, points_vehicle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N,3) vehicle-frame points -> (N,2) pixels and (N,) depth along optical axis.

        Points with depth <= 0 are behind the camera; their pixels are NaN.
        """
        points_camera = apply_transform(self.camera_from_vehicle, points_vehicle)
        depth = points_camera[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.c_u - self.f_u * points_camera[:, 1] / depth
            v = self.c_v - self.f_v * points_camera[:, 2] / depth
        pixels = np.stack([u, v], axis=1)
        pixels[depth <= 1e-6] = np.nan
        return pixels, depth

    def pixel_ray_in_vehicle(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (origin, direction) of the viewing ray through pixel (u, v), in the vehicle frame."""
        direction_camera = np.array([1.0, (self.c_u - u) / self.f_u, (self.c_v - v) / self.f_v])
        rotation = self.vehicle_from_camera[:3, :3]
        direction = rotation @ direction_camera
        return self.vehicle_from_camera[:3, 3].copy(), direction / np.linalg.norm(direction)


@dataclass
class SensorFrame:
    """Everything a deployed tracker could observe at one time step (INPUT DATA)."""

    frame_index: int
    timestamp_s: float
    world_from_vehicle: np.ndarray | None  # 4x4 ego pose; None if unavailable
    image_loader: Callable[[], np.ndarray] | None = None  # lazily decodes an RGB image

    def load_image(self) -> np.ndarray | None:
        return self.image_loader() if self.image_loader is not None else None


@dataclass
class SequenceData:
    """A driving segment: inputs and ground truth are held in separate fields.

    The inference pipeline only ever receives ``inputs`` and ``camera``;
    ``ground_truth`` is handed to evaluation and training-label code.
    """

    name: str
    source: DataSource
    frame_rate_hz: float
    camera: CameraCalibration
    inputs: list[SensorFrame]
    ground_truth: list[GroundTruthFrame] | None
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.inputs)

    def describe(self) -> str:
        n_objects = (
            len({oid for gt in self.ground_truth for oid in gt.object_ids}) if self.ground_truth else 0
        )
        duration = len(self.inputs) / self.frame_rate_hz if self.frame_rate_hz else float("nan")
        return (
            f"[{self.source.upper()}] {self.name}: {len(self.inputs)} frames @ {self.frame_rate_hz:.2f} Hz "
            f"({duration:.1f} s), {n_objects} labelled objects, camera {self.camera.name} "
            f"{self.camera.width}x{self.camera.height}"
        )
