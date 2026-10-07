"""MotionGuard — ego-motion compensation for image-space tracking (supporting technology).

Problem: the camera moves with the car. A parked car therefore "moves" in the
image, and when the ego vehicle turns, every object sweeps sideways. A
constant-velocity Kalman filter in pixels then mixes the object's own motion
with the camera's motion, which degrades prediction — especially for objects
that are temporarily unobserved (GhostTrack) and during turns.

Idea (same role as camera-motion compensation in BoT-SORT, but computed from
the vehicle pose instead of from image features): between frames t-1 and t we
know the ego pose change from Waymo's ``world_from_vehicle`` transforms. For
each track we

  1. take its footpoint (bottom-centre of the box), which lies on the ground;
  2. cast the camera ray through that pixel and intersect it with the ground
     plane -> a 3D point in the t-1 vehicle frame;
  3. move that point into the t vehicle frame using the relative ego pose;
  4. project it back into the image -> where a *static* object's footpoint
     appears now; the box height is scaled by depth_old / depth_new.

The track's Kalman state (position, size, velocity, covariance) is warped
accordingly, so the filter's velocity represents the object's own motion.

If the ray does not hit the ground within ``max_depth_m`` (e.g. footpoint above
the horizon), only the ego rotation is compensated, treating the point as
infinitely far away. Assumptions (documented limitations): flat ground near
the vehicle, objects standing on the ground, no lens distortion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from trackguard.data.frame import CameraCalibration
from trackguard.utils.geometry import apply_transform, invert_transform


@dataclass
class MotionGuardConfig:
    enabled: bool = True
    ground_z_in_vehicle_frame: float = 0.0
    max_depth_m: float = 80.0
    min_depth_m: float = 1.0

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> MotionGuardConfig:
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


@dataclass
class BoxCompensation:
    new_xyah: np.ndarray
    scale: float
    mode: str  # "ground", "rotation_only" or "none"


class MotionGuard:
    def __init__(self, camera: CameraCalibration, config: MotionGuardConfig | None = None):
        self.camera = camera
        self.config = config or MotionGuardConfig()
        self._previous_pose: np.ndarray | None = None
        self.current_relative_pose: np.ndarray | None = None  # vehicle_t <- vehicle_{t-1}

    @staticmethod
    def relative_pose(previous_world_from_vehicle: np.ndarray, current_world_from_vehicle: np.ndarray) -> np.ndarray:
        """Transform mapping points in the previous vehicle frame into the current vehicle frame."""
        return invert_transform(current_world_from_vehicle) @ previous_world_from_vehicle

    def begin_frame(self, world_from_vehicle: np.ndarray | None) -> np.ndarray | None:
        """Register the new ego pose; returns the relative pose (or None if unavailable/disabled)."""
        relative = None
        if self.config.enabled and world_from_vehicle is not None and self._previous_pose is not None:
            relative = self.relative_pose(self._previous_pose, world_from_vehicle)
        self._previous_pose = world_from_vehicle
        self.current_relative_pose = relative
        return relative

    def compensate_box(self, xyah: np.ndarray, relative_pose: np.ndarray) -> BoxCompensation:
        cx, cy, aspect, height = xyah
        foot_u, foot_v = cx, cy + height / 2.0
        origin, direction = self.camera.pixel_ray_in_vehicle(foot_u, foot_v)
        ground_z = self.config.ground_z_in_vehicle_frame

        if direction[2] < -1e-6:
            distance = (ground_z - origin[2]) / direction[2]
            ground_point = origin + distance * direction
            depth_before = float(apply_transform(self.camera.camera_from_vehicle, ground_point)[0, 0])
            if self.config.min_depth_m <= depth_before <= self.config.max_depth_m:
                moved = apply_transform(relative_pose, ground_point)
                pixels, depth_after = self.camera.project_vehicle_points(moved)
                if depth_after[0] > self.config.min_depth_m and np.all(np.isfinite(pixels)):
                    scale = depth_before / float(depth_after[0])
                    new_height = height * scale
                    new_xyah = np.array([pixels[0, 0], pixels[0, 1] - new_height / 2.0, aspect, new_height])
                    return BoxCompensation(new_xyah, scale, "ground")

        # Fallback: rotation-only (a point at infinity is unaffected by translation).
        rotated = relative_pose[:3, :3] @ direction
        far_point = self.camera.vehicle_from_camera[:3, 3] + 1e4 * rotated
        pixels, depth = self.camera.project_vehicle_points(far_point[None, :])
        if depth[0] > 0 and np.all(np.isfinite(pixels)):
            shift = pixels[0] - np.array([foot_u, foot_v])
            return BoxCompensation(np.array([cx + shift[0], cy + shift[1], aspect, height]), 1.0, "rotation_only")
        return BoxCompensation(np.asarray(xyah, dtype=float).copy(), 1.0, "none")

    def compensate_state(self, mean: np.ndarray, covariance: np.ndarray, relative_pose: np.ndarray):
        """Warp an 8-D Kalman state into the current camera view. Returns (mean, cov, shift_px, mode)."""
        result = self.compensate_box(mean[:4], relative_pose)
        scale = result.scale
        new_mean = mean.copy()
        new_mean[:4] = result.new_xyah
        new_mean[[4, 5, 7]] *= scale  # pixel velocities scale with apparent size
        jacobian = np.diag([scale, scale, 1.0, scale, scale, scale, 1.0, scale])
        new_covariance = jacobian @ covariance @ jacobian.T
        shift = float(np.hypot(*(result.new_xyah[:2] - mean[:2])))
        return new_mean, new_covariance, shift, result.mode
