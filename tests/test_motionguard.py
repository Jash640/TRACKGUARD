"""MotionGuard: ego-motion compensation must move static ground objects to their true new image position."""

from __future__ import annotations

import numpy as np
import pytest

from trackguard.tracking.ego_motion import MotionGuard, MotionGuardConfig
from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.utils.geometry import invert_transform, make_transform, yaw_rotation


def _box_for_ground_object(camera, foot_vehicle, height_m=1.7):
    """xyah of an upright object standing at ``foot_vehicle`` (vehicle frame)."""
    pixels, depth = camera.project_vehicle_points(np.array([foot_vehicle, foot_vehicle + [0, 0, height_m]]))
    foot, head = pixels
    h = foot[1] - head[1]
    return np.array([foot[0], foot[1] - h / 2, 0.4, h])


@pytest.mark.parametrize("forward, yaw", [(1.0, 0.0), (0.8, 0.05), (0.0, -0.08)])
def test_static_object_is_compensated_exactly(camera, forward, yaw):
    pose_before = np.eye(4)
    pose_after = make_transform(yaw_rotation(yaw), np.array([forward, 0.0, 0.0]))
    guard = MotionGuard(camera, MotionGuardConfig())
    relative = guard.relative_pose(pose_before, pose_after)

    foot_world = np.array([22.0, -4.0, 0.0])
    box_before = _box_for_ground_object(camera, foot_world)
    foot_after_vehicle = (invert_transform(pose_after) @ np.r_[foot_world, 1.0])[:3]
    box_after_true = _box_for_ground_object(camera, foot_after_vehicle)

    result = guard.compensate_box(box_before, relative)
    assert result.mode == "ground"
    np.testing.assert_allclose(result.new_xyah[:2], box_after_true[:2], atol=0.5)  # sub-pixel
    np.testing.assert_allclose(result.new_xyah[3], box_after_true[3], rtol=0.01)


def test_footpoint_above_horizon_falls_back_to_rotation_only(camera):
    guard = MotionGuard(camera, MotionGuardConfig())
    relative = guard.relative_pose(np.eye(4), make_transform(yaw_rotation(0.05), np.array([1.0, 0, 0])))
    box = np.array([camera.c_u, camera.c_v - 200, 0.5, 100.0])  # bottom edge above the horizon
    result = guard.compensate_box(box, relative)
    assert result.mode == "rotation_only"
    assert result.new_xyah[0] > box[0]  # turning left moves the scene right in the image
    assert result.new_xyah[3] == box[3]


def test_no_motion_means_no_change_and_disabled_guard_is_inert(camera):
    guard = MotionGuard(camera, MotionGuardConfig())
    assert guard.begin_frame(np.eye(4)) is None  # first frame: nothing to compensate
    relative = guard.begin_frame(np.eye(4))
    kalman = KalmanFilterXYAH()
    mean, cov = kalman.initiate(np.array([900.0, 800.0, 0.4, 120.0]))
    new_mean, new_cov, shift, _ = guard.compensate_state(mean, cov, relative)
    np.testing.assert_allclose(new_mean, mean, atol=1e-6)
    assert shift < 1e-6
    disabled = MotionGuard(camera, MotionGuardConfig(enabled=False))
    disabled.begin_frame(np.eye(4))
    assert disabled.begin_frame(make_transform(np.eye(3), np.array([1.0, 0, 0]))) is None


def test_covariance_scales_with_apparent_size(camera):
    guard = MotionGuard(camera, MotionGuardConfig())
    relative = guard.relative_pose(np.eye(4), make_transform(np.eye(3), np.array([2.0, 0, 0])))
    kalman = KalmanFilterXYAH()
    mean, cov = kalman.initiate(_box_for_ground_object(camera, np.array([15.0, 2.0, 0.0])))
    new_mean, new_cov, _, mode = guard.compensate_state(mean, cov, relative)
    assert mode == "ground" and new_mean[3] > mean[3]  # approaching -> bigger
    assert new_cov[0, 0] > cov[0, 0]
