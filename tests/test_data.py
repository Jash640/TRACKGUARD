"""Dataset parsing: synthetic generator, camera model, Waymo v2 loader, simulated detector."""

from __future__ import annotations

import dataclasses

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trackguard.data import waymo_loader as wl
from trackguard.data.synthetic import SyntheticConfig, generate_sequence
from trackguard.detection.detector import Detections
from trackguard.detection.simulated import SimulatedDetector


def test_synthetic_is_deterministic_and_well_formed(short_sequence):
    again = generate_sequence(7, SyntheticConfig(num_frames=60))
    assert len(short_sequence) == 60 and short_sequence.frame_rate_hz == 10.0
    assert short_sequence.source == "synthetic"
    for a, b in zip(short_sequence.ground_truth, again.ground_truth):
        assert a.object_ids == b.object_ids
        np.testing.assert_allclose(a.boxes, b.boxes)
    for gt in short_sequence.ground_truth:
        assert len(set(gt.object_ids)) == len(gt.object_ids)
        assert np.all(gt.boxes[:, 0] >= 0) and np.all(gt.boxes[:, 2] <= 1920)
        assert np.all(gt.boxes[:, 2] > gt.boxes[:, 0]) and np.all(gt.boxes[:, 3] > gt.boxes[:, 1])
        assert np.all((gt.visibility >= 0.3) & (gt.visibility <= 1.0))


def test_inputs_carry_no_ground_truth(short_sequence):
    field_names = {f.name for f in dataclasses.fields(short_sequence.inputs[0])}
    assert field_names == {"frame_index", "timestamp_s", "world_from_vehicle", "image_loader"}


def test_projection_and_backprojection_agree(camera):
    point = np.array([[25.0, -3.0, 0.0]])  # on the ground, 25 m ahead, 3 m right
    pixel, depth = camera.project_vehicle_points(point)
    assert depth[0] == pytest.approx(25.0 - 1.5)
    assert pixel[0, 0] > camera.c_u and pixel[0, 1] > camera.c_v  # right of centre, below horizon
    origin, direction = camera.pixel_ray_in_vehicle(*pixel[0])
    distance = -origin[2] / direction[2]
    np.testing.assert_allclose(origin + distance * direction, point[0], atol=1e-6)


def test_points_behind_camera_are_invalid(camera):
    pixel, depth = camera.project_vehicle_points(np.array([[-5.0, 0.0, 1.0]]))
    assert depth[0] < 0 and np.isnan(pixel).all()


def _write_waymo_fixture(root, segment="seg_a"):
    """Tiny Parquet files using the column names of the official v2 component definitions."""
    split = root / "validation"
    for component in ("camera_box", "camera_calibration", "vehicle_pose"):
        (split / component).mkdir(parents=True)
    times = [1_000_000, 1_100_000, 1_200_000]
    poses = [np.eye(4) for _ in times]
    poses[1][0, 3] = 1.0  # moved 1 m forward
    pq.write_table(pa.table({
        wl.KEY_SEGMENT: [segment] * 3, wl.KEY_TIMESTAMP: times,
        wl.POSE_COLUMN: [p.reshape(-1).tolist() for p in poses],
    }), split / "vehicle_pose" / f"{segment}.parquet")
    extrinsic = np.eye(4)
    extrinsic[2, 3] = 2.0
    cal = wl.CALIBRATION_COLUMNS
    pq.write_table(pa.table({
        wl.KEY_SEGMENT: [segment] * 2, wl.KEY_CAMERA: pa.array([1, 2], pa.int8()),
        cal["f_u"]: [2000.0, 1000.0], cal["f_v"]: [2000.0, 1000.0], cal["c_u"]: [960.0, 1.0],
        cal["c_v"]: [640.0, 1.0], cal["extrinsic"]: [extrinsic.reshape(-1).tolist()] * 2,
        cal["width"]: pa.array([1920, 10], pa.int32()), cal["height"]: pa.array([1280, 10], pa.int32()),
    }), split / "camera_calibration" / f"{segment}.parquet")
    box = wl.BOX_COLUMNS
    pq.write_table(pa.table({
        wl.KEY_SEGMENT: [segment] * 4, wl.KEY_TIMESTAMP: [times[0], times[0], times[2], times[2]],
        wl.KEY_CAMERA: pa.array([1, 1, 1, 3], pa.int8()), wl.KEY_CAMERA_OBJECT: ["a", "sign", "a", "other_cam"],
        box["center_x"]: [100.0, 50.0, 110.0, 5.0], box["center_y"]: [200.0, 50.0, 205.0, 5.0],
        box["size_x"]: [20.0, 10.0, 22.0, 2.0], box["size_y"]: [40.0, 10.0, 42.0, 2.0],
        box["type"]: pa.array([2, 3, 2, 1], pa.int8()),
    }), split / "camera_box" / f"{segment}.parquet")


def test_waymo_loader_parses_v2_layout(tmp_path):
    _write_waymo_fixture(tmp_path)
    assert wl.find_segments(tmp_path, "validation") == ["seg_a"]
    sequence = wl.load_segment(tmp_path, "validation", "seg_a", object_types=[1, 2, 4])
    assert sequence.source == "waymo" and len(sequence) == 3
    assert sequence.frame_rate_hz == pytest.approx(10.0)
    assert sequence.camera.f_u == 2000.0 and sequence.camera.vehicle_from_camera[2, 3] == 2.0
    assert sequence.inputs[1].world_from_vehicle[0, 3] == 1.0  # row-major 4x4
    gt0, gt1, gt2 = sequence.ground_truth
    assert gt0.object_ids == ["a"]  # sign filtered out by object type
    np.testing.assert_allclose(gt0.boxes[0], [90, 180, 110, 220])
    assert len(gt1) == 0 and gt2.object_ids == ["a"]  # frame without labels; other camera ignored


def test_waymo_loader_reports_schema_mismatch(tmp_path):
    _write_waymo_fixture(tmp_path)
    path = tmp_path / "validation" / "camera_box" / "seg_a.parquet"
    table = pq.read_table(path).drop_columns([wl.BOX_COLUMNS["size_x"]])
    pq.write_table(table, path)
    with pytest.raises(wl.WaymoFormatError, match="missing expected columns"):
        wl.load_segment(tmp_path, "validation", "seg_a")


def test_simulated_detector_hides_identities_and_degrades_with_occlusion(short_sequence):
    detector = SimulatedDetector(short_sequence.ground_truth, (1920, 1280), sequence_name=short_sequence.name)
    detections = detector.detect(short_sequence.inputs[0])
    assert isinstance(detections, Detections)
    assert {f.name for f in dataclasses.fields(detections)} == {"boxes", "scores", "classes"}
    p_clear = detector._detection_probability(1.0, 100.0)
    p_occluded = detector._detection_probability(0.3, 100.0)
    assert p_clear > 0.9 > 0.5 > p_occluded
    again = SimulatedDetector(short_sequence.ground_truth, (1920, 1280), sequence_name=short_sequence.name)
    np.testing.assert_allclose(again.detect(short_sequence.inputs[0]).boxes, detections.boxes)


def test_waymo_loader_accepts_per_segment_layout_and_gt_height_filter(tmp_path):
    _write_waymo_fixture(tmp_path)
    split = tmp_path / "validation"
    for component in ("camera_box", "camera_calibration", "vehicle_pose"):  # move to <split>/<seg>/<component>/
        target = split / "seg_a" / component
        target.mkdir(parents=True)
        (split / component / "seg_a.parquet").rename(target / "seg_a.parquet")
        (split / component).rmdir()
    assert wl.find_segments(tmp_path, "validation") == ["seg_a"]
    sequence = wl.load_segment(tmp_path, "validation", "seg_a", object_types=[1, 2, 4])
    assert sequence.ground_truth[0].object_ids == ["a"]
    filtered = wl.load_segment(tmp_path, "validation", "seg_a", object_types=[1, 2, 4], gt_min_box_height_px=41)
    assert filtered.ground_truth[0].object_ids == [] and filtered.ground_truth[2].object_ids == ["a"]  # 40 vs 42 px
