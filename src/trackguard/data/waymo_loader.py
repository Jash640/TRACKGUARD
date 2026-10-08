"""Loader for the Waymo Open Dataset *Perception v2* (Apache Parquet) format.

Why v2 / Parquet?  The v1 format is TFRecord + protobuf and needs the
``waymo-open-dataset`` package, which depends on TensorFlow and has no wheels
for Apple-Silicon macOS. v2 stores each "component" as a Parquet table that can
be read with ``pyarrow`` alone.

Expected layout (one Parquet file per segment and component, as distributed in
``gs://waymo_open_dataset_v_2_0_0/<split>/<component>/<segment>.parquet``)::

    $WAYMO_DATA_ROOT/
      training/                # or validation/ — the "split" in configs/dataset.yaml
        camera_box/<segment>.parquet          (required: 2D GT boxes + object ids)
        camera_calibration/<segment>.parquet  (required: intrinsics/extrinsics)
        vehicle_pose/<segment>.parquet        (required for MotionGuard)
        camera_image/<segment>.parquet        (optional: JPEG images, large)

Column names below are taken from the official component definitions in
``waymo_open_dataset/v2/perception/{box,context,pose,camera_image}.py`` and
``v2/component.py`` (names are ``key.<field>`` and ``[ComponentName].<path>``).
They have NOT yet been verified against a downloaded file in this project;
``scripts/prepare_waymo.py --inspect`` prints the real schema and
:func:`validate_columns` raises a clear error if anything differs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trackguard.data.annotations import GroundTruthFrame
from trackguard.data.frame import CameraCalibration, SensorFrame, SequenceData
from trackguard.utils.logging import get_logger

logger = get_logger(__name__)

CAMERA_NAMES = {"FRONT": 1, "FRONT_LEFT": 2, "FRONT_RIGHT": 3, "SIDE_LEFT": 4, "SIDE_RIGHT": 5}

KEY_SEGMENT = "key.segment_context_name"
KEY_TIMESTAMP = "key.frame_timestamp_micros"
KEY_CAMERA = "key.camera_name"
KEY_CAMERA_OBJECT = "key.camera_object_id"

BOX_COLUMNS = {
    "center_x": "[CameraBoxComponent].box.center.x",
    "center_y": "[CameraBoxComponent].box.center.y",
    "size_x": "[CameraBoxComponent].box.size.x",
    "size_y": "[CameraBoxComponent].box.size.y",
    "type": "[CameraBoxComponent].type",
}
CALIBRATION_COLUMNS = {
    "f_u": "[CameraCalibrationComponent].intrinsic.f_u",
    "f_v": "[CameraCalibrationComponent].intrinsic.f_v",
    "c_u": "[CameraCalibrationComponent].intrinsic.c_u",
    "c_v": "[CameraCalibrationComponent].intrinsic.c_v",
    "extrinsic": "[CameraCalibrationComponent].extrinsic.transform",
    "width": "[CameraCalibrationComponent].width",
    "height": "[CameraCalibrationComponent].height",
}
POSE_COLUMN = "[VehiclePoseComponent].world_from_vehicle.transform"
IMAGE_COLUMN = "[CameraImageComponent].image"


class WaymoFormatError(RuntimeError):
    """Raised when files do not match the expected Waymo v2 layout/schema."""


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - pyarrow is a core dependency
        raise WaymoFormatError("pyarrow is required to read Waymo v2 Parquet files") from error
    return pq


def component_path(data_root: str | Path, split: str, component: str, segment: str) -> Path:
    """Path of one component file. Two layouts are accepted:

    * bucket layout      ``<split>/<component>/<segment>.parquet``
    * per-segment layout ``<split>/<segment>/<component>/<segment>.parquet`` (how our segment was downloaded)
    """
    per_segment = Path(data_root) / split / segment / component / f"{segment}.parquet"
    if per_segment.exists():
        return per_segment
    return Path(data_root) / split / component / f"{segment}.parquet"


def find_segments(data_root: str | Path, split: str) -> list[str]:
    """Segment names that have the required ``camera_box`` component (either layout)."""
    split_dir = Path(data_root) / split
    if not split_dir.is_dir():
        return []
    segments = {path.stem for path in (split_dir / "camera_box").glob("*.parquet")}
    segments |= {path.stem for path in split_dir.glob("*/camera_box/*.parquet") if path.parent.parent.name == path.stem}
    return sorted(segments)


def describe_layout(data_root: str | Path) -> str:
    """Human-readable listing of what is actually present under ``data_root``."""
    root = Path(data_root)
    if not root.exists():
        return f"{root} does not exist"
    lines = [f"Contents of {root}:"]
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        lines.append(f"  {split_dir.name}/")
        for sub_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = list(sub_dir.rglob("*.parquet"))
            size_mb = sum(f.stat().st_size for f in files) / 1e6
            lines.append(f"    {sub_dir.name}/  {len(files)} parquet file(s), {size_mb:.1f} MB")
            for component_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):  # per-segment layout
                size = sum(f.stat().st_size for f in component_dir.glob("*.parquet")) / 1e6
                lines.append(f"      {component_dir.name}/  {size:.1f} MB")
    other = [p.name for p in root.iterdir() if p.is_file()]
    if other:
        lines.append(f"  files: {', '.join(sorted(other)[:20])}")
    return "\n".join(lines)


def read_schema(path: str | Path) -> list[str]:
    return list(_parquet().read_schema(path).names)


def validate_columns(path: Path, required: list[str]) -> None:
    available = read_schema(path)
    missing = [column for column in required if column not in available]
    if missing:
        raise WaymoFormatError(
            f"{path} is missing expected columns {missing}.\nAvailable columns: {available}\n"
            "Run `python scripts/prepare_waymo.py --inspect` and adapt the column constants in "
            "src/trackguard/data/waymo_loader.py to the actual schema."
        )


def _read(path: Path, columns: list[str], camera_id: int | None = None):
    validate_columns(path, columns)
    filters = [(KEY_CAMERA, "=", camera_id)] if camera_id is not None else None
    return _parquet().read_table(path, columns=columns, filters=filters).to_pandas()


def _transform(values) -> np.ndarray:
    # Waymo stores 4x4 transforms flattened in row-major order.
    return np.asarray(values, dtype=float).reshape(4, 4)


def load_calibration(data_root: str | Path, split: str, segment: str, camera: str = "FRONT") -> CameraCalibration:
    path = component_path(data_root, split, "camera_calibration", segment)
    table = _read(path, [KEY_CAMERA, *CALIBRATION_COLUMNS.values()], CAMERA_NAMES[camera])
    if table.empty:
        raise WaymoFormatError(f"No calibration for camera {camera} in {path}")
    row = table.iloc[0]
    columns = CALIBRATION_COLUMNS
    return CameraCalibration(
        f_u=float(row[columns["f_u"]]), f_v=float(row[columns["f_v"]]),
        c_u=float(row[columns["c_u"]]), c_v=float(row[columns["c_v"]]),
        vehicle_from_camera=_transform(row[columns["extrinsic"]]),
        width=int(row[columns["width"]]), height=int(row[columns["height"]]), name=camera,
    )


def load_poses(data_root: str | Path, split: str, segment: str) -> dict[int, np.ndarray]:
    path = component_path(data_root, split, "vehicle_pose", segment)
    if not path.exists():
        logger.warning("No vehicle_pose component for %s; MotionGuard will be inactive.", segment)
        return {}
    table = _read(path, [KEY_TIMESTAMP, POSE_COLUMN])
    return {int(ts): _transform(values) for ts, values in zip(table[KEY_TIMESTAMP], table[POSE_COLUMN])}


def load_camera_boxes(data_root: str | Path, split: str, segment: str, camera: str = "FRONT"):
    path = component_path(data_root, split, "camera_box", segment)
    columns = [KEY_TIMESTAMP, KEY_CAMERA, KEY_CAMERA_OBJECT, *BOX_COLUMNS.values()]
    return _read(path, columns, CAMERA_NAMES[camera])


def _image_loaders(data_root: str | Path, split: str, segment: str, camera: str) -> dict[int, object]:
    path = component_path(data_root, split, "camera_image", segment)
    if not path.exists():
        return {}
    table = _read(path, [KEY_TIMESTAMP, KEY_CAMERA, IMAGE_COLUMN], CAMERA_NAMES[camera])

    def make_loader(jpeg: bytes):
        def load() -> np.ndarray:
            import cv2

            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise WaymoFormatError("Could not decode camera image (expected JPEG bytes)")
            return bgr[:, :, ::-1].copy()

        return load

    return {int(ts): make_loader(jpeg) for ts, jpeg in zip(table[KEY_TIMESTAMP], table[IMAGE_COLUMN])}


def load_segment(
    data_root: str | Path,
    split: str,
    segment: str,
    camera: str = "FRONT",
    object_types: list[int] | None = None,
    load_images: bool = True,
    max_frames: int | None = None,
    gt_min_box_height_px: float = 0.0,
) -> SequenceData:
    """Load one Waymo segment as a ``SequenceData`` (source = "waymo").

    ``gt_min_box_height_px`` drops labelled boxes smaller than this many pixels (Waymo labels objects
    down to ~4 px, far below what any detector finds); 0 keeps every label.
    """
    calibration = load_calibration(data_root, split, segment, camera)
    poses = load_poses(data_root, split, segment)
    boxes = load_camera_boxes(data_root, split, segment, camera)
    images = _image_loaders(data_root, split, segment, camera) if load_images else {}

    # Frames are defined by the pose timestamps when available (every frame has a pose even
    # if it has no labelled boxes); otherwise by the box timestamps.
    timestamps = sorted(poses) if poses else sorted(set(int(t) for t in boxes[KEY_TIMESTAMP]))
    if max_frames is not None:
        timestamps = timestamps[:max_frames]
    if len(timestamps) < 2:
        raise WaymoFormatError(f"Segment {segment} has fewer than 2 frames")
    intervals_s = np.diff(timestamps) / 1e6
    frame_rate = float(1.0 / np.median(intervals_s))
    t0 = timestamps[0]

    grouped = {int(ts): group for ts, group in boxes.groupby(KEY_TIMESTAMP)}
    inputs, ground_truth = [], []
    for frame_index, ts in enumerate(timestamps):
        inputs.append(SensorFrame(
            frame_index=frame_index, timestamp_s=(ts - t0) / 1e6,
            world_from_vehicle=poses.get(ts), image_loader=images.get(ts),  # type: ignore[arg-type]
        ))
        group = grouped.get(ts)
        if group is not None and object_types:
            group = group[group[BOX_COLUMNS["type"]].isin(object_types)]
        if group is not None and gt_min_box_height_px > 0:
            group = group[group[BOX_COLUMNS["size_y"]] >= gt_min_box_height_px]
        if group is None or group.empty:
            ground_truth.append(GroundTruthFrame(frame_index, [], np.zeros((0, 4)), np.zeros(0, dtype=int)))
            continue
        cx, cy = group[BOX_COLUMNS["center_x"]].to_numpy(), group[BOX_COLUMNS["center_y"]].to_numpy()
        w, h = group[BOX_COLUMNS["size_x"]].to_numpy(), group[BOX_COLUMNS["size_y"]].to_numpy()
        ground_truth.append(GroundTruthFrame(
            frame_index=frame_index,
            object_ids=[str(oid) for oid in group[KEY_CAMERA_OBJECT]],
            boxes=np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1),
            classes=group[BOX_COLUMNS["type"]].to_numpy().astype(int),
        ))

    metadata = {
        "segment": segment, "split": split,
        "frame_interval_s": {"median": float(np.median(intervals_s)), "min": float(intervals_s.min()),
                             "max": float(intervals_s.max())},
        "has_poses": bool(poses), "has_images": bool(images), "gt_min_box_height_px": gt_min_box_height_px,
    }
    sequence = SequenceData(
        name=segment, source="waymo", frame_rate_hz=frame_rate, camera=calibration,
        inputs=inputs, ground_truth=ground_truth, metadata=metadata,
    )
    logger.info(sequence.describe())
    return sequence
