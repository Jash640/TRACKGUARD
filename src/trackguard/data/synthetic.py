"""Synthetic driving sequences with the same structure as Waymo data.

Why synthetic data?  The Waymo Open Dataset requires a licence agreement and an
authenticated download, so the whole pipeline is first developed and tested on
a small, fully controlled 3D world. The generator produces exactly the
structures the Waymo loader produces (``SequenceData`` with ego poses, a camera
calibration and 2D ground-truth boxes), so every downstream module runs
unchanged on either source. All synthetic results are labelled SYNTHETIC.

The world:
  * a road defined by a centreline with an optional curve, expressed in path
    coordinates (s = distance along the road, d = lateral offset, left positive);
  * an ego vehicle driving along the centreline (speed profile depends on the
    scenario), carrying a forward camera mounted like Waymo's FRONT camera;
  * parked cars, lead/oncoming vehicles, cyclists, pedestrians walking along
    sidewalks (some in side-by-side groups) and pedestrians crossing the road.

Per frame every object's 3D box is projected into the image. Occlusion is
computed by painting boxes nearest-first onto a coarse raster, which gives the
fraction of each box that is still visible. This creates the situations
TRACKGUARD is about: objects disappearing behind parked cars or each other,
pedestrians crossing paths, and apparent motion of static objects caused by
the ego vehicle moving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from trackguard.data.annotations import GroundTruthFrame, ObjectClass
from trackguard.data.frame import CameraCalibration, SensorFrame, SequenceData
from trackguard.utils.geometry import apply_transform, invert_transform, make_transform, yaw_rotation

SCENARIOS = ("urban_drive", "crosswalk", "turning")

_CLASS_SIZES = {  # (length, width, height) ranges in metres
    ObjectClass.VEHICLE: ((4.2, 5.0), (1.8, 2.0), (1.45, 1.8)),
    ObjectClass.PEDESTRIAN: ((0.5, 0.7), (0.5, 0.7), (1.55, 1.9)),
    ObjectClass.CYCLIST: ((1.7, 1.9), (0.6, 0.7), (1.6, 1.8)),
}


@dataclass
class SyntheticConfig:
    num_frames: int = 200
    frame_rate_hz: float = 10.0
    image_width: int = 1920
    image_height: int = 1280
    focal_px: float = 2050.0  # close to Waymo FRONT camera intrinsics
    camera_height_m: float = 2.1
    camera_forward_m: float = 1.5
    min_visibility_for_gt: float = 0.3
    min_box_height_px: float = 12.0
    min_in_image_fraction: float = 0.3
    occlusion_raster_scale: int = 8
    scenario: str | None = None  # None -> cycles through SCENARIOS by seed (balanced mix)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SyntheticConfig:
        known = {key: value for key, value in values.items() if key in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class _Keyframe:
    t: float
    s: float
    d: float


@dataclass
class _WorldObject:
    object_id: str
    object_class: ObjectClass
    size: tuple[float, float, float]
    keyframes: list[_Keyframe]
    sway_amplitude: float = 0.0
    sway_phase: float = 0.0
    tags: list[str] = field(default_factory=list)

    def path_state(self, t: float) -> tuple[float, float, float, float]:
        """(s, d, ds/dt, dd/dt) by linear interpolation; constant extrapolation outside keyframes."""
        times = np.array([k.t for k in self.keyframes])
        s_values = np.array([k.s for k in self.keyframes])
        d_values = np.array([k.d for k in self.keyframes])
        s = float(np.interp(t, times, s_values))
        d = float(np.interp(t, times, d_values))
        index = int(np.clip(np.searchsorted(times, t) - 1, 0, max(len(times) - 2, 0)))
        if len(times) > 1 and times[0] <= t <= times[-1]:
            dt = max(times[index + 1] - times[index], 1e-6)
            ds_dt = (s_values[index + 1] - s_values[index]) / dt
            dd_dt = (d_values[index + 1] - d_values[index]) / dt
        else:
            ds_dt = dd_dt = 0.0
        if self.sway_amplitude:
            d += self.sway_amplitude * np.sin(2.0 * np.pi * 0.9 * t + self.sway_phase)
        return s, d, ds_dt, dd_dt


class _Road:
    """Road centreline sampled every ``step`` metres, with heading from a curvature profile."""

    def __init__(self, length: float, curvature_profile: list[tuple[float, float, float]], step: float = 0.25):
        self.step = step
        self.s = np.arange(0.0, length + step, step)
        curvature = np.zeros_like(self.s)
        for start, end, kappa in curvature_profile:
            curvature[(self.s >= start) & (self.s < end)] = kappa
        self.heading = np.concatenate([[0.0], np.cumsum(curvature[:-1] * step)])
        self.x = np.concatenate([[0.0], np.cumsum(np.cos(self.heading[:-1]) * step)])
        self.y = np.concatenate([[0.0], np.cumsum(np.sin(self.heading[:-1]) * step)])

    def pose(self, s: float) -> tuple[np.ndarray, float]:
        x = float(np.interp(s, self.s, self.x))
        y = float(np.interp(s, self.s, self.y))
        heading = float(np.interp(s, self.s, self.heading))
        return np.array([x, y]), heading

    def to_world(self, s: float, d: float) -> tuple[np.ndarray, float]:
        centre, heading = self.pose(s)
        left_normal = np.array([-np.sin(heading), np.cos(heading)])
        return centre + d * left_normal, heading


def make_front_camera(config: SyntheticConfig) -> CameraCalibration:
    """A forward-looking pinhole camera in Waymo convention (x forward, y left, z up)."""
    extrinsic = make_transform(np.eye(3), np.array([config.camera_forward_m, 0.0, config.camera_height_m]))
    return CameraCalibration(
        f_u=config.focal_px,
        f_v=config.focal_px,
        c_u=config.image_width / 2.0,
        c_v=config.image_height / 2.0,
        vehicle_from_camera=extrinsic,
        width=config.image_width,
        height=config.image_height,
        name="FRONT",
    )


def _box_corners(center: np.ndarray, size: tuple[float, float, float], heading: float) -> np.ndarray:
    length, width, height = size
    xs = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * length / 2
    ys = np.array([1, -1, 1, -1, 1, -1, 1, -1]) * width / 2
    zs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * height / 2
    corners = np.stack([xs, ys, zs], axis=1) @ yaw_rotation(heading).T
    return corners + center


class _ScenarioBuilder:
    """Randomly populates the world for one scenario type."""

    def __init__(self, rng: np.random.Generator, duration: float):
        self.rng = rng
        self.duration = duration
        self.objects: list[_WorldObject] = []

    def _size(self, object_class: ObjectClass) -> tuple[float, float, float]:
        ranges = _CLASS_SIZES[object_class]
        length, width, height = (float(self.rng.uniform(*r)) for r in ranges)
        return (length, width, height)

    def add(self, object_class: ObjectClass, keyframes: list[_Keyframe], tag: str, sway: float = 0.0) -> None:
        object_id = f"{object_class.name.lower()}_{len(self.objects):03d}"
        self.objects.append(
            _WorldObject(
                object_id=object_id,
                object_class=object_class,
                size=self._size(object_class),
                keyframes=keyframes,
                sway_amplitude=sway,
                sway_phase=float(self.rng.uniform(0, 2 * np.pi)),
                tags=[tag],
            )
        )

    def straight_mover(self, object_class: ObjectClass, s0: float, d: float, speed: float, tag: str,
                       sway: float = 0.0) -> None:
        keyframes = [_Keyframe(0.0, s0, d), _Keyframe(self.duration, s0 + speed * self.duration, d)]
        self.add(object_class, keyframes, tag, sway)

    def parked_cars(self, s_start: float, s_end: float, d: float, gap: tuple[float, float]) -> None:
        s = s_start + float(self.rng.uniform(0, gap[1]))
        while s < s_end:
            if self.rng.random() < 0.8:
                self.straight_mover(ObjectClass.VEHICLE, s, d + float(self.rng.normal(0, 0.15)), 0.0, "parked")
            s += float(self.rng.uniform(*gap))

    def sidewalk_pedestrians(self, s_start: float, s_end: float, count: int, group_probability: float) -> None:
        for _ in range(count):
            side = self.rng.choice([-1.0, 1.0])
            d = side * float(self.rng.uniform(5.6, 7.4)) + (2.6 if side > 0 else 0.0)
            s0 = float(self.rng.uniform(s_start, s_end))
            speed = float(self.rng.uniform(1.0, 1.7)) * self.rng.choice([-1.0, 1.0])
            members = int(self.rng.integers(2, 4)) if self.rng.random() < group_probability else 1
            for member in range(members):
                # Side-by-side walkers share speed and direction: hard to tell apart.
                self.straight_mover(
                    ObjectClass.PEDESTRIAN, s0 + float(self.rng.normal(0, 0.3)), d - side * 0.75 * member,
                    speed + float(self.rng.normal(0, 0.05)), "sidewalk_group" if members > 1 else "sidewalk",
                    sway=0.05,
                )

    def crossing_pedestrians(self, s_cross: float, start_times: list[float]) -> None:
        for start in start_times:
            direction = self.rng.choice([-1.0, 1.0])
            d_from, d_to = (-7.0, 10.0) if direction > 0 else (10.0, -7.0)
            speed = float(self.rng.uniform(1.1, 1.8))
            s = s_cross + float(self.rng.uniform(-2.0, 2.0))
            end = start + abs(d_to - d_from) / speed
            keyframes = [_Keyframe(start, s, d_from), _Keyframe(end, s + float(self.rng.normal(0, 0.5)), d_to)]
            if start > 0:  # wait on the kerb before crossing
                keyframes.insert(0, _Keyframe(0.0, s, d_from))
            self.add(ObjectClass.PEDESTRIAN, keyframes, "crossing", sway=0.04)


def _ego_speed_profile(scenario: str, rng: np.random.Generator, times: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ego arc-length s(t) and the crosswalk position (crosswalk scenario only)."""
    dt = times[1] - times[0] if len(times) > 1 else 0.1
    if scenario == "crosswalk":
        v0 = float(rng.uniform(5.0, 7.0))
        stop_distance = float(rng.uniform(22.0, 30.0))
        deceleration = v0 ** 2 / (2 * stop_distance)
        stop_time = v0 / deceleration
        wait = float(rng.uniform(4.0, 7.0))
        speeds = np.where(
            times < stop_time, v0 - deceleration * times,
            np.where(times < stop_time + wait, 0.0, np.minimum(1.2 * (times - stop_time - wait), 8.0)),
        )
        crosswalk_s = stop_distance + 9.0
    else:
        base = float(rng.uniform(6.0, 10.0))
        speeds = base + 0.6 * np.sin(2 * np.pi * times / float(rng.uniform(8, 15)))
        crosswalk_s = float("nan")
    s = np.concatenate([[0.0], np.cumsum(np.maximum(speeds, 0.0)[:-1] * dt)])
    return s, crosswalk_s


def generate_sequence(seed: int, config: SyntheticConfig | None = None) -> SequenceData:
    """Generate one synthetic driving sequence (deterministic for a given seed)."""
    config = config or SyntheticConfig()
    rng = np.random.default_rng(seed)
    scenario = config.scenario or SCENARIOS[seed % len(SCENARIOS)]
    times = np.arange(config.num_frames) / config.frame_rate_hz
    duration = float(times[-1]) if len(times) else 0.0

    ego_s, crosswalk_s = _ego_speed_profile(scenario, rng, times)
    road_length = float(ego_s[-1]) + 160.0
    curvature: list[tuple[float, float, float]] = []
    if scenario == "turning":
        start = float(rng.uniform(25, 60))
        radius = float(rng.uniform(35, 60)) * rng.choice([-1.0, 1.0])
        curvature.append((start, start + float(rng.uniform(35, 60)), 1.0 / radius))
    elif scenario == "urban_drive" and rng.random() < 0.4:
        start = float(rng.uniform(30, 90))
        curvature.append((start, start + 40.0, 1.0 / (float(rng.uniform(80, 150)) * rng.choice([-1.0, 1.0]))))
    road = _Road(road_length, curvature)

    builder = _ScenarioBuilder(rng, duration)
    s_end = road_length - 5
    builder.parked_cars(5.0, s_end, -3.4, (6.0, 16.0))
    builder.parked_cars(5.0, s_end, 7.0, (8.0, 22.0))
    if scenario == "crosswalk":
        n_cross = int(rng.integers(6, 11))
        builder.crossing_pedestrians(crosswalk_s, sorted(rng.uniform(0.0, duration * 0.8, n_cross).tolist()))
        builder.sidewalk_pedestrians(crosswalk_s - 25, crosswalk_s + 30, int(rng.integers(3, 7)), 0.5)
        for _ in range(int(rng.integers(1, 3))):
            builder.straight_mover(ObjectClass.VEHICLE, crosswalk_s + float(rng.uniform(40, 90)), 3.5,
                                   -float(rng.uniform(6, 10)), "oncoming")
    else:
        ego_speed = float(np.mean(np.diff(ego_s))) * config.frame_rate_hz
        builder.straight_mover(ObjectClass.VEHICLE, float(rng.uniform(18, 30)), float(rng.normal(0, 0.1)),
                               ego_speed + float(rng.normal(0, 0.8)), "lead")
        for _ in range(int(rng.integers(2, 5))):
            builder.straight_mover(ObjectClass.VEHICLE, float(rng.uniform(60, road_length)), 3.5,
                                   -float(rng.uniform(7, 12)), "oncoming")
        for _ in range(int(rng.integers(0, 3))):
            builder.straight_mover(ObjectClass.CYCLIST, float(rng.uniform(10, 60)), -2.0,
                                   float(rng.uniform(3.5, 6.0)), "cyclist", sway=0.05)
        builder.sidewalk_pedestrians(10.0, float(ego_s[-1]) + 70.0, int(rng.integers(8, 15)), 0.45)
        if rng.random() < 0.6:
            jaywalk_s = float(ego_s[int(len(ego_s) * rng.uniform(0.3, 0.6))]) + 45.0
            builder.crossing_pedestrians(jaywalk_s, sorted(rng.uniform(0.0, duration * 0.5, 2).tolist()))

    camera = make_front_camera(config)
    camera_from_vehicle = camera.camera_from_vehicle
    inputs: list[SensorFrame] = []
    ground_truth: list[GroundTruthFrame] = []
    render_cache: list[list[tuple[float, np.ndarray, int]]] = []

    for frame_index, t in enumerate(times):
        ego_xy, ego_yaw = road.pose(float(ego_s[frame_index]))
        world_from_vehicle = make_transform(yaw_rotation(ego_yaw), np.array([ego_xy[0], ego_xy[1], 0.0]))
        vehicle_from_world = invert_transform(world_from_vehicle)

        candidates = []
        for obj in builder.objects:
            s, d, ds_dt, dd_dt = obj.path_state(float(t))
            position, road_heading = road.to_world(s, d)
            heading = road_heading + (np.arctan2(dd_dt, ds_dt) if abs(ds_dt) + abs(dd_dt) > 1e-3 else 0.0)
            center = np.array([position[0], position[1], obj.size[2] / 2.0])
            corners_vehicle = apply_transform(vehicle_from_world, _box_corners(center, obj.size, heading))
            corners_camera = apply_transform(camera_from_vehicle, corners_vehicle)
            if np.any(corners_camera[:, 0] < 0.5):
                continue  # (partly) behind the image plane: not visible in the front camera
            pixels, _ = camera.project_vehicle_points(corners_vehicle)
            full_box = np.array([pixels[:, 0].min(), pixels[:, 1].min(), pixels[:, 0].max(), pixels[:, 1].max()])
            clipped = np.array([
                max(full_box[0], 0.0), max(full_box[1], 0.0),
                min(full_box[2], config.image_width), min(full_box[3], config.image_height),
            ])
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            full_area = (full_box[2] - full_box[0]) * (full_box[3] - full_box[1])
            in_image = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1]) / max(full_area, 1e-9)
            depth = float(np.mean(corners_camera[:, 0]))
            candidates.append((depth, obj, clipped, in_image))

        candidates.sort(key=lambda item: item[0])
        visibilities = _occlusion_visibility([c[2] for c in candidates], config)

        ids, boxes, classes, visibility = [], [], [], []
        frame_render = []
        for (depth, obj, box, in_image), visible in zip(candidates, visibilities):
            frame_render.append((depth, box, int(obj.object_class)))
            if (visible >= config.min_visibility_for_gt and box[3] - box[1] >= config.min_box_height_px
                    and in_image >= config.min_in_image_fraction):
                ids.append(obj.object_id)
                boxes.append(box)
                classes.append(int(obj.object_class))
                visibility.append(visible)
        ground_truth.append(GroundTruthFrame(
            frame_index=frame_index, object_ids=ids, boxes=np.array(boxes).reshape(-1, 4),
            classes=np.array(classes, dtype=int), visibility=np.array(visibility),
        ))
        render_cache.append(frame_render)
        inputs.append(SensorFrame(
            frame_index=frame_index,
            timestamp_s=float(t),
            world_from_vehicle=world_from_vehicle,
            image_loader=_make_image_loader(frame_render, camera, road, world_from_vehicle),
        ))

    metadata = {
        "seed": seed,
        "scenario": scenario,
        "num_world_objects": len(builder.objects),
        "object_tags": {obj.object_id: obj.tags for obj in builder.objects},
        "note": "SYNTHETIC data generated by trackguard.data.synthetic — not Waymo data.",
    }
    return SequenceData(
        name=f"synthetic_{scenario}_seed{seed}",
        source="synthetic",
        frame_rate_hz=config.frame_rate_hz,
        camera=camera,
        inputs=inputs,
        ground_truth=ground_truth,
        metadata=metadata,
    )


def _occlusion_visibility(boxes_near_to_far: list[np.ndarray], config: SyntheticConfig) -> list[float]:
    """Fraction of each box not covered by nearer boxes (boxes treated as opaque rectangles)."""
    scale = config.occlusion_raster_scale
    covered = np.zeros((config.image_height // scale + 1, config.image_width // scale + 1), dtype=bool)
    visibilities = []
    for box in boxes_near_to_far:
        x1, y1 = int(box[0] // scale), int(box[1] // scale)
        x2, y2 = max(int(np.ceil(box[2] / scale)), x1 + 1), max(int(np.ceil(box[3] / scale)), y1 + 1)
        region = covered[y1:y2, x1:x2]
        visibilities.append(float(1.0 - region.mean()) if region.size else 0.0)
        covered[y1:y2, x1:x2] = True
    return visibilities


_RENDER_COLORS = {  # BGR-free RGB colours for the schematic image
    int(ObjectClass.VEHICLE): (70, 110, 160),
    int(ObjectClass.PEDESTRIAN): (190, 120, 70),
    int(ObjectClass.CYCLIST): (120, 160, 80),
}


def _make_image_loader(frame_render, camera: CameraCalibration, road: _Road, world_from_vehicle: np.ndarray):
    """Lazily render a schematic RGB 'camera image' of the synthetic scene (for visualisation only)."""

    def render() -> np.ndarray:
        image = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
        image[:] = (205, 215, 225)
        vehicle_from_world = invert_transform(world_from_vehicle)
        ego_s = _closest_s(road, world_from_vehicle[:2, 3])
        s_values = np.arange(ego_s + 2.0, ego_s + 150.0, 1.0)
        image[int(camera.c_v):] = (150, 150, 150)
        for d_value, colour, thickness in ((-1.75, (235, 235, 235), 3), (1.75, (230, 200, 60), 3),
                                           (5.25, (235, 235, 235), 3), (-5.0, (120, 120, 120), 2),
                                           (8.0, (120, 120, 120), 2)):
            points = np.array([np.append(road.to_world(s, d_value)[0], 0.0) for s in s_values])
            pixels, depth = camera.project_vehicle_points(apply_transform(vehicle_from_world, points))
            valid = (depth > 1.0) & np.isfinite(pixels).all(axis=1)
            if valid.sum() > 1:
                cv2.polylines(image, [pixels[valid].astype(np.int32)], False, colour, thickness, cv2.LINE_AA)
        for _, box, object_class in sorted(frame_render, key=lambda item: -item[0]):  # far to near
            x1, y1, x2, y2 = box.astype(int)
            colour = _RENDER_COLORS.get(object_class, (128, 128, 128))
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, -1)
            cv2.rectangle(image, (x1, y1), (x2, y2), (40, 40, 40), 2)
        return image

    return render


def _closest_s(road: _Road, xy: np.ndarray) -> float:
    index = int(np.argmin((road.x - xy[0]) ** 2 + (road.y - xy[1]) ** 2))
    return float(road.s[index])


def generate_dataset(num_sequences: int, base_seed: int, config: SyntheticConfig | None = None) -> list[SequenceData]:
    return [generate_sequence(base_seed + index, config) for index in range(num_sequences)]
