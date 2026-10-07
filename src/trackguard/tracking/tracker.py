"""The TRACKGUARD multi-object tracker (ByteTrack algorithm + TRACKGUARD hooks).

Per frame (``update``):
  0. MotionGuard registers the ego pose (relative motion since last frame).
  1. Predict every live track with the Kalman filter, then warp it by the ego
     motion (MotionGuard) so the prediction lives in the current camera view.
  2. Split detections into high-score and low-score sets (ByteTrack).
  3. Stage 1  — confirmed tracks (+ ghosts in baseline mode) vs high-score detections.
  4. Stage 2  — still-unmatched confirmed tracks vs low-score detections
                (recovers partly-occluded objects). Unmatched -> GHOST.
  5. Ghost re-identification (GhostTrack only) — ghosts vs leftover detections
     with the uncertainty-gated cost.
  6. Stage 3  — tentative tracks vs leftover high-score detections; a tentative
     track is confirmed after ``min_hits`` matches, otherwise deleted.
  7. Start tentative tracks from leftover confident detections.
  8. Expire ghosts that are too old or have left the image.

The tracker receives only ``SensorFrame`` + ``Detections``: it has no access to
ground truth. Each stage stores an ``AssociationRecord`` (cue matrices, weights,
cost, decisions) that LinkLens uses to explain decisions, and each live track
exposes a ``TrackSnapshot`` of internal signals used by SwapRadar and PreMortem.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from trackguard.data.frame import CameraCalibration, SensorFrame
from trackguard.detection.detector import Detections
from trackguard.ghosttrack.ghost_manager import GhostEvent, GhostManager, GhostTrackConfig
from trackguard.tracking.association import (
    AssociationRecord,
    CueWeights,
    combine_cues,
    compute_cues,
    feasibility_mask,
    linear_assignment,
    match_margin,
)
from trackguard.tracking.ego_motion import MotionGuard, MotionGuardConfig
from trackguard.tracking.motion_model import KalmanFilterXYAH
from trackguard.tracking.track import AssociationInfo, Track, TrackState
from trackguard.utils.geometry import iou_matrix, xyxy_to_xyah


@dataclass
class TrackerConfig:
    high_score_threshold: float = 0.5
    low_score_threshold: float = 0.1
    new_track_threshold: float = 0.6
    match_threshold: float = 0.8
    second_match_threshold: float = 0.5
    tentative_match_threshold: float = 0.7
    min_hits: int = 2
    duplicate_iou: float = 0.85
    association: CueWeights = field(default_factory=CueWeights)
    ghosttrack: GhostTrackConfig = field(default_factory=lambda: GhostTrackConfig(enabled=False))
    motionguard: MotionGuardConfig = field(default_factory=lambda: MotionGuardConfig(enabled=False))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TrackerConfig:
        scalars = {k: v for k, v in values.items() if k in cls.__dataclass_fields__
                   and k not in ("association", "ghosttrack", "motionguard")}
        return cls(
            **scalars,
            association=CueWeights.from_dict(values.get("association", {})),
            ghosttrack=GhostTrackConfig.from_dict(values.get("ghosttrack", {"enabled": False})),
            motionguard=MotionGuardConfig.from_dict(values.get("motionguard", {"enabled": False})),
        )


@dataclass
class TrackOutput:
    track_id: int
    box: np.ndarray  # xyxy
    score: float
    object_class: int


@dataclass
class TrackSnapshot:
    """Tracker-internal state of one live track after a frame's update (no GT)."""

    track_id: int
    state: str
    box: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    projected_covariance: np.ndarray
    object_class: int
    age: int
    hits: int
    frames_since_update: int
    score: float
    association: AssociationInfo
    score_history: list[float]
    height_history: list[float]
    nis_history: list[float]
    margin_history: list[float]
    ego_shift_px: float
    ghost_since: int | None


@dataclass
class FrameOutput:
    frame_index: int
    tracks: list[TrackOutput]  # confirmed tracks updated this frame (what is evaluated)
    snapshots: list[TrackSnapshot]  # all confirmed + ghost tracks (internal state)
    records: list[AssociationRecord]
    num_detections: int
    ego_relative_pose: np.ndarray | None


class TrackGuardTracker:
    def __init__(self, config: TrackerConfig, camera: CameraCalibration, frame_rate_hz: float):
        self.config = config
        self.camera = camera
        self.kalman = KalmanFilterXYAH()
        self.motion_guard = MotionGuard(camera, config.motionguard)
        self.ghosts = GhostManager(config.ghosttrack, frame_rate_hz, (camera.width, camera.height))
        self.tracks: list[Track] = []
        self._next_id = 1
        self._next_tentative_id = -1
        self._first_frame: int | None = None
        self._last_frame_index = 0

    # ------------------------------------------------------------------ helpers
    def _by_state(self, state: TrackState) -> list[Track]:
        return [t for t in self.tracks if t.state == state]

    def _associate(
        self, stage: str, frame_index: int, tracks: list[Track], detections: Detections,
        det_indices: list[int], weights: CueWeights, threshold: float,
    ) -> tuple[AssociationRecord, list[tuple[Track, int, AssociationInfo]]]:
        boxes = detections.boxes[det_indices]
        scores = detections.scores[det_indices]
        cues, mahalanobis_sq = compute_cues(self.kalman, [t.mean for t in tracks], [t.covariance for t in tracks],
                                            boxes)
        feasible = feasibility_mask(weights, mahalanobis_sq, np.array([t.object_class for t in tracks], dtype=int),
                                    detections.classes[det_indices])
        cost = combine_cues(cues, weights, scores, feasible)
        matches, _, _ = linear_assignment(cost, threshold)
        record = AssociationRecord(
            frame_index=frame_index, stage=stage, track_ids=[t.track_id for t in tracks],
            detection_indices=list(det_indices), cues=cues, mahalanobis_sq=mahalanobis_sq, weights=weights,
            detection_scores=scores, feasible=feasible, cost=cost, threshold=threshold, matches=matches,
        )
        results = []
        for row, col in matches:
            info = AssociationInfo(
                cost=float(cost[row, col]), iou=float(1.0 - cues["iou"][row, col]),
                mahalanobis_sq=float(mahalanobis_sq[row, col]), margin=match_margin(cost, row, col),
                num_candidates=int(np.sum(cost[row] <= threshold)), stage=stage,
            )
            results.append((tracks[row], det_indices[col], info))
        return record, results

    def _apply_match(self, track: Track, detections: Detections, det_index: int, info: AssociationInfo,
                     frame_index: int) -> None:
        if track.state == TrackState.GHOST:
            self.ghosts.recover(track, frame_index, info.stage)
        track.update(self.kalman, xyxy_to_xyah(detections.boxes[det_index]), float(detections.scores[det_index]),
                     int(detections.classes[det_index]), frame_index, info)

    def _confirm(self, track: Track) -> None:
        track.state = TrackState.CONFIRMED
        track.track_id = self._next_id
        self._next_id += 1

    # ------------------------------------------------------------------ main step
    def update(self, frame: SensorFrame, detections: Detections) -> FrameOutput:
        frame_index = frame.frame_index
        self._last_frame_index = frame_index
        if self._first_frame is None:
            self._first_frame = frame_index
        records: list[AssociationRecord] = []

        # 0-1. predict + ego-motion compensation
        relative_pose = self.motion_guard.begin_frame(frame.world_from_vehicle)
        for track in self.tracks:
            noise = self.ghosts.prediction_noise_scale if track.state == TrackState.GHOST else 1.0
            track.predict(self.kalman, noise)
            track.ego_shift_px = 0.0
            if relative_pose is not None:
                track.mean, track.covariance, track.ego_shift_px, _ = self.motion_guard.compensate_state(
                    track.mean, track.covariance, relative_pose)

        # 2. split detections
        scores = detections.scores
        high = [i for i in range(len(detections)) if scores[i] >= self.config.high_score_threshold]
        low = [i for i in range(len(detections))
               if self.config.low_score_threshold <= scores[i] < self.config.high_score_threshold]
        weights = self.config.association
        confirmed = self._by_state(TrackState.CONFIRMED)
        ghosts_before = self._by_state(TrackState.GHOST)
        tentative = self._by_state(TrackState.TENTATIVE)

        # 3. stage 1
        pool = confirmed + (ghosts_before if self.ghosts.ghosts_in_first_stage else [])
        record, matched = self._associate("stage1_high", frame_index, pool, detections, high, weights,
                                          self.config.match_threshold)
        records.append(record)
        used_dets: set[int] = set()
        matched_tracks: set[int] = set()
        for track, det_index, info in matched:
            self._apply_match(track, detections, det_index, info, frame_index)
            used_dets.add(det_index)
            matched_tracks.add(id(track))

        # 4. stage 2: remaining confirmed tracks vs low-score detections (ByteTrack: no score fusion)
        remaining_confirmed = [t for t in pool if id(t) not in matched_tracks and t.state == TrackState.CONFIRMED]
        record, matched = self._associate("stage2_low", frame_index, remaining_confirmed, detections, low,
                                          replace(weights, fuse_score=False), self.config.second_match_threshold)
        records.append(record)
        for track, det_index, info in matched:
            self._apply_match(track, detections, det_index, info, frame_index)
            used_dets.add(det_index)
            matched_tracks.add(id(track))
        for track in remaining_confirmed:
            if id(track) not in matched_tracks:
                self.ghosts.make_ghost(track, frame_index)

        # 5. GhostTrack re-identification stage
        unmatched_ghosts = [t for t in ghosts_before if t.state == TrackState.GHOST]
        if self.ghosts.dedicated_stage and unmatched_ghosts:
            candidates = [i for i in high if i not in used_dets]
            if self.ghosts.config.use_low_score_detections:
                candidates += [i for i in low if i not in used_dets]
            record, matched = self._associate("ghost_reid", frame_index, unmatched_ghosts, detections, candidates,
                                              self.ghosts.cue_weights(), self.ghosts.config.match_threshold)
            records.append(record)
            for track, det_index, info in matched:
                self._apply_match(track, detections, det_index, info, frame_index)
                used_dets.add(det_index)

        # 6. stage 3: tentative tracks
        leftover_high = [i for i in high if i not in used_dets]
        record, matched = self._associate("stage3_tentative", frame_index, tentative, detections, leftover_high,
                                          weights, self.config.tentative_match_threshold)
        records.append(record)
        matched_tentative = set()
        for track, det_index, info in matched:
            self._apply_match(track, detections, det_index, info, frame_index)
            used_dets.add(det_index)
            matched_tentative.add(id(track))
            if track.hits >= self.config.min_hits:
                self._confirm(track)
        for track in tentative:
            if id(track) not in matched_tentative:
                track.state = TrackState.REMOVED

        # 7. new tracks
        for det_index in high:
            if det_index in used_dets or scores[det_index] < self.config.new_track_threshold:
                continue
            mean, covariance = self.kalman.initiate(xyxy_to_xyah(detections.boxes[det_index]))
            track = Track(track_id=self._next_tentative_id, mean=mean, covariance=covariance,
                          score=float(scores[det_index]), object_class=int(detections.classes[det_index]),
                          start_frame=frame_index, last_update_frame=frame_index)
            track.score_history.append(track.score)
            track.height_history.append(float(mean[3]))
            self._next_tentative_id -= 1
            if frame_index == self._first_frame:
                self._confirm(track)  # ByteTrack activates tracks immediately in the first frame
            self.tracks.append(track)

        # 8. housekeeping
        self.ghosts.expire_ghosts(self._by_state(TrackState.GHOST), frame_index)
        self._remove_duplicates(frame_index)
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]

        return FrameOutput(
            frame_index=frame_index,
            tracks=[TrackOutput(t.track_id, t.box_xyxy, t.score, t.object_class)
                    for t in self.tracks if t.state == TrackState.CONFIRMED],
            snapshots=[self._snapshot(t, frame_index) for t in self.tracks
                       if t.state in (TrackState.CONFIRMED, TrackState.GHOST)],
            records=records,
            num_detections=len(detections),
            ego_relative_pose=relative_pose,
        )

    def _remove_duplicates(self, frame_index: int) -> None:
        """ByteTrack's remove_duplicate_stracks: a ghost overlapping a confirmed track is the same object."""
        confirmed = self._by_state(TrackState.CONFIRMED)
        ghosts = self._by_state(TrackState.GHOST)
        if not confirmed or not ghosts:
            return
        overlap = iou_matrix(np.array([t.box_xyxy for t in confirmed]), np.array([t.box_xyxy for t in ghosts]))
        for i, j in zip(*np.where(overlap > self.config.duplicate_iou)):
            active, ghost = confirmed[i], ghosts[j]
            if ghost.state == TrackState.REMOVED or active.state == TrackState.REMOVED:
                continue
            if active.age(frame_index) >= ghost.age(frame_index):
                ghost.state = TrackState.REMOVED
                self.ghosts.events.append(GhostEvent(ghost.track_id, ghost.ghost_since or frame_index,
                                                     frame_index, "merged"))
            else:
                active.state = TrackState.REMOVED

    def _snapshot(self, track: Track, frame_index: int) -> TrackSnapshot:
        _, projected_cov = self.kalman.project(track.mean, track.covariance)
        return TrackSnapshot(
            track_id=track.track_id, state=track.state.value, box=track.box_xyxy, mean=track.mean.copy(),
            covariance=track.covariance.copy(), projected_covariance=projected_cov,
            object_class=track.object_class, age=track.age(frame_index),
            hits=track.hits, frames_since_update=track.frames_since_update(frame_index), score=track.score,
            association=copy.copy(track.association), score_history=list(track.score_history),
            height_history=list(track.height_history), nis_history=list(track.nis_history),
            margin_history=list(track.margin_history), ego_shift_px=track.ego_shift_px,
            ghost_since=track.ghost_since,
        )

    def finalize(self) -> list[GhostEvent]:
        """Close ghost episodes still open at the end of the sequence and return all ghost events."""
        self.ghosts.close_open_ghosts(self._by_state(TrackState.GHOST), self._last_frame_index)
        return self.ghosts.events
