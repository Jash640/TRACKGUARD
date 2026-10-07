"""GhostTrack — keeping an object's identity through temporary disappearance.

Life-cycle of a ghost:
  1. A confirmed track receives no detection -> it becomes a GHOST. Its identity,
     appearance-independent state (position, size, velocity) and covariance are kept.
  2. Every frame the ghost is predicted forward with the Kalman motion model
     (after MotionGuard ego-motion compensation). Its covariance grows, i.e. the
     region where it may reappear widens the longer it is unseen.
  3. After the confirmed tracks have taken their detections, a dedicated
     re-identification stage matches the remaining detections (high AND
     low score: a re-emerging, partly occluded object often has a low score) to
     ghosts using the uncertainty-gated cost in ``reidentification.py``.
  4. Success -> the ghost becomes CONFIRMED again with its ORIGINAL identity
     ("recovered"). Otherwise it expires after ``max_ghost_seconds`` or when its
     prediction leaves the image ("left_view").

Running the re-identification after the active tracks (rather than letting
ghosts compete in the first stage, as ByteTrack does) prevents a ghost with a
large uncertainty region from stealing a detection that belongs to a visible
track — similar in spirit to DeepSORT's matching cascade.

Baseline mode (``enabled=False``) reproduces ByteTrack: lost tracks compete in
the first IoU stage and are deleted after ``track_buffer`` frames. Ghost events
are logged in both modes so the recovery behaviour can be compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trackguard.tracking.association import CueWeights
from trackguard.tracking.track import Track, TrackState
from trackguard.utils.geometry import xyah_to_xyxy

from .reidentification import ghost_cue_weights


@dataclass
class GhostTrackConfig:
    enabled: bool = True
    max_ghost_seconds: float = 3.0
    process_noise_scale: float = 1.0  # extra growth of uncertainty while unobserved
    gate_probability: float = 0.99
    motion_weight: float = 0.7
    size_weight: float = 0.3
    match_threshold: float = 0.3
    use_low_score_detections: bool = True
    ghosts_in_first_stage: bool = True  # also try the tight IoU match (ByteTrack) before re-identification
    remove_outside_image: bool = True
    baseline_track_buffer: int = 30  # ByteTrack's default, specified at 30 FPS

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> GhostTrackConfig:
        return cls(**{key: value for key, value in values.items() if key in cls.__dataclass_fields__})


@dataclass
class GhostEvent:
    track_id: int
    start_frame: int  # first frame the track was a ghost
    end_frame: int  # frame of recovery / expiry
    outcome: str  # "recovered" | "expired" | "left_view" | "open" (still a ghost at sequence end)
    stage: str = ""  # association stage that recovered it

    @property
    def gap_frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass
class GhostManager:
    config: GhostTrackConfig
    frame_rate_hz: float
    image_size: tuple[int, int]
    events: list[GhostEvent] = field(default_factory=list)

    @property
    def max_ghost_frames(self) -> int:
        if self.config.enabled:
            return max(1, int(round(self.config.max_ghost_seconds * self.frame_rate_hz)))
        # ByteTrack: buffer_size = frame_rate / 30 * track_buffer
        return max(1, int(self.frame_rate_hz / 30.0 * self.config.baseline_track_buffer))

    @property
    def dedicated_stage(self) -> bool:
        return self.config.enabled

    @property
    def ghosts_in_first_stage(self) -> bool:
        return (not self.config.enabled) or self.config.ghosts_in_first_stage

    @property
    def prediction_noise_scale(self) -> float:
        return self.config.process_noise_scale if self.config.enabled else 1.0

    def cue_weights(self) -> CueWeights:
        return ghost_cue_weights(self.config.motion_weight, self.config.size_weight, self.config.gate_probability)

    def make_ghost(self, track: Track, frame_index: int) -> None:
        track.state = TrackState.GHOST
        track.ghost_since = frame_index

    def recover(self, track: Track, frame_index: int, stage: str) -> None:
        start = track.ghost_since if track.ghost_since is not None else frame_index
        self.events.append(GhostEvent(track.track_id, start, frame_index, "recovered", stage))
        track.state = TrackState.CONFIRMED
        track.ghost_since = None

    def expire_ghosts(self, ghosts: list[Track], frame_index: int) -> list[Track]:
        """Remove ghosts that are too old or have left the image. Returns the removed tracks."""
        removed = []
        width, height = self.image_size
        for track in ghosts:
            outcome = None
            if frame_index - track.last_update_frame > self.max_ghost_frames:
                outcome = "expired"
            elif self.config.enabled and self.config.remove_outside_image:
                x1, y1, x2, y2 = xyah_to_xyxy(track.mean[:4])
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if not (0 <= cx <= width and 0 <= cy <= height) or track.mean[3] <= 2:
                    outcome = "left_view"
            if outcome:
                start = track.ghost_since if track.ghost_since is not None else frame_index
                self.events.append(GhostEvent(track.track_id, start, frame_index, outcome))
                track.state = TrackState.REMOVED
                removed.append(track)
        return removed

    def close_open_ghosts(self, ghosts: list[Track], frame_index: int) -> None:
        for track in ghosts:
            start = track.ghost_since if track.ghost_since is not None else frame_index
            self.events.append(GhostEvent(track.track_id, start, frame_index, "open"))

    @staticmethod
    def uncertainty_ok(covariance: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(covariance)))
