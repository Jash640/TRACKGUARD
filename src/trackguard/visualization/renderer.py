"""Frame renderer for the TRACKGUARD demo video.

Main view (camera image + overlays) and a side panel. What is drawn:
  * confirmed tracks: solid box in the identity's colour + "ID n";
  * GhostTrack: ghosts as dashed grey boxes at the predicted position with the
    95% uncertainty ellipse and the number of frames unseen; a "RECOVERED" tag
    when an identity is reconnected;
  * SwapRadar: a line between the two tracks of a warning pair with its level;
  * PreMortem: "failure risk p" tag under tracks above the warning threshold;
  * LinkLens: the explanation of one association (thick outline in the view,
    full breakdown in the panel);
  * MotionGuard: ego speed / yaw rate and the mean compensation applied.
The data-source label (SYNTHETIC / SAMPLE / WAYMO) is always shown.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from trackguard.ghosttrack.uncertainty import confidence_ellipse, position_covariance
from trackguard.linklens.decision_explainer import AssociationExplanation, explain_frame
from trackguard.tracking.tracker import FrameOutput
from trackguard.visualization.overlays import (
    GHOST,
    INK,
    MUTED,
    PANEL_BG,
    STATUS,
    draw_dashed_box,
    draw_ellipse,
    draw_label,
    draw_text_block,
    track_color,
)

SOURCE_LABELS = {"synthetic": "SYNTHETIC DATA (not Waymo)", "sample": "SAMPLE DATA", "waymo": "WAYMO OPEN DATASET"}


@dataclass
class RenderStyle:
    view_width: int = 1248
    view_height: int = 832
    panel_width: int = 560


class DemoRenderer:
    def __init__(self, image_size: tuple[int, int], source: str, detection_source: str, frame_rate_hz: float,
                 style: RenderStyle | None = None, premortem_threshold: float | None = None,
                 premortem_note: str = ""):
        self.premortem_note = premortem_note
        self.style = style or RenderStyle()
        self.scale = self.style.view_width / image_size[0]
        self.source = source
        self.detection_source = detection_source
        self.frame_rate_hz = frame_rate_hz
        self.premortem_threshold = premortem_threshold
        self._last_explanation: AssociationExplanation | None = None
        self._explanation_age = 0
        self._recovered: dict[int, tuple[int, int]] = {}  # track -> (frame recovered, gap)

    @staticmethod
    def pick_explanation(explanations: list[AssociationExplanation]) -> AssociationExplanation | None:
        """Most informative decision: a ghost reconnection, else the most ambiguous contested one."""
        reid = [e for e in explanations if e.stage == "ghost_reid"]
        if reid:
            return reid[0]
        contested = [e for e in explanations if e.margin is not None and e.margin < 0.3]
        return min(contested, key=lambda e: e.margin or 0.0) if contested else None

    def _s(self, value):
        return np.asarray(value, dtype=float) * self.scale

    def render(self, image: np.ndarray, output: FrameOutput, assessments: list, premortem_scores: dict[int, float],
               ghost_events: list | None = None) -> np.ndarray:
        style = self.style
        view = cv2.resize(image, (style.view_width, style.view_height), interpolation=cv2.INTER_AREA)
        for event in ghost_events or []:
            if event.outcome == "recovered" and event.end_frame == output.frame_index and event.gap_frames >= 3:
                self._recovered[event.track_id] = (output.frame_index, event.gap_frames)

        explanations = explain_frame(output.records)
        chosen = self.pick_explanation(explanations)
        if chosen is not None:
            self._last_explanation, self._explanation_age = chosen, 0
        else:
            self._explanation_age += 1
            if self._explanation_age > 15:
                self._last_explanation = None
        fresh = self._last_explanation is not None and self._explanation_age == 0
        explained_id = self._last_explanation.track_id if fresh and self._last_explanation else None

        snapshots = {s.track_id: s for s in output.snapshots}
        for snapshot in output.snapshots:
            if snapshot.state != "ghost":
                continue
            box = self._s(snapshot.box)
            draw_dashed_box(view, box, GHOST, 2)
            major, minor, angle = confidence_ellipse(position_covariance(snapshot.projected_covariance))
            center = (box[:2] + box[2:]) / 2
            draw_ellipse(view, center, (major * self.scale, minor * self.scale), angle, GHOST, 1)
            draw_label(view, f"ID {snapshot.track_id} GHOST {snapshot.frames_since_update}f",
                       (box[0], box[1] - 2), GHOST, 0.45)

        for track in output.tracks:
            box = self._s(track.box)
            color = track_color(track.track_id)
            thickness = 5 if track.track_id == explained_id else 2
            cv2.rectangle(view, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), color, thickness, cv2.LINE_AA)
            draw_label(view, f"ID {track.track_id}", (box[0], box[1] - 2), color, 0.5)
            if box[3] - box[1] < 25:
                continue  # tiny (far) box: keep only the ID tag to avoid clutter; details are in the panel
            recovered = self._recovered.get(track.track_id)
            if recovered and output.frame_index - recovered[0] < 8:
                draw_label(view, f"RECOVERED after {recovered[1]}f", (box[0], box[3] + 18), STATUS["good"], 0.45)
            probability = premortem_scores.get(track.track_id)
            if (probability is not None and self.premortem_threshold is not None
                    and probability >= self.premortem_threshold):
                offset = 38 if recovered and output.frame_index - recovered[0] < 8 else 18
                draw_label(view, f"failure risk {probability:.2f}", (box[0], box[3] + offset), STATUS["serious"], 0.45,
                           text_color=INK)

        # SwapRadar is drawn last so the warning is never hidden behind boxes.
        warnings = sorted([a for a in assessments if a.is_warning], key=lambda a: -a.risk)
        for assessment in warnings:
            a, b = snapshots.get(assessment.track_a), snapshots.get(assessment.track_b)
            if a is None or b is None:
                continue
            color = STATUS["critical"] if assessment.level == "HIGH" else STATUS["warning"]
            pa = self._s((a.box[:2] + a.box[2:]) / 2).astype(int)
            pb = self._s((b.box[:2] + b.box[2:]) / 2).astype(int)
            cv2.line(view, tuple(pa), tuple(pb), color, 3, cv2.LINE_AA)
            mid = (pa + pb) // 2
            draw_label(view, f"SWAP {assessment.level} {assessment.risk:.2f}", (mid[0] - 50, mid[1] - 8), color, 0.45,
                       text_color=INK)

        draw_label(view, SOURCE_LABELS.get(self.source, self.source.upper()), (10, 30),
                   STATUS["critical"] if self.source == "synthetic" else (42, 120, 214), 0.6)
        panel = self._panel(output, warnings, premortem_scores)
        return np.concatenate([view, panel], axis=1)

    def _panel(self, output: FrameOutput, warnings: list, premortem_scores: dict[int, float]) -> np.ndarray:
        style = self.style
        panel = np.full((style.view_height, style.panel_width, 3), PANEL_BG, dtype=np.uint8)
        width = style.panel_width - 30
        n_ghosts = sum(s.state == "ghost" for s in output.snapshots)
        speed = yaw = 0.0
        if output.ego_relative_pose is not None:
            speed = float(np.linalg.norm(output.ego_relative_pose[:3, 3])) * self.frame_rate_hz
            yaw = float(np.arctan2(output.ego_relative_pose[1, 0], output.ego_relative_pose[0, 0])) * self.frame_rate_hz
        shifts = [s.ego_shift_px for s in output.snapshots]
        lines = [
            ("TRACKGUARD", INK, 0.9),
            (f"frame {output.frame_index}  t={output.frame_index / self.frame_rate_hz:.1f}s", MUTED, 0.5),
            (f"detections: {self.detection_source}", MUTED, 0.42),
            ("", INK, 0.3),
            (f"tracks {len(output.tracks)}   ghosts {n_ghosts}   detections {output.num_detections}", INK, 0.5),
            (f"MotionGuard: ego {speed:.1f} m/s, yaw {np.degrees(yaw):+.1f} deg/s,", INK, 0.45),
            (f"  mean compensation {np.mean(shifts) if shifts else 0:.1f} px/frame", INK, 0.45),
            ("", INK, 0.3), ("SwapRadar", INK, 0.6),
        ]
        lines += [(a.explain(), STATUS["critical"] if a.level == "HIGH" else (160, 110, 0), 0.42)
                  for a in warnings[:3]] or [("no swap warnings", MUTED, 0.42)]
        lines += [("", INK, 0.3), ("PreMortem (ML failure prediction)", INK, 0.6)]
        if self.premortem_note:
            lines.append((f"model {self.premortem_note} - not validated here", MUTED, 0.42))
        if self.premortem_threshold is None:
            lines.append(("model not loaded", MUTED, 0.42))
        else:
            risky = sorted(((p, t) for t, p in premortem_scores.items() if p >= self.premortem_threshold), reverse=True)
            lines += [(f"Track {t}: elevated failure probability {p:.2f}", (180, 80, 40), 0.42) for p, t in risky[:3]]
            if not risky:
                lines.append((f"no track above threshold {self.premortem_threshold:.2f}", MUTED, 0.42))
        lines += [("", INK, 0.3), ("LinkLens (why this link?)", INK, 0.6)]
        if self._last_explanation is None:
            lines.append(("no contested association", MUTED, 0.42))
        else:
            stale = f" (from frame {self._last_explanation.frame_index})" if self._explanation_age else ""
            lines += [(line + (stale if i == 0 else ""), INK if i == 0 else (60, 60, 60), 0.42)
                      for i, line in enumerate(self._last_explanation.summary_lines())]
        draw_text_block(panel, lines, (15, 10), max_width=width)
        return panel


def write_video(frames: list[np.ndarray], path, fps: float) -> None:
    import imageio.v2 as imageio

    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=16) as writer:
        for frame in frames:
            writer.append_data(frame)  # type: ignore[attr-defined]
