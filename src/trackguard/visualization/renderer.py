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

from trackguard.data.annotations import ObjectClass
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

# Display names for the class the TRACKER holds at inference time (the detector's class, in the Waymo
# BoxType taxonomy). VEHICLE is deliberately not shown as "CAR": it merges car, truck, bus and motorcycle.
DISPLAY_CLASS = {int(ObjectClass.VEHICLE): "VEHICLE", int(ObjectClass.PEDESTRIAN): "PEDESTRIAN",
                 int(ObjectClass.CYCLIST): "CYCLIST", int(ObjectClass.SIGN): "SIGN"}
HUD_CLASSES = ((int(ObjectClass.VEHICLE), "Vehicles"), (int(ObjectClass.PEDESTRIAN), "Pedestrians"),
               (int(ObjectClass.CYCLIST), "Cyclists"))


def track_label(object_class: int, track_id: int) -> str:
    """'VEHICLE #17': object type (inference-time class) + persistent tracker identity."""
    return f"{DISPLAY_CLASS.get(int(object_class), 'OBJECT')} #{track_id}"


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
            draw_label(view, f"{track_label(snapshot.object_class, snapshot.track_id)} • GHOST "
                              f"{snapshot.frames_since_update}f",
                       (box[0], box[1] - 2), GHOST, 0.45)

        for track in output.tracks:
            box = self._s(track.box)
            color = track_color(track.track_id)
            thickness = 5 if track.track_id == explained_id else 2
            cv2.rectangle(view, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), color, thickness, cv2.LINE_AA)
            draw_label(view, track_label(track.object_class, track.track_id), (box[0], box[1] - 2), color, 0.5)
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
            draw_label(view, f"POSSIBLE ID CONFUSION ({assessment.level} {assessment.risk:.2f})",
                       (mid[0] - 90, mid[1] - 8), color, 0.45, text_color=INK)

        draw_label(view, SOURCE_LABELS.get(self.source, self.source.upper()), (10, 30),
                   STATUS["critical"] if self.source == "synthetic" else (42, 120, 214), 0.6)
        self._draw_live_counts(view, output)
        panel = self._panel(output, warnings, premortem_scores, snapshots)
        return np.concatenate([view, panel], axis=1)

    @staticmethod
    def _draw_live_counts(view: np.ndarray, output: FrameOutput) -> None:
        """Top-right HUD: objects tracked IN THIS FRAME (confirmed tracks output now), by inference-time class.

        Counts are per frame, not cumulative unique identities; ghosts (currently unseen) are listed separately.
        """
        counts: dict[int, int] = {}
        for track in output.tracks:
            counts[int(track.object_class)] = counts.get(int(track.object_class), 0) + 1
        shown = {cls for cls, _ in HUD_CLASSES}
        rows = [(name, counts.get(cls, 0)) for cls, name in HUD_CLASSES]
        other = sum(n for cls, n in counts.items() if cls not in shown)
        if other:
            rows.append(("Other", other))
        n_ghosts = sum(s.state == "ghost" for s in output.snapshots)
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.52
        lines = [("LIVE TRACKS (this frame)", 0.5, (255, 255, 255))]
        lines += [(f"{name}: {n}", scale, (235, 235, 235)) for name, n in rows]
        lines += [(f"Active tracks: {len(output.tracks)}", scale, (255, 255, 255)),
                  (f"Ghosts (unseen): {n_ghosts}", 0.45, (190, 190, 190))]
        width = max(cv2.getTextSize(t, font, s, 1)[0][0] for t, s, _ in lines) + 24
        line_height = 24
        x2, y1 = view.shape[1] - 12, 12
        x1, y2 = x2 - width, y1 + 14 + line_height * len(lines)
        # Dark translucent backing keeps the text readable on bright sky and dark road alike.
        region = view[y1:y2, x1:x2]
        view[y1:y2, x1:x2] = (region * 0.35 + np.array([20, 20, 24]) * 0.65).astype(np.uint8)
        y = y1 + 8
        for i, (text, s, colour) in enumerate(lines):
            y += line_height
            cv2.putText(view, text, (x1 + 12, y - 6), font, s, colour, 1, cv2.LINE_AA)
            if i == 0:
                cv2.line(view, (x1 + 12, y + 2), (x2 - 12, y + 2), (120, 120, 120), 1, cv2.LINE_AA)
            if text.startswith("Active tracks"):
                cv2.line(view, (x1 + 12, y - line_height + 4), (x2 - 12, y - line_height + 4), (90, 90, 90), 1)

    def _panel(self, output: FrameOutput, warnings: list, premortem_scores: dict[int, float],
               snapshots: dict | None = None) -> np.ndarray:
        snapshots = snapshots or {}

        def name(track_id: int) -> str:
            snapshot = snapshots.get(track_id)
            return track_label(snapshot.object_class, track_id) if snapshot is not None else f"Track {track_id}"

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
        for a in warnings[:3]:
            colour = STATUS["critical"] if a.level == "HIGH" else (160, 110, 0)
            reasons = a.explain().split(" — ", 1)[1] if " — " in a.explain() else ""
            lines.append((f"POSSIBLE ID CONFUSION: {name(a.track_a)} ↔ {name(a.track_b)}", colour, 0.42))
            lines.append((f"  swap risk {a.level} {a.risk:.2f}" + (f" — {reasons}" if reasons else ""), colour, 0.42))
        if not warnings:
            lines.append(("no swap warnings", MUTED, 0.42))
        lines += [("", INK, 0.3), ("PreMortem (ML failure prediction)", INK, 0.6)]
        if self.premortem_note:
            lines.append((f"model {self.premortem_note} - not validated here", MUTED, 0.42))
        if self.premortem_threshold is None:
            lines.append(("model not loaded", MUTED, 0.42))
        else:
            risky = sorted(((p, t) for t, p in premortem_scores.items() if p >= self.premortem_threshold), reverse=True)
            lines += [(f"{name(t)}: elevated failure probability {p:.2f}", (180, 80, 40), 0.42)
                      for p, t in risky[:3]]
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
