"""Low-level OpenCV drawing primitives for the demo overlays (images are RGB)."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (11, 11, 11)
MUTED = (137, 135, 129)
PANEL_BG = (250, 250, 248)
GHOST = (120, 120, 120)
STATUS = {"warning": (250, 178, 25), "serious": (236, 131, 90), "critical": (208, 59, 59), "good": (12, 163, 12)}


def track_color(track_id: int) -> tuple[int, int, int]:
    """Stable, saturated colour per identity (golden-ratio hue spacing)."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_label(image: np.ndarray, text: str, origin: tuple[int, int], color, scale: float = 0.5,
               text_color=(255, 255, 255), thickness: int = 1) -> None:
    """Filled tag with text; ``origin`` is the tag's bottom-left corner."""
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x = int(np.clip(origin[0], 0, max(image.shape[1] - width - 6, 0)))
    y = int(np.clip(origin[1], height + 4, image.shape[0] - baseline - 2))
    cv2.rectangle(image, (x, y - height - 6), (x + width + 6, y + baseline - 2), color, -1)
    cv2.putText(image, text, (x + 3, y - 3), FONT, scale, text_color, thickness, cv2.LINE_AA)


def draw_dashed_box(image: np.ndarray, box: np.ndarray, color, thickness: int = 2, dash: int = 10) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    for start, end in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(end[0] - start[0], end[1] - start[1]))
        for offset in range(0, max(length, 1), dash * 2):
            a = offset / max(length, 1)
            b = min(offset + dash, length) / max(length, 1)
            p = (int(start[0] + (end[0] - start[0]) * a), int(start[1] + (end[1] - start[1]) * a))
            q = (int(start[0] + (end[0] - start[0]) * b), int(start[1] + (end[1] - start[1]) * b))
            cv2.line(image, p, q, color, thickness, cv2.LINE_AA)


def draw_ellipse(image: np.ndarray, center, axes, angle_deg: float, color, thickness: int = 2) -> None:
    axes = (max(int(axes[0]), 1), max(int(axes[1]), 1))
    cv2.ellipse(image, (int(center[0]), int(center[1])), axes, angle_deg, 0, 360, color, thickness, cv2.LINE_AA)


def draw_text_block(image: np.ndarray, lines: list[tuple[str, tuple, float]], origin: tuple[int, int],
                    line_gap: int = 6, max_width: int | None = None) -> int:
    """Draw (text, colour, scale) lines; returns the y after the block."""
    x, y = origin
    for text, color, scale in lines:
        for i, part in enumerate(_wrap(text, scale, max_width) if max_width else [text]):
            (_, height), _ = cv2.getTextSize(part or " ", FONT, scale, 1)
            y += height + line_gap
            cv2.putText(image, part, (x + (12 if i else 0), y), FONT, scale, color, 1 if scale < 0.6 else 2,
                        cv2.LINE_AA)
    return y


def _wrap(text: str, scale: float, max_width: int) -> list[str]:
    """Greedy word wrap so panel text is never cut off."""
    lines, current = [], ""
    for word in text.split(" "):
        candidate = f"{current} {word}".strip()
        if current and cv2.getTextSize(candidate, FONT, scale, 1)[0][0] > max_width - 12:
            lines.append(current)
            current = word
        else:
            current = candidate
    return [*lines, current]
