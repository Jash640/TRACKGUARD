"""Static result charts (matplotlib) built from outputs/metrics/evaluation_<source>.json.

Colours follow a validated categorical palette: TRACKGUARD in blue, the
strongest baseline in orange, default ByteTrack in grey; every series is also
direct-labelled so identity never depends on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893"
INK, MUTED, SURFACE = "#0b0b0b", "#898781", "#fcfcfb"
MAIN, STRONG, DEFAULT = "trackguard_full", "bytetrack_3s_buffer_plus_motionguard", "bytetrack_baseline"
VARIANT_COLORS = {MAIN: BLUE, STRONG: ORANGE, DEFAULT: GREY}


def _style(ax, title: str, source: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(f"{title}\n[{source} data]", loc="left", fontsize=11, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def ablation_chart(report: dict, path: Path) -> Path:
    tracking = report["tracking"]
    variants = list(tracking)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric in zip(axes, ("IDF1", "MOTA")):
        values = [tracking[v][metric] for v in variants]
        colors = [VARIANT_COLORS.get(v, "#c9c8c3") for v in variants]
        y = np.arange(len(variants))
        # Dot plot (not bars): the axis does not start at zero, which is only honest for position encodings.
        ax.hlines(y, min(values) - 0.02, values, color="#e6e5e1", linewidth=1)
        ax.scatter(values, y, color=colors, s=70, zorder=3)
        for yi, value in zip(y, values):
            ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [v.replace("_", " ") for v in variants])
        ax.invert_yaxis()
        low = min(values)
        ax.set_xlim(max(0.0, low - 0.08), max(values) + 0.04)
        _style(ax, f"{metric} by variant (higher is better)", report["data_source"])
    return _save(fig, path)


def gap_recovery_chart(report: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    label_offsets = {MAIN: (8, 8), STRONG: (8, -16), DEFAULT: (8, 10)}
    for variant, color in VARIANT_COLORS.items():
        table = report["ghosttrack"][variant]["gap_recovery"]
        buckets = [b for b in table if b != "all"]
        # Buckets without any disappearance (possible on a single real segment) are null in the JSON.
        rates = np.array([np.nan if table[b]["recovery_rate"] is None else table[b]["recovery_rate"] for b in buckets])
        x = np.arange(len(buckets))
        ax.plot(x, rates, color=color, linewidth=2, marker="o", markersize=7)
        finite = np.flatnonzero(np.isfinite(rates))
        anchor = int(finite[finite <= (3 if variant == DEFAULT else 4)].max()) if finite.size else 0
        ax.annotate(variant.replace("_", " "), (x[anchor], rates[anchor]), textcoords="offset points",
                    xytext=label_offsets[variant], fontsize=8, color=INK)
    ax.set_xticks(x, [f"{b} frames" for b in buckets])
    ax.set_ylabel("identity recovered (fraction)", color=INK)
    ax.set_ylim(-0.03, 1.05)
    _style(ax, "Same ID after a disappearance gap", report["data_source"])
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    return _save(fig, path)


def lead_time_chart(report: dict, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    series = [("SwapRadar: lead time before identity switch", report["main"]["swapradar"]["lead_times"], ORANGE)]
    if "premortem" in report["main"]:
        series.append(("PreMortem: lead time before failure", report["main"]["premortem"]["lead_times"], BLUE))
    for ax, (title, values, color) in zip(axes, series):
        bins = np.arange(0.5, 21.5, 1.0)
        ax.hist(values, bins=bins, color=color, rwidth=0.85)
        ax.set_xlabel("frames before the event (10 frames = 1 s)", color=INK)
        ax.set_ylabel("warned events", color=INK)
        if not values:
            ax.text(0.5, 0.5, "no warned events on this data", transform=ax.transAxes, ha="center", color=MUTED)
        ax.text(0.98, 0.92, f"n={len(values)}, median {np.median(values) if values else float('nan'):.0f}",
                transform=ax.transAxes, ha="right", fontsize=9, color=INK)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style(ax, title, report["data_source"])
    axes[-1].text(0.98, 0.84, "lead time is capped by the\nprediction horizon (10 frames)",
                  transform=axes[-1].transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    return _save(fig, path)


def calibration_chart(report: dict, path: Path) -> Path | None:
    premortem = report["main"].get("premortem")
    if not premortem:
        return None
    bins = premortem["calibration"]
    predicted = [b["mean_predicted"] for b in bins]
    observed = [b["observed_rate"] for b in bins]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.62, 0.55, "perfect calibration", rotation=40, fontsize=8, color=MUTED)
    ax.plot(predicted, observed, color=BLUE, linewidth=2, marker="o", markersize=8)
    ax.set_xlabel("predicted failure probability", color=INK)
    ax.set_ylabel("observed failure rate", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, f"PreMortem calibration (Brier {premortem['brier']:.3f})", report["data_source"])
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    return _save(fig, path)


def motionguard_chart(frames: np.ndarray, iou_without: np.ndarray, iou_with: np.ndarray, yaw_deg_s: np.ndarray,
                      source: str, path: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(frames, iou_without, color=GREY, linewidth=2)
    axes[0].plot(frames, iou_with, color=BLUE, linewidth=2)
    axes[0].annotate("with MotionGuard", (frames[-1], iou_with[-1]), xytext=(-110, 10), textcoords="offset points",
                     fontsize=9, color=INK)
    axes[0].annotate("without", (frames[-1], iou_without[-1]), xytext=(-60, -16), textcoords="offset points",
                     fontsize=9, color=INK)
    axes[0].set_ylabel("IoU(prediction, detection)", color=INK)
    _style(axes[0], "MotionGuard: how well the Kalman prediction matches the next detection", source)
    axes[0].grid(axis="y", color="#e6e5e1", linewidth=0.8)
    axes[1].plot(frames, yaw_deg_s, color=ORANGE, linewidth=2)
    axes[1].set_ylabel("ego yaw rate\n(deg/s)", color=INK)
    axes[1].set_xlabel("frame", color=INK)
    _style(axes[1], "", source)
    axes[1].set_title("ego vehicle turning", loc="left", fontsize=10, color=INK)
    return _save(fig, path)


def write_index_html(figures: list[Path], summary_markdown: str, path: Path) -> Path:
    """Very small static page listing the figures and the evaluation summary."""
    import html

    images = "\n".join(f'<figure><img src="{f.name}" alt="{f.stem}"><figcaption>{f.stem}</figcaption></figure>'
                       for f in figures)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>TRACKGUARD results</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;background:#f9f9f7;color:#0b0b0b;margin:0 auto;
max-width:1100px;padding:16px}}
figure{{margin:24px 0}}img{{max-width:100%;border:1px solid #e6e5e1}}pre{{white-space:pre-wrap;background:#fcfcfb;
padding:12px;border:1px solid #e6e5e1;font-size:13px}}</style></head><body>
<h1>TRACKGUARD results</h1>{images}<h2>Evaluation summary</h2><pre>{html.escape(summary_markdown)}</pre>
</body></html>"""
    path.write_text(page, encoding="utf-8")
    return path
