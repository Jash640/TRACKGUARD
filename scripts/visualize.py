"""Render the TRACKGUARD demonstration: video, key frames for each feature and result charts.

Outputs (under outputs/):
  videos/demo_<sequence>.mp4                 full annotated sequence
  visualizations/keyframe_*.png              one frame per feature
  visualizations/*.png, index.html           result charts (needs scripts/evaluate.py output)

The data-source label (SYNTHETIC / WAYMO) is burnt into every frame and chart.
Ground truth is used here only to CHOOSE interesting key frames for the demo,
never to produce what is drawn.

Usage:  python scripts/visualize.py [--source synthetic|waymo] [--sequences 48 49] [--no-video]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from trackguard.experiment import ExperimentContext
from trackguard.linklens.decision_explainer import explain_frame
from trackguard.premortem.failure_model import PreMortemModel, PreMortemPredictor
from trackguard.utils.io import load_json
from trackguard.utils.logging import get_logger, setup_logging
from trackguard.visualization import dashboard
from trackguard.visualization.renderer import DemoRenderer, write_video

logger = get_logger("visualize")


def choose_keyframes(result) -> dict[str, int]:
    """Pick one representative frame per feature from the inference result (no GT needed)."""
    outputs = result.outputs
    keyframes = {"normal_tracking": min(30, len(outputs) - 1)}
    reid = [e for e in result.ghost_events if e.outcome == "recovered" and e.gap_frames >= 4]
    if reid:
        event = max(reid, key=lambda e: (e.stage == "ghost_reid", min(e.gap_frames, 15)))
        keyframes["ghost_during_disappearance"] = (event.start_frame + event.end_frame) // 2
        keyframes["ghost_recovered"] = event.end_frame
    heights = [{s.track_id: s.box[3] - s.box[1] for s in output.snapshots} for output in outputs]
    # Prefer warnings on objects large enough to be seen clearly in the demo.
    swap = [(min(heights[a.frame_index].get(a.track_a, 0), heights[a.frame_index].get(a.track_b, 0)), a.frame_index)
            for frame in result.swap_assessments for a in frame if a.level == "HIGH"]
    if swap:
        keyframes["swapradar_warning"] = max(swap)[1]
    if result.premortem_scores and result.premortem_threshold is not None:
        risky = [(p * min(heights[f].get(t, 0), 150), f) for f, scores in enumerate(result.premortem_scores)
                 for t, p in scores.items() if p >= result.premortem_threshold]
        if risky:
            keyframes["premortem_warning"] = max(risky)[1]
    contested = []
    for output in outputs:
        for explanation in explain_frame(output.records):
            if explanation.decisive_cues and explanation.margin is not None:
                contested.append((explanation.margin, output.frame_index))
    if contested:
        keyframes["linklens_explanation"] = min(contested)[1]
    return keyframes


def motionguard_comparison(context: ExperimentContext, sequence, path: Path) -> Path:
    """Mean stage-1 IoU between prediction and matched detection, with vs without ego-motion compensation."""
    def per_frame_iou(variant):
        result = context.run(sequence, variant, with_swapradar=False)
        values = []
        for output in result.outputs:
            ious = [s.association.iou for s in output.snapshots
                    if s.frames_since_update == 0 and s.association.stage == "stage1_high"]
            values.append(np.mean(ious) if ious else np.nan)
        return np.array(values), result

    without, _ = per_frame_iou("bytetrack_3s_buffer")
    with_mg, result = per_frame_iou("bytetrack_3s_buffer_plus_motionguard")
    poses = [o.ego_relative_pose for o in result.outputs]
    yaw = np.array([np.degrees(np.arctan2(p[1, 0], p[0, 0])) * sequence.frame_rate_hz if p is not None else 0.0
                    for p in poses])
    kernel = np.ones(5) / 5  # light smoothing for readability; raw values are noisy per frame
    smooth = lambda v: np.convolve(np.nan_to_num(v, nan=np.nanmean(v)), kernel, mode="same")  # noqa: E731
    frames = np.arange(len(yaw))
    return dashboard.motionguard_chart(frames[2:-2], smooth(without)[2:-2], smooth(with_mg)[2:-2], yaw[2:-2],
                                       sequence.source.upper(), path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None)
    parser.add_argument("--sequences", type=int, nargs="*", default=None,
                        help="synthetic sequence indices (default: first two of the test split)")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--detector", choices=["simulated", "yolo"], default=None, help="override detector type")
    parser.add_argument("--segments", nargs="+", default=None, help="waymo: segment names to render")
    parser.add_argument("--vis-dir-name", default=None,
                        help="sub-folder of outputs/visualizations for key frames/charts (keeps demos from overwriting "
                             "each other); default derives from source/detector/GT filter")
    parser.add_argument("--no-report-charts", action="store_true",
                        help="skip charts built from an evaluation report (use when rendering a segment that the "
                             "default report does not describe)")
    args = parser.parse_args()
    setup_logging()
    context = ExperimentContext.load(source=args.source)
    if args.detector:
        context.dataset["detector"]["type"] = args.detector
    if args.segments:
        context.dataset["waymo"]["segments"] = args.segments
    tag = context.source
    if context.source == "waymo":  # real-data figures go to their own folder; synthetic figures are never overwritten
        tag = f"waymo_{context.dataset['detector']['type']}_gt{int(context.dataset['waymo']['gt_min_box_height_px'])}px"
    out_dir = context.output_dir
    vis_dir = out_dir / "visualizations" / (tag if context.source != "synthetic" else "")
    if args.vis_dir_name:
        vis_dir = out_dir / "visualizations" / args.vis_dir_name
    video_dir = out_dir / "videos"
    vis_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    if context.source == "synthetic":
        indices = args.sequences or list(context.split_indices("test"))[:2]
        cfg = context.dataset["synthetic"]
        from trackguard.data.synthetic import SyntheticConfig, generate_sequence

        sequences = [generate_sequence(cfg["base_seed"] + i, SyntheticConfig.from_dict(cfg)) for i in indices]
    else:
        sequences = context.sequences()[:2]

    model_path = out_dir / "models" / "premortem.joblib"
    model = PreMortemModel.load(model_path) if model_path.exists() else None
    for sequence in sequences:
        size = (sequence.camera.width, sequence.camera.height)
        predictor = PreMortemPredictor(model, size, sequence.frame_rate_hz) if model else None
        result = context.run(sequence, premortem=predictor)
        renderer = DemoRenderer(size, sequence.source, context.detection_source, sequence.frame_rate_hz,
                                premortem_threshold=predictor.threshold if predictor else None,
                                premortem_note="" if sequence.source == "synthetic" else "trained on SYNTHETIC data")
        keyframes = choose_keyframes(result)
        frames = []
        for index, (frame, output) in enumerate(zip(sequence.inputs, result.outputs)):
            image = frame.load_image()
            if image is None:
                image = np.full((size[1], size[0], 3), 60, np.uint8)
            rendered = renderer.render(image, output, result.swap_assessments[index],
                                       result.premortem_scores[index] if result.premortem_scores else {},
                                       result.ghost_events)
            if not args.no_video:
                frames.append(rendered)
            for name, key in keyframes.items():
                if key == index:
                    cv2.imwrite(str(vis_dir / f"keyframe_{sequence.name}_{name}.png"), rendered[:, :, ::-1])
        if frames:
            suffix = "" if sequence.source == "synthetic" else f"_{context.dataset['detector']['type']}"
            video_path = video_dir / f"demo_{sequence.name}{suffix}.mp4"
            write_video(frames, video_path, sequence.frame_rate_hz)
            logger.info("Wrote %s (%d frames)", video_path, len(frames))
        logger.info("Key frames for %s: %s", sequence.name, keyframes)

    figures = []
    turning = [s for s in sequences if s.metadata.get("scenario") == "turning"] or sequences
    if context.source == "synthetic" or turning[0].inputs[0].world_from_vehicle is not None:
        figures.append(motionguard_comparison(context, turning[0], vis_dir / "motionguard_prediction_iou.png"))
    report_path = out_dir / "metrics" / f"evaluation_{tag}.json"
    if args.no_report_charts:
        logger.info("Skipping report-based charts (--no-report-charts).")
    elif report_path.exists():
        report = load_json(report_path)
        figures += [dashboard.ablation_chart(report, vis_dir / "ablation.png"),
                    dashboard.gap_recovery_chart(report, vis_dir / "ghosttrack_gap_recovery.png"),
                    dashboard.lead_time_chart(report, vis_dir / "lead_times.png")]
        calibration = dashboard.calibration_chart(report, vis_dir / "premortem_calibration.png")
        if calibration:
            figures.append(calibration)
        summary = (out_dir / "metrics" / f"summary_{tag}.md").read_text(encoding="utf-8")
        dashboard.write_index_html(figures, summary, vis_dir / "index.html")
    else:
        logger.warning("No %s — run scripts/evaluate.py for the result charts.", report_path)
    logger.info("Figures: %s", [f.name for f in figures])


if __name__ == "__main__":
    main()
