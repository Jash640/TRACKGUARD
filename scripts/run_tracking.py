"""Run TRACKGUARD on one sequence and export the results.

Writes to outputs/tracks/:
  <name>.txt           tracks in MOT Challenge format: frame,id,x,y,w,h,score,-1,-1,-1 (frame is 1-based)
  <name>_events.json   GhostTrack events, SwapRadar warnings, PreMortem warnings (all from inference only)
Prints tracking metrics when ground truth is available (evaluation happens after inference).

Usage:
  python scripts/run_tracking.py --index 48                       # synthetic sequence 48
  python scripts/run_tracking.py --source waymo --segment <name>  # a local Waymo v2 segment
  python scripts/run_tracking.py --index 48 --variant bytetrack_baseline
"""

from __future__ import annotations

import argparse

from trackguard.evaluation.ground_truth import match_sequence
from trackguard.evaluation.metrics import compute_counts
from trackguard.experiment import ExperimentContext
from trackguard.premortem.failure_model import PreMortemModel, PreMortemPredictor
from trackguard.utils.io import ensure_dir, save_json
from trackguard.utils.logging import get_logger, setup_logging

logger = get_logger("run_tracking")


def load_sequence(context: ExperimentContext, index: int, segment: str | None):
    if context.source == "sample":
        return context.sequences()[0]
    if context.source == "synthetic":
        from trackguard.data.synthetic import SyntheticConfig, generate_sequence

        cfg = context.dataset["synthetic"]
        return generate_sequence(cfg["base_seed"] + index, SyntheticConfig.from_dict(cfg))
    from trackguard.data import waymo_loader
    from trackguard.utils.config import resolve_path

    cfg = context.dataset["waymo"]
    cfg["data_root"] = str(resolve_path(cfg["data_root"]))
    segments = waymo_loader.find_segments(cfg["data_root"], cfg["split"])
    name = segment or (segments[index] if index < len(segments) else (segments[0] if segments else None))
    if name is None:
        raise SystemExit(f"No Waymo segment found under {cfg['data_root']}/{cfg['split']}. See data/README.md.")
    return waymo_loader.load_segment(cfg["data_root"], cfg["split"], name, cfg.get("camera", "FRONT"),
                                     cfg.get("object_types"), cfg.get("load_images", True), cfg.get("max_frames"),
                                     cfg.get("gt_min_box_height_px", 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None)
    parser.add_argument("--index", type=int, default=48)
    parser.add_argument("--segment", default=None)
    parser.add_argument("--variant", default=None, help="variant from configs/experiment.yaml (default: main)")
    args = parser.parse_args()
    setup_logging()
    context = ExperimentContext.load(source=args.source)
    sequence = load_sequence(context, args.index, args.segment)
    logger.info(sequence.describe())

    model_path = context.output_dir / "models" / "premortem.joblib"
    predictor = None
    if model_path.exists():
        predictor = PreMortemPredictor(PreMortemModel.load(model_path), (sequence.camera.width, sequence.camera.height),
                                       sequence.frame_rate_hz)
    else:
        logger.warning("PreMortem model not found (%s); run scripts/train_premortem.py.", model_path)
    result = context.run(sequence, args.variant, premortem=predictor)

    out_dir = ensure_dir(context.output_dir / "tracks")
    with open(out_dir / f"{sequence.name}.txt", "w", encoding="utf-8") as handle:
        for output in result.outputs:
            for track in output.tracks:
                x1, y1, x2, y2 = track.box
                handle.write(f"{output.frame_index + 1},{track.track_id},{x1:.1f},{y1:.1f},{x2 - x1:.1f},"
                             f"{y2 - y1:.1f},{track.score:.3f},-1,-1,-1\n")
    threshold = result.premortem_threshold
    events = {
        "data_source": sequence.source.upper(), "detection_source": result.detection_source,
        "ghost_events": [vars(e) | {"gap_frames": e.gap_frames} for e in result.ghost_events],
        "swap_warnings": [{"frame": a.frame_index, "tracks": [a.track_a, a.track_b], "risk": a.risk,
                           "level": a.level, "explanation": a.explain()}
                          for frame in result.swap_assessments for a in frame if a.is_warning],
        "premortem_warnings": [{"frame": f, "track": t, "probability": p}
                               for f, scores in enumerate(result.premortem_scores) for t, p in scores.items()
                               if threshold is not None and p >= threshold],
    }
    save_json(events, out_dir / f"{sequence.name}_events.json")
    logger.info("Tracks: %s  |  ghost recoveries %d, swap warnings %d, PreMortem warnings %d",
                out_dir / f"{sequence.name}.txt", sum(e.outcome == "recovered" for e in result.ghost_events),
                len(events["swap_warnings"]), len(events["premortem_warnings"]))

    if sequence.ground_truth is not None:
        summary = compute_counts(match_sequence(sequence.ground_truth, result.outputs)).summary()
        logger.info("[%s] MOTA %.3f  IDF1 %.3f  HOTA %.3f  IDSW %d  (evaluated after inference)",
                    sequence.source.upper(), summary["MOTA"], summary["IDF1"], summary["HOTA"], summary["IDSW"])


if __name__ == "__main__":
    main()
