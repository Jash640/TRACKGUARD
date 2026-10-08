"""Full evaluation on the held-out TEST split (or on all Waymo segments).

  1. Tracking metrics for every ablation variant in configs/experiment.yaml
     (+ per-sequence paired comparison of the main variant vs the baselines).
  2. GhostTrack: identity recovery by disappearance-gap length, reconnection precision.
  3. SwapRadar: early-warning recall / lead time / precision, ranking quality.
  4. PreMortem: online predictions of the trained model (scripts/train_premortem.py).
  5. LinkLens: explanation fidelity and counterfactual statistics.

Inference never receives ground truth; GT is used here only to score the outputs.
Writes outputs/metrics/evaluation_<source>.json and summary_<source>.md.

Usage:  python scripts/evaluate.py [--source synthetic|waymo] [--split test]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from trackguard.evaluation.failure_analysis import (
    evaluate_linklens,
    evaluate_premortem,
    evaluate_swapradar,
    find_disappearance_gaps,
    gap_recovery_table,
    ghost_reconnection_quality,
)
from trackguard.evaluation.ground_truth import match_sequence
from trackguard.evaluation.metrics import TrackingCounts, compute_counts, detection_quality
from trackguard.experiment import ExperimentContext
from trackguard.premortem.failure_labels import build_failure_labels
from trackguard.premortem.failure_model import PreMortemModel, PreMortemPredictor
from trackguard.premortem.feature_builder import FEATURE_NAMES, sequence_features
from trackguard.utils.config import deep_merge, resolve_path
from trackguard.utils.io import save_json
from trackguard.utils.logging import get_logger, setup_logging

logger = get_logger("evaluate")
TABLE_METRICS = ["MOTA", "IDF1", "HOTA", "AssA", "DetA", "IDSW", "IDSW_swap_type", "Frag", "FP", "FN", "MT", "ML",
                 "IdentityContinuity", "IDsPerGTObject"]
COMPARE_TO = ["bytetrack_baseline", "bytetrack_3s_buffer_plus_motionguard"]
PER_SEQUENCE_METRICS = ["MOTA", "IDF1", "HOTA", "IDSW", "FP", "FN", "Frag"]
# metric -> True if higher is better (used to count improved / worse segments)
COMPARISON_METRICS = {"MOTA": True, "IDF1": True, "IDSW": False}
PER_SEGMENT_VARIANTS = ["bytetrack_baseline", "baseline_plus_motionguard", "bytetrack_3s_buffer_plus_motionguard",
                        "trackguard_full"]
FEW_EVENTS = 30  # below this many events, statistics are flagged as too few for strong conclusions


def evaluate_variants(context: ExperimentContext, sequences) -> tuple[dict, dict, dict]:
    iou = context.experiment["evaluation"]["iou_threshold"]
    totals, per_sequence, recovery = {}, defaultdict(dict), {}
    for variant in context.experiment["variants"]:
        total, gaps, quality = TrackingCounts(), [], defaultdict(float)
        for sequence in sequences:
            result = context.run(sequence, variant, with_swapradar=False)
            matching = match_sequence(sequence.ground_truth, result.outputs, iou)
            counts = compute_counts(matching)
            total = total + counts
            summary = counts.summary()
            per_sequence[variant][sequence.name] = {m: summary[m] for m in PER_SEQUENCE_METRICS}
            gaps += find_disappearance_gaps(matching)
            for key, value in ghost_reconnection_quality(matching, result.ghost_events).items():
                if key != "reconnection_precision":
                    quality[key] += value
        verified = quality["recovered_correct"] + quality["recovered_wrong_object"]
        quality["reconnection_precision"] = quality["recovered_correct"] / verified if verified else float("nan")
        totals[variant] = total.summary()
        recovery[variant] = {"gap_recovery": gap_recovery_table(gaps), "reconnections": dict(quality)}
        logger.info("%-38s MOTA %.3f IDF1 %.3f HOTA %.3f IDSW %d", variant, totals[variant]["MOTA"],
                    totals[variant]["IDF1"], totals[variant]["HOTA"], totals[variant]["IDSW"])
    return totals, dict(per_sequence), recovery


def paired_comparison(per_sequence: dict, main: str) -> dict:
    """Per-sequence differences main - other, and how many sequences improved / got worse / tied."""
    result = {}
    for other in COMPARE_TO:
        if other not in per_sequence or main not in per_sequence:
            continue
        for metric, higher_is_better in COMPARISON_METRICS.items():
            diffs = np.array([per_sequence[main][s][metric] - per_sequence[other][s][metric]
                              for s in per_sequence[main]])
            better = diffs > 0 if higher_is_better else diffs < 0
            worse = diffs < 0 if higher_is_better else diffs > 0
            result[f"{main}_vs_{other}/{metric}"] = {
                "metric": metric, "higher_is_better": higher_is_better, "sequences": len(diffs),
                "mean_difference": float(diffs.mean()),
                "std_difference": float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan"),
                "sequences_improved": int(better.sum()), "sequences_worse": int(worse.sum()),
                "sequences_tied": int(len(diffs) - better.sum() - worse.sum()),
            }
    return result


def cross_sequence_spread(per_sequence: dict) -> dict:
    """Mean ± sample standard deviation of per-sequence metrics (NOT the pooled result)."""
    spread = {}
    for variant, by_sequence in per_sequence.items():
        spread[variant] = {}
        for metric in PER_SEQUENCE_METRICS:
            values = np.array([v[metric] for v in by_sequence.values()], dtype=float)
            spread[variant][metric] = {"mean": float(values.mean()),
                                       "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan")}
    return spread


def evaluate_main_variant(context: ExperimentContext, sequences) -> dict:
    """SwapRadar, PreMortem and LinkLens on the main variant (single online run per sequence)."""
    evaluation = context.experiment["evaluation"]
    model_path = context.output_dir / "models" / "premortem.joblib"
    model = PreMortemModel.load(model_path) if model_path.exists() else None
    if model is None:
        logger.warning("No PreMortem model at %s — run scripts/train_premortem.py first.", model_path)

    matchings, assessments, outputs = [], [], []
    y_true, probabilities, labels, swap_feature, score_feature = [], [], [], [], []
    for sequence in sequences:
        predictor = (PreMortemPredictor(model, (sequence.camera.width, sequence.camera.height),
                                        sequence.frame_rate_hz) if model else None)
        result = context.run(sequence, premortem=predictor)
        matching = match_sequence(sequence.ground_truth, result.outputs, evaluation["iou_threshold"])
        matchings.append(matching)
        assessments.append(result.swap_assessments)
        outputs.append(result.outputs)
        if model is None:
            continue
        features = sequence_features(result.outputs, result.swap_assessments,
                                     (sequence.camera.width, sequence.camera.height), sequence.frame_rate_hz)
        for label in build_failure_labels(matching, evaluation["premortem_horizon_frames"],
                                          evaluation["track_loss_min_frames"], sequence.name):
            probability = result.premortem_scores[label.frame_index].get(label.track_id)
            if probability is None:
                continue
            vector = features[label.frame_index][label.track_id]
            y_true.append(int(label.failure))
            probabilities.append(probability)
            labels.append(label)
            swap_feature.append(vector[FEATURE_NAMES.index("swap_risk_max")])
            score_feature.append(1.0 - vector[FEATURE_NAMES.index("score")])

    report: dict = {
        "swapradar": evaluate_swapradar(matchings, assessments, evaluation["swap_warning_window_frames"]),
        "linklens": evaluate_linklens(outputs, matchings),
    }
    if model is not None:
        report["premortem"] = evaluate_premortem(
            np.array(y_true), np.array(probabilities), model.threshold, labels,
            baselines={"swapradar_risk_only": np.array(swap_feature),
                       "low_detection_confidence": np.array(score_feature)})
        report["premortem"]["model"] = model.kind
        report["premortem"]["per_sequence"] = _premortem_per_sequence(np.array(y_true), np.array(probabilities), labels)
    return report


def _premortem_per_sequence(y_true: np.ndarray, probabilities: np.ndarray, labels: list) -> dict:
    """Per-sequence ranking quality, to show whether a pooled AUROC hides between-sequence differences."""
    from sklearn.metrics import roc_auc_score

    names = np.array([label.sequence for label in labels])
    result = {}
    for name in dict.fromkeys(names):
        mask = names == name
        y, p = y_true[mask], probabilities[mask]
        result[name] = {"samples": int(mask.sum()), "positives": int(y.sum()),
                        "positive_rate": float(y.mean()) if mask.any() else float("nan"),
                        "mean_predicted": float(p.mean()) if mask.any() else float("nan"),
                        "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")}
    return result


def write_markdown(report: dict, path) -> None:
    source = report["data_source"]
    lines = [f"# TRACKGUARD evaluation — {source} data", "",
             f"*Data source: **{source}** · detections: {report['detection_source']} · split: {report['split']} "
             f"· {report['num_sequences']} sequences, {report['num_frames']} frames.*", ""]
    if source == "SYNTHETIC":
        lines += ["> These numbers come from the synthetic world generator, NOT from the Waymo Open Dataset.", ""]
    if source == "WAYMO":
        lines += [f"> REAL Waymo Open Dataset data: {report['num_sequences']} segment(s) — "
                  + "; ".join(report["sequences"]) + ".",
                  f"> GT boxes shorter than {report['gt_min_box_height_px']} px are excluded (0 = all labels kept).",
                  "> No parameter was tuned on Waymo: tracker settings come from the synthetic experiments unchanged, "
                  "and PreMortem is the SYNTHETIC-trained model with its synthetic-validation threshold applied to "
                  "real data (synthetic-to-real transfer test; not trained on Waymo).", ""]
    if report.get("tracker_override_posthoc"):
        lines += [f"> **POST-HOC SENSITIVITY RUN** — tracker settings {report['tracker_override_posthoc']} were chosen "
                  "after seeing results on this same data. Optimistic; not a fair test result.", ""]
    dq = report["detection_quality"]
    lines += ["## Detector quality (before tracking)", "",
              f"- precision {dq['precision']:.3f}, recall {dq['recall']:.3f} at IoU 0.5 "
              f"({dq['detections']} detections, {dq['gt_boxes']} GT boxes); median score TP "
              f"{dq['median_score_true_positive']:.2f} / FP {dq['median_score_false_positive']:.2f}",
              "- recall by GT box height: " + ", ".join(
                  f"{k}: {v['recall']:.2f} (n={v['gt_boxes']})" for k, v in dq["recall_by_gt_height"].items()), ""]
    if report["num_sequences"] > 1 and "detection_quality_per_sequence" in report:
        lines += _per_sequence_section(report)
    lines += ["## Tracking (all variants, POOLED: counts summed over sequences, then metrics computed)", "",
              "| variant | " + " | ".join(TABLE_METRICS) + " |",
              "|---|" + "---|" * len(TABLE_METRICS)]
    for variant, metrics in report["tracking"].items():
        cells = [f"{metrics[m]:.3f}" if m in ("MOTA", "IDF1", "HOTA", "AssA", "DetA", "IdentityContinuity",
                                                "IDsPerGTObject") else f"{metrics[m]:.0f}" for m in TABLE_METRICS]
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    lines += ["", "### Paired per-sequence differences (main variant − baseline)", ""]
    for name, comparison in report["paired_comparison"].items():
        lines.append(f"- {name}: mean {comparison['mean_difference']:+.4f} ± {comparison['std_difference']:.4f} "
                     f"(improved {comparison['sequences_improved']}/{comparison['sequences']}, "
                     f"worse {comparison['sequences_worse']}, tied {comparison.get('sequences_tied', 0)})")
    lines += ["", "## GhostTrack — identity recovery by gap length", "",
              "| variant | " + " | ".join(next(iter(report["ghosttrack"].values()))["gap_recovery"]) +
              " | reconnection precision |", "|---|" + "---|" * 8]
    for variant, values in report["ghosttrack"].items():
        cells = [f"{v['recovery_rate']:.2f} (n={v['gaps']})" for v in values["gap_recovery"].values()]
        lines.append(f"| {variant} | " + " | ".join(cells) +
                     f" | {values['reconnections'].get('reconnection_precision', float('nan')):.3f} |")
    lines += ["", "Ghost reconnections made by the tracker, checked against GT (correct object / wrong object / "
              "unverifiable):"]
    for variant, values in report["ghosttrack"].items():
        r = values["reconnections"]
        lines.append(f"- {variant}: {r.get('recovered_correct', 0):.0f} / {r.get('recovered_wrong_object', 0):.0f} / "
                     f"{r.get('recovered_unverifiable', 0):.0f}")
    swap = report["main"]["swapradar"]
    lines += ["", "## SwapRadar (heuristic early warning)", "",
              f"- swap-type identity switches warned BEFORE they happened: {swap['swap_type_recall']:.3f} "
              f"(of {swap['swap_type_switches']})",
              f"- all identity switches warned before: {swap['event_recall']:.3f} (of {swap['identity_switches']})",
              f"- median lead time: {swap['lead_time_frames_median']} frames",
              f"- warning-episode precision: {swap['episode_precision']:.3f} ({swap['warning_episodes']} episodes)",
              f"- pair-frame AUROC / PR-AUC: {swap['risk_score']['auroc']:.3f} / {swap['risk_score']['pr_auc']:.3f} "
              f"(proximity-only baseline {swap['proximity_only_baseline']['auroc']:.3f} / "
              f"{swap['proximity_only_baseline']['pr_auc']:.3f}; "
              f"positive rate {swap['risk_score']['positive_rate']:.4f})"]
    if swap["swap_type_switches"] < FEW_EVENTS:
        lines.append(f"- **only {swap['swap_type_switches']} swap-type and {swap['identity_switches']} total identity "
                     "switches — too few events for strong conclusions.**")
    if "premortem" in report["main"]:
        pm = report["main"]["premortem"]
        transfer = " — SYNTHETIC-TO-REAL TRANSFER (not trained on Waymo)" if source == "WAYMO" else ""
        lines += ["", f"## PreMortem (ML: {pm['model']}, trained on SYNTHETIC train split){transfer}", "",
                  f"- samples {pm['samples']}, positives {pm['positives']}",
                  f"- AUROC {pm['auroc']:.3f}, PR-AUC {pm['pr_auc']:.3f} (positive rate {pm['positive_rate']:.3f})",
                  f"- at threshold {pm['threshold']:.3f}: precision {pm['precision']:.3f}, recall {pm['recall']:.3f}, "
                  f"F1 {pm['f1']:.3f}",
                  f"- Brier {pm['brier']:.4f} (constant-rate baseline {pm['brier_constant_baseline']:.4f})",
                  f"- failure events warned before they happened: {pm['event_recall']:.3f} of "
                  f"{pm['failure_events']} (by type {pm['event_recall_by_type']}), "
                  f"median lead {pm['lead_time_frames_median']} frames",
                  "- non-ML baselines (AUROC / PR-AUC): " + ", ".join(
                      f"{k} {v['auroc']:.3f} / {v['pr_auc']:.3f}" for k, v in pm["baselines"].items())]
        if len(pm.get("per_sequence", {})) > 1:
            lines.append("- per segment (samples / positives / positive rate / mean predicted p / AUROC): " + "; ".join(
                f"{k[:12]}… {v['samples']} / {v['positives']} / {v['positive_rate']:.3f} / {v['mean_predicted']:.3f} / "
                f"{v['auroc']:.3f}" for k, v in pm["per_sequence"].items()))
        if pm["failure_events"] < FEW_EVENTS:
            lines.append(f"- **only {pm['failure_events']} failure events — too few for strong conclusions.**")
    link = report["main"]["linklens"]
    lines += ["", "## LinkLens", "",
              f"- decisions explained: {link['decisions_explained']} ({link['decisions_by_stage']})",
              f"- max |sum of contributions - recorded cost|: {link['max_fidelity_error']:.2e}",
              f"- replay consistency (recomputed decision == tracker decision): {link['replay_consistency']:.3f}",
              f"- decisions changed by removing at least one cue: {link['fragile_decision_rate']:.3f}; "
              f"at identity-switch decisions: {link['fragile_rate_at_identity_switches']:.3f} "
              f"(n={link['identity_switch_decisions']})",
              f"- decisions with margin < 0.1: {link['small_margin_rate']:.3f}",
              "- counterfactual flip rate per stage/cue: " + ", ".join(
                  f"{k} {v:.3f}" for k, v in link["counterfactual_flip_rate"].items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _per_sequence_section(report: dict) -> list[str]:
    per_seq, dq = report["per_sequence_metrics"], report["detection_quality_per_sequence"]
    short_names = ("bytetrack", "baseline+MG", "strong", "full")  # same order as PER_SEGMENT_VARIANTS
    header = ["segment", "det P", "det R"] + [f"{n} {m}" for n in short_names for m in ("MOTA", "IDF1", "IDSW")]
    lines = ["## Per-segment results", "",
             "Variants: bytetrack = `bytetrack_baseline`, baseline+MG = `baseline_plus_motionguard`, strong = "
             "`bytetrack_3s_buffer_plus_motionguard`, full = `trackguard_full`.", "",
             "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for name in per_seq[PER_SEGMENT_VARIANTS[0]]:
        cells = [name, f"{dq[name]['precision']:.3f}", f"{dq[name]['recall']:.3f}"]
        for variant in PER_SEGMENT_VARIANTS:
            m = per_seq[variant][name]
            cells += [f"{m['MOTA']:.3f}", f"{m['IDF1']:.3f}", f"{m['IDSW']:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    spread = report["cross_sequence_spread"]
    lines += ["", "Mean ± std across segments (unweighted per-segment values; NOT the pooled result):", ""]
    for variant in PER_SEGMENT_VARIANTS:
        s = spread[variant]
        lines.append(f"- {variant}: MOTA {s['MOTA']['mean']:.3f} ± {s['MOTA']['std']:.3f}, "
                     f"IDF1 {s['IDF1']['mean']:.3f} ± {s['IDF1']['std']:.3f}, "
                     f"IDSW {s['IDSW']['mean']:.1f} ± {s['IDSW']['std']:.1f}")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None)
    parser.add_argument("--split", default="test", help="synthetic split to evaluate (ignored for waymo)")
    parser.add_argument("--detector", choices=["simulated", "yolo"], default=None, help="override detector type")
    parser.add_argument("--gt-min-height", type=float, default=None, help="waymo: override GT min box height (px)")
    parser.add_argument("--tag", default=None,
                        help="name for the output files (evaluation_<tag>.json, summary_<tag>.md); default derives "
                             "from source/detector/GT filter. Distinct tags prevent overwriting.")
    parser.add_argument("--segments", nargs="+", default=None,
                        help="waymo: segment names, or @file with one name per line (default: config / all found)")
    parser.add_argument("--tracker-override", default=None,
                        help='JSON merged into configs/tracker.yaml, e.g. \'{"new_track_threshold": 0.4}\'. '
                             "Results are tagged POST-HOC: settings chosen after seeing the evaluation data.")
    args = parser.parse_args()
    setup_logging()
    context = ExperimentContext.load(source=args.source)
    if args.detector:
        context.dataset["detector"]["type"] = args.detector
    if args.gt_min_height is not None:
        context.dataset["waymo"]["gt_min_box_height_px"] = args.gt_min_height
    override = json.loads(args.tracker_override) if args.tracker_override else None
    if override:
        context.tracker = deep_merge(context.tracker, override)
    tag = context.source
    if context.source == "waymo":  # real-data runs never overwrite each other or the synthetic results
        tag = f"waymo_{context.dataset['detector']['type']}_gt{int(context.dataset['waymo']['gt_min_box_height_px'])}px"
    if override:
        tag += "_posthoc"
    if args.tag:
        tag = args.tag + ("_posthoc" if override and not args.tag.endswith("_posthoc") else "")
    if args.segments:
        names = []
        for item in args.segments:
            if item.startswith("@"):
                with open(resolve_path(item[1:]), encoding="utf-8") as handle:
                    names += [line.strip() for line in handle if line.strip() and not line.startswith("#")]
            else:
                names.append(item)
        context.dataset["waymo"]["segments"] = names
    start = time.time()
    sequences = context.sequences(args.split if context.source == "synthetic" else None)
    if any(s.ground_truth is None for s in sequences):
        raise SystemExit("Evaluation needs ground-truth labels for every sequence.")

    tracking, per_sequence, recovery = evaluate_variants(context, sequences)
    main_variant = context.experiment.get("main_variant", "trackguard_full")
    report = {
        "data_source": context.source.upper(), "detection_source": context.detection_source,
        "split": args.split if context.source == "synthetic" else "all segments",
        "num_sequences": len(sequences), "num_frames": int(sum(len(s) for s in sequences)),
        "sequences": [s.describe() for s in sequences],
        "gt_min_box_height_px": (context.dataset["waymo"].get("gt_min_box_height_px") if context.source == "waymo"
                                 else context.dataset["synthetic"].get("min_box_height_px")),
        "detector_config": context.dataset["detector"].get(context.dataset["detector"]["type"], {}),
        "detection_quality": detection_quality([g for s in sequences for g in s.ground_truth],
                                               [d for s in sequences for d in context.detections(s)],
                                               context.experiment["evaluation"]["iou_threshold"]),
        "detection_quality_per_sequence": {
            s.name: detection_quality(s.ground_truth, context.detections(s),
                                      context.experiment["evaluation"]["iou_threshold"]) for s in sequences},
        "tracker_override_posthoc": override,
        "tracking": tracking, "paired_comparison": paired_comparison(per_sequence, main_variant),
        "per_sequence_metrics": per_sequence, "cross_sequence_spread": cross_sequence_spread(per_sequence),
        "aggregation": "pooled: raw counts summed over sequences, then metrics computed once; "
                       "cross_sequence_spread: mean ± sample std of per-sequence metrics",
        "tag": tag, "ghosttrack": recovery,
        "main": evaluate_main_variant(context, sequences),
        "runtime_s": round(time.time() - start, 1),
    }
    metrics_dir = context.output_dir / "metrics"
    save_json(report, metrics_dir / f"evaluation_{tag}.json")
    write_markdown(report, metrics_dir / f"summary_{tag}.md")
    logger.info("Wrote %s", metrics_dir / f"summary_{tag}.md")


if __name__ == "__main__":
    main()
