"""Train and evaluate the PreMortem tracking-failure predictor.

Steps
  1. Run the full TRACKGUARD tracker (+ SwapRadar) on train / val / test sequences.
     Inference never sees ground truth.
  2. Build features from the stored tracker output (FeatureBuilder, no GT).
  3. Build failure labels from the GT matching (the only use of GT).
  4. Fit candidates on TRAIN, choose model + threshold on VAL, report on TEST.

Usage:  python scripts/train_premortem.py [--source synthetic|waymo]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from trackguard.evaluation.failure_analysis import evaluate_premortem
from trackguard.evaluation.ground_truth import match_sequence
from trackguard.experiment import ExperimentContext
from trackguard.premortem.failure_labels import assemble_training_set, build_failure_labels
from trackguard.premortem.failure_model import PreMortemModel
from trackguard.premortem.feature_builder import FEATURE_DESCRIPTIONS, FEATURE_NAMES, sequence_features
from trackguard.utils.io import save_json
from trackguard.utils.logging import get_logger, setup_logging

logger = get_logger("train_premortem")


def build_split(context: ExperimentContext, split: str):
    horizon = context.experiment["evaluation"]["premortem_horizon_frames"]
    loss_frames = context.experiment["evaluation"]["track_loss_min_frames"]
    xs, ys, labels = [], [], []
    for sequence in context.sequences(split):
        result = context.run(sequence)  # inference: no ground truth
        features = sequence_features(result.outputs, result.swap_assessments,
                                     (sequence.camera.width, sequence.camera.height), sequence.frame_rate_hz)
        matching = match_sequence(sequence.ground_truth, result.outputs,
                                  context.experiment["evaluation"]["iou_threshold"])
        x, y, kept = assemble_training_set(features, build_failure_labels(matching, horizon, loss_frames,
                                                                          sequence.name))
        xs.append(x)
        ys.append(y)
        labels.extend(kept)
    return np.vstack(xs), np.concatenate(ys), labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=None, help="override configs/dataset.yaml source")
    args = parser.parse_args()
    setup_logging()
    context = ExperimentContext.load(source=args.source)
    horizon = context.experiment["evaluation"]["premortem_horizon_frames"]
    start = time.time()

    data = {split: build_split(context, split) for split in ("train", "val", "test")}
    for split, (_, y, _) in data.items():
        logger.info("%s: %d samples, %d positives (%.1f%%)", split, len(y), y.sum(), 100 * y.mean())

    (x_train, y_train, _), (x_val, y_val, _), (x_test, y_test, test_labels) = data["train"], data["val"], data["test"]
    model = PreMortemModel.train(x_train, y_train, x_val, y_val, horizon_frames=horizon)
    logger.info("Selected %s (validation %s), threshold %.3f", model.kind, model.validation, model.threshold)

    probabilities = model.predict_proba(x_test)
    swap_index, score_index = FEATURE_NAMES.index("swap_risk_max"), FEATURE_NAMES.index("score")
    report = evaluate_premortem(y_test, probabilities, model.threshold, test_labels, baselines={
        "swapradar_risk_only": x_test[:, swap_index],
        "low_detection_confidence": 1.0 - x_test[:, score_index],
    })

    from sklearn.inspection import permutation_importance

    importance = permutation_importance(model.estimator, x_val, y_val, scoring="average_precision",
                                        n_repeats=5, random_state=0)
    order = np.argsort(-importance.importances_mean)
    report["feature_importance_val_pr_auc_drop"] = {
        FEATURE_NAMES[i]: float(importance.importances_mean[i]) for i in order}

    model_path = context.output_dir / "models" / "premortem.joblib"
    model.save(model_path)
    report.update({
        "data_source": context.source.upper(),
        "detection_source": context.detection_source,
        "model": model.kind, "validation": model.validation, "horizon_frames": horizon,
        "split_sizes": {split: {"samples": int(len(y)), "positives": int(y.sum())}
                        for split, (_, y, _) in data.items()},
        "features": FEATURE_DESCRIPTIONS, "model_path": str(model_path.relative_to(context.output_dir.parent)),
        "runtime_s": round(time.time() - start, 1),
    })
    save_json(report, context.output_dir / "metrics" / f"premortem_{context.source}.json")
    logger.info("TEST [%s]: AUROC %.3f  PR-AUC %.3f  P %.3f  R %.3f  Brier %.4f  event recall %.3f  lead %s frames",
                context.source.upper(), report["auroc"], report["pr_auc"], report["precision"], report["recall"],
                report["brier"], report["event_recall"], report["lead_time_frames_median"])


if __name__ == "__main__":
    main()
