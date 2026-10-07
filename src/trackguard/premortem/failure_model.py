"""PreMortem model: predicts P(tracking failure within the next H frames) for each confirmed track.

Training (offline, uses GT-derived labels):
  * candidates: logistic regression (standardised features, class-balanced) and
    gradient-boosted decision trees (sklearn HistGradientBoostingClassifier);
  * the candidate with the higher validation PR-AUC is kept (PR-AUC because
    failures are rare, so ROC-AUC alone can look optimistic);
  * the warning threshold is the one maximising F1 on the validation split.
The test split is never used for any choice.

Inference (online, no GT): ``PreMortemPredictor.step`` turns the current frame's
tracker output into features and returns {track_id: probability}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trackguard.premortem.feature_builder import FEATURE_NAMES, FeatureBuilder
from trackguard.tracking.tracker import FrameOutput


@dataclass
class PreMortemModel:
    estimator: Any = None
    kind: str = ""
    threshold: float = 0.5
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    horizon_frames: int = 10
    validation: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def candidates(random_state: int = 0) -> dict[str, Any]:
        return {
            "logistic_regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            "gradient_boosting": HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                l2_regularization=1.0, random_state=random_state),
        }

    @classmethod
    def train(cls, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
              horizon_frames: int, random_state: int = 0) -> PreMortemModel:
        scores: dict[str, float] = {}
        fitted: dict[str, Any] = {}
        for name, estimator in cls.candidates(random_state).items():
            estimator.fit(x_train, y_train)
            fitted[name] = estimator
            scores[f"val_pr_auc_{name}"] = float(average_precision_score(y_val, estimator.predict_proba(x_val)[:, 1]))
        best = max(fitted, key=lambda name: scores[f"val_pr_auc_{name}"])
        model = cls(estimator=fitted[best], kind=best, horizon_frames=horizon_frames, validation=scores)
        model.threshold = model._best_f1_threshold(x_val, y_val)
        return model

    def _best_f1_threshold(self, x_val: np.ndarray, y_val: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(y_val, self.predict_proba(x_val))
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        return float(thresholds[int(np.argmax(f1))])

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1, len(self.feature_names))
        if len(x) == 0:
            return np.zeros(0)
        return self.estimator.predict_proba(x)[:, 1]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> PreMortemModel:
        model = joblib.load(path)
        if model.feature_names != FEATURE_NAMES:
            raise ValueError("Saved PreMortem model was trained with a different feature set; retrain it.")
        return model


class PreMortemPredictor:
    """Online wrapper used inside ``run_inference``: tracker output in, failure probabilities out."""

    def __init__(self, model: PreMortemModel, image_size: tuple[int, int], frame_rate_hz: float,
                 threshold: float | None = None):
        self.model = model
        self.builder = FeatureBuilder(image_size, frame_rate_hz)
        self.threshold = model.threshold if threshold is None else threshold

    def reset(self) -> None:
        self.builder.reset()

    def step(self, output: FrameOutput, pair_assessments: list[Any]) -> dict[int, float]:
        features = self.builder.step(output, pair_assessments)
        if not features:
            return {}
        track_ids = list(features)
        probabilities = self.model.predict_proba(np.stack([features[t] for t in track_ids]))
        return {track_id: float(p) for track_id, p in zip(track_ids, probabilities)}
