"""Uncertainty of a ghost's predicted position, derived from the Kalman covariance.

While an object is unobserved, the Kalman filter keeps predicting and adds
process noise each frame, so the position covariance grows. GhostTrack uses
that covariance (not a fixed radius) to decide how far from the prediction a
reappearing detection may be.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def position_covariance(projected_covariance: np.ndarray) -> np.ndarray:
    """2x2 covariance of the box centre from the 4x4 projected measurement covariance."""
    return np.asarray(projected_covariance)[:2, :2]


def confidence_ellipse(covariance_2d: np.ndarray, probability: float = 0.95) -> tuple[float, float, float]:
    """Semi-axes (major, minor) in pixels and rotation angle (degrees) of the confidence ellipse."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_2d)
    eigenvalues = np.clip(eigenvalues, 1e-9, None)
    scale = np.sqrt(chi2.ppf(probability, 2))
    major_index = int(np.argmax(eigenvalues))
    major = float(scale * np.sqrt(eigenvalues[major_index]))
    minor = float(scale * np.sqrt(eigenvalues[1 - major_index]))
    angle = float(np.degrees(np.arctan2(eigenvectors[1, major_index], eigenvectors[0, major_index])))
    return major, minor, angle


def uncertainty_radius(covariance_2d: np.ndarray) -> float:
    """Single-number uncertainty: sqrt of the covariance trace (pixels)."""
    return float(np.sqrt(np.trace(covariance_2d)))
