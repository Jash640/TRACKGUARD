"""Constant-velocity Kalman filter in image space (as used by SORT/DeepSORT/ByteTrack).

State (8-D): [cx, cy, a, h, vcx, vcy, va, vh]  (centre, aspect w/h, height, velocities
per frame). Measurement (4-D): [cx, cy, a, h].

Noise is proportional to the box height, so a large (near) object is allowed
larger pixel errors than a small (far) one — this follows the ByteTrack
reference implementation exactly so the baseline is faithful.

The covariance is what GhostTrack uses as its uncertainty: while an object is
not observed, every ``predict`` adds process noise and the uncertainty region
grows.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.stats import chi2

STD_WEIGHT_POSITION = 1.0 / 20
STD_WEIGHT_VELOCITY = 1.0 / 160


def chi2_gate(probability: float, dof: int = 4) -> float:
    """Squared-Mahalanobis threshold containing ``probability`` of a ``dof``-dimensional Gaussian."""
    return float(chi2.ppf(probability, dof))


class KalmanFilterXYAH:
    def __init__(self) -> None:
        self.motion_matrix = np.eye(8)
        for i in range(4):
            self.motion_matrix[i, 4 + i] = 1.0
        self.update_matrix = np.eye(4, 8)

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[measurement, np.zeros(4)]
        h = measurement[3]
        std = [
            2 * STD_WEIGHT_POSITION * h, 2 * STD_WEIGHT_POSITION * h, 1e-2, 2 * STD_WEIGHT_POSITION * h,
            10 * STD_WEIGHT_VELOCITY * h, 10 * STD_WEIGHT_VELOCITY * h, 1e-5, 10 * STD_WEIGHT_VELOCITY * h,
        ]
        return mean, np.diag(np.square(std))

    def process_noise(self, mean: np.ndarray, scale: float = 1.0) -> np.ndarray:
        h = mean[3]
        std = [
            STD_WEIGHT_POSITION * h, STD_WEIGHT_POSITION * h, 1e-2, STD_WEIGHT_POSITION * h,
            STD_WEIGHT_VELOCITY * h, STD_WEIGHT_VELOCITY * h, 1e-5, STD_WEIGHT_VELOCITY * h,
        ]
        return np.diag(np.square(std)) * scale

    def predict(self, mean: np.ndarray, covariance: np.ndarray, noise_scale: float = 1.0):
        mean = self.motion_matrix @ mean
        covariance = self.motion_matrix @ covariance @ self.motion_matrix.T + self.process_noise(mean, noise_scale)
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predicted measurement and its covariance S = H P H^T + R."""
        h = mean[3]
        measurement_noise = np.diag(np.square([STD_WEIGHT_POSITION * h, STD_WEIGHT_POSITION * h, 1e-1,
                                               STD_WEIGHT_POSITION * h]))
        return self.update_matrix @ mean, self.update_matrix @ covariance @ self.update_matrix.T + measurement_noise

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        projected_mean, projected_cov = self.project(mean, covariance)
        cholesky = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(cholesky, (covariance @ self.update_matrix.T).T, check_finite=False).T
        innovation = measurement - projected_mean
        return mean + innovation @ gain.T, covariance - gain @ projected_cov @ gain.T

    def mahalanobis_squared(self, mean: np.ndarray, covariance: np.ndarray, measurements: np.ndarray,
                            position_only: bool = False) -> np.ndarray:
        """Squared Mahalanobis distance of each measurement (N, 4) to the predicted measurement."""
        projected_mean, projected_cov = self.project(mean, covariance)
        dims = 2 if position_only else 4
        projected_mean, projected_cov = projected_mean[:dims], projected_cov[:dims, :dims]
        cholesky = np.linalg.cholesky(projected_cov)
        diff = np.asarray(measurements, dtype=float).reshape(-1, 4)[:, :dims] - projected_mean
        z = scipy.linalg.solve_triangular(cholesky, diff.T, lower=True, check_finite=False)
        return np.sum(z * z, axis=0)
