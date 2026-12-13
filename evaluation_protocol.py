"""
Subject-wise evaluation and Youden's J-statistic clinical threshold calibration
protocol (prevents patient-level data leakage across multi-view splits).
"""

from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class ScreeningMetrics:
    accuracy: float
    sensitivity: float
    specificity: float
    roc_auc: float
    calibrated_threshold: float


def compute_youden_threshold(y_true: Sequence[int], y_prob: Sequence[float]) -> Tuple[float, float]:
    """
    Find probability threshold maximizing Youden's J = Sensitivity + Specificity - 1.
    Returns (optimal_threshold, max_j_statistic).
    """
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t, best_j = 0.5, -1.0
    for t in thresholds:
        preds = (y_prob_arr >= t).astype(int)
        tp = np.sum((preds == 1) & (y_true_arr == 1))
        tn = np.sum((preds == 0) & (y_true_arr == 0))
        fp = np.sum((preds == 1) & (y_true_arr == 0))
        fn = np.sum((preds == 0) & (y_true_arr == 1))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = sens + spec - 1.0
        if j > best_j:
            best_j, best_t = float(j), float(t)
    return best_t, best_j
