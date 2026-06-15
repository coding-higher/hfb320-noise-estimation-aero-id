from __future__ import annotations

import numpy as np


def _as_2d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return array[:, None]
    if array.ndim != 2:
        raise ValueError("Metric inputs must be one-dimensional or two-dimensional arrays.")
    return array


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true = _as_2d(y_true)
    pred = _as_2d(y_pred)
    if true.shape != pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    return np.mean(np.abs(true - pred), axis=0)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true = _as_2d(y_true)
    pred = _as_2d(y_pred)
    if true.shape != pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    return np.sqrt(np.mean((true - pred) ** 2, axis=0))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    true = _as_2d(y_true)
    pred = _as_2d(y_pred)
    if true.shape != pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")

    residual_sum = np.sum((true - pred) ** 2, axis=0)
    total_sum = np.sum((true - np.mean(true, axis=0, keepdims=True)) ** 2, axis=0)
    safe_total = np.where(total_sum < eps, eps, total_sum)
    return 1.0 - residual_sum / safe_total


def max_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true = _as_2d(y_true)
    pred = _as_2d(y_pred)
    if true.shape != pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    return np.max(np.abs(true - pred), axis=0)
