"""Family calibration: none, bias_only, linear_ridge."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge


def fit_bias_only(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    bias = float(np.mean(y_true - y_pred))
    return {"type": "bias_only", "bias": bias}


def fit_linear_ridge(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 1.0,
) -> dict[str, Any]:
    reg = Ridge(alpha=alpha)
    reg.fit(y_pred.reshape(-1, 1), y_true)
    return {
        "type": "linear_ridge",
        "a": float(reg.coef_[0]),
        "b": float(reg.intercept_),
    }


def fit_calibration(
    cal_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    if cal_type == "none":
        return {"type": "none"}
    if cal_type == "bias_only":
        return fit_bias_only(y_true, y_pred)
    if cal_type == "linear_ridge":
        return fit_linear_ridge(y_true, y_pred)
    raise ValueError(f"unknown calibration type: {cal_type}")


def apply_calibration(y_pred: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    cal_type = cal.get("type", "none")
    if cal_type == "none":
        return y_pred.copy()
    if cal_type == "bias_only":
        return y_pred + cal["bias"]
    if cal_type == "linear_ridge":
        return cal["a"] * y_pred + cal["b"]
    return y_pred.copy()
