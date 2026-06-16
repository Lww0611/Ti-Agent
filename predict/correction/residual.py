"""Residual expert: standardization, clipping, gamma shrinkage."""

from __future__ import annotations

from typing import Any

import numpy as np
import xgboost as xgb

from predict.correction_utils import predict_xgb_booster


def residual_stats(residual: np.ndarray) -> dict[str, float]:
    std = float(np.std(residual))
    if std < 1e-8:
        std = 1.0
    return {
        "residual_mean": float(np.mean(residual)),
        "residual_std": std,
    }


def clip_bounds(residual: np.ndarray, q_low: float = 0.05, q_high: float = 0.95) -> dict[str, float]:
    return {
        "clip_low": float(np.quantile(residual, q_low)),
        "clip_high": float(np.quantile(residual, q_high)),
    }


def scale_residual(residual: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (residual - mean) / std


def unscale_residual(scaled: np.ndarray, mean: float, std: float) -> np.ndarray:
    return scaled * std + mean


def predict_raw_residual(
    booster: xgb.Booster,
    X: np.ndarray,
    residual_mean: float,
    residual_std: float,
    clip_low: float,
    clip_high: float,
    gamma: float = 1.0,
) -> np.ndarray:
    scaled = predict_xgb_booster(booster, X)
    raw = unscale_residual(scaled, residual_mean, residual_std)
    clipped = np.clip(raw, clip_low, clip_high)
    return gamma * clipped


def apply_residual_correction(
    y_base: np.ndarray,
    booster: xgb.Booster | None,
    X: np.ndarray,
    residual_cfg: dict[str, Any],
) -> np.ndarray:
    if booster is None or not residual_cfg.get("enabled", False):
        return y_base.copy()
    gamma = float(residual_cfg.get("gamma", 1.0))
    if gamma <= 0:
        return y_base.copy()
    delta = predict_raw_residual(
        booster,
        X,
        float(residual_cfg.get("residual_mean", 0.0)),
        float(residual_cfg.get("residual_std", 1.0)),
        float(residual_cfg.get("clip_low", -np.inf)),
        float(residual_cfg.get("clip_high", np.inf)),
        gamma=gamma,
    )
    return y_base + delta
