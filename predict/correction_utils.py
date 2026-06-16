"""
Baseline Correction 共享工具：全局 split、特征、批量预测。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from predict.bert_xgb_v2_model import BertXGBV2Model
from predict.material_family import EXPERT_FAMILIES, FAMILY_TO_EXPERT_DIR, V2_ELEMENTS
from predict.v2_training import (
    PROCESS_COL,
    build_feature_matrix,
    compute_metrics,
    load_master_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MASTER = REPO_ROOT / "data" / "master_dataset.csv"
BASELINE_DIR = Path(__file__).resolve().parent / "baseline"
CORRECTION_DIR = Path(__file__).resolve().parent / "correction"
# V2 评估 CSV 输出目录（与 V1 预测路径隔离）
V2_RESULTS_DIR = REPO_ROOT / "results" / "v2_correction"
RESULTS_DIR = V2_RESULTS_DIR

SPLIT_SEED = 42
VAL_SIZE = 0.1
TEST_SIZE = 0.1

from predict.correction_gating import (  # noqa: E402
    MIN_TRAIN_FOR_RESIDUAL,
    MIN_VAL_FOR_CALIBRATION,
    MIN_VAL_FOR_LINEAR_RIDGE,
)

RESIDUAL_GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
ROUTER_CONFIG_NAME = "router_correction_config.json"


def assign_global_split(
    n: int,
    seed: int = SPLIT_SEED,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
) -> np.ndarray:
    """返回长度 n 的 split 标签数组：train / val / test。"""
    idx = np.arange(n)
    idx_tv, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    relative_val = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(idx_tv, test_size=relative_val, random_state=seed)
    labels = np.empty(n, dtype=object)
    labels[idx_train] = "train"
    labels[idx_val] = "val"
    labels[idx_test] = "test"
    return labels


def ensure_master_split(
    master_path: Path | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """确保 master_dataset 含 split 列（全局 80/10/10）。"""
    path = master_path or DEFAULT_MASTER
    df = load_master_dataset(path)
    if "split" in df.columns and df["split"].notna().all():
        return df
    df = df.copy()
    df["split"] = assign_global_split(len(df))
    if write:
        out_cols = V2_ELEMENTS + ["Process", "Rm", "A", "Moeq", "Family", "source", "split"]
        df[out_cols].to_csv(path, index=False, encoding="utf-8")
    return df


def load_master_with_split(master_path: Path | None = None) -> pd.DataFrame:
    return ensure_master_split(master_path, write=True)


def get_family_splits(df: pd.DataFrame, family: str) -> dict[str, pd.DataFrame]:
    sub = df[df["Family"] == family].copy()
    return {
        "train": sub[sub["split"] == "train"],
        "val": sub[sub["split"] == "val"],
        "test": sub[sub["split"] == "test"],
    }


def row_to_v2_features(row: pd.Series) -> dict[str, Any]:
    features = {el: float(row[el]) for el in V2_ELEMENTS}
    features["Process"] = str(row[PROCESS_COL])
    return features


def composition_to_v2_features(composition: dict[str, float], process: str) -> dict[str, Any]:
    from predict.material_family import normalize_composition

    comp = normalize_composition(composition or {})
    features = {el: comp[el] for el in V2_ELEMENTS}
    features["Process"] = (process or "").strip() or "as-received"
    return features


def batch_baseline_predict(
    model: BertXGBV2Model,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    rm_preds, a_preds = [], []
    for _, row in df.iterrows():
        r = model.predict(row_to_v2_features(row))
        rm_preds.append(r["strength"])
        a_preds.append(r["elongation"])
    return np.array(rm_preds, dtype=np.float32), np.array(a_preds, dtype=np.float32)


def build_features_for_df(
    df: pd.DataFrame,
    encoder: SentenceTransformer,
    batch_size: int = 32,
) -> np.ndarray:
    return build_feature_matrix(df, encoder, batch_size)


def load_baseline_model() -> BertXGBV2Model:
    return BertXGBV2Model(weights_dir=BASELINE_DIR)


def load_expert_model(family: str) -> BertXGBV2Model | None:
    name = FAMILY_TO_EXPERT_DIR.get(family)
    if not name:
        return None
    d = Path(__file__).resolve().parent / "experts" / name
    if not (d / "manifest.json").is_file():
        return None
    return BertXGBV2Model(weights_dir=d)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def train_xgb_residual(
    X_train: np.ndarray,
    y_residual_train: np.ndarray,
    params: dict[str, Any],
) -> xgb.Booster:
    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": params["max_depth"],
        "eta": params["learning_rate"],
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "min_child_weight": params["min_child_weight"],
        "reg_lambda": params["reg_lambda"],
        "reg_alpha": params["reg_alpha"],
        "seed": params.get("random_state", 42),
        "nthread": 1,
    }
    dtrain = xgb.DMatrix(X_train.astype(np.float32), label=y_residual_train)
    return xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=params["n_estimators"],
        verbose_eval=False,
    )


def predict_xgb_booster(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X.astype(np.float32)))


RESIDUAL_RM_PARAMS = {
    "n_estimators": 80,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 8,
    "reg_lambda": 20,
    "reg_alpha": 2,
    "random_state": 42,
}

RESIDUAL_A_PARAMS = {
    "n_estimators": 60,
    "max_depth": 2,
    "learning_rate": 0.02,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_lambda": 30,
    "reg_alpha": 3,
    "random_state": 42,
}
