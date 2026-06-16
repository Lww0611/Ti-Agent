"""
V2 训练共享工具（Baseline / Expert Models）。

数据格式：master_dataset.csv（19 元素 + Process + Rm + A）
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sentence_transformers import SentenceTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

V2_ELEMENTS = [
    "Ti", "Al", "V", "Mo", "Nb", "Ta", "Cr", "Fe", "Mn", "Ni", "Co",
    "W", "Zr", "Sn", "Si", "Cu", "O", "N", "C",
]

PROCESS_COL = "Process"
RM_COL = "Rm"
A_COL = "A"


@dataclass
class TrainConfig:
    data_path: Path
    output_dir: Path
    sentence_model: str = "all-MiniLM-L6-v2"
    encoder_path: Path | None = None
    seed: int = 42
    val_size: float = 0.1
    test_size: float = 0.1
    encode_batch_size: int = 32
    finetune_epochs: int = 2
    finetune_batch: int = 16
    finetune_lr: float = 2e-5
    cpu: bool = False
    n_rounds: int = 800
    early_stopping: int = 80
    max_depth: int = 6
    eta: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    min_child_weight: float = 1.0
    gamma: float = 0.0
    # 延伸率模型可单独正则（None 则与 Rm 相同）
    elongation_max_depth: int | None = None
    elongation_eta: float | None = None
    elongation_subsample: float | None = None
    elongation_colsample_bytree: float | None = None
    elongation_reg_alpha: float | None = None
    elongation_reg_lambda: float | None = None
    elongation_min_child_weight: float | None = None
    elongation_gamma: float | None = None
    elongation_n_rounds: int | None = None
    elongation_early_stopping: int | None = None
    model_name: str = "baseline"
    report_path: Path | None = None


@dataclass
class TrainResult:
    manifest: dict[str, Any]
    df: pd.DataFrame
    family_counts: dict[str, int] = field(default_factory=dict)


def load_master_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = V2_ELEMENTS + [PROCESS_COL, RM_COL, A_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少列: {missing}")

    df = df.dropna(subset=[PROCESS_COL, RM_COL, A_COL]).copy()
    df[PROCESS_COL] = df[PROCESS_COL].astype(str).str.strip()
    df = df[df[PROCESS_COL].str.len() > 0]
    for el in V2_ELEMENTS:
        df[el] = df[el].fillna(0.0).astype(np.float32)
    df[RM_COL] = df[RM_COL].astype(np.float32)
    df[A_COL] = np.maximum(df[A_COL].astype(np.float32).to_numpy(), 0.0)
    return df


def numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[V2_ELEMENTS].astype(np.float32).to_numpy()


def finetune_encoder(
    model: SentenceTransformer,
    texts: list[str],
    y_strength: np.ndarray,
    y_elong: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> SentenceTransformer:
    model = model.to(device)
    model.train()
    dim = model.get_sentence_embedding_dimension()
    head = torch.nn.Linear(dim, 2).to(device)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    y = torch.tensor(np.stack([y_strength, y_elong], axis=1), dtype=torch.float32)
    n = len(texts)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size].tolist()
            batch_texts = [texts[i] for i in idx]
            feats = model.tokenize(batch_texts)
            feats = {k: v.to(device) for k, v in feats.items()}
            out = model(feats)
            emb = out["sentence_embedding"]
            pred = head(emb)
            target = y[idx].to(device)
            loss = torch.nn.functional.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def encode_process(
    encoder: SentenceTransformer,
    texts: list[str],
    batch_size: int,
) -> np.ndarray:
    emb = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return np.asarray(emb, dtype=np.float32)


def build_feature_matrix(df: pd.DataFrame, encoder: SentenceTransformer, batch_size: int) -> np.ndarray:
    X_num = numeric_matrix(df)
    emb = encode_process(encoder, df[PROCESS_COL].tolist(), batch_size)
    return np.hstack([X_num, emb])


def predict_xgb(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X.astype(np.float32)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def make_xgb_params(config: TrainConfig, *, for_elongation: bool = False) -> dict[str, Any]:
    """构建 XGBoost 参数字典；延伸率默认使用更强正则。"""
    if for_elongation:
        return {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "max_depth": config.elongation_max_depth if config.elongation_max_depth is not None else max(2, config.max_depth - 1),
            "eta": config.elongation_eta if config.elongation_eta is not None else config.eta * 0.8,
            "subsample": config.elongation_subsample if config.elongation_subsample is not None else config.subsample,
            "colsample_bytree": (
                config.elongation_colsample_bytree
                if config.elongation_colsample_bytree is not None
                else config.colsample_bytree
            ),
            "reg_alpha": config.elongation_reg_alpha if config.elongation_reg_alpha is not None else config.reg_alpha,
            "reg_lambda": (
                config.elongation_reg_lambda
                if config.elongation_reg_lambda is not None
                else max(config.reg_lambda, 2.0)
            ),
            "min_child_weight": (
                config.elongation_min_child_weight
                if config.elongation_min_child_weight is not None
                else max(config.min_child_weight, 3.0)
            ),
            "gamma": config.elongation_gamma if config.elongation_gamma is not None else config.gamma,
            "seed": config.seed,
            "nthread": 1,
        }
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": config.max_depth,
        "eta": config.eta,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "min_child_weight": config.min_child_weight,
        "gamma": config.gamma,
        "seed": config.seed,
        "nthread": 1,
    }


def expert_hyperparams(n_samples: int) -> dict[str, Any]:
    """
    按 Family 样本量返回 Expert 训练超参（冻结 encoder，强化 XGBoost 正则）。

    403 维特征 / 小样本 → 必须降低模型容量，延伸率单独加强正则。
    """
    if n_samples < 150:
        return {
            "finetune_epochs": 0,
            "max_depth": 3,
            "eta": 0.05,
            "subsample": 0.75,
            "colsample_bytree": 0.5,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "min_child_weight": 8.0,
            "gamma": 0.1,
            "n_rounds": 100,
            "early_stopping": 15,
            "elongation_max_depth": 2,
            "elongation_eta": 0.03,
            "elongation_subsample": 0.7,
            "elongation_colsample_bytree": 0.4,
            "elongation_reg_alpha": 1.0,
            "elongation_reg_lambda": 6.0,
            "elongation_min_child_weight": 12.0,
            "elongation_gamma": 0.2,
            "elongation_n_rounds": 80,
            "elongation_early_stopping": 12,
        }
    if n_samples < 350:
        return {
            "finetune_epochs": 0,
            "max_depth": 4,
            "eta": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.3,
            "reg_lambda": 2.0,
            "min_child_weight": 5.0,
            "gamma": 0.05,
            "n_rounds": 150,
            "early_stopping": 20,
            "elongation_max_depth": 3,
            "elongation_eta": 0.03,
            "elongation_subsample": 0.75,
            "elongation_colsample_bytree": 0.5,
            "elongation_reg_alpha": 0.8,
            "elongation_reg_lambda": 4.0,
            "elongation_min_child_weight": 8.0,
            "elongation_gamma": 0.15,
            "elongation_n_rounds": 120,
            "elongation_early_stopping": 15,
        }
    return {
        "finetune_epochs": 0,
        "max_depth": 5,
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.2,
        "reg_lambda": 1.5,
        "min_child_weight": 3.0,
        "gamma": 0.0,
        "n_rounds": 200,
        "early_stopping": 25,
        "elongation_max_depth": 4,
        "elongation_eta": 0.03,
        "elongation_subsample": 0.8,
        "elongation_colsample_bytree": 0.55,
        "elongation_reg_alpha": 0.5,
        "elongation_reg_lambda": 3.0,
        "elongation_min_child_weight": 6.0,
        "elongation_gamma": 0.1,
        "elongation_n_rounds": 150,
        "elongation_early_stopping": 20,
    }


def split_dataset(
    X: np.ndarray,
    y_s: np.ndarray,
    y_e: np.ndarray,
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """80/10/10 train/val/test split."""
    X_tv, X_test, y_s_tv, y_s_test, y_e_tv, y_e_test = train_test_split(
        X, y_s, y_e, test_size=test_size, random_state=seed
    )
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_s_train, y_s_val, y_e_train, y_e_val = train_test_split(
        X_tv, y_s_tv, y_e_tv, test_size=relative_val, random_state=seed
    )
    return X_train, X_val, X_test, y_s_train, y_s_val, y_s_test, y_e_train, y_e_val, y_e_test


def train_xgb_one(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict[str, Any],
    n_rounds: int,
    early_stopping: int,
) -> xgb.Booster:
    dtr = xgb.DMatrix(X_train, label=y_train)
    dva = xgb.DMatrix(X_val, label=y_val)
    return xgb.train(
        params,
        dtr,
        num_boost_round=n_rounds,
        evals=[(dtr, "train"), (dva, "val")],
        early_stopping_rounds=early_stopping,
        verbose_eval=50,
    )


def evaluate_splits(
    bst_s: xgb.Booster,
    bst_e: xgb.Booster,
    splits: tuple[np.ndarray, ...],
) -> dict[str, dict[str, dict[str, float]]]:
    X_train, X_val, X_test, y_s_train, y_s_val, y_s_test, y_e_train, y_e_val, y_e_test = splits
    result: dict[str, dict[str, dict[str, float]]] = {}
    for split_name, X, y_s, y_e in [
        ("train", X_train, y_s_train, y_e_train),
        ("val", X_val, y_s_val, y_e_val),
        ("test", X_test, y_s_test, y_e_test),
    ]:
        pred_s = predict_xgb(bst_s, X)
        pred_e = predict_xgb(bst_e, X)
        result[split_name] = {
            "strength": compute_metrics(y_s, pred_s),
            "elongation": compute_metrics(y_e, pred_e),
        }
    return result


def save_artifacts(
    out_dir: Path,
    encoder: SentenceTransformer,
    bst_s: xgb.Booster,
    bst_e: xgb.Booster,
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder_dir = out_dir / "encoder"
    encoder.save(str(encoder_dir))
    bst_s.save_model(str(out_dir / "strength_xgb.json"))
    bst_e.save_model(str(out_dir / "elongation_xgb.json"))
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def build_training_report(
    result: TrainResult,
    config: TrainConfig,
    report_path: Path,
) -> None:
    manifest = result.manifest
    metrics = manifest["metrics"]
    family_counts = result.family_counts
    total = len(result.df)

    lines = [
        "# Baseline Model Training Report",
        "",
        "> V2 Phase 2 统一 Baseline 模型（SentenceTransformer + XGBoost）",
        "",
        "## 1. 数据集",
        "",
        f"- 数据文件: `{config.data_path.name}`",
        f"- 样本数: **{manifest['n_samples']}**",
        "",
        "### Family 分布",
        "",
        "| Family | 样本数 | 占比 |",
        "|--------|--------|------|",
    ]
    for fam, n in sorted(family_counts.items(), key=lambda x: -x[1]):
        pct = f"{100 * n / total:.1f}%" if total else "0%"
        lines.append(f"| {fam} | {n} | {pct} |")

    lines += [
        "",
        "## 2. 特征",
        "",
        f"- 成分特征: {len(V2_ELEMENTS)} 维（Ti, Al, V, …, C）",
        f"- Process embedding: {manifest['embedding_dim']} 维（{config.sentence_model}）",
        f"- 总特征维度: {manifest['feature_dim']}",
        "",
        "## 3. 训练配置",
        "",
        f"- SentenceTransformer 微调: **{config.finetune_epochs} epoch**",
        f"- 数据划分: train {100 * (1 - config.val_size - config.test_size):.0f}% / "
        f"val {100 * config.val_size:.0f}% / test {100 * config.test_size:.0f}%",
        f"- random_state: {config.seed}",
        f"- XGBoost: max_depth={config.max_depth}, eta={config.eta}, "
        f"n_rounds={config.n_rounds}, early_stopping={config.early_stopping}",
        "",
        "## 4. Test 集指标",
        "",
        "| 目标 | R² | MAE | RMSE |",
        "|------|-----|-----|------|",
    ]
    for target, key in [("Rm (抗拉强度)", "strength"), ("A (延伸率)", "elongation")]:
        m = metrics["test"][key]
        lines.append(f"| {target} | {m['r2']:.4f} | {m['mae']:.2f} | {m['rmse']:.2f} |")

    lines += [
        "",
        "## 5. Train / Val 指标（过拟合参考）",
        "",
        "| 划分 | 目标 | R² | MAE | RMSE |",
        "|------|------|-----|-----|------|",
    ]
    for split in ("train", "val"):
        for target, key in [("Rm", "strength"), ("A", "elongation")]:
            m = metrics[split][key]
            lines.append(f"| {split} | {target} | {m['r2']:.4f} | {m['mae']:.2f} | {m['rmse']:.2f} |")

    lines += [
        "",
        "## 6. 与 V1 对比说明",
        "",
        "- V1 模型训练于 newdata3.csv（843 条），使用 22 元素 + transition temperature 特征。",
        "- V2 Baseline 训练于 master_dataset.csv（983 条），使用 19 元素特征，数据与特征空间不同。",
        "- **两者指标不可直接对比**，V2 Baseline 作为 Expert Models 的统一对照组。",
        "",
        "## 7. Phase 3 接续建议",
        "",
        "- 按 Family 分别训练 Expert Models（alpha / alphabeta / nearbeta / highoxygen）。",
        "- 在各 Family 测试集上对比 Expert vs Baseline，验证专家模型优势。",
        "- 权重目录: `predict/baseline/`（本模型），Expert 输出至 `predict/experts/`。",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_training(config: TrainConfig) -> TrainResult:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    df = load_master_dataset(config.data_path)
    y_s = df[RM_COL].to_numpy()
    y_e = df[A_COL].to_numpy()
    texts = df[PROCESS_COL].tolist()

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not config.cpu else "cpu"
    )

    print(f"Loading sentence model: {config.sentence_model} …")
    if config.encoder_path and config.encoder_path.is_dir():
        print(f"  from local encoder: {config.encoder_path}")
        encoder = SentenceTransformer(str(config.encoder_path), trust_remote_code=True)
    else:
        encoder = SentenceTransformer(config.sentence_model, trust_remote_code=True)

    if config.finetune_epochs > 0:
        print(
            f"Fine-tuning encoder for {config.finetune_epochs} epochs "
            f"(device={device}, batch={config.finetune_batch}) …"
        )
        encoder = finetune_encoder(
            encoder,
            texts,
            y_s,
            y_e,
            epochs=config.finetune_epochs,
            batch_size=config.finetune_batch,
            lr=config.finetune_lr,
            device=device,
        )

    print("Encoding Process texts …")
    X_full = build_feature_matrix(df, encoder, config.encode_batch_size)
    splits = split_dataset(
        X_full, y_s, y_e, config.val_size, config.test_size, config.seed
    )
    X_train, X_val, X_test = splits[0], splits[1], splits[2]

    xgb_params_s = make_xgb_params(config, for_elongation=False)
    xgb_params_e = make_xgb_params(config, for_elongation=True)
    n_rounds_e = config.elongation_n_rounds if config.elongation_n_rounds is not None else config.n_rounds
    early_stop_e = (
        config.elongation_early_stopping
        if config.elongation_early_stopping is not None
        else config.early_stopping
    )

    print(
        f"XGB Rm: depth={xgb_params_s['max_depth']} eta={xgb_params_s['eta']} "
        f"reg_λ={xgb_params_s['reg_lambda']}",
        flush=True,
    )
    print("Training strength (Rm) XGBoost …", flush=True)
    bst_s = train_xgb_one(
        X_train, splits[3], X_val, splits[4], xgb_params_s, config.n_rounds, config.early_stopping
    )
    print(
        f"XGB A: depth={xgb_params_e['max_depth']} eta={xgb_params_e['eta']} "
        f"reg_λ={xgb_params_e['reg_lambda']}",
        flush=True,
    )
    print("Training elongation (A) XGBoost …", flush=True)
    bst_e = train_xgb_one(
        X_train, splits[6], X_val, splits[7], xgb_params_e, n_rounds_e, early_stop_e
    )

    metrics = evaluate_splits(bst_s, bst_e, splits)

    print("\n=== Test Metrics ===")
    for key, label in [("strength", "Rm"), ("elongation", "A")]:
        m = metrics["test"][key]
        print(f"  {label}: R²={m['r2']:.4f}  MAE={m['mae']:.2f}  RMSE={m['rmse']:.2f}")

    manifest: dict[str, Any] = {
        "version": 2,
        "model_type": config.model_name,
        "sentence_model_start": config.sentence_model,
        "numeric_columns": V2_ELEMENTS,
        "embedding_dim": int(X_full.shape[1] - len(V2_ELEMENTS)),
        "feature_dim": int(X_full.shape[1]),
        "process_column": PROCESS_COL,
        "strength_column": RM_COL,
        "elongation_column": A_COL,
        "n_samples": int(len(df)),
        "finetune_epochs": config.finetune_epochs,
        "xgb": {
            "strength": {
                "n_rounds": config.n_rounds,
                "early_stopping": config.early_stopping,
                "params": xgb_params_s,
            },
            "elongation": {
                "n_rounds": n_rounds_e,
                "early_stopping": early_stop_e,
                "params": xgb_params_e,
            },
            # 兼容旧字段
            "n_rounds": config.n_rounds,
            "early_stopping": config.early_stopping,
            "params": xgb_params_s,
        },
        "metrics": metrics,
        "split": {
            "val_size": config.val_size,
            "test_size": config.test_size,
            "random_state": config.seed,
        },
    }

    save_artifacts(config.output_dir, encoder, bst_s, bst_e, manifest)
    print(f"Saved artifacts to {config.output_dir}")

    family_counts: dict[str, int] = {}
    if "Family" in df.columns:
        family_counts = df["Family"].value_counts().to_dict()

    train_result = TrainResult(manifest=manifest, df=df, family_counts=family_counts)

    if config.report_path:
        build_training_report(train_result, config, config.report_path)
        print(f"Wrote report: {config.report_path}")

    return train_result
