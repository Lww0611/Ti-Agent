#!/usr/bin/env python3
"""
训练 V2 Baseline 模型（master_dataset → predict/baseline/）。

示例:
  cd predict && python train_baseline.py \\
    --data_path ../data/master_dataset.csv \\
    --output_dir baseline \\
    --finetune_epochs 2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.v2_training import TrainConfig, run_training  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Train V2 Baseline model")
    p.add_argument("--data_path", type=Path, default=REPO_ROOT / "data" / "master_dataset.csv")
    p.add_argument("--output_dir", type=Path, default=ROOT / "baseline")
    p.add_argument("--report_path", type=Path, default=REPO_ROOT / "docs" / "reports" / "Baseline_Model_Training_Report.md")
    p.add_argument("--sentence_model", type=str, default="all-MiniLM-L6-v2")
    p.add_argument(
        "--encoder_path",
        type=Path,
        default=ROOT / "encoder",
        help="本地 SentenceTransformer 目录（默认 predict/encoder，避免联网下载）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_size", type=float, default=0.1)
    p.add_argument("--test_size", type=float, default=0.1)
    p.add_argument("--encode_batch_size", type=int, default=32)
    p.add_argument("--finetune_epochs", type=int, default=2)
    p.add_argument("--finetune_batch", type=int, default=16)
    p.add_argument("--finetune_lr", type=float, default=2e-5)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--n_rounds", type=int, default=800)
    p.add_argument("--early_stopping", type=int, default=80)
    p.add_argument("--max_depth", type=int, default=6)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--subsample", type=float, default=0.9)
    p.add_argument("--colsample_bytree", type=float, default=0.9)
    args = p.parse_args()

    hub_cache = REPO_ROOT / ".hf_hub_cache"
    hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hub_cache))
    os.environ.setdefault("HF_HUB_CACHE", str(hub_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hub_cache))

    config = TrainConfig(
        data_path=args.data_path.resolve(),
        output_dir=args.output_dir.resolve(),
        report_path=args.report_path.resolve(),
        sentence_model=args.sentence_model,
        encoder_path=args.encoder_path.resolve() if args.encoder_path else None,
        seed=args.seed,
        val_size=args.val_size,
        test_size=args.test_size,
        encode_batch_size=args.encode_batch_size,
        finetune_epochs=args.finetune_epochs,
        finetune_batch=args.finetune_batch,
        finetune_lr=args.finetune_lr,
        cpu=args.cpu,
        n_rounds=args.n_rounds,
        early_stopping=args.early_stopping,
        max_depth=args.max_depth,
        eta=args.eta,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        model_name="baseline",
    )

    if not config.data_path.is_file():
        print(f"ERROR: data file not found: {config.data_path}")
        return 1

    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
