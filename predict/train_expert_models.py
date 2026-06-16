#!/usr/bin/env python3
"""
按 Family 训练 V2 Expert Models（Phase 3，自适应正则版）。

改进策略：
  - 冻结 baseline encoder（finetune_epochs=0），避免小样本破坏句向量
  - 按样本量自动选择 XGBoost 深度 / 正则
  - Rm 与 A 使用独立超参（延伸率更强正则）

示例:
  cd predict && python train_expert_models.py --cpu
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.v2_training import (  # noqa: E402
    TrainConfig,
    expert_hyperparams,
    load_master_dataset,
    run_training,
)

EXPERTS = [
    ("Alpha", "alpha_dataset.csv", "alpha"),
    ("AlphaBeta", "alphabeta_dataset.csv", "alphabeta"),
    ("NearBeta", "nearbeta_dataset.csv", "nearbeta"),
    ("HighOxygen", "highoxygen_dataset.csv", "highoxygen"),
]


def main() -> int:
    p = argparse.ArgumentParser(description="Train V2 Expert models by Family")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--output-root", type=Path, default=ROOT / "experts")
    p.add_argument(
        "--encoder_path",
        type=Path,
        default=ROOT / "baseline" / "encoder",
        help="冻结 encoder 来源（默认 baseline 微调后的 encoder）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    hub_cache = REPO_ROOT / ".hf_hub_cache"
    hub_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hub_cache))
    os.environ.setdefault("HF_HUB_CACHE", str(hub_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hub_cache))

    if not args.encoder_path.is_dir():
        print(f"WARNING: encoder not found at {args.encoder_path}, falling back to predict/encoder")
        args.encoder_path = ROOT / "encoder"

    results: list[tuple[str, int, dict, dict]] = []
    for family_name, csv_name, out_name in EXPERTS:
        data_path = args.data_dir / csv_name
        if not data_path.is_file():
            print(f"ERROR: missing {data_path}")
            return 1

        df = load_master_dataset(data_path)
        n = len(df)
        hp = expert_hyperparams(n)

        print(f"\n{'=' * 60}")
        print(f"Training Expert: {family_name} (n={n}, finetune=0, max_depth={hp['max_depth']})")
        print(f"{'=' * 60}")

        config = TrainConfig(
            data_path=data_path.resolve(),
            output_dir=(args.output_root / out_name).resolve(),
            report_path=None,
            encoder_path=args.encoder_path.resolve(),
            seed=args.seed,
            cpu=args.cpu,
            model_name=f"expert-{out_name}",
            **hp,
        )
        result = run_training(config)
        test = result.manifest["metrics"]["test"]
        train = result.manifest["metrics"]["train"]
        results.append((family_name, n, test, train))

    print(f"\n{'=' * 60}")
    print("All experts trained (v2 regularized). Summary:")
    print(f"{'=' * 60}")
    print(f"{'Family':<12} {'n':>4}  {'Rm test':>8}  {'A test':>8}  {'Rm train':>8}  {'gap':>6}")
    for family_name, n, test, train in results:
        gap = train["strength"]["r2"] - test["strength"]["r2"]
        print(
            f"  {family_name:<10} {n:>4}  "
            f"{test['strength']['r2']:>8.4f}  "
            f"{test['elongation']['r2']:>8.4f}  "
            f"{train['strength']['r2']:>8.4f}  "
            f"{gap:>6.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
