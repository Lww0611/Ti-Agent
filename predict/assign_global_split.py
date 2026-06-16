#!/usr/bin/env python3
"""为 master_dataset.csv 写入全局 split 列（80/10/10, seed=42）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_utils import ensure_master_split, load_master_with_split  # noqa: E402


def main() -> int:
    df = load_master_with_split()
    counts = df["split"].value_counts().to_dict()
    print(f"master_dataset.csv updated with split column (n={len(df)})")
    for k in ("train", "val", "test"):
        print(f"  {k}: {counts.get(k, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
