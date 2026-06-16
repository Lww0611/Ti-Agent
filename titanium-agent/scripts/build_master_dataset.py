#!/usr/bin/env python3
"""
构建 Master Titanium Dataset（Phase 1 / docs/18_数据集整合规范.md）。

用法:
  cd titanium-agent && python scripts/build_master_dataset.py
  python scripts/build_master_dataset.py --data-dir ../data --output-dir ../data
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

ELEMENTS = [
    "Ti", "Al", "V", "Mo", "Nb", "Ta", "Cr", "Fe", "Mn", "Ni", "Co",
    "W", "Zr", "Sn", "Si", "Cu", "O", "N", "C",
]

FAMILIES = ["Alpha", "AlphaBeta", "NearBeta", "Beta", "HighOxygen"]

# 专家模型训练用 Family（NearBeta + Beta 已合并）
EXPERT_FAMILIES = ["Alpha", "AlphaBeta", "NearBeta", "HighOxygen"]

EXPERT_DATASET_FILES = {
    "Alpha": "alpha_dataset.csv",
    "AlphaBeta": "alphabeta_dataset.csv",
    "NearBeta": "nearbeta_dataset.csv",
    "HighOxygen": "highoxygen_dataset.csv",
}

INPUT_FILES = [
    "newdata3.csv",
    "data5.csv",
    "data6.csv",
    "ti-data.xlsx",
]

# CSV 列名 → 统一元素名
CSV_ELEMENT_MAP: dict[str, str] = {
    "Ti (wt%)": "Ti",
    "Al (wt%)": "Al",
    "V (wt%)": "V",
    "Mo (wt%)": "Mo",
    "Nb (wt%)": "Nb",
    "Ta (wt%)": "Ta",
    "Cr (wt%)": "Cr",
    "Fe (wt%)": "Fe",
    "Mn (wt%)": "Mn",
    "Ni (wt%)": "Ni",
    "Co (wt%)": "Co",
    "W (wt%)": "W",
    "Zr (wt%)": "Zr",
    "Sn (wt%)": "Sn",
    "Si (wt%)": "Si",
    "Cu (wt%)": "Cu",
    "O (wt%)": "O",
    "N (wt%)": "N",
    "C (wt%)": "C",
}

RM_ALIASES = ["Rm", "Strength (MPa)", "抗拉强度/MPa", "UTS", "Tensile Strength", "抗拉强度"]
A_ALIASES = ["A", "Elongation (%)", "断裂延伸率/%", "均匀延伸率/%", "断后延伸率"]
PROCESS_ALIASES = ["Process", "process", "整体工艺", "工艺"]

MIN_SAMPLES_WARNING = 100


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build master titanium dataset")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Input data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Output CSV directory",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "docs" / "reports" / "Titanium_Dataset_Construction_Report.md",
        help="Analysis report output path",
    )
    return parser.parse_args()


def parse_numeric(value) -> float | None:
    """解析数值，支持 '1402 ± 18'、'1297.83±29.90' 等格式。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "-", "—", "bal.", "bal"}:
        return None
    match = re.match(r"^([+-]?\d+(?:\.\d+)?)", text.replace(" ", ""))
    if match:
        return float(match.group(1))
    return None


def empty_frame(source: str) -> pd.DataFrame:
    cols = ELEMENTS + ["Process", "Rm", "A", "source"]
    df = pd.DataFrame(columns=cols)
    df["source_file"] = source
    return df


def normalize_csv(path: Path, source_name: str) -> pd.DataFrame:
    """读取 CSV 并映射到统一 schema。"""
    for encoding in ("utf-8", "utf-8-sig", "gbk", "latin-1"):
        try:
            raw = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Cannot decode CSV: {path}")

    rows: list[dict] = []
    for _, row in raw.iterrows():
        record: dict = {el: 0.0 for el in ELEMENTS}
        for csv_col, el in CSV_ELEMENT_MAP.items():
            if csv_col in raw.columns:
                val = parse_numeric(row[csv_col])
                if val is not None:
                    record[el] = val

        process = ""
        for alias in PROCESS_ALIASES:
            if alias in raw.columns and pd.notna(row[alias]):
                process = str(row[alias]).strip()
                if process:
                    break
        record["Process"] = process or "Unknown Process"

        rm_val = None
        for alias in RM_ALIASES:
            if alias in raw.columns:
                rm_val = parse_numeric(row[alias])
                if rm_val is not None:
                    break
        record["Rm"] = rm_val

        a_val = None
        for alias in A_ALIASES:
            if alias in raw.columns:
                a_val = parse_numeric(row[alias])
                if a_val is not None:
                    break
        record["A"] = a_val

        src = str(row["source"]).strip() if "source" in raw.columns and pd.notna(row["source"]) else source_name
        record["source"] = src
        record["source_file"] = source_name
        rows.append(record)

    return pd.DataFrame(rows)


def normalize_xlsx(path: Path, source_name: str) -> pd.DataFrame:
    """读取 ti-data.xlsx 并映射到统一 schema。"""
    raw = pd.read_excel(path)
    xlsx_elements = ["Al", "V", "Mo", "Nb", "Ta", "Cr", "Fe", "Mn", "Ni", "Co",
                      "W", "Zr", "Sn", "Si", "Cu", "O", "N", "C", "H"]
    rows: list[dict] = []

    for _, row in raw.iterrows():
        record: dict = {el: 0.0 for el in ELEMENTS}

        for el in xlsx_elements:
            if el in raw.columns:
                val = parse_numeric(row[el])
                if val is not None:
                    record[el] = val

        # TiB 不在标准 schema，但参与 Bal. 平衡计算
        tib = parse_numeric(row.get("TiB")) or 0.0
        ti_val = parse_numeric(row.get("Ti"))
        if ti_val is None:
            others_sum = sum(record[el] for el in ELEMENTS if el != "Ti") + tib
            ti_val = max(0.0, 100.0 - others_sum)
        record["Ti"] = ti_val

        process = ""
        for alias in ["process", "整体工艺", "工艺", "Process"]:
            if alias in raw.columns and pd.notna(row[alias]):
                text = str(row[alias]).strip()
                if text:
                    process = text
                    break
        record["Process"] = process or "Unknown Process"

        rm_val = parse_numeric(row.get("抗拉强度/MPa"))
        record["Rm"] = rm_val

        a_val = parse_numeric(row.get("断裂延伸率/%"))
        if a_val is None:
            a_val = parse_numeric(row.get("均匀延伸率/%"))
        record["A"] = a_val

        src = str(row["DOI"]).strip() if "DOI" in raw.columns and pd.notna(row["DOI"]) else source_name
        record["source"] = src
        record["source_file"] = source_name
        rows.append(record)

    return pd.DataFrame(rows)


def load_source(path: Path) -> pd.DataFrame:
    name = path.name
    if path.suffix.lower() == ".csv":
        return normalize_csv(path, name)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return normalize_xlsx(path, name)
    raise ValueError(f"Unsupported file type: {path}")


def drop_invalid_performance(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    mask = df["Rm"].notna() & df["A"].notna()
    df = df[mask].copy()
    return df, before - len(df)


def drop_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    counts: dict[str, int] = {}
    rules = [
        ("Rm <= 0", lambda d: d["Rm"] <= 0),
        ("Rm > 2500", lambda d: d["Rm"] > 2500),
        ("A < 0", lambda d: d["A"] < 0),
        ("A > 100", lambda d: d["A"] > 100),
        ("O > 2", lambda d: d["O"] > 2),
        ("Al > 20", lambda d: d["Al"] > 20),
        ("V > 30", lambda d: d["V"] > 30),
    ]
    for label, rule in rules:
        cond = rule(df)
        n = int(cond.sum())
        if n:
            counts[label] = n
        df = df.loc[~cond].copy()
    return df, counts


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    key_cols = ELEMENTS + ["Process", "Rm", "A"]
    before = len(df)
    df = df.drop_duplicates(subset=key_cols, keep="first")
    return df, before - len(df)


def compute_moeq(row: pd.Series) -> float:
    moeq = (
        row["Mo"]
        + 0.67 * row["V"]
        + 0.44 * row["W"]
        + 0.28 * row["Nb"]
        + 0.22 * row["Ta"]
        + 1.6 * row["Cr"]
        + 1.25 * row["Ni"]
        + 1.7 * row["Mn"]
        + 1.7 * row["Co"]
        + 2.5 * row["Fe"]
    )
    return round(float(moeq), 2)


def classify_family(row: pd.Series) -> str:
    if (
        row["Ti"] > 95
        and row["Al"] < 1
        and row["V"] < 1
        and row["Mo"] < 1
    ):
        return "HighOxygen"
    moeq = row["Moeq"]
    if moeq < 2:
        return "Alpha"
    if moeq < 10:
        return "AlphaBeta"
    if moeq < 20:
        return "NearBeta"
    return "Beta"


def merge_nearbeta_beta(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """将 Beta 并入 NearBeta，供专家模型训练使用。返回合并前原始计数。"""
    raw_counts = {
        "NearBeta": int((df["Family"] == "NearBeta").sum()),
        "Beta": int((df["Family"] == "Beta").sum()),
    }
    df = df.copy()
    df.loc[df["Family"] == "Beta", "Family"] = "NearBeta"
    return df, raw_counts


def export_datasets(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_cols = ELEMENTS + ["Process", "Rm", "A", "Moeq", "Family", "source"]
    master_path = output_dir / "master_dataset.csv"
    df[out_cols].to_csv(master_path, index=False, encoding="utf-8")
    print(f"Wrote {master_path} ({len(df)} rows)")

    for family, fname in EXPERT_DATASET_FILES.items():
        sub = df[df["Family"] == family]
        path = output_dir / fname
        sub[out_cols].to_csv(path, index=False, encoding="utf-8")
        print(f"Wrote {path} ({len(sub)} rows)")

    # 不再单独导出 beta_dataset.csv
    legacy_beta = output_dir / "beta_dataset.csv"
    if legacy_beta.is_file():
        legacy_beta.unlink()
        print(f"Removed legacy {legacy_beta}")


def build_report(
    source_stats: list[dict],
    pipeline_stats: dict,
    family_counts: dict[str, int],
    moeq_stats: dict,
    warnings: list[str],
    report_path: Path,
    merge_info: dict[str, int] | None = None,
) -> None:
    total = sum(family_counts.values())
    lines = [
        "# Titanium Dataset Construction Report",
        "",
        "> 自动生成于 Phase 1 数据集整合（docs/18_数据集整合规范.md）",
        "",
        "## 1. 数据来源统计",
        "",
        "| 文件 | 原始行数 | 整合后行数 |",
        "|------|----------|------------|",
    ]
    for s in source_stats:
        lines.append(f"| {s['file']} | {s['raw_rows']} | {s['normalized_rows']} |")

    lines += [
        "",
        "## 2. 清洗前后样本数变化",
        "",
        f"- 合并后总行数: **{pipeline_stats['merged']}**",
        f"- 删除性能缺失: **{pipeline_stats['missing_performance']}**",
        f"- 删除异常值: **{pipeline_stats['outliers_removed']}**",
        f"- 删除完全重复: **{pipeline_stats['duplicates_removed']}**",
        f"- 最终样本数: **{pipeline_stats['final']}**",
        "",
        "### 异常值明细",
        "",
    ]
    for label, count in pipeline_stats.get("outlier_detail", {}).items():
        lines.append(f"- {label}: {count}")

    lines += [
        "",
        "## 3. Moeq 分布",
        "",
        f"- 最小值: {moeq_stats['min']}",
        f"- 最大值: {moeq_stats['max']}",
        f"- 平均值: {moeq_stats['mean']}",
        f"- 中位数: {moeq_stats['median']}",
        "",
        "## 4. Family 分布",
        "",
        "> NearBeta 已包含原 Beta 样本（Moeq ≥ 10 的 β 相合金统一归入 NearBeta 专家集）。",
        "",
        "| Family | 样本数 | 占比 |",
        "|--------|--------|------|",
    ]
    for fam in EXPERT_FAMILIES:
        n = family_counts.get(fam, 0)
        pct = f"{100 * n / total:.1f}%" if total else "0%"
        lines.append(f"| {fam} | {n} | {pct} |")

    lines += ["", "## 5. 各体系样本占比", ""]
    for fam in EXPERT_FAMILIES:
        n = family_counts.get(fam, 0)
        pct = f"{100 * n / total:.1f}%" if total else "0%"
        lines.append(f"- **{fam}**: {n} ({pct})")

    lines += ["", "## 6. 后续专家模型训练建议", ""]
    for fam in EXPERT_FAMILIES:
        n = family_counts.get(fam, 0)
        if n >= MIN_SAMPLES_WARNING:
            lines.append(f"- **{fam}** ({n} 条): 样本量充足，可独立训练专家模型。")
        elif n > 0:
            lines.append(
                f"- **{fam}** ({n} 条): 样本量不足（<{MIN_SAMPLES_WARNING}），"
                "建议与邻近体系合并训练。"
            )
        else:
            lines.append(f"- **{fam}** (0 条): 无样本，无法训练。")

    lines += ["", "## 7. NearBeta 与 Beta 合并", ""]
    if merge_info:
        nb = merge_info.get("NearBeta", 0)
        beta = merge_info.get("Beta", 0)
        lines.append(
            f"- **已合并**: 原 NearBeta {nb} 条 + 原 Beta {beta} 条 → "
            f"NearBeta 专家集 **{nb + beta}** 条（`nearbeta_dataset.csv`）。"
        )
    else:
        lines.append("- 未执行合并。")

    lines += ["", "## 8. 对 Agent Router 的数据支持情况分析", ""]
    covered = [f for f in EXPERT_FAMILIES if family_counts.get(f, 0) >= MIN_SAMPLES_WARNING]
    partial = [f for f in EXPERT_FAMILIES if 0 < family_counts.get(f, 0) < MIN_SAMPLES_WARNING]
    empty = [f for f in EXPERT_FAMILIES if family_counts.get(f, 0) == 0]
    lines.append(f"- 可独立路由的体系 ({len(covered)}): {', '.join(covered) or '无'}")
    lines.append(f"- 需合并/谨慎路由的体系 ({len(partial)}): {', '.join(partial) or '无'}")
    lines.append(f"- 无数据支持的体系 ({len(empty)}): {', '.join(empty) or '无'}")
    lines.append(
        f"- 总样本 **{total}** 条，覆盖 **{len([f for f in EXPERT_FAMILIES if family_counts.get(f, 0) > 0])}/4** "
        "个专家模型体系，可支撑 Agent Model Router 的初步验证。"
    )

    if warnings:
        lines += ["", "## 警告", ""]
        for w in warnings:
            lines.append(f"- {w}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report: {report_path}")


def main() -> int:
    args = _parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    source_stats: list[dict] = []
    frames: list[pd.DataFrame] = []
    warnings: list[str] = []

    for fname in INPUT_FILES:
        path = data_dir / fname
        if not path.is_file():
            warnings.append(f"Missing input file: {path}")
            print(f"WARNING: {path} not found, skipping.")
            continue
        raw_count = 0
        if path.suffix.lower() == ".csv":
            raw_count = sum(1 for _ in open(path, encoding="utf-8", errors="replace")) - 1
        else:
            raw_count = len(pd.read_excel(path))
        df = load_source(path)
        source_stats.append({
            "file": fname,
            "raw_rows": raw_count,
            "normalized_rows": len(df),
        })
        frames.append(df)
        print(f"Loaded {fname}: {len(df)} rows")

    if not frames:
        print("ERROR: No input files loaded.")
        return 1

    merged = pd.concat(frames, ignore_index=True)
    merged_count = len(merged)

    merged, missing_perf = drop_invalid_performance(merged)
    merged, outlier_detail = drop_outliers(merged)
    outliers_removed = sum(outlier_detail.values())
    merged, dup_removed = deduplicate(merged)

    for el in ELEMENTS:
        merged[el] = merged[el].fillna(0.0).astype(float)
    merged["Process"] = merged["Process"].fillna("Unknown Process")

    merged["Moeq"] = merged.apply(compute_moeq, axis=1)
    merged["Family"] = merged.apply(classify_family, axis=1)

    merged, merge_info = merge_nearbeta_beta(merged)

    family_counts = {fam: int((merged["Family"] == fam).sum()) for fam in EXPERT_FAMILIES}
    for fam, n in family_counts.items():
        if 0 < n < MIN_SAMPLES_WARNING:
            warnings.append(
                f"Family {fam} 仅 {n} 条样本，不足 {MIN_SAMPLES_WARNING}，"
                "建议与邻近体系合并训练。"
            )

    moeq_stats = {
        "min": round(float(merged["Moeq"].min()), 2),
        "max": round(float(merged["Moeq"].max()), 2),
        "mean": round(float(merged["Moeq"].mean()), 2),
        "median": round(float(merged["Moeq"].median()), 2),
    }

    pipeline_stats = {
        "merged": merged_count,
        "missing_performance": missing_perf,
        "outliers_removed": outliers_removed,
        "outlier_detail": outlier_detail,
        "duplicates_removed": dup_removed,
        "final": len(merged),
    }

    export_datasets(merged, output_dir)
    build_report(
        source_stats,
        pipeline_stats,
        family_counts,
        moeq_stats,
        warnings,
        args.report_path.resolve(),
        merge_info=merge_info,
    )

    print("\n=== Summary ===")
    print(f"Final samples: {len(merged)}")
    for fam in EXPERT_FAMILIES:
        print(f"  {fam}: {family_counts[fam]}")
    print(f"  (merged NearBeta = {merge_info['NearBeta']} + Beta {merge_info['Beta']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
