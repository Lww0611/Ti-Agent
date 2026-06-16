#!/usr/bin/env python3
"""将 CSV 导入 titanium_dataset。用法：cd titanium-agent && python scripts/import_dataset.py"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, inspect

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from database.models import TitaniumDataset  # noqa: E402
from database.session import SessionLocal, engine, init_db  # noqa: E402
from services import sql_service  # noqa: E402

CSV_COLUMN_MAP: dict[str, str] = {
    "Ti (wt%)": "Ti",
    "Mo (wt%)": "Mo",
    "Al (wt%)": "Al",
    "Sn (wt%)": "Sn",
    "V (wt%)": "V",
    "Zr (wt%)": "Zr",
    "Cr (wt%)": "Cr",
    "Nb (wt%)": "Nb",
    "Ta (wt%)": "Ta",
    "Fe (wt%)": "Fe",
    "W (wt%)": "W",
    "Si (wt%)": "Si",
    "O (wt%)": "O",
    "C (wt%)": "C",
    "N (wt%)": "N",
    "H (wt%)": "H",
    "Ni (wt%)": "Ni",
    "Cu (wt%)": "Cu",
    "B (wt%)": "B",
    "Mn (wt%)": "Mn",
    "Y (wt%)": "Y",
    "Zn (wt%)": "Zn",
    "transition temperature (°C)": "transition_temperature",
    "Process": "process",
    "Strength (MPa)": "strength",
    "Elongation (%)": "elongation",
    "source": "source",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import titanium_dataset from CSV")
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "newdata3.csv",
        help="CSV file path (default: ../newdata3.csv)",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="Delete all rows in titanium_dataset before import",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse only, do not write to database",
    )
    parser.add_argument(
        "--recreate-table",
        action="store_true",
        help="Drop and recreate titanium_dataset (fixes legacy schema)",
    )
    return parser.parse_args()


def _schema_matches() -> bool:
    insp = inspect(engine)
    if "titanium_dataset" not in insp.get_table_names():
        return False
    cols = {c["name"] for c in insp.get_columns("titanium_dataset")}
    required = {"Ti", "Al", "strength", "elongation", "process", "source"}
    return required.issubset(cols)


def _recreate_table() -> None:
    TitaniumDataset.__table__.drop(engine, checkfirst=True)
    TitaniumDataset.__table__.create(engine)
    print("Recreated titanium_dataset with current ORM schema.")


def _row_to_model(row: pd.Series) -> TitaniumDataset | None:
    data: dict = {}
    for csv_col, field in CSV_COLUMN_MAP.items():
        if csv_col not in row.index:
            continue
        val = row[csv_col]
        if pd.isna(val):
            data[field] = None
            continue
        if field in ("process", "source"):
            data[field] = str(val).strip() or None
        else:
            data[field] = float(val)
    if not data:
        return None
    return TitaniumDataset(**data)


def main() -> int:
    args = _parse_args()
    csv_path = args.csv.resolve()
    if not csv_path.is_file():
        print(f"ERROR: CSV not found: {csv_path}")
        return 1

    df = pd.read_csv(csv_path)
    missing = [c for c in CSV_COLUMN_MAP if c not in df.columns]
    if missing:
        print(f"ERROR: CSV missing columns: {missing}")
        return 1

    rows: list[TitaniumDataset] = []
    skipped = 0
    for _, row in df.iterrows():
        model = _row_to_model(row)
        if model is None:
            skipped += 1
            continue
        rows.append(model)

    print(f"Parsed {len(rows)} rows from {csv_path.name} (skipped {skipped})")

    if args.dry_run:
        print("Dry-run: no database writes.")
        return 0

    if args.recreate_table or not _schema_matches():
        if not _schema_matches() and not args.recreate_table:
            print("Legacy schema detected; recreating titanium_dataset...")
        _recreate_table()
    else:
        init_db()

    db = SessionLocal()
    try:
        if args.truncate and _schema_matches():
            db.execute(delete(TitaniumDataset))
            db.commit()
            print("Truncated titanium_dataset.")

        db.add_all(rows)
        db.commit()
        inserted = len(rows)
        overview = sql_service.get_dataset_overview(db)
        print(f"inserted={inserted} skipped={skipped}")
        print(f"overview: total_samples={overview['total_samples']}")
        print(
            f"  strength {overview['strength_min']}–{overview['strength_max']} MPa "
            f"(avg {overview['strength_avg']})"
        )
        print(
            f"  elongation {overview['elongation_min']}–{overview['elongation_max']} % "
            f"(avg {overview['elongation_avg']})"
        )
    except Exception as exc:
        db.rollback()
        print(f"ERROR: {exc}")
        return 1
    finally:
        db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
