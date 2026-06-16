"""材料数据库只读统计（dataset API、SQL Tool 共用）。"""

from __future__ import annotations

import math
import re
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import ELEMENT_COLUMNS, TitaniumDataset

DEFAULT_ELEMENT_DISTRIBUTION = ["Ti", "Al", "Mo", "V"]
HISTOGRAM_BIN_COUNT = 10


def _round_value(value: float, decimals: int = 1) -> float:
    return round(value, decimals)


def _build_bins(
    db: Session,
    column,
    *,
    num_bins: int = HISTOGRAM_BIN_COUNT,
    label_decimals: int = 0,
) -> list[dict[str, int | str]]:
    """对数值列做等宽分箱 histogram。"""
    row = db.execute(
        select(
            func.min(column),
            func.max(column),
            func.count(column),
        ).where(column.is_not(None))
    ).one()

    min_v, max_v, total = row[0], row[1], row[2] or 0
    if total == 0 or min_v is None or max_v is None:
        return []

    min_f, max_f = float(min_v), float(max_v)
    if math.isclose(min_f, max_f):
        label = _format_range(min_f, max_f, label_decimals)
        return [{"range": label, "count": int(total)}]

    width = (max_f - min_f) / num_bins
    bins: list[dict[str, int | str]] = []

    for i in range(num_bins):
        low = min_f + i * width
        high = min_f + (i + 1) * width
        if i == num_bins - 1:
            condition = (column >= low) & (column <= max_f)
            high = max_f
        else:
            condition = (column >= low) & (column < high)

        count = db.scalar(select(func.count()).select_from(TitaniumDataset).where(condition)) or 0
        label = _format_range(low, high, label_decimals)
        bins.append({"range": label, "count": int(count)})

    return bins


def _format_range(low: float, high: float, decimals: int) -> str:
    if decimals == 0:
        return f"{low:.0f}-{high:.0f}"
    return f"{low:.{decimals}f}-{high:.{decimals}f}"


def get_dataset_overview(db: Session) -> dict:
    total = db.scalar(select(func.count()).select_from(TitaniumDataset)) or 0

    strength = db.execute(
        select(
            func.min(TitaniumDataset.strength),
            func.max(TitaniumDataset.strength),
            func.avg(TitaniumDataset.strength),
        ).where(TitaniumDataset.strength.is_not(None))
    ).one()

    elongation = db.execute(
        select(
            func.min(TitaniumDataset.elongation),
            func.max(TitaniumDataset.elongation),
            func.avg(TitaniumDataset.elongation),
        ).where(TitaniumDataset.elongation.is_not(None))
    ).one()

    def optional_float(value) -> float | None:
        return None if value is None else _round_value(float(value), 2)

    return {
        "total_samples": int(total),
        "strength_min": optional_float(strength[0]),
        "strength_max": optional_float(strength[1]),
        "strength_avg": optional_float(strength[2]),
        "elongation_min": optional_float(elongation[0]),
        "elongation_max": optional_float(elongation[1]),
        "elongation_avg": optional_float(elongation[2]),
    }


def get_strength_distribution(db: Session) -> dict:
    return {"bins": _build_bins(db, TitaniumDataset.strength, label_decimals=0)}


def get_elongation_distribution(db: Session) -> dict:
    return {"bins": _build_bins(db, TitaniumDataset.elongation, label_decimals=1)}


def get_element_distribution(db: Session, element: str | None = None) -> dict:
    if element is not None:
        if element not in ELEMENT_COLUMNS:
            raise ValueError(f"Unknown element: {element}")
        names = [element]
    else:
        names = DEFAULT_ELEMENT_DISTRIBUTION

    elements: list[dict] = []
    for name in names:
        col = getattr(TitaniumDataset, name)
        stats = db.execute(
            select(func.min(col), func.max(col), func.avg(col)).where(col.is_not(None))
        ).one()
        elements.append(
            {
                "name": name,
                "min": None if stats[0] is None else _round_value(float(stats[0]), 2),
                "max": None if stats[1] is None else _round_value(float(stats[1]), 2),
                "avg": None if stats[2] is None else _round_value(float(stats[2]), 2),
                "bins": _build_bins(db, col, label_decimals=1),
            }
        )

    return {"elements": elements}


def search_samples(
    db: Session,
    *,
    page: int = 1,
    page_size: int = 20,
    strength_min: float | None = None,
    strength_max: float | None = None,
    elongation_min: float | None = None,
    elongation_max: float | None = None,
    sort: str = "id_desc",
) -> dict[str, Any]:
    """分页查询样本列表。"""
    page = max(1, page)
    page_size = min(max(1, page_size), 100)

    filters = []
    if strength_min is not None:
        filters.append(TitaniumDataset.strength >= strength_min)
    if strength_max is not None:
        filters.append(TitaniumDataset.strength <= strength_max)
    if elongation_min is not None:
        filters.append(TitaniumDataset.elongation >= elongation_min)
    if elongation_max is not None:
        filters.append(TitaniumDataset.elongation <= elongation_max)

    count_q = select(func.count()).select_from(TitaniumDataset)
    for f in filters:
        count_q = count_q.where(f)
    total = db.scalar(count_q) or 0

    q = select(TitaniumDataset)
    for f in filters:
        q = q.where(f)

    if sort == "strength_desc":
        q = q.order_by(TitaniumDataset.strength.desc().nulls_last())
    elif sort == "strength_asc":
        q = q.order_by(TitaniumDataset.strength.asc().nulls_last())
    elif sort == "elongation_desc":
        q = q.order_by(TitaniumDataset.elongation.desc().nulls_last())
    else:
        q = q.order_by(TitaniumDataset.id.desc())

    offset = (page - 1) * page_size
    rows = db.scalars(q.offset(offset).limit(page_size)).all()

    items = []
    for row in rows:
        items.append(
            {
                "id": row.id,
                "composition": row.to_composition_dict(),
                "transition_temperature": row.transition_temperature,
                "process": row.process,
                "strength": row.strength,
                "elongation": row.elongation,
                "source": row.source,
            }
        )

    return {
        "page": page,
        "page_size": page_size,
        "total": int(total),
        "items": items,
    }


_PROCESS_KEYWORDS = [
    ("Solution", "固溶"),
    ("Aging", "时效"),
    ("LDED", "激光增材"),
    ("SPS", "放电烧结"),
    ("Ball milling", "球磨"),
    ("Quench", "淬火"),
    ("Anneal", "退火"),
]


def get_process_summary(db: Session) -> dict[str, Any]:
    """按工艺关键词分桶统计样本数。"""
    rows = db.scalars(
        select(TitaniumDataset.process).where(TitaniumDataset.process.is_not(None))
    ).all()
    buckets: dict[str, int] = {}
    other = 0
    for proc in rows:
        text = proc or ""
        matched = False
        for keyword, label in _PROCESS_KEYWORDS:
            if re.search(re.escape(keyword), text, re.IGNORECASE):
                buckets[label] = buckets.get(label, 0) + 1
                matched = True
                break
        if not matched:
            other += 1
    if other:
        buckets["其他"] = other
    items = [{"name": k, "count": v} for k, v in sorted(buckets.items(), key=lambda x: -x[1])]
    return {"items": items}


def get_transition_temperature_distribution(db: Session) -> dict:
    return {
        "bins": _build_bins(
            db,
            TitaniumDataset.transition_temperature,
            label_decimals=0,
        )
    }


def get_data_quality(db: Session) -> dict[str, Any]:
    """数据质量摘要。"""
    total = db.scalar(select(func.count()).select_from(TitaniumDataset)) or 0
    if total == 0:
        return {
            "total_samples": 0,
            "missing_strength": 0,
            "missing_elongation": 0,
            "missing_process": 0,
            "ti_sum_outliers": 0,
            "element_nonzero_rates": {},
        }

    missing_strength = db.scalar(
        select(func.count()).select_from(TitaniumDataset).where(TitaniumDataset.strength.is_(None))
    ) or 0
    missing_elongation = db.scalar(
        select(func.count())
        .select_from(TitaniumDataset)
        .where(TitaniumDataset.elongation.is_(None))
    ) or 0
    missing_process = db.scalar(
        select(func.count()).select_from(TitaniumDataset).where(TitaniumDataset.process.is_(None))
    ) or 0

    ti_outliers = 0
    rows = db.scalars(select(TitaniumDataset)).all()
    for row in rows:
        comp = row.to_composition_dict()
        s = sum(comp.values())
        if s < 95.0 or s > 105.0:
            ti_outliers += 1

    element_rates: dict[str, float] = {}
    for name in ELEMENT_COLUMNS:
        col = getattr(TitaniumDataset, name)
        nonzero = db.scalar(
            select(func.count()).select_from(TitaniumDataset).where(col > 0)
        ) or 0
        element_rates[name] = _round_value(nonzero / total * 100, 1)

    return {
        "total_samples": int(total),
        "missing_strength": int(missing_strength),
        "missing_elongation": int(missing_elongation),
        "missing_process": int(missing_process),
        "ti_sum_outliers": int(ti_outliers),
        "element_nonzero_rates": element_rates,
    }


def find_similar_samples(
    db: Session,
    composition: dict[str, float],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """按 L1 距离在库中检索成分最接近的样本。"""
    top_k = min(max(1, top_k), 20)
    target = {name: float(composition.get(name, 0.0)) for name in ELEMENT_COLUMNS}

    rows = db.scalars(select(TitaniumDataset)).all()
    scored: list[tuple[float, TitaniumDataset]] = []
    for row in rows:
        comp = row.to_composition_dict()
        dist = sum(abs(target.get(n, 0.0) - comp.get(n, 0.0)) for n in ELEMENT_COLUMNS)
        scored.append((dist, row))

    scored.sort(key=lambda x: x[0])
    items = []
    for dist, row in scored[:top_k]:
        items.append(
            {
                "id": row.id,
                "distance": _round_value(dist, 3),
                "composition": row.to_composition_dict(),
                "strength": row.strength,
                "elongation": row.elongation,
                "process": row.process,
                "source": row.source,
            }
        )
    return {"items": items, "top_k": top_k}
