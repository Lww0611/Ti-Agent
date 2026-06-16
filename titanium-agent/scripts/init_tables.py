#!/usr/bin/env python3
"""根据 SQLAlchemy 元数据创建表。用法：cd titanium-agent && python scripts/init_tables.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database.session import init_db  # noqa: E402

if __name__ == "__main__":
    init_db()
    print("Tables created (or already exist).")
