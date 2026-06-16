"""仓库根目录与 ML 包 import 路径 bootstrap。"""

import sys
from pathlib import Path

# titanium-agent/ml_paths.py → parent = titanium-agent → parent = 仓库根
REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_repo_root_on_path() -> Path:
    """将仓库根加入 sys.path，使 `from predict.*` / `from inverse.*` 可导入。"""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return REPO_ROOT
