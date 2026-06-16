#!/usr/bin/env python3
"""Phase4-Step1 离线验收脚本。在 titanium-agent/ 下运行：.venv/bin/python scripts/verify_step1.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 确保从 titanium-agent/ 运行时能 import 本地模块
_TA_ROOT = Path(__file__).resolve().parent.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import REPO_ROOT, ensure_repo_root_on_path  # noqa: E402
from config import get_settings  # noqa: E402


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    failed = False

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failed
        if not ok:
            failed = True
        results.append((name, ok, detail))

    ensure_repo_root_on_path()

    # REPO_ROOT
    predict_dir = REPO_ROOT / "predict"
    inverse_dir = REPO_ROOT / "inverse"
    check(
        "REPO_ROOT 正确",
        predict_dir.is_dir() and inverse_dir.is_dir(),
        str(REPO_ROOT),
    )

    # config
    settings = get_settings()
    check(
        "config.py 生效",
        settings.bert_xgb_weights_dir == predict_dir.resolve()
        and settings.cvae_ckpt == (inverse_dir / "cvae_composition.pt").resolve()
        and settings.design_verify_process == "as-received"
        and settings.bert_embedding_dim == 384,
        f"weights={settings.bert_xgb_weights_dir}",
    )

    env_example = _TA_ROOT / ".env.example"
    env_text = env_example.read_text(encoding="utf-8")
    check(
        ".env.example 更新",
        all(k in env_text for k in ("BERT_XGB_WEIGHTS_DIR", "CVAE_CKPT", "DESIGN_VERIFY_PROCESS")),
        str(env_example),
    )

    # BertXGBV2Model
    from predict.builder import build_features  # noqa: E402
    from predict.bert_xgb_v2_model import BertXGBV2Model  # noqa: E402

    model = BertXGBV2Model()
    check("BertXGBV2Model 加载成功", model.encoder is not None)

    process_text = "solution 950C 1h WQ"
    emb = model.encoder.encode([process_text], convert_to_numpy=True)
    emb_dim = int(emb.shape[-1])
    check(
        "SentenceTransformer encode 成功（384维）",
        emb_dim == 384,
        f"shape={emb.shape}",
    )

    check(
        "strength_xgb.json 加载成功",
        model.strength_booster is not None,
        str(model.strength_path),
    )
    check(
        "elongation_xgb.json 加载成功",
        model.elongation_booster is not None,
        str(model.elongation_path),
    )

    payload = {
        "elements": {"Al": 6, "V": 4},
        "heatTreatmentMode": "text",
        "heatTreatmentText": process_text,
    }
    features = build_features(payload)
    pred = model.predict(features)
    strength_ok = 900 <= pred["strength"] <= 970
    elong_ok = 10 <= pred["elongation"] <= 20
    check(
        "完整 predict() 推理成功",
        strength_ok and elong_ok,
        json.dumps(pred, ensure_ascii=False),
    )

    # CVAE
    import torch  # noqa: E402
    from inverse.cvae_generator import CompositionGenerator  # noqa: E402

    ckpt = torch.load(str(settings.cvae_ckpt), map_location="cpu", weights_only=False)
    check(
        "CVAE checkpoint 加载成功",
        "model_state_dict" in ckpt and "meta" in ckpt,
        f"elements={ckpt.get('meta', {}).get('elements', [])}",
    )

    # Step2 未开始
    pred_svc = (_TA_ROOT / "services" / "prediction_service.py").read_text(encoding="utf-8")
    design_svc = (_TA_ROOT / "services" / "design_service.py").read_text(encoding="utf-8")
    check(
        "未开始 prediction_service",
        "def predict" not in pred_svc and "BertXGBV2Model" not in pred_svc,
        "仍为 stub",
    )
    check(
        "未开始 design_service",
        "def design" not in design_svc and "CompositionGenerator" not in design_svc,
        "仍为 stub",
    )

    print("=" * 60)
    print("Phase4-Step1 验收结果")
    print("=" * 60)
    for name, ok, detail in results:
        mark = "✅" if ok else "❌"
        line = f"{mark} {name}"
        if detail:
            line += f"  ({detail})"
        print(line)
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
