# 模型权重说明

本目录为 [06_项目目录结构.md](../../docs/06_项目目录结构.md) 中的约定占位；**当前运行时权重不在此目录**，而在仓库根目录，由 [`config.py`](../config.py) 默认指向。

## 实际布局（Phase4，零拷贝）

```text
AgentDemo- v1/
├── predict/                          # BERT-XGB-v2（Prediction）
│   ├── manifest.json
│   ├── strength_xgb.json
│   ├── elongation_xgb.json
│   ├── encoder/                      # SentenceTransformer（含 model.safetensors）
│   ├── builder.py, process_rewriter.py, bert_xgb_v2_model.py, base.py
│   └── …
└── inverse/                          # CVAE（Design）
    ├── cvae_composition.pt
    ├── cond_scaler.pkl
    ├── element_constraints.json        # 14 元素 [min,max]
    └── cvae_generator.py
```

## 环境变量（`.env`）

| 变量 | 默认 |
|------|------|
| `BERT_XGB_WEIGHTS_DIR` | `{仓库根}/predict` |
| `CVAE_CKPT` | `{仓库根}/inverse/cvae_composition.pt` |
| `CVAE_SCALER` | `{仓库根}/inverse/cond_scaler.pkl` |
| `CVAE_CONSTRAINTS_PATH` | `{仓库根}/inverse/element_constraints.json` |
| `DESIGN_VERIFY_PROCESS` | `as-received` |
| `BERT_EMBEDDING_DIM` | `384`（与 manifest 一致） |

## 导入方式

`main.py` 启动时调用 `ml_paths.ensure_repo_root_on_path()`，使 `from predict.*`、`from inverse.*` 可导入。

## 本目录 `models/` 用途

可将权重**复制或软链**到此处以符合旧文档命名，但**非必须**；当前实现不依赖 `models/strength_model.pkl` 等旧文件名。

大文件不纳入 Git（见 `titanium-agent/.gitignore` 与仓库根 `.gitignore` 规则）。
