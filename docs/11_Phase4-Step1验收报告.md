# Phase4-Step1 验收报告

**日期**：2026-06-02  
**范围**：环境与路径基线（不含 prediction_service / design_service）  
**验收脚本**：[`titanium-agent/scripts/verify_step1.py`](../titanium-agent/scripts/verify_step1.py)

---

## 验收结论

**全部通过，允许进入 Step2（Prediction Service 开发）。**

---

## 检查项

| # | 检查项 | 结果 | 说明 |
|---|--------|:----:|------|
| 1 | REPO_ROOT 正确 | ✅ | `/Users/uu/Documents/AgentDemo- v1`；其下 `predict/`、`inverse/` 均存在 |
| 2 | config.py 生效 | ✅ | 默认 `bert_xgb_weights_dir` → `predict/`；`cvae_ckpt` → `inverse/cvae_composition.pt`；`design_verify_process=as-received`；`bert_embedding_dim=384` |
| 3 | .env.example 更新 | ✅ | 已含 `BERT_XGB_WEIGHTS_DIR`、`CVAE_CKPT`、`CVAE_SCALER`、`CVAE_CONSTRAINTS_PATH`、`DESIGN_VERIFY_PROCESS`、`BERT_EMBEDDING_DIM` |
| 4 | requirements 安装完成 | ✅ | `pip install -r requirements.txt` 成功；关键包：torch 2.12.0、transformers 4.57.6、sentence-transformers 3.4.1、xgboost 2.1.4、numpy 2.4.6、scikit-learn 1.8.0 |
| 5 | pip check 通过 | ✅ | `No broken requirements found.` |
| 6 | BertXGBV2Model 加载成功 | ✅ | SentenceTransformer + 双 XGBoost 初始化无报错 |
| 7 | SentenceTransformer encode 成功（384维） | ✅ | `shape=(1, 384)`，与 `manifest.json` 中 `embedding_dim` 一致 |
| 8 | strength_xgb.json 加载成功 | ✅ | `predict/strength_xgb.json` |
| 9 | elongation_xgb.json 加载成功 | ✅ | `predict/elongation_xgb.json` |
| 10 | 完整 predict() 推理成功 | ✅ | 样例 `Al=6, V=4, process=solution 950C 1h WQ` → **strength=935.07, elongation=14.28**（与 Phase4 预验证一致） |
| 11 | CVAE checkpoint 加载成功 | ✅ | `inverse/cvae_composition.pt`；`meta["elements"]` 为 14 元素 |
| 12 | 未开始 prediction_service | ✅ | [`services/prediction_service.py`](../titanium-agent/services/prediction_service.py) 仍为 docstring stub |
| 13 | 未开始 design_service | ✅ | [`services/design_service.py`](../titanium-agent/services/design_service.py) 仍为 docstring stub |

---

## Step1 交付物

| 文件 | 变更 |
|------|------|
| [`titanium-agent/ml_paths.py`](../titanium-agent/ml_paths.py) | 新增：`REPO_ROOT`、`ensure_repo_root_on_path()` |
| [`titanium-agent/config.py`](../titanium-agent/config.py) | 扩展 ML 路径与 `design_verify_process`、`bert_embedding_dim` |
| [`titanium-agent/main.py`](../titanium-agent/main.py) | 启动时调用 `ensure_repo_root_on_path()` |
| [`titanium-agent/.env.example`](../titanium-agent/.env.example) | 追加 Phase4 环境变量说明 |
| [`titanium-agent/requirements.txt`](../titanium-agent/requirements.txt) | 删除重复注释块，保留 ML 依赖 |
| [`docs/08_阶段四模型接入检查清单.md`](./08_阶段四模型接入检查清单.md) | 路径对齐真实文件名（`strength_xgb.json`、`cvae_composition.pt` 等） |
| [`titanium-agent/scripts/verify_step1.py`](../titanium-agent/scripts/verify_step1.py) | 新增：可重复执行的 Step1 验收脚本 |

---

## 路径策略（已确认）

- **权重零拷贝**：保留在仓库根 `predict/`、`inverse/`，不复制到 `titanium-agent/weights/`
- **导入方式**：`main.py` 将 `REPO_ROOT` 加入 `sys.path`，`from predict.*` / `from inverse.*` 与预验证命令一致
- **配置覆盖**：可通过 `.env` 覆盖各路径，相对路径解析为相对 `REPO_ROOT`

---

## 已知环境提示（未阻塞，沿用 docs/10 §4.3）

| 项 | 现象 | 决策 |
|----|------|------|
| SentenceTransformer | encoder 由 ST 5.3.0 保存，运行 3.4.1，加载时有版本警告 | 暂不升级，推理已通过 |
| scikit-learn | `cond_scaler.pkl` 由 1.6.1 保存，运行 1.8.0 | 暂不重导出，Step3 前 CVAE 采样再验 |

---

## 复现命令

```bash
cd titanium-agent
.venv/bin/pip install -r requirements.txt
.venv/bin/pip check
.venv/bin/python scripts/verify_step1.py
```

预期：脚本退出码 `0`，predict 样例输出 strength ≈ 935.07、elongation ≈ 14.28。

---

## 下一步：Step2

- 实现 [`services/prediction_service.py`](../titanium-agent/services/prediction_service.py)（单例 + API→builder 映射）
- [`api/predict.py`](../titanium-agent/api/predict.py) 去掉 501
- 冒烟：与上表数值一致

**Step3 前须落盘**：`inverse/element_constraints.json`（14 元素约束，不影响 Step2）。
