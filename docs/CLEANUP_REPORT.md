# 工程清理报告（GitHub 上传前）

> 清理日期：2026-06-16  
> 目标：保留 V1 默认可运行、V2 代码与成果隔离、目录适合上传 GitHub。

---

## 1. 删除的文件

以下类型已从项目代码树中**移除**（非 archive）：

| 类型 | 说明 |
|------|------|
| `__pycache__/` | `predict/`、`inverse/`、`titanium-agent/` 下共 8 处 |
| `.DS_Store` | 项目根及 `data/`、`frontend/`、`inverse/`、`predict/`、`titanium-agent/` 等 |

未删除任何 `.py` 源码、模型权重或数据 master 文件。

---

## 2. 移至 archive 的文件

| 原路径 | 新路径 | 原因 |
|--------|--------|------|
| `newdata3.csv`（仓库根） | `archive/data_duplicates/newdata3.csv` | 与 `data/newdata3.csv` MD5 完全相同 |

`archive/README.md` 说明了归档用途。

---

## 3. 重新组织的路径

| 原路径 | 新路径 |
|--------|--------|
| `predict/results/*.csv`（7 个） | `results/v2_correction/*.csv` |

`predict/results/README.md` 指向新位置。  
`predict/correction_utils.py` 中 `RESULTS_DIR` 已改为 `results/v2_correction/`。

**未移动**（保持原路径以免破坏引用）：

- `predict/correction/router_correction_config.json`
- `predict/baseline/`、`predict/experts/`、`predict/correction/`
- `predict/` 根目录 V1 权重
- `docs/reports/*.md`

---

## 4. 保留的关键成果文件

### V1

- `predict/manifest.json`、`strength_xgb.json`、`elongation_xgb.json`、`encoder/`
- `predict/builder.py`、`bert_xgb_v2_model.py`、`train_bert_xgb_v2.py`
- `inverse/cvae_composition.pt`、`cond_scaler.pkl`
- `data/master_dataset.csv` 及 family 数据集

### V2

- `predict/baseline/`、`predict/experts/`、`predict/correction/`
- `predict/correction/router_correction_config.json`
- `predict/train_correction_pipeline.py`
- `predict/evaluate_correction_ablation.py`
- `predict/evaluate_correction_pipeline.py`
- `predict/evaluate_correction_multiseed.py`
- `predict/correction_train_core.py`、`correction_gating.py`、`correction_eval_core.py`
- `results/v2_correction/` 下 7 个 CSV
- `docs/reports/` 评估报告 6 份
- `docs/V2_CORRECTION_SUMMARY.md`、`docs/v2/README.md`

---

## 5. V1 默认运行路径

```text
Agent predict_material
  → titanium-agent/services/prediction_service.predict()
  → USE_V2_CORRECTION=0（默认）
  → predict_v1()
  → BertXGBV2Model(weights_dir=predict/)   # V1 根目录权重
  → build_features()                       # V1 特征 schema
```

配置：`titanium-agent/config.py` 默认 `use_v2_correction=False`；`.env.example` 中 `USE_V2_CORRECTION=0`。

---

## 6. V2 启用方式

在 `titanium-agent/.env` 中设置：

```env
USE_V2_CORRECTION=1
```

运行路径：

```text
predict_v2() → CorrectionPipeline → predict/baseline/ + router_correction_config.json
```

关闭 V2：设为 `0` 或删除该变量。

---

## 7. `.gitignore` 变更

**新增** 仓库根 `.gitignore`，涵盖：

- Python 缓存、虚拟环境
- `.env`、`.cursor/`、IDE 目录
- `frontend/node_modules/`、`frontend/dist/`
- 临时 CSV 模式、日志、Jupyter checkpoint

**保留** 原有：

- `frontend/.gitignore`
- `titanium-agent/.gitignore`（补充说明见根 `.gitignore`）

**未忽略**（需上传或本地放置才能运行）：

- `predict/` 下模型权重（约 529 MB）
- `inverse/*.pt`
- `data/*.csv`

---

## 8. 需人工确认的大文件

| 路径 | 约大小 | 建议 |
|------|--------|------|
| `predict/encoder/` + `baseline/encoder/` + `experts/*/encoder/` | ~522 MB | 5 份 BERT encoder 中 baseline 与 4 expert 相同 hash；可考虑 Git LFS 或文档说明 `train_baseline.py` / `train_expert_models.py` 再生成 |
| `predict/*.json`（XGB） | ~1 MB | 可提交 |
| `predict/correction/` | ~436 KB | 可提交 |
| `titanium-agent/.venv/` | ~1 GB | **已 gitignore，不上传** |
| `frontend/node_modules/` | ~200 MB | **已 gitignore** |
| `titanium-agent/.env` | 小 | **已 gitignore，含密钥** |

---

## 9. 上传 GitHub 前还需注意

1. **不要提交** `titanium-agent/.env`（仅提交 `.env.example`）。
2. **模型权重**：若仓库体积超限，使用 Git LFS 或在 README 中写清训练命令再生权重。
3. **首次 clone 后**：`cd titanium-agent && python -m venv .venv && pip install -r requirements.txt`。
4. **V1  smoke test**：`python scripts/verify_step2.py`。
5. **V2 smoke test**：先 `train_correction_pipeline.py`（若权重已有可跳过），再 `verify_correction.py`。
6. **前端**：`cd frontend && npm install && npm run build`（`dist/` 不提交）。
7. 仓库当前**未** `git init`；上传前需自行 `git init` / 关联 remote。

---

## 10. 新增文档

| 文件 | 用途 |
|------|------|
| `docs/V2_CORRECTION_SUMMARY.md` | V2 结论与 V1/V2 差异 |
| `docs/v2/README.md` | V2 文档索引 |
| `docs/CLEANUP_REPORT.md` | 本报告 |
| `results/README.md` | 结果目录说明 |
| `archive/README.md` | 归档说明 |
| `predict/results/README.md` | 迁移说明 |

---

## 11. 验收自检

| 项 | 状态 |
|----|------|
| V1 默认 `USE_V2_CORRECTION=0` | 是 |
| V2 代码与配置保留 | 是 |
| V2 评估 CSV 在 `results/v2_correction/` | 是 |
| 无根目录 stray CSV | 是 |
| 根 `.gitignore` 存在 | 是 |
| `.env.example` 含 V2 开关 | 是 |
| V1 预测路径未改 | 是 |
