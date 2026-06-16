# Agent驱动的钛合金智能设计平台

设计文档位于 `docs/`。代码按六阶段迭代开发，**架构以文档为准，不做擅自调整**。

## 仓库布局

```text
AgentDemo- v1/
├── docs/                 # 设计文档与评估报告
├── data/                 # 数据集（master + family CSV）
├── predict/              # V1 预测权重 + V2 baseline/expert/correction 代码
├── inverse/              # CVAE 逆向设计权重
├── results/v2_correction/  # V2 评估 CSV（与 V1 隔离）
├── archive/              # 已移出的重复/过程文件
├── titanium-agent/       # FastAPI + Qwen Agent 后端
└── frontend/             # Vue3 前端
```

## V1 / V2 预测版本

| 版本 | 默认 | 环境变量 | 模型路径 |
|------|------|----------|----------|
| **V1** | **是** | `USE_V2_CORRECTION=0` 或不设置 | `predict/` 根目录 |
| V2 Correction | 否 | `USE_V2_CORRECTION=1` | `predict/baseline/` + `predict/correction/` |

- V1：Agent 与 API 默认行为，见 `titanium-agent/services/prediction_service.py`。
- V2：Baseline + Correction Router，**不路由 Expert**；详见 [docs/V2_CORRECTION_SUMMARY.md](docs/V2_CORRECTION_SUMMARY.md)。
- 清理说明：[docs/CLEANUP_REPORT.md](docs/CLEANUP_REPORT.md)

## 快速启动（V1）

```bash
cd titanium-agent
cp .env.example .env          # 编辑数据库与 QWEN_API_KEY
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/verify_step2.py   # V1 预测 smoke test
uvicorn main:app --reload
```

启用 V2：在 `.env` 中设 `USE_V2_CORRECTION=1`，并确保 `predict/baseline/` 与 `predict/correction/router_correction_config.json` 存在。

## 模型权重说明

V1 依赖 `predict/manifest.json`、`strength_xgb.json`、`elongation_xgb.json`、`encoder/`（约 90 MB）。  
V2 额外需要 `predict/baseline/`、`predict/correction/`（约 440 MB 含 expert 评估权重）。

若 GitHub 不上传大文件，clone 后运行：

```bash
python predict/train_bert_xgb_v2.py    # 或已有 V1 权重包
python predict/train_baseline.py       # V2 baseline
python predict/train_correction_pipeline.py  # V2 router
```

## 设计文档索引

| 文档 | 说明 |
|------|------|
| [01_需求规格说明书.md](docs/01_需求规格说明书.md) | 功能与非功能需求 |
| [02_系统架构设计.md](docs/02_系统架构设计.md) | 总体架构与模块职责 |
| [10_项目进度与接续开发指南.md](docs/10_项目进度与接续开发指南.md) | **新对话同步入口（必读）** |
| [V2_CORRECTION_SUMMARY.md](docs/V2_CORRECTION_SUMMARY.md) | V2 阶段性结论 |
| [CLEANUP_REPORT.md](docs/CLEANUP_REPORT.md) | GitHub 上传前清理报告 |

详细后端说明见 [titanium-agent/README.md](./titanium-agent/README.md)。

## 当前进度

- [x] 第一阶段：项目目录结构
- [x] 第二–三阶段：数据库 + FastAPI
- [x] Phase4 预验证
- [x] Phase5 Qwen Agent（见 docs/Phase5_Qwen_Real_Verification_Report.md）
- [x] V2 Baseline Correction 实验（默认关闭，见 docs/v2/）
- [ ] 第六阶段：Vue3 前端完善
