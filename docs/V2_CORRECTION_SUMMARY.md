# V2 Baseline Correction 阶段性总结

> 本文档说明 V2 correction 的设计结论、实验发现与运行方式。V2 **默认关闭**，不影响 V1 生产路径。

---

## 1. 为什么 Expert 不直接进入生产路由

Family Expert 在 **983 条全量 Baseline** 对比下，于各 Family 测试集上 **0/4 在 Rm、0/4 在 A 上优于 Baseline**（见 `docs/reports/Expert_Model_Evaluation_Report.md`）。

原因简要归纳：

- Baseline 在全量数据上训练，已见过各 Family 大部分样本；
- Expert 仅用 129–391 条子集，Rm 上数据量劣势明显；
- 即使正则化后，Expert test R² 仍普遍低于 Baseline。

Ablation 中 Expert 在部分 cell 的 test MAE 低于 Cal+Res，但 val 选型不稳定，且小样本过拟合风险高。**因此 Agent 生产路径不路由 Expert**，仅保留于 `predict/experts/` 供评估与后续研究。

---

## 2. 为什么采用 Baseline Correction

在 family-specific 数据有限时，体系相关信息更适合作为 **全局 Baseline 的校正信号**，而非独立预测器：

```text
Global Baseline → Family Calibration → Residual Expert → Gated Router
```

- **Calibration**：`bias_only` / `linear_ridge`，修正系统性偏差；
- **Residual**：XGB 学习 `y_true - y_baseline`，含标准化、clipping、gamma shrinkage；
- **Router**：仅在 **val set** 上选型，且需通过相对 + 绝对双阈值；
- **Multi-seed**：7 个 seed 稳定性过滤后，才最终 `enabled=true`。

---

## 3. Ablation 核心发现

详见 `docs/reports/Correction_Ablation_Report.md` 与 `results/v2_correction/correction_ablation_eval.csv`。

| 发现 | 说明 |
|------|------|
| Alpha Rm 改善来自 Residual | val 上 Calibration Δ≈0，Residual Δ≈4.76 MPa |
| Calibration 单独贡献有限 | 多数 Family×Target 上 Calibration ≈ Baseline |
| Cal+Res 不总是最优 | NearBeta Rm test：Residual alone (110.06) 优于 Cal+Res (111.63) |
| Expert test MAE 常最低 | 但未纳入生产（稳定性不足） |

---

## 4. 为什么最终只有 Alpha-A 启用

Pipeline 经历两阶段门控：

1. **Val gating**：相对改善 ≥1%、绝对改善 ≥ 阈值（Rm 2 MPa / A 0.1%）；
2. **Multi-seed stability**：win rate ≥ 60%，且 mean 改善仍过阈值。

`predict/correction/router_correction_config.json` 当前状态（seed=42 训练 + stability 过滤后）：

| Family×Target | enabled | 原因 |
|---------------|---------|------|
| **Alpha A** | **是** | val 通过 + 71% win rate + stable |
| Alpha Rm | 否 | mean test 绝对改善 1.58 MPa < 2 MPa |
| NearBeta Rm | 否 | val 曾通过，但 test win rate 14%，stability 失败 |
| HighOxygen A | 否 | win rate 57% < 60% |
| 其余 | 否 | val 未过阈值 |

Gated router test 结果：**1/8** Family×Target 优于 Baseline（Alpha A：2.16 → 2.04 MAE）。

---

## 5. V1 与 V2 运行方式

### V1（默认）

```env
USE_V2_CORRECTION=0
```

或不设置该变量。

- 入口：`titanium-agent/services/prediction_service.py` → `predict_v1()`
- 模型：`predict/` 根目录 V1 权重（`manifest.json` + XGB + `encoder/`）
- Agent 工具：`predict_material` → 同上
- **不使用** `predict/baseline/`、`predict/experts/`、`predict/correction/`

### V2（显式启用）

```env
USE_V2_CORRECTION=1
```

- 入口：`predict_v2()` → `predict/correction_pipeline.py`
- 主干：`predict/baseline/` 全局 Baseline
- 校正：`predict/correction/router_correction_config.json`
- **仍不路由 Expert**

验证：

```bash
cd titanium-agent
python scripts/verify_step2.py      # V1
python scripts/verify_correction.py # V2（需 USE_V2_CORRECTION 或仅测 pipeline）
```

### 重新训练 / 评估 V2

```bash
titanium-agent/.venv/bin/python predict/train_correction_pipeline.py
titanium-agent/.venv/bin/python predict/evaluate_correction_ablation.py
titanium-agent/.venv/bin/python predict/evaluate_correction_pipeline.py
titanium-agent/.venv/bin/python predict/evaluate_correction_multiseed.py
```

输出目录：`results/v2_correction/`。

---

## 6. 关键文件索引

| 类型 | 路径 |
|------|------|
| Router 配置 | `predict/correction/router_correction_config.json` |
| V2 Baseline 权重 | `predict/baseline/` |
| Expert 权重（评估） | `predict/experts/` |
| Residual 模型 | `predict/correction/{family}/` |
| 评估 CSV | `results/v2_correction/` |
| 报告 | `docs/reports/`、`docs/v2/README.md` |

---

## 7. 后续开发建议

- 继续 V2 时仅改 `predict/correction*`、`predict/train_correction_*`，勿动 V1 的 `predict/manifest.json` 与 `predict_v1` 路径；
- 新实验 CSV 写入 `results/v2_correction/`，勿混入 V1 目录；
- 若引入 Expert 路由，需单独实现 val-based Model Router，与 V1 开关并存。
