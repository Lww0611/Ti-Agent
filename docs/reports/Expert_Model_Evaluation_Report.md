# Expert Model Evaluation Report

> Phase 4：各 Family 测试集上 Expert vs Baseline（与训练相同的 80/10/10 划分，seed=42）

## 1. 抗拉强度 Rm

| Family | n_test | Baseline R² | Expert R² | Baseline MAE | Expert MAE | Expert 更优 |
|--------|--------|-------------|-----------|--------------|------------|-------------|
| Alpha | 13 | 0.8699 | 0.6378 | 21.6 | 36.3 | 否 |
| AlphaBeta | 40 | 0.9303 | 0.7476 | 37.4 | 82.5 | 否 |
| NearBeta | 34 | 0.9300 | 0.7997 | 41.7 | 94.1 | 否 |
| HighOxygen | 13 | 0.8340 | 0.5801 | 74.3 | 142.4 | 否 |

## 2. 延伸率 A

| Family | n_test | Baseline R² | Expert R² | Baseline MAE | Expert MAE | Expert 更优 |
|--------|--------|-------------|-----------|--------------|------------|-------------|
| Alpha | 13 | 0.9378 | 0.8502 | 1.48 | 2.66 | 否 |
| AlphaBeta | 40 | 0.8427 | 0.2815 | 2.09 | 5.01 | 否 |
| NearBeta | 34 | 0.7023 | 0.2897 | 3.11 | 5.47 | 否 |
| HighOxygen | 13 | 0.7295 | 0.2613 | 3.63 | 6.97 | 否 |

## 3. 总结

- Rm：Expert 在 **0/4** 个 Family 上 R² 优于 Baseline
- A：Expert 在 **0/4** 个 Family 上 R² 优于 Baseline

## 4. 调参重训说明（v2 regularized）

### 此前效果差的原因

1. **严重过拟合**：403 维特征（19 元素 + 384 维 embedding）/ 仅 130–391 条样本，train R²≈0.99、test R²≈0.54。
2. **Encoder 二次微调**：在 130 条 Alpha 上 finetune 1 epoch，破坏 baseline 已学好的 Process 语义。
3. **XGBoost 容量过大**：max_depth=6 与 Baseline 相同，小样本下树过深。
4. **延伸率未单独正则**：A 噪声大，与 Rm 共用同一套超参。

### 改进措施

- 冻结 baseline encoder（finetune_epochs=0）
- 按样本量自适应 max_depth / reg_lambda / min_child_weight
- Rm 与 A 独立 XGBoost 超参（A 更强正则）

### Expert 自身 Test 指标变化

| Family | Rm R² (旧→新) | A R² (旧→新) | train-test gap (旧→新) |
|--------|---------------|--------------|------------------------|
| Alpha | 0.54 → 0.65 | 0.95 → 0.85 | 0.45 → 0.00 |
| AlphaBeta | 0.73 → 0.74 | 0.37 → 0.28 | — |
| NearBeta | 0.86 → 0.80 | -0.01 → 0.29 | — |
| HighOxygen | 0.74 → 0.60 | -0.06 → 0.26 | — |

### 为何 Rm 仍难超过 Baseline

Baseline 在 **983 条全量数据**上训练，已见过各 Family 大部分样本；Expert 仅用 129–391 条子集，
在 Rm 上数据量劣势明显。Expert 价值在于 **降低过拟合、改善延伸率**（NearBeta/HighOxygen 的 A 由负变正）。

**建议 Router 策略**：各 Family 在 val 集上对比 Expert/Baseline，择优使用；而非固定路由 Expert。
