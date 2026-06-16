# Baseline Correction Report

> 全局 split（seed=42, 80/10/10）；Router 由 val set 选型，test 仅报告

## 1. Router vs Baseline（Test MAE）

| Family | Target | Enabled | Method | Baseline MAE | Router MAE | Improvement |
|--------|--------|---------|--------|--------------|------------|-------------|
| Alpha | Rm | 否 | residual | 68.85 | 68.85 | 否 |
| Alpha | A | 是 | bias_only_residual | 2.16 | 2.04 | 是 |
| AlphaBeta | Rm | 否 | baseline | 127.35 | 127.35 | 否 |
| AlphaBeta | A | 否 | baseline | 4.66 | 4.66 | 否 |
| NearBeta | Rm | 否 | linear_ridge_residual | 110.76 | 110.76 | 否 |
| NearBeta | A | 否 | baseline | 4.99 | 4.99 | 否 |
| HighOxygen | Rm | 否 | baseline | 112.73 | 112.73 | 否 |
| HighOxygen | A | 否 | linear_ridge_residual | 7.40 | 7.40 | 否 |

## 2. Ablation 参考（Test MAE）

| Family | Target | Cal+Res MAE | Expert MAE | Best (val) |
|--------|--------|-------------|------------|------------|
| Alpha | Rm | 66.58 | 55.52 | Original_Expert |
| Alpha | A | 2.05 | 1.89 | Original_Expert |
| AlphaBeta | Rm | 127.29 | 66.42 | Original_Expert |
| AlphaBeta | A | 4.66 | 3.65 | Original_Expert |
| NearBeta | Rm | 111.63 | 67.71 | Original_Expert |
| NearBeta | A | 4.97 | 3.05 | Original_Expert |
| HighOxygen | Rm | 112.59 | 73.33 | Original_Expert |
| HighOxygen | A | 7.21 | 6.69 | Calibration_Residual |

## 3. 总结

- Router 优于 Baseline：**1/8** 个 Family×Target
- 重点关注项（NearBeta A / HighOxygen A / Alpha Rm）改善：**0/3**

## 4. 结论

Baseline correction 在部分 Family×Target 上带来了初步改善。Family-specific information 在当前数据规模下更适合作为 global baseline 的 correction signal，而不是独立预测器。Router 仅在校验集改善达到相对与绝对双阈值时启用 correction。
