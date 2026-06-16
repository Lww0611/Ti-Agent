# Correction Stability Report

> Multi-seed evaluation (seeds=[0, 1, 2, 3, 4, 42, 3407]); fixed baseline, varying split only

| Family | Target | Method | Win Rate | Mean Δ MAE | Stable | Val42 Enabled |
|--------|--------|--------|----------|------------|--------|---------------|
| Alpha | A | bias_only_residual | 71% | 0.11 | 是 | 是 |
| Alpha | Rm | residual | 71% | 1.58 | 否 | 是 |
| AlphaBeta | A | linear_ridge_residual | 71% | 0.11 | 是 | 是 |
| AlphaBeta | Rm | linear_ridge | 43% | 2.05 | 否 | 否 |
| HighOxygen | A | linear_ridge | 57% | 0.08 | 否 | 否 |
| HighOxygen | Rm | baseline | 14% | -0.47 | 否 | 否 |
| NearBeta | A | linear_ridge_residual | 71% | 0.14 | 是 | 是 |
| NearBeta | Rm | baseline | 14% | -0.89 | 否 | 是 |

## 稳定启用规则

- Win rate ≥ 60%
- Mean absolute & relative improvement ≥ target thresholds
