# Correction Ablation Report

> 全局 split（seed=42, 80/10/10）；Ablation 模式下各方法均强制启用（不受 gate 限制）

## 1. Validation Ablation（MAE）

| Family | Target | Baseline | Calibration | Residual | Cal+Res | Expert | Best (val) |
|--------|--------|----------|-------------|----------|---------|--------|------------|
| Alpha | Rm | 65.18 | 65.18 | 60.43 | 60.43 | 48.53 | Original_Expert |
| Alpha | A | 3.14 | 3.10 | 2.90 | 2.88 | 2.69 | Original_Expert |
| AlphaBeta | Rm | 99.01 | 99.01 | 99.02 | 99.02 | 39.40 | Original_Expert |
| AlphaBeta | A | 4.47 | 4.47 | 4.44 | 4.44 | 2.78 | Original_Expert |
| NearBeta | Rm | 71.79 | 69.52 | 69.63 | 68.04 | 58.11 | Original_Expert |
| NearBeta | A | 6.39 | 6.39 | 6.38 | 6.38 | 4.68 | Original_Expert |
| HighOxygen | Rm | 111.67 | 111.67 | 111.72 | 111.72 | 95.98 | Original_Expert |
| HighOxygen | A | 7.07 | 6.65 | 6.95 | 6.58 | 7.06 | Calibration_Residual |

## 2. Test Ablation（MAE）

| Family | Target | Baseline | Calibration | Residual | Cal+Res | Expert | Best (val) | Test best MAE |
|--------|--------|----------|-------------|----------|---------|--------|------------|---------------|
| Alpha | Rm | 68.85 | 68.85 | 66.58 | 66.58 | 55.52 | Original_Expert | 55.52 |
| Alpha | A | 2.16 | 2.12 | 2.07 | 2.05 | 1.89 | Original_Expert | 1.89 |
| AlphaBeta | Rm | 127.35 | 127.35 | 127.29 | 127.29 | 66.42 | Original_Expert | 66.42 |
| AlphaBeta | A | 4.66 | 4.66 | 4.66 | 4.66 | 3.65 | Original_Expert | 3.65 |
| NearBeta | Rm | 110.76 | 110.94 | 110.06 | 111.63 | 67.71 | Original_Expert | 67.71 |
| NearBeta | A | 4.99 | 4.99 | 4.97 | 4.97 | 3.05 | Original_Expert | 3.05 |
| HighOxygen | Rm | 112.73 | 112.73 | 112.59 | 112.59 | 73.33 | Original_Expert | 73.33 |
| HighOxygen | A | 7.40 | 7.38 | 7.26 | 7.21 | 6.69 | Calibration_Residual | 7.21 |

## 3. 解读

- **Alpha Rm** (val): Calibration Δ=0.00, Residual Δ=4.76, Cal+Res Δ=4.76
- **NearBeta Rm** (val): Calibration Δ=2.27, Residual Δ=2.16, Cal+Res Δ=3.75
- **NearBeta A** (val): Calibration Δ=0.00, Residual Δ=0.01, Cal+Res Δ=0.01
