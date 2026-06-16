# V2 文档索引

V2（Baseline Correction）与 V1 隔离：**默认关闭**，通过 `USE_V2_CORRECTION=1` 启用。

| 文档 | 说明 |
|------|------|
| [V2_CORRECTION_SUMMARY.md](../V2_CORRECTION_SUMMARY.md) | 阶段性结论与 V1/V2 运行差异 |
| [reports/Expert_Model_Evaluation_Report.md](../reports/Expert_Model_Evaluation_Report.md) | Expert vs Baseline |
| [reports/Correction_Ablation_Report.md](../reports/Correction_Ablation_Report.md) | Ablation |
| [reports/Correction_Stability_Report.md](../reports/Correction_Stability_Report.md) | Multi-seed 稳定性 |
| [reports/Baseline_Correction_Report.md](../reports/Baseline_Correction_Report.md) | Gated router test 结果 |

代码与配置：

```text
predict/baseline/              # V2 全局 Baseline 权重
predict/experts/               # Family Expert（评估用，生产不路由）
predict/correction/          # Router 配置 + Residual 模型
predict/train_correction_pipeline.py
predict/evaluate_correction_*.py
results/v2_correction/         # 评估 CSV
```
