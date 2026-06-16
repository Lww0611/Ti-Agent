# Baseline Model Training Report

> V2 Phase 2 统一 Baseline 模型（SentenceTransformer + XGBoost）

## 1. 数据集

- 数据文件: `master_dataset.csv`
- 样本数: **983**

### Family 分布

| Family | 样本数 | 占比 |
|--------|--------|------|
| AlphaBeta | 391 | 39.8% |
| NearBeta | 333 | 33.9% |
| Alpha | 130 | 13.2% |
| HighOxygen | 129 | 13.1% |

## 2. 特征

- 成分特征: 19 维（Ti, Al, V, …, C）
- Process embedding: 384 维（all-MiniLM-L6-v2）
- 总特征维度: 403

## 3. 训练配置

- SentenceTransformer 微调: **2 epoch**
- 数据划分: train 80% / val 10% / test 10%
- random_state: 42
- XGBoost: max_depth=6, eta=0.05, n_rounds=200, early_stopping=30

## 4. Test 集指标

| 目标 | R² | MAE | RMSE |
|------|-----|-----|------|
| Rm (抗拉强度) | 0.7062 | 107.07 | 171.29 |
| A (延伸率) | 0.4581 | 4.75 | 7.77 |

## 5. Train / Val 指标（过拟合参考）

| 划分 | 目标 | R² | MAE | RMSE |
|------|------|-----|-----|------|
| train | Rm | 0.9813 | 28.29 | 40.41 |
| train | A | 0.9445 | 1.72 | 2.31 |
| val | Rm | 0.7724 | 87.53 | 130.81 |
| val | A | 0.3105 | 5.36 | 8.69 |

## 6. 与 V1 对比说明

- V1 模型训练于 newdata3.csv（843 条），使用 22 元素 + transition temperature 特征。
- V2 Baseline 训练于 master_dataset.csv（983 条），使用 19 元素特征，数据与特征空间不同。
- **两者指标不可直接对比**，V2 Baseline 作为 Expert Models 的统一对照组。

## 7. Phase 3 接续建议

- 按 Family 分别训练 Expert Models（alpha / alphabeta / nearbeta / highoxygen）。
- 在各 Family 测试集上对比 Expert vs Baseline，验证专家模型优势。
- 权重目录: `predict/baseline/`（本模型），Expert 输出至 `predict/experts/`。
