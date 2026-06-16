# Titanium Dataset Construction Report

> 自动生成于 Phase 1 数据集整合（docs/18_数据集整合规范.md）

## 1. 数据来源统计

| 文件 | 原始行数 | 整合后行数 |
|------|----------|------------|
| newdata3.csv | 843 | 843 |
| data5.csv | 98 | 98 |
| data6.csv | 173 | 173 |
| ti-data.xlsx | 93 | 93 |

## 2. 清洗前后样本数变化

- 合并后总行数: **1207**
- 删除性能缺失: **38**
- 删除异常值: **32**
- 删除完全重复: **154**
- 最终样本数: **983**

### 异常值明细

- Rm <= 0: 25
- O > 2: 3
- Al > 20: 4

## 3. Moeq 分布

- 最小值: 0.0
- 最大值: 41.25
- 平均值: 7.06
- 中位数: 5.44

## 4. Family 分布

> NearBeta 已包含原 Beta 样本（Moeq ≥ 10 的 β 相合金统一归入 NearBeta 专家集）。

| Family | 样本数 | 占比 |
|--------|--------|------|
| Alpha | 130 | 13.2% |
| AlphaBeta | 391 | 39.8% |
| NearBeta | 333 | 33.9% |
| HighOxygen | 129 | 13.1% |

## 5. 各体系样本占比

- **Alpha**: 130 (13.2%)
- **AlphaBeta**: 391 (39.8%)
- **NearBeta**: 333 (33.9%)
- **HighOxygen**: 129 (13.1%)

## 6. 后续专家模型训练建议

- **Alpha** (130 条): 样本量充足，可独立训练专家模型。
- **AlphaBeta** (391 条): 样本量充足，可独立训练专家模型。
- **NearBeta** (333 条): 样本量充足，可独立训练专家模型。
- **HighOxygen** (129 条): 样本量充足，可独立训练专家模型。

## 7. NearBeta 与 Beta 合并

- **已合并**: 原 NearBeta 311 条 + 原 Beta 22 条 → NearBeta 专家集 **333** 条（`nearbeta_dataset.csv`）。

## 8. 对 Agent Router 的数据支持情况分析

- 可独立路由的体系 (4): Alpha, AlphaBeta, NearBeta, HighOxygen
- 需合并/谨慎路由的体系 (0): 无
- 无数据支持的体系 (0): 无
- 总样本 **983** 条，覆盖 **4/4** 个专家模型体系，可支撑 Agent Model Router 的初步验证。
