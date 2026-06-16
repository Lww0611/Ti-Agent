# Phase4 接入前验证报告

验证时间：2026-06-01  
环境：Python 3.11.15（`titanium-agent/.venv`）

---

## 验证1：CVAE Checkpoint

**状态：✅ 通过（可加载、可采样）**

### 1. 顶层结构

```python
checkpoint.keys()
# dict_keys(['model_state_dict', 'config', 'meta'])
```

### 2. meta 信息

```json
{
  "elements": [
    "Ti", "Al", "Sn", "V", "Zr", "Mo", "Cr", "Nb", "Ta", "Fe", "Si", "O", "C", "N"
  ]
}
```

**不存在**：`feature_names`、`element_ranges`、`constraints`、`feature_ranges`。

### 3. config

```json
{
  "input_dim": 14,
  "cond_dim": 2,
  "latent_dim": 8,
  "hidden_dim": 32
}
```

### 4. constraints 来源结论

**情况B**：checkpoint **未**保存约束范围。

`CompositionGenerator.sample_compositions()` 中 `constraints` 为**必填**参数（无默认值）。  
`_decoder_rows_to_compositions` 使用 `constraints.get(ele, [0.0, 0.0])`：若传入 `{}`，非 Ti 元素在 `max_v<=0` 时成分恒为 0。

**结论**：需要单独维护 `element_constraints.json`（至少覆盖 meta 中 14 个元素）。

### 5. 冒烟采样

使用临时 constraints（Ti `[0,100]`，其余 `[0,20]`）已成功采样 3 组，模型与 `cond_scaler.pkl` 可正常加载。

**附注**：`cond_scaler.pkl` 由 sklearn 1.6.1 保存，当前环境 1.8.0 有 `InconsistentVersionWarning`，但未阻塞推理。

---

## 验证2：CVAE 元素顺序

**状态：⚠ 需要映射（与平台 22 元素规范不一致）**

### meta["elements"]（14 维，非 22 维）

```python
["Ti", "Al", "Sn", "V", "Zr", "Mo", "Cr", "Nb", "Ta", "Fe", "Si", "O", "C", "N"]
```

### 平台标准顺序（22 维）

```python
["Ti", "Mo", "Al", "Sn", "V", "Zr", "Cr", "Nb", "Ta", "Fe",
 "W", "Si", "O", "C", "N", "H", "Ni", "Cu", "B", "Mn", "Y", "Zn"]
```

### 对比

| 维度 | 说明 |
|------|------|
| 元素个数 | CVAE **14** vs 平台 **22** |
| 顺序 | 在 14 个共有元素上，顺序与平台索引不一致（如 CVAE 第 2 位为 Al，平台 Al 索引为 2，但 Mo 在 CVAE 索引 5、平台索引 1） |

CVAE 输出为 **`Dict[元素符号, 含量]`**，不按数组下标交付，故 **Prediction 验证** 可直接按符号填入 `builder`（缺省元素补 0）。

**后续 design_service 必须**：

1. 为 14 个 CVAE 元素提供 `constraints`（来自 `element_constraints.json`）。
2. API 若要求 22 元素 `composition`，将 CVAE 未生成的 8 元素（W、H、Ni、Cu、B、Mn、Y、Zn）补 **0.0**，键名仍用平台符号。

**不是**对 14 个输出做下标重排，而是 **补全 + 约束文件**。

---

## 验证3：Prediction 推理

**状态：✅ 成功输出预测值**

### 依赖

已安装：`torch 2.12`、`transformers 4.57`、`sentence-transformers 3.4.1`、`xgboost 2.1.4`、`numpy`、`scikit-learn 1.8`、`joblib`。

### 已修复（迁移/路径，未改算法）

| 文件 | 修改 |
|------|------|
| `predict/builder.py` | `from predict.process_rewriter import rewrite_process_text` |
| `predict/bert_xgb_v2_model.py` | `from predict.base import BaseModel` |
| `predict/bert_xgb_v2_model.py` | `base_dir = Path(__file__).resolve().parent`（权重在 `predict/` 下） |

### 权重文件

| 文件 | 状态 |
|------|------|
| `predict/manifest.json` | ✅ |
| `predict/strength_xgb.json` | ✅ |
| `predict/elongation_xgb.json` | ✅ |
| `predict/encoder/model.safetensors` | ✅ |

### 测试样例与结果

```python
payload = {
    "elements": {"Al": 6.0, "V": 4.0},
    "heatTreatmentMode": "text",
    "heatTreatmentText": "solution 950C 1h WQ",
}
# Process 经 rewrite: "Solution: 950.0°C for 1.0h, cooled by Water Quench (WQ)."
# Ti (wt%): 90.0（自动平衡）
# transition temperature: 882.0

result = {
    "model": "BERT-XGB-v2",
    "strength": 935.07,
    "elongation": 14.28,
    ...
}
```

### 环境提示（未阻塞）

- SentenceTransformer：encoder 由 ST **5.3.0** 保存，当前 **3.4.1**，有版本警告，推理仍成功。

---

## element_constraints.json 模板（14 元素，待旧项目校准）

```json
{
  "Ti": [0, 100],
  "Al": [0, 15],
  "Sn": [0, 10],
  "V": [0, 15],
  "Zr": [0, 5],
  "Mo": [0, 20],
  "Cr": [0, 5],
  "Nb": [0, 5],
  "Ta": [0, 5],
  "Fe": [0, 5],
  "Si": [0, 2],
  "O": [0, 0.5],
  "C": [0, 0.5],
  "N": [0, 0.5]
}
```

**说明**：上表为验证用临时范围，**实施前请用旧项目真实上下界替换**，否则生成成分分布可能偏离原系统。

---

## 是否允许进入 Phase4

### 结论B（已与产品方确认 2026-06-01）

```text
允许进入 Phase4-Step1

已确认决策：
1. 设计阶段以 CVAE 14 元素为准；其余 8 元素需要时补 0
2. SentenceTransformer 暂不升级（有警告，推理已通过）
3. cond_scaler.pkl 暂不重导出（有警告，采样已通过）

Step3 前须落盘：
- inverse/element_constraints.json（14 元素；模板见上文）

接续开发见：docs/10_项目进度与接续开发指南.md
```
