# API接口设计

## POST /api/chat

### Request

```json
{
  "session_id": "123",
  "message": "帮我设计1000MPa的钛合金"
}
```

### Response

```json
{
  "workflow": [
    "识别任务",
    "调用CVAE",
    "性能验证"
  ],
  "result": {}
}
```

`result` 结构随任务类型变化，与对应 Tool 输出一致（预测、设计、查询、实验建议）。

---

## POST /api/predict

### Request

```json
{
  "composition": {
    "Al": 6,
    "Mo": 2,
    "V": 4
  },
  "transition_temperature": 0,
  "process": "Solution treatment..."
}
```

说明：

* `composition` 可为稀疏字典，服务层按 [07_模型输入规范.md](./07_模型输入规范.md) 补零。
* `transition_temperature` 可选；未传时按 `0.0` 处理。

### Response

```json
{
  "strength": 1020,
  "elongation": 15.2
}
```

---

## POST /api/design

### Request

```json
{
  "target_strength": 1000,
  "target_elongation": 15
}
```

### Response

```json
{
  "candidates": [
    {
      "rank": 1,
      "composition": {
        "Ti": 80,
        "Al": 6,
        "Mo": 2,
        "V": 4
      },
      "predicted_strength": 1020,
      "predicted_elongation": 15.1,
      "strength_error": 20,
      "elongation_error": 0.1,
      "total_error": 20.1
    }
  ],
  "recommended_candidate": {
    "rank": 1,
    "composition": {},
    "predicted_strength": 1020,
    "predicted_elongation": 15.1,
    "strength_error": 20,
    "elongation_error": 0.1,
    "total_error": 20.1
  }
}
```

说明：

* 固定返回 **5** 组 `candidates`（由 CVAE 生成，见 [07_模型输入规范.md](./07_模型输入规范.md)）。
* 排序规则：`total_error` 升序，`rank` 从 1 开始。
* `recommended_candidate` 为 `rank == 1` 的项，字段与 `candidates` 单项相同。
* `composition` 为 22 元素字典（`CVAE_ELEMENT_ORDER`）。

---

## GET /api/history/{session_id}

返回该会话历史对话列表（按 `create_time` 升序或降序，实现时固定一种并在代码注释中说明）。

### Response 示例

```json
{
  "session_id": "123",
  "records": [
    {
      "id": 1,
      "user_message": "帮我预测性能",
      "agent_response": "...",
      "create_time": "2026-05-31T10:00:00"
    }
  ]
}
```

---

## DELETE /api/history/{session_id}

删除该 `session_id` 下全部历史记录（FR-06）。

### Response 示例

```json
{
  "deleted": true,
  "session_id": "123"
}
```

---

## 数据可视化接口（FR-07）

统计与聚合**在后端完成**，前端 `DatasetView` 仅负责 ECharts 渲染，不承担 SQL 聚合逻辑。

### GET /api/dataset/overview

数据总览。

```json
{
  "total_samples": 1250,
  "strength_min": 850,
  "strength_max": 1200,
  "strength_avg": 1025.5,
  "elongation_min": 5.0,
  "elongation_max": 22.0,
  "elongation_avg": 14.2
}
```

### GET /api/dataset/strength-distribution

抗拉强度分布（ECharts 直方图 / 柱状图）。

```json
{
  "bins": [
    { "range": "850-900", "count": 120 },
    { "range": "900-950", "count": 200 }
  ]
}
```

### GET /api/dataset/elongation-distribution

延伸率分布。

```json
{
  "bins": [
    { "range": "5-8", "count": 80 },
    { "range": "8-11", "count": 150 }
  ]
}
```

### GET /api/dataset/element-distribution

元素含量分布（可按元素查询，默认返回主要元素统计）。

Query 参数（可选）：

* `element`：如 `Al`、`Mo`；未传时返回多元素摘要。

```json
{
  "elements": [
    {
      "name": "Al",
      "min": 0,
      "max": 8,
      "avg": 5.2,
      "bins": [
        { "range": "0-2", "count": 100 },
        { "range": "2-4", "count": 300 }
      ]
    }
  ]
}
```

---

## 接口与模块映射

| 路径 | 实现文件 |
|------|----------|
| `/api/chat` | `api/chat.py` |
| `/api/predict` | `api/predict.py` |
| `/api/design` | `api/design.py` |
| `/api/history/{session_id}` | `api/history.py` |
| `/api/dataset/*` | `api/dataset.py` |
