# Agent设计文档

## Agent模型

Qwen3-32B API

---

## Agent职责

### 任务识别

识别：

* 性能预测
* 逆向设计
* 数据查询
* 实验建议

---

### Tool调用

根据任务自动调用工具（Function Calling）。

---

## Tool列表

| Tool | 实现方式 | 说明 |
|------|----------|------|
| Prediction Tool | `services/prediction_service.py` | BERT + XGBoost，见 [07_模型输入规范.md](./07_模型输入规范.md) |
| Design Tool | `services/design_service.py` | CVAE + Prediction 验证与排序 |
| SQL Tool | `services/sql_service.py` | 只读查询 `titanium_dataset` |
| Experiment Tool | **Agent 内直接调用 Qwen** | 见下文 |

---

## Experiment Tool 设计说明

Experiment Tool **不作为独立后端服务**，**不新增** `experiment_service.py`。

### 原因

实验建议由大模型生成；若经独立 Service 再调 Qwen，将与 Agent 主对话形成**重复 LLM 调用**。

### 实现方式

1. Agent 识别为「实验建议」任务。
2. 在 `agent/planner.py`（或 `agent/tools.py` 中的薄封装）内，**直接调用 Qwen API**，将用户提供的候选方案 / 材料体系写入 Prompt。
3. Function Calling 层**保留 Experiment Tool 的 schema 定义**（名称、参数、描述），供 Qwen 选择与填参。
4. Tool 执行函数返回文本建议，并入 `workflow` 与 `result`。

```text
用户 → Agent（识别实验建议）→ Qwen（生成建议）→ 返回结果
```

**不经过** `services/` 下的 Experiment 模块。

---

## Agent输出格式

工作流：

✓ 识别任务

✓ 调用工具

✓ 获取结果

✓ 完成响应

最终结果：

具体预测结果、设计方案、查询结果或实验建议文本。

`POST /api/chat` 响应中的 `result` 字段与上述 Tool 输出结构一致。
