# Phase5 验收报告

**日期**：2026-06-02  
**范围**：Qwen Agent + `POST /api/chat`  
**验收脚本**：[`titanium-agent/scripts/verify_step5.py`](../titanium-agent/scripts/verify_step5.py)

---

## 验收结论

**通过（Mock FC 冒烟）；配置 `QWEN_API_KEY` 后可调用真实 DashScope API。**

---

## 交付物

| 模块 | 说明 |
|------|------|
| [`agent/qwen_client.py`](../titanium-agent/agent/qwen_client.py) | OpenAI 兼容 `chat/completions`（httpx） |
| [`agent/prompts.py`](../titanium-agent/agent/prompts.py) | 系统 Prompt、历史压缩、workflow 文案 |
| [`agent/planner.py`](../titanium-agent/agent/planner.py) | FC 多轮循环、`run_chat`、Experiment 直调 Qwen |
| [`api/chat.py`](../titanium-agent/api/chat.py) | 接入 planner + `save_conversation_turn` |
| [`config.py`](../titanium-agent/config.py) | `QWEN_*` 配置项 |
| [`.env.example`](../titanium-agent/.env.example) | API Key / Base URL / Model |

---

## 行为说明

1. 加载同 `session_id` 最近 **20** 条历史，拼入多轮 messages  
2. Qwen 选择 Tool → `execute_tool` / `generate_experiment_advice`  
3. Tool 结果回传模型，直至无 `tool_calls` 或达最大轮次（6）  
4. 返回 `workflow` + `result`；`agent_response` 以 JSON 写入历史  

### Experiment Tool

不经过 `experiment_service`；`suggest_experiment` 在 planner 内第二次调用 Qwen（专家 Prompt）生成 `advice` 文本。

### 环境变量

| 变量 | 默认 |
|------|------|
| `QWEN_API_KEY` | （必填，真实调用） |
| `QWEN_API_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `QWEN_MODEL` | `qwen-plus`（可改为账号内 Qwen3-32B 对应模型名） |

---

## 复现

```bash
cd titanium-agent
cp .env.example .env   # 填入 QWEN_API_KEY
.venv/bin/python scripts/verify_step5.py
uvicorn main:app --reload --port 8000
# POST /api/chat  {"session_id":"demo","message":"..."}
```

---

## 下一步：第六阶段

Vue3 页面、ECharts、`api/index.js` 对接 `/api/chat`、`/api/predict`、`/api/design`、dataset 接口。
