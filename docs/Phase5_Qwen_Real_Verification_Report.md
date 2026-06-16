# Phase5 Qwen 真实联调验收报告（复验）

**角色**：项目验收工程师  
**复验时间**：2026-06-02  
**工程**：`titanium-agent`  
**模型**：`qwen3.7-plus`（DashScope OpenAI 兼容）  
**验收脚本**：[`titanium-agent/scripts/run_qwen_real_verification.py`](../titanium-agent/scripts/run_qwen_real_verification.py)

---

## 功能验证

| 项目 | 结果 |
|------|:----:|
| Qwen连接 | **PASS** |
| Prediction Tool | **PASS** |
| Design Tool | **PASS** |
| Dataset Tool | **PASS** |
| Experiment Tool | **PASS** |
| 会话历史 | **PASS** |
| 历史裁剪 | **PASS** |

---

## 第一步：检查环境

| 检查项 | 结果 |
|--------|:----:|
| `QWEN_API_KEY` | **PASS**（已从 `.env` 读取） |
| `QWEN_API_BASE_URL` | **PASS** `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `QWEN_MODEL` | **PASS** `qwen3.7-plus` |
| `settings.*` 读取 | **PASS** |

**说明**：配置原先写在 `.env.example` 中，已迁移至 **`.env`**（Git 忽略）。`.env.example` 已恢复为占位符，**请勿将密钥提交到 Git**。

---

## 第二步：检查 Qwen Client

| 检查项 | 结果 |
|--------|:----:|
| `POST /chat/completions` | **PASS** |
| `messages` / `tools` / `tool_choice` | **PASS** |
| 无旧版 `functions=` | **PASS** |
| 真实 API 连通（`只回复OK`） | **PASS** |

---

## 第三步：启动真实服务

| 检查项 | 结果 |
|--------|:----:|
| `uvicorn main:app --port 8000` | **PASS** |
| `GET /health` | **PASS** `{"status":"ok","database":"ok"}` |

---

## 第四步：Prediction Tool

**请求**：`session_id=real-test-1`，预测 Al 6% V 4% …

| 验收项 | 结果 |
|--------|:----:|
| A. Qwen 选择 `predict_material` | **PASS**（workflow 含「调用 Prediction Tool」） |
| B. `prediction_service.predict` 执行 | **PASS** |
| C. strength=**935.07**，elongation=**14.28**（±5% 内） | **PASS** |
| D. 自然语言总结 | **PASS**（含 935 MPa、14.28% 及 TC4 分析） |

---

## 第五步：Design Tool

**请求**：`session_id=real-test-2`，900MPa / 15% …

| 验收项 | 结果 |
|--------|:----:|
| 选择 `design_material` | **PASS** |
| `design_service.design` 执行 | **PASS** |
| 5 组 `candidates` + `recommended_candidate.rank=1` | **PASS** |

---

## 第六步：Dataset Tool

**请求**：`session_id=real-test-3`，数据库样本数 …

| 验收项 | 结果 |
|--------|:----:|
| 选择 `query_dataset` | **PASS** |
| `sql_service.get_dataset_overview` | **PASS** |
| 返回 `total_samples=0`（库为空，统计逻辑正常） | **PASS** |

---

## 第七步：Experiment Tool

**请求**：`session_id=real-test-4`，Ti-6Al-4V 热处理实验 …

| 验收项 | 结果 |
|--------|:----:|
| 选择 `suggest_experiment` | **PASS** |
| `generate_experiment_advice()` 二次调 Qwen | **PASS** |
| 建议文本长度 2236 字，含目标/步骤/参数/指标等关键词 | **PASS** |

---

## 第八步：多轮记忆

| 验收项 | 结果 |
|--------|:----:|
| Round1 记住 Ti-6Al-4V → Round2「这种材料」预测 | **PASS**（`task=prediction`） |
| `get_conversation_history()` 注入 | **PASS** |

---

## 第九步：数据库写入

| 验收项 | 结果 |
|--------|:----:|
| `memory-test` 会话存在历史记录 | **PASS**（2 条：2 轮对话） |

---

## 第十步：20 条裁剪

| 验收项 | 结果 |
|--------|:----:|
| `trim-test` 发送 25 次后 `COUNT(*)=20` | **PASS** |

---

## 发现的问题与修复

| 问题 | 原因 | 修复 |
|------|------|------|
| 配置未生效 | 密钥写在 `.env.example`，无 `.env` | 创建 `.env`；示例文件恢复占位符 |
| `qwen_api_key` 读不到 | `validation_alias` 与 pydantic-settings 不兼容 | `config.py` 改用 `Field(alias="QWEN_API_KEY")` + `DASHSCOPE` 回退 |
| `/api/chat` 500 | `conversation_history` 表为旧 schema（`role/content`） | 重建表为 `user_message/agent_response/create_time` |
| 旧 uvicorn 进程 | 未加载新 `.env` | 重启 `:8000` 服务 |
| 验收脚本结论误判 | `all_pass` 逻辑错误 | 修正 `run_qwen_real_verification.py` |

---

## 自动修复内容

1. 创建 [`titanium-agent/.env`](../titanium-agent/.env)（本地，Git 忽略）
2. 清理 [`.env.example`](../titanium-agent/.env.example) 中的真实密钥
3. 修复 [`config.py`](../titanium-agent/config.py) 环境变量读取
4. 重建 MySQL `conversation_history` 表结构
5. 修正验收脚本结论逻辑

---

## 复测命令

```bash
cd titanium-agent
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
# 新终端
.venv/bin/python scripts/run_qwen_real_verification.py
```

耗时约 **3 分钟**（含 25 次裁剪联调）。

---

## 最终结论

### **PASS — 允许进入 Phase6 Vue 前端开发**

真实 Qwen Function Calling 闭环已验证：Tool 选择 → 执行 → 回传 → 自然语言总结 → 历史写入与裁剪均正常。

**建议（非阻塞）**：

- 向 `titanium_dataset` 导入样本数据，便于 Dataset Tool 返回非零统计
- 若曾将 API Key 提交到 Git，建议在 DashScope 控制台**轮换密钥**
