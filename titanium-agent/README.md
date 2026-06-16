# Agent驱动的钛合金智能设计平台

前后端分离架构，目录结构严格遵循 `docs/06_项目目录结构.md`。

## 目录说明

| 目录 | 职责 |
|------|------|
| `agent/` | Qwen Agent：任务识别、Tool 调度、Prompt |
| `api/` | FastAPI 路由层 |
| `services/` | 预测、逆向设计、SQL（**无** experiment_service） |
| `api/dataset.py` | 数据可视化四个 GET 接口 |
| `database/` | SQLAlchemy 实体与会话 |
| `models/` | 离线模型权重（BERT、XGBoost、CVAE） |
| `backend/` | 预留扩展目录（与架构文档一致） |

## 数据库（第二阶段）

```bash
# 1. 创建库
mysql -e "CREATE DATABASE IF NOT EXISTS titanium_agent CHARACTER SET utf8mb4;"

# 2. 配置连接
cp .env.example .env   # 编辑 DATABASE_URL

# 3. 建表（二选一）
mysql -u root -p titanium_agent < scripts/init_db.sql
# 或
python scripts/init_tables.py
```

会话历史：每个 `session_id` 最多保留 20 条（`save_conversation_turn` 自动裁剪）。

## 虚拟环境与 API 启动（第三阶段）

```bash
cd titanium-agent

# 创建并激活虚拟环境（Python 3.11，仅需一次）
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python --version                   # 应显示 3.11.x

cp .env.example .env               # 配置 DATABASE_URL
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

不激活 venv 时也可直接运行：

```bash
.venv/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

| 方法 | 路径 | 状态 |
|------|------|------|
| GET | `/health` | 已实现 |
| GET | `/api/history/{session_id}` | 已实现 |
| DELETE | `/api/history/{session_id}` | 已实现 |
| GET | `/api/dataset/overview` 等 4 个 | 已实现 |
| POST | `/api/chat` | stub |
| POST | `/api/predict` | stub（501） |
| POST | `/api/design` | stub（501） |

文档：<http://127.0.0.1:8000/docs>

## 开发阶段

1. 项目目录结构
2. 数据库模型
3. FastAPI 接口（已完成）
4. Prediction / Design Tool（**等待 predict.py、cvae_inference.py、模型文件**）
5. Qwen Function Calling
6. Vue3 前端

## 启动（后续阶段完成后）

```bash
# 后端（使用 .venv）
cd titanium-agent
source .venv/bin/activate
uvicorn main:app --reload

# 前端
cd frontend
npm install
npm run dev
```
