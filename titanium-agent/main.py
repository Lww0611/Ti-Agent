"""
FastAPI 应用入口。

技术栈：FastAPI + SQLAlchemy + MySQL + Qwen3-32B API（Agent 第五阶段）
"""

from ml_paths import ensure_repo_root_on_path

ensure_repo_root_on_path()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import chat, dataset, design, health, history, predict

app = FastAPI(
    title="钛合金智能设计平台",
    description="Agent驱动的钛合金性能预测与逆向设计 API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 健康检查（无 /api 前缀）
app.include_router(health.router)

# 业务 API（/api 前缀）
api_router_prefix = "/api"
app.include_router(chat.router, prefix=api_router_prefix)
app.include_router(predict.router, prefix=api_router_prefix)
app.include_router(design.router, prefix=api_router_prefix)
app.include_router(history.router, prefix=api_router_prefix)
app.include_router(dataset.router, prefix=api_router_prefix)
