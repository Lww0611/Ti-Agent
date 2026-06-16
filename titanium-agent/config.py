"""应用配置（环境变量 / .env）。"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml_paths import REPO_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str = (
        "mysql+pymysql://root:password@127.0.0.1:3306/titanium_agent"
        "?charset=utf8mb4"
    )

    # 会话历史：每个 session_id 最多保留条数（FR-01 / FR-06）
    conversation_history_limit: int = 20

    # Phase4：Prediction / Design 模型路径（默认指向仓库根 predict/、inverse/）
    bert_xgb_weights_dir: Path = REPO_ROOT / "predict"
    cvae_ckpt: Path = REPO_ROOT / "inverse" / "cvae_composition.pt"
    cvae_scaler: Path = REPO_ROOT / "inverse" / "cond_scaler.pkl"
    cvae_constraints_path: Path = REPO_ROOT / "inverse" / "element_constraints.json"
    design_verify_process: str = "as-received"
    bert_embedding_dim: int = 384

    # V2 Baseline Correction Pipeline
    use_v2_correction: bool = Field(default=False, alias="USE_V2_CORRECTION")
    v2_baseline_dir: Path = REPO_ROOT / "predict" / "baseline"
    v2_correction_dir: Path = REPO_ROOT / "predict" / "correction"

    # Phase5：Qwen Agent（OpenAI 兼容 / DashScope）
    qwen_api_key: str = Field(default="", alias="QWEN_API_KEY")
    qwen_api_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-plus"
    qwen_temperature: float = 0.2
    qwen_timeout_seconds: float = 120.0
    agent_max_tool_rounds: int = 6

    @model_validator(mode="after")
    def _dashscope_key_fallback(self) -> "Settings":
        import os

        if not self.qwen_api_key.strip():
            alt = os.getenv("DASHSCOPE_API_KEY", "").strip()
            if alt:
                object.__setattr__(self, "qwen_api_key", alt)
        return self

    @field_validator(
        "bert_xgb_weights_dir",
        "cvae_ckpt",
        "cvae_scaler",
        "cvae_constraints_path",
        "v2_baseline_dir",
        "v2_correction_dir",
        mode="before",
    )
    @classmethod
    def _resolve_path(cls, v: str | Path) -> Path:
        p = Path(v)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p.resolve()

    def ml_paths_exist(self) -> dict[str, bool]:
        """检查 ML 权重文件是否存在。"""
        w = self.bert_xgb_weights_dir
        return {
            "bert_xgb_weights_dir": w.is_dir(),
            "manifest.json": (w / "manifest.json").is_file(),
            "encoder": (w / "encoder" / "model.safetensors").is_file(),
            "strength_xgb.json": (w / "strength_xgb.json").is_file(),
            "elongation_xgb.json": (w / "elongation_xgb.json").is_file(),
            "cvae_ckpt": self.cvae_ckpt.is_file(),
            "cvae_scaler": self.cvae_scaler.is_file(),
            "cvae_constraints": self.cvae_constraints_path.is_file(),
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
