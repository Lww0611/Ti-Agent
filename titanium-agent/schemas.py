"""API 请求/响应模型（对齐 docs/04_API接口设计.md）。"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# --- chat（第三阶段 stub）---


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    workflow: list[str]
    result: dict[str, Any] = Field(default_factory=dict)


# --- predict / design（第三阶段 stub）---


class PredictRequest(BaseModel):
    composition: dict[str, float] = Field(default_factory=dict)
    transition_temperature: float | None = None
    process: str = ""


class PredictResponse(BaseModel):
    strength: float
    elongation: float


class DesignRequest(BaseModel):
    target_strength: float
    target_elongation: float


class DesignCandidate(BaseModel):
    rank: int
    composition: dict[str, float]
    predicted_strength: float
    predicted_elongation: float
    strength_error: float
    elongation_error: float
    total_error: float


class DesignResponse(BaseModel):
    candidates: list[DesignCandidate]
    recommended_candidate: DesignCandidate | None = None


# --- history ---


class HistoryRecord(BaseModel):
    id: int
    user_message: str
    agent_response: str
    create_time: datetime

    model_config = {"from_attributes": True}


class HistoryListResponse(BaseModel):
    session_id: str
    records: list[HistoryRecord]


class HistoryDeleteResponse(BaseModel):
    deleted: bool
    session_id: str
    deleted_count: int = 0


# --- dataset ---


class DatasetOverviewResponse(BaseModel):
    total_samples: int
    strength_min: float | None = None
    strength_max: float | None = None
    strength_avg: float | None = None
    elongation_min: float | None = None
    elongation_max: float | None = None
    elongation_avg: float | None = None


class DistributionBin(BaseModel):
    range: str
    count: int


class DistributionResponse(BaseModel):
    bins: list[DistributionBin]


class ElementDistributionItem(BaseModel):
    name: str
    min: float | None = None
    max: float | None = None
    avg: float | None = None
    bins: list[DistributionBin]


class ElementDistributionResponse(BaseModel):
    elements: list[ElementDistributionItem]


class DatasetSampleItem(BaseModel):
    id: int
    composition: dict[str, float]
    transition_temperature: float | None = None
    process: str | None = None
    strength: float | None = None
    elongation: float | None = None
    source: str | None = None


class DatasetSamplesResponse(BaseModel):
    page: int
    page_size: int
    total: int
    items: list[DatasetSampleItem]


class ProcessSummaryItem(BaseModel):
    name: str
    count: int


class ProcessSummaryResponse(BaseModel):
    items: list[ProcessSummaryItem]


class DataQualityResponse(BaseModel):
    total_samples: int
    missing_strength: int
    missing_elongation: int
    missing_process: int
    ti_sum_outliers: int
    element_nonzero_rates: dict[str, float]


class SimilarSampleItem(BaseModel):
    id: int
    distance: float
    composition: dict[str, float]
    strength: float | None = None
    elongation: float | None = None
    process: str | None = None
    source: str | None = None


class SimilarSamplesRequest(BaseModel):
    composition: dict[str, float] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=1, le=20)


class SimilarSamplesResponse(BaseModel):
    top_k: int
    items: list[SimilarSampleItem]


# --- health ---


class HealthResponse(BaseModel):
    status: str
    database: str
