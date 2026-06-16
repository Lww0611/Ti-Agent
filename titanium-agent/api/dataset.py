"""GET /api/dataset/* — 数据可视化统计（第三阶段完整实现）。"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from database.session import get_db
from schemas import (
    DataQualityResponse,
    DatasetOverviewResponse,
    DatasetSamplesResponse,
    DistributionResponse,
    ElementDistributionResponse,
    ProcessSummaryResponse,
    SimilarSamplesRequest,
    SimilarSamplesResponse,
)
from services import sql_service

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.get("/overview", response_model=DatasetOverviewResponse)
def dataset_overview(db: Session = Depends(get_db)) -> DatasetOverviewResponse:
    return DatasetOverviewResponse(**sql_service.get_dataset_overview(db))


@router.get("/strength-distribution", response_model=DistributionResponse)
def strength_distribution(db: Session = Depends(get_db)) -> DistributionResponse:
    return DistributionResponse(**sql_service.get_strength_distribution(db))


@router.get("/elongation-distribution", response_model=DistributionResponse)
def elongation_distribution(db: Session = Depends(get_db)) -> DistributionResponse:
    return DistributionResponse(**sql_service.get_elongation_distribution(db))


@router.get("/element-distribution", response_model=ElementDistributionResponse)
def element_distribution(
    element: str | None = Query(default=None, description="元素符号，如 Al、Mo"),
    db: Session = Depends(get_db),
) -> ElementDistributionResponse:
    try:
        data = sql_service.get_element_distribution(db, element=element)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ElementDistributionResponse(**data)


@router.get("/samples", response_model=DatasetSamplesResponse)
def dataset_samples(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    strength_min: float | None = None,
    strength_max: float | None = None,
    elongation_min: float | None = None,
    elongation_max: float | None = None,
    sort: str = Query(default="id_desc", description="id_desc|strength_desc|strength_asc|elongation_desc"),
    db: Session = Depends(get_db),
) -> DatasetSamplesResponse:
    return DatasetSamplesResponse(
        **sql_service.search_samples(
            db,
            page=page,
            page_size=page_size,
            strength_min=strength_min,
            strength_max=strength_max,
            elongation_min=elongation_min,
            elongation_max=elongation_max,
            sort=sort,
        )
    )


@router.get("/process-summary", response_model=ProcessSummaryResponse)
def process_summary(db: Session = Depends(get_db)) -> ProcessSummaryResponse:
    return ProcessSummaryResponse(**sql_service.get_process_summary(db))


@router.get(
    "/transition-temperature-distribution",
    response_model=DistributionResponse,
)
def transition_temperature_distribution(
    db: Session = Depends(get_db),
) -> DistributionResponse:
    return DistributionResponse(**sql_service.get_transition_temperature_distribution(db))


@router.get("/quality", response_model=DataQualityResponse)
def data_quality(db: Session = Depends(get_db)) -> DataQualityResponse:
    return DataQualityResponse(**sql_service.get_data_quality(db))


@router.post("/similar", response_model=SimilarSamplesResponse)
def similar_samples(
    body: SimilarSamplesRequest,
    db: Session = Depends(get_db),
) -> SimilarSamplesResponse:
    return SimilarSamplesResponse(
        **sql_service.find_similar_samples(
            db,
            body.composition,
            top_k=body.top_k,
        )
    )
