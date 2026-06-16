"""POST /api/predict — 性能预测。"""

from fastapi import APIRouter, HTTPException

from schemas import PredictRequest, PredictResponse
from services import prediction_service

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        out = prediction_service.predict(
            composition=request.composition,
            process=request.process,
            transition_temperature=request.transition_temperature,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {e}") from e

    return PredictResponse(strength=out["strength"], elongation=out["elongation"])
