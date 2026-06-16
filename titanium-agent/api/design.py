"""POST /api/design — 逆向设计。"""

from fastapi import APIRouter, HTTPException

from schemas import DesignCandidate, DesignRequest, DesignResponse
from services import design_service

router = APIRouter(tags=["design"])


def _to_candidate(item: dict) -> DesignCandidate:
    return DesignCandidate(
        rank=item["rank"],
        composition=item["composition"],
        predicted_strength=item["predicted_strength"],
        predicted_elongation=item["predicted_elongation"],
        strength_error=item["strength_error"],
        elongation_error=item["elongation_error"],
        total_error=item["total_error"],
    )


@router.post("/design", response_model=DesignResponse)
def design(request: DesignRequest) -> DesignResponse:
    try:
        result = design_service.design(
            target_strength=request.target_strength,
            target_elongation=request.target_elongation,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"逆向设计失败: {e}") from e

    candidates = [_to_candidate(c) for c in result["candidates"]]
    rec = result.get("recommended_candidate")
    recommended = _to_candidate(rec) if rec else None

    return DesignResponse(candidates=candidates, recommended_candidate=recommended)
