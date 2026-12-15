import logging

from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag import answer_question

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        return answer_question(
            user_id=request.user_id,
            repo=request.repo,
            question=request.question,
            top_k=request.top_k,
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except RuntimeError as exc:
        logger.exception("Chat failed with a runtime error")
        raise HTTPException(status_code=503, detail=str(exc))

    except Exception:
        logger.exception("Chat failed unexpectedly")
        raise HTTPException(
            status_code=502,
            detail="The repository question-answering service failed.",
        )
