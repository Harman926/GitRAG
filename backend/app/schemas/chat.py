from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    repo: str = Field(min_length=3, max_length=256)
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    path: str
    start_line: int
    end_line: int
    score: float | None = None
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
