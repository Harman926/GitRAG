from fastapi import FastAPI
from app.api.ingest import router as ingest_router  # noqa: E402
from app.api.chat import router as chat_router

app = FastAPI(title="GitRAG API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}

app.include_router(ingest_router)
app.include_router(chat_router)