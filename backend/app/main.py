from fastapi import FastAPI
from app.api.ingest import router as ingest_router  # noqa: E402

app = FastAPI(title="GitRAG API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}

app.include_router(ingest_router)
