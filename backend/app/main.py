from fastapi import FastAPI

app = FastAPI(title="GitRAG API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}

from app.api.ingest import router as ingest_router  # noqa: E402
app.include_router(ingest_router)
