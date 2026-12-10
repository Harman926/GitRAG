from fastapi import FastAPI

app = FastAPI(title="GitRAG API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}
