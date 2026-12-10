import pytest
from fastapi.testclient import TestClient

from app.api import ingest as ingest_api
from app.main import app
from app.services.github_client import GitHubError, RateLimitError, RepoNotFoundError
from app.services.github_url import InvalidRepoURLError
from app.services.ingest import IngestResult

client = TestClient(app)


@pytest.mark.parametrize(
    "exc, status",
    [
        (InvalidRepoURLError("bad url"), 400),
        (RepoNotFoundError("nope"), 404),
        (RateLimitError("slow down"), 429),
        (GitHubError("boom"), 502),
    ],
)
def test_error_mapping(monkeypatch, exc, status):
    def fake(url):
        raise exc

    monkeypatch.setattr(ingest_api, "ingest_repository", fake)

    response = client.post("/ingest", json={"url": "https://github.com/o/r"})

    assert response.status_code == status


def test_success_returns_summary_without_contents(monkeypatch):
    result = IngestResult(
        repo={"full_name": "o/r"},
        branch="main",
        documents=[{"path": "a.py", "sha": "1", "content": "x"}],
        total_files=3,
        skipped={"lockfile": 1},
        failed={},
        truncated_tree=False,
        capped=False,
    )
    monkeypatch.setattr(ingest_api, "ingest_repository", lambda url: result)

    response = client.post("/ingest", json={"url": "https://github.com/o/r"})

    assert response.status_code == 200
    body = response.json()
    assert body["repo"] == "o/r"
    assert body["document_count"] == 1
    assert "documents" not in body
