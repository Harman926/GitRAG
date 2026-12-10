from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.services import embedder
from app.services.indexer import index_repository
from app.services.vector_store import namespace_for


class LogIndex:
    def __init__(self):
        self.log, self.upserts = [], []

    def delete(self, delete_all, namespace):
        self.log.append("delete")

    def upsert(self, vectors, namespace):
        self.log.append("upsert")
        self.upserts.append((namespace, vectors))


def fake_ingest(url):
    return SimpleNamespace(
        repo={"full_name": "o/r"},
        documents=[{"path": "a.py", "sha": "s", "content": "def f():\n    return 1\n"}],
    )


def fake_embed(texts):
    return [[0.0] * settings.embedding_dim for _ in texts]


def test_index_repository_flow(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda t: 10)
    index = LogIndex()
    res = index_repository("u1", "https://github.com/o/r", index=index,
                           embed=fake_embed, ingest=fake_ingest)
    assert res.repo == "o/r" and res.vectors_upserted == 1 and res.tokens == 10
    assert index.log == ["delete", "upsert"]
    assert index.upserts[0][0] == namespace_for("u1", "o/r")


def test_cost_guard(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda t: 1_000_000)
    index = LogIndex()
    with pytest.raises(ValueError, match="cost"):
        index_repository("u1", "https://github.com/o/r", index=index, embed=fake_embed,
                         ingest=fake_ingest, max_cost_usd=0.001)
    assert index.log == []  # nothing touched
