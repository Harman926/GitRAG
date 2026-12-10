from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.services.chunker import Chunk
from app.services.vector_store import (
    delete_repo, namespace_for, query_repo, upsert_chunks,
)


class FakeIndex:
    def __init__(self):
        self.upserts, self.deleted, self.matches = [], [], []

    def upsert(self, vectors, namespace):
        self.upserts.append((namespace, vectors))

    def delete(self, delete_all, namespace):
        self.deleted.append(namespace)

    def query(self, vector, top_k, namespace, include_metadata):
        return SimpleNamespace(matches=self.matches)


def make_chunk(i):
    return Chunk("o/r", f"f{i}.py", "python", 1, 2, i, "sha", f"text {i}")


def test_namespace_isolation():
    assert namespace_for("u1", "O/R") == namespace_for("u1", "o/r")
    assert namespace_for("u1", "o/r") != namespace_for("u2", "o/r")
    assert namespace_for("u1", "o/r") != namespace_for("u1", "o/other")


def test_upsert_batches_and_metadata():
    index = FakeIndex()
    chunks = [make_chunk(i) for i in range(250)]
    vectors = [[0.0] * settings.embedding_dim for _ in chunks]
    assert upsert_chunks(index, "u1", "o/r", chunks, vectors) == 250
    assert [len(v) for _, v in index.upserts] == [100, 100, 50]
    assert all(ns == namespace_for("u1", "o/r") for ns, _ in index.upserts)
    first = index.upserts[0][1][0]
    assert first["metadata"]["text"] == "text 0"
    assert first["metadata"]["path"] == "f0.py"
    assert None not in first["metadata"].values()
    ids = [item["id"] for _, batch in index.upserts for item in batch]
    assert len(set(ids)) == 250


def test_upsert_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        upsert_chunks(FakeIndex(), "u1", "o/r", [make_chunk(0)], [[0.0, 1.0]])


def test_delete_repo_ignores_404():
    class NotFound(Exception):
        status = 404

    class Idx(FakeIndex):
        def delete(self, delete_all, namespace):
            raise NotFound()

    delete_repo(Idx(), "u1", "o/r")  # must not raise


def test_delete_repo_raises_other_errors():
    class Idx(FakeIndex):
        def delete(self, delete_all, namespace):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        delete_repo(Idx(), "u1", "o/r")


def test_query_repo_formats_hits():
    index = FakeIndex()
    index.matches = [SimpleNamespace(score=0.9, metadata={
        "path": "a.py", "start_line": 147.0, "end_line": 170.0, "chunk_index": 4.0, "text": "x"})]
    hits = query_repo(index, "u1", "o/r", [0.0] * settings.embedding_dim, top_k=3)
    assert hits[0]["score"] == 0.9
    assert hits[0]["start_line"] == 147 and isinstance(hits[0]["start_line"], int)
    assert hits[0]["path"] == "a.py"

def test_upsert_rejects_non_finite_vectors():
    import math
    import pytest

    index = FakeIndex()
    chunk = make_chunk(0)
    vector = [0.0] * settings.embedding_dim
    vector[0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        upsert_chunks(index, "u1", "o/r", [chunk], [vector])


def test_query_rejects_wrong_dimension():
    import pytest

    with pytest.raises(ValueError, match="dimensions"):
        query_repo(FakeIndex(), "u1", "o/r", [0.0, 1.0])


def test_upsert_rejects_mismatched_counts():
    import pytest

    with pytest.raises(ValueError, match="must match"):
        upsert_chunks(FakeIndex(), "u1", "o/r", [make_chunk(0)], [])

