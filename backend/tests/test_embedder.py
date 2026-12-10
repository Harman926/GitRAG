from types import SimpleNamespace

from app.services import embedder
from app.services.embedder import (
    count_tokens, embed_texts, embedding_input, estimate_cost, make_batches,
)


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append({
            "model": model,
            "contents": list(contents),
            "task_type": config.task_type,
            "dimension": config.output_dimensionality,
        })
        embeddings = [
            SimpleNamespace(values=[float(len(text))])
            for text in contents
        ]
        return SimpleNamespace(embeddings=embeddings)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


def test_batches_respect_input_cap(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda text: 1)
    batches = make_batches(["x"] * 250)
    assert [len(batch) for batch in batches] == [100, 100, 50]


def test_batches_respect_token_cap(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", len)
    monkeypatch.setattr(embedder, "MAX_BATCH_TOKENS", 10)
    assert make_batches(["aaaa"] * 5) == [[0, 1], [2, 3], [4]]


def test_batches_reject_oversized_input(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda text: 2000)
    try:
        make_batches(["oversized"])
        assert False, "Expected oversized input to be rejected"
    except ValueError as exc:
        assert "maximum allowed" in str(exc)


def test_embed_preserves_order_and_uses_gemini_config():
    texts = ["a", "bb", "ccc", "dddd"]
    client = FakeClient()

    result = embed_texts(texts, client=client)

    assert result == [[1.0], [2.0], [3.0], [4.0]]
    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == "gemini-embedding-001"
    assert client.models.calls[0]["task_type"] == "RETRIEVAL_DOCUMENT"
    assert client.models.calls[0]["dimension"] == 1536


def test_embed_supports_query_task_type():
    client = FakeClient()

    embed_texts(["How does routing work?"], client=client, task_type="RETRIEVAL_QUERY")

    assert client.models.calls[0]["task_type"] == "RETRIEVAL_QUERY"


def test_estimate_cost(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda text: 1000)
    chunks = [
        SimpleNamespace(path="a.py", text="x"),
        SimpleNamespace(path="b.py", text="y"),
    ]

    tokens, cost = estimate_cost(chunks, model="gemini-embedding-001")

    assert tokens == 2000
    assert abs(cost - 2000 / 1_000_000 * 0.15) < 1e-12
    assert embedding_input(chunks[0]) == "a.py\nx"


def test_count_tokens_estimate():
    assert count_tokens("abcdef") == 3
