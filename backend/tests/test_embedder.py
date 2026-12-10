from types import SimpleNamespace

from app.services import embedder
from app.services.embedder import (
    count_tokens, embed_texts, embedding_input, estimate_cost, make_batches,
)


class FakeClient:
    def __init__(self):
        self.calls = []
        self.embeddings = self

    def create(self, model, input):
        self.calls.append(list(input))
        data = [SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose


def test_batches_respect_input_cap(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda t: 1)
    batches = make_batches(["x"] * 250)
    assert [len(b) for b in batches] == [100, 100, 50]


def test_batches_respect_token_cap(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", len)
    monkeypatch.setattr(embedder, "MAX_BATCH_TOKENS", 10)
    assert make_batches(["aaaa"] * 5) == [[0, 1], [2, 3], [4]]


def test_embed_preserves_order(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", len)
    texts = ["a", "bb", "ccc", "dddd"]
    client = FakeClient()
    assert embed_texts(texts, client=client) == [[1.0], [2.0], [3.0], [4.0]]
    assert len(client.calls) == 1


def test_estimate_cost(monkeypatch):
    monkeypatch.setattr(embedder, "count_tokens", lambda t: 1000)
    chunks = [SimpleNamespace(path="a.py", text="x"), SimpleNamespace(path="b.py", text="y")]
    tokens, cost = estimate_cost(chunks, model="text-embedding-3-small")
    assert tokens == 2000
    assert abs(cost - 2000 / 1_000_000 * 0.02) < 1e-12
    assert embedding_input(chunks[0]) == "a.py\nx"


def test_count_tokens_fallback(monkeypatch):
    monkeypatch.setattr(embedder, "_encoder", lambda: None)
    assert count_tokens("abcdef") == 3
