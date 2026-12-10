"""OpenAI embeddings: batching, token/cost estimates. Retries are built into the SDK client."""
from functools import lru_cache

from openai import OpenAI

from app.core.config import settings

# USD per 1M tokens (list price I believe is current; verify on the OpenAI pricing page).
PRICE_PER_1M_TOKENS = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}
MAX_BATCH_INPUTS = 100
MAX_BATCH_TOKENS = 100_000


@lru_cache
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline or encoding file unavailable: fall back to a rough estimate
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is None:
        return len(text) // 3 + 1  # conservative: over-counts a bit
    return len(enc.encode(text, disallowed_special=()))


def embedding_input(chunk) -> str:
    """What we actually embed: the path helps match questions that name a file."""
    return f"{chunk.path}\n{chunk.text}"


def estimate_cost(chunks: list, model: str | None = None) -> tuple:
    model = model or settings.embedding_model
    tokens = sum(count_tokens(embedding_input(c)) for c in chunks)
    return tokens, tokens / 1_000_000 * PRICE_PER_1M_TOKENS.get(model, 0.13)


def make_batches(texts: list) -> list:
    """Group text indexes so no request exceeds the input or token caps."""
    batches, cur, cur_tokens = [], [], 0
    for i, text in enumerate(texts):
        n = count_tokens(text)
        if cur and (len(cur) >= MAX_BATCH_INPUTS or cur_tokens + n > MAX_BATCH_TOKENS):
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += n
    if cur:
        batches.append(cur)
    return batches


def get_client() -> OpenAI:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env")
    # The SDK retries 429/5xx/timeouts with backoff on its own.
    return OpenAI(api_key=settings.openai_api_key, max_retries=5, timeout=60)


def embed_texts(texts: list, client=None, model: str | None = None) -> list:
    if not texts:
        return []
    client = client or get_client()
    model = model or settings.embedding_model
    vectors = [None] * len(texts)
    for batch in make_batches(texts):
        resp = client.embeddings.create(model=model, input=[texts[i] for i in batch])
        for item in resp.data:
            vectors[batch[item.index]] = item.embedding
    if any(v is None for v in vectors):
        raise RuntimeError("embedding response was missing vectors")
    return vectors
