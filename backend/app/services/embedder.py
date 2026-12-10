"""Gemini embeddings, batching, and approximate cost estimates."""

from functools import lru_cache

from google import genai
from google.genai import types

from app.core.config import settings

# Gemini Embedding 001 standard paid-tier list price, USD per 1M tokens.
# This is a conservative estimate; eligible free-tier usage may cost $0.
PRICE_PER_1M_TOKENS = {"gemini-embedding-001": 0.15}

MAX_BATCH_INPUTS = 100
MAX_BATCH_TOKENS = 100_000
MAX_INPUT_TOKENS = 1800


def count_tokens(text: str) -> int:
    """Conservative character-based estimate; not Google's exact tokenizer."""
    return len(text) // 3 + 1


def embedding_input(chunk) -> str:
    """Include the file path to help retrieval match file-specific questions."""
    return f"{chunk.path}\n{chunk.text}"


def estimate_cost(chunks: list, model: str | None = None) -> tuple:
    model = model or settings.embedding_model
    tokens = sum(count_tokens(embedding_input(c)) for c in chunks)
    price = PRICE_PER_1M_TOKENS.get(model, 0.15)
    return tokens, tokens / 1_000_000 * price


def make_batches(texts: list) -> list:
    """Group inputs within request-count and conservative token limits."""
    batches, cur, cur_tokens = [], [], 0

    for i, text in enumerate(texts):
        n = count_tokens(text)

        if n > MAX_INPUT_TOKENS:
            raise ValueError(
                f"embedding input {i} is estimated at {n} tokens; "
                f"maximum allowed is {MAX_INPUT_TOKENS}"
            )

        if cur and (
            len(cur) >= MAX_BATCH_INPUTS
            or cur_tokens + n > MAX_BATCH_TOKENS
        ):
            batches.append(cur)
            cur, cur_tokens = [], 0

        cur.append(i)
        cur_tokens += n

    if cur:
        batches.append(cur)

    return batches


@lru_cache
def get_client():
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the project .env")
    return genai.Client(api_key=settings.gemini_api_key)


def embed_texts(
    texts: list,
    client=None,
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list:
    """Embed texts in batches, preserving their original order."""
    if not texts:
        return []

    client = client or get_client()
    model = model or settings.embedding_model
    vectors = [None] * len(texts)

    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=settings.embedding_dim,
    )

    for batch in make_batches(texts):
        response = client.models.embed_content(
            model=model,
            contents=[texts[i] for i in batch],
            config=config,
        )

        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise RuntimeError("embedding response returned an unexpected number of vectors")

        for original_index, item in zip(batch, embeddings):
            if item.values is None:
                raise RuntimeError("embedding response contained an empty vector")
            vectors[original_index] = list(item.values)

    if any(vector is None for vector in vectors):
        raise RuntimeError("embedding response was missing vectors")

    return vectors
