"""Pinecone wrapper. One namespace per (user, repo): isolation and cleanup."""

import hashlib
import math
import time
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings
from pinecone.errors.exceptions import NotFoundError
UPSERT_BATCH = 100


@lru_cache
def _pc() -> Pinecone:
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in .env")
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index():
    pc = _pc()
    name = settings.pinecone_index_name

    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=settings.embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )

    dim = pc.describe_index(name).dimension
    if dim != settings.embedding_dim:
        raise ValueError(
            f"Index '{name}' has dimension {dim}, "
            f"expected {settings.embedding_dim}"
        )

    return pc.Index(name)


def namespace_for(user_id: str, repo: str) -> str:
    if not user_id or not repo:
        raise ValueError("user_id and repo are required")

    repo_hash = hashlib.sha1(repo.lower().encode()).hexdigest()[:16]
    return f"{user_id}-{repo_hash}"


def vector_id(chunk) -> str:
    path_hash = hashlib.sha1(chunk.path.encode()).hexdigest()[:16]
    return f"{path_hash}-{chunk.chunk_index}"


def validate_vector(vector: list) -> None:
    if len(vector) != settings.embedding_dim:
        raise ValueError(
            f"vector has {len(vector)} dimensions, "
            f"expected {settings.embedding_dim}"
        )

    try:
        valid = all(math.isfinite(value) for value in vector)
    except (TypeError, ValueError):
        valid = False

    if not valid:
        raise ValueError("vector must contain only finite numeric values")


def upsert_chunks(index, user_id: str, repo: str, chunks: list, vectors: list) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("number of chunks and vectors must match")

    ns = namespace_for(user_id, repo)
    items = []

    for chunk, vector in zip(chunks, vectors, strict=True):
        validate_vector(vector)

        items.append({
            "id": vector_id(chunk),
            "values": vector,
            "metadata": {
                **chunk.metadata(),
                "text": chunk.text,
            },
        })

    for i in range(0, len(items), UPSERT_BATCH):
        index.upsert(
            vectors=items[i:i + UPSERT_BATCH],
            namespace=ns,
        )

    return len(items)

def delete_repo(index, user_id, repo):
    namespace = namespace_for(user_id, repo)

    try:
        index.delete(
            delete_all=True,
            namespace=namespace,
        )
    except Exception as exc:
        status = getattr(exc, "status", None)
        if status is None:
            status = getattr(exc, "status_code", None)

        if status == 404:
            return

        raise

def query_repo(index, user_id: str, repo: str, vector: list, top_k: int = 5) -> list:
    validate_vector(vector)

    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")

    result = index.query(
        vector=vector,
        top_k=top_k,
        namespace=namespace_for(user_id, repo),
        include_metadata=True,
    )

    hits = []

    for match in result.matches:
        metadata = dict(match.metadata)

        for key in ("start_line", "end_line", "chunk_index"):
            if key in metadata:
                metadata[key] = int(metadata[key])

        hits.append({
            "score": match.score,
            **metadata,
        })

    return hits


def namespace_count(index, user_id: str, repo: str) -> int:
    info = index.describe_index_stats().namespaces.get(
        namespace_for(user_id, repo)
    )
    return info.vector_count if info else 0


def wait_for_count(
    index,
    user_id: str,
    repo: str,
    expected: int,
    timeout: int = 90,
) -> bool:
    """Poll Pinecone until the namespace count reaches the expected value."""
    end = time.time() + timeout

    while time.time() < end:
        if namespace_count(index, user_id, repo) == expected:
            return True
        time.sleep(2)

    return False
