"""Pinecone wrapper. One namespace per (user, repo): isolation and one-call cleanup."""
import hashlib
import time
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings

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
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
    dim = pc.describe_index(name).dimension
    if dim != settings.embedding_dim:
        raise ValueError(f"index '{name}' has dimension {dim}, expected {settings.embedding_dim}")
    return pc.Index(name)


def namespace_for(user_id: str, repo: str) -> str:
    return f"{user_id}-{hashlib.sha1(repo.lower().encode()).hexdigest()[:16]}"


def vector_id(chunk) -> str:
    return f"{hashlib.sha1(chunk.path.encode()).hexdigest()[:16]}-{chunk.chunk_index}"


def upsert_chunks(index, user_id: str, repo: str, chunks: list, vectors: list) -> int:
    ns = namespace_for(user_id, repo)
    items = []
    for c, v in zip(chunks, vectors, strict=True):
        if len(v) != settings.embedding_dim:
            raise ValueError(f"vector has {len(v)} dims, expected {settings.embedding_dim}")
        items.append({"id": vector_id(c), "values": v, "metadata": {**c.metadata(), "text": c.text}})
    for i in range(0, len(items), UPSERT_BATCH):
        index.upsert(vectors=items[i:i + UPSERT_BATCH], namespace=ns)
    return len(items)


def delete_repo(index, user_id: str, repo: str) -> None:
    try:
        index.delete(delete_all=True, namespace=namespace_for(user_id, repo))
    except Exception as exc:
        if getattr(exc, "status", None) != 404:  # namespace never existed: nothing to delete
            raise


def query_repo(index, user_id: str, repo: str, vector: list, top_k: int = 5) -> list:
    res = index.query(
        vector=vector, top_k=top_k, namespace=namespace_for(user_id, repo), include_metadata=True
    )
    hits = []
    for m in res.matches:
        meta = dict(m.metadata)
        for key in ("start_line", "end_line", "chunk_index"):  # Pinecone returns numbers as floats
            if key in meta:
                meta[key] = int(meta[key])
        hits.append({"score": m.score, **meta})
    return hits


def namespace_count(index, user_id: str, repo: str) -> int:
    info = index.describe_index_stats().namespaces.get(namespace_for(user_id, repo))
    return info.vector_count if info else 0


def wait_for_count(index, user_id: str, repo: str, expected: int, timeout: int = 90) -> bool:
    """Pinecone is eventually consistent: poll until the count settles."""
    end = time.time() + timeout
    while time.time() < end:
        if namespace_count(index, user_id, repo) == expected:
            return True
        time.sleep(2)
    return False
