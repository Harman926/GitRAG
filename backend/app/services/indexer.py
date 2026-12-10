"""Ingest -> chunk -> embed -> upsert for one repository."""
from dataclasses import dataclass

from app.services.chunker import chunk_documents
from app.services.embedder import embed_texts, embedding_input, estimate_cost
from app.services.ingest import ingest_repository
from app.services.vector_store import delete_repo, ensure_index, upsert_chunks


@dataclass
class IndexResult:
    repo: str
    user_id: str
    chunks: int
    skipped: list
    truncated_files: list
    tokens: int
    est_cost_usd: float
    vectors_upserted: int


def index_repository(user_id, url, *, index=None, embed=embed_texts,
                     ingest=ingest_repository, max_cost_usd: float = 0.50) -> IndexResult:
    result = ingest(url)
    repo = result.repo["full_name"]
    out = chunk_documents(repo, result.documents)
    if not out.chunks:
        raise ValueError("no indexable content found in this repository")

    tokens, cost = estimate_cost(out.chunks)
    if cost > max_cost_usd:
        raise ValueError(f"estimated embedding cost ${cost:.2f} exceeds limit ${max_cost_usd:.2f}")

    vectors = embed([embedding_input(c) for c in out.chunks])  # costly step first
    index = index or ensure_index()
    delete_repo(index, user_id, repo)  # drop stale vectors from a previous index
    n = upsert_chunks(index, user_id, repo, out.chunks, vectors)
    return IndexResult(repo, user_id, len(out.chunks), out.skipped,
                       out.truncated_files, tokens, cost, n)
