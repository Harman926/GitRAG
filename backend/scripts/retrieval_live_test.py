"""Live check: index a repo, query it, verify isolation, clean up."""
import sys
import time

from app.services.embedder import embed_texts
from app.services.indexer import index_repository
from app.services.vector_store import (
    delete_repo, ensure_index, query_repo, wait_for_count,
)

QUESTIONS = [
    "How does Flask register a blueprint on the app?",
    "Where is the application context pushed and popped?",
    "How does Flask turn a return value into a response object?",
]


def main(url: str) -> None:
    index = ensure_index()
    res = None
    try:
        t0 = time.time()
        res = index_repository("live-test", url, index=index)
        print(f"indexed {res.repo}: {res.vectors_upserted} vectors, ~{res.tokens} tokens, "
              f"est ${res.est_cost_usd:.4f}, {time.time() - t0:.1f}s")
        print("count settled:", wait_for_count(index, "live-test", res.repo, res.vectors_upserted))

        qv = None
        for q in QUESTIONS:
            qv = embed_texts([q], task_type="RETRIEVAL_QUERY")[0]
            print("\nQ:", q)
            for h in query_repo(index, "live-test", res.repo, qv, top_k=3):
                print(f"  {h['score']:.3f}  {h['path']} L{h['start_line']}-{h['end_line']}")

        other = query_repo(index, "other-user", res.repo, qv, top_k=3)
        print("\nisolation: other user's hits =", len(other))
    finally:
        if res is not None:
            delete_repo(index, "live-test", res.repo)
            print("after delete, count 0 reached:", wait_for_count(index, "live-test", res.repo, 0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "https://github.com/pallets/flask")

