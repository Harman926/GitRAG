"""Live check: ingest a repo, chunk it, verify chunk text matches source lines."""
import sys
from collections import Counter

from app.services.chunker import MAX_CHARS, chunk_documents, split_lines
from app.services.ingest import ingest_repository


def main(url: str) -> None:
    result = ingest_repository(url)
    repo = str(getattr(result.repo, "full_name", result.repo))
    out = chunk_documents(repo, result.documents)
    sizes = [len(c.text) for c in out.chunks]

    print("repo:", repo, "| files ingested:", len(result.documents))
    print("chunks:", len(out.chunks), "| skipped:", len(out.skipped),
          "| truncated files:", len(out.truncated_files))
    print("chunk chars: max", max(sizes), "avg", sum(sizes) // len(sizes))
    print("by language:", Counter(c.language for c in out.chunks).most_common(6))
    print("skip reasons:", dict(Counter(s["reason"] for s in out.skipped)))

    assert max(sizes) <= MAX_CHARS, "chunk over MAX_CHARS"

    content = {d["path"]: split_lines(d["content"]) for d in result.documents}
    for c in out.chunks:
        ref = "\n".join(content[c.path][c.start_line - 1:c.end_line])
        assert c.text == ref or c.text in ref, f"line mismatch in {c.path}"
    print("line-reference check: OK for all", len(out.chunks), "chunks")

    c = out.chunks[len(out.chunks) // 2]
    print(f"--- sample: {c.path} L{c.start_line}-{c.end_line} #{c.chunk_index} [{c.language}]")
    print(c.text[:400])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "https://github.com/pallets/flask")
