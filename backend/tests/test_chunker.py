from app.services.chunker import (
    MAX_CHARS, chunk_documents, chunk_file, skip_reason,
)

PY = """import os

# helper
def a():
    return 1


@decorator
def b():
    return 2


class C:
    def m(self):
        return 3
"""

JS = """import x from "x";

export function foo() {
  return 1;
}

export const bar = async () => {
  return 2;
};

class Baz {
  m() {}
}
"""

MD = "# Title\nintro\n\n## A\ntext a\n\n```\n# not a heading\n```\n\n## B\ntext b\n"


def no_merge(monkeypatch):
    monkeypatch.setattr("app.services.chunker.MIN_CHARS", 0)


def test_python_split_on_functions_and_classes(monkeypatch):
    no_merge(monkeypatch)
    chunks = chunk_file("o/r", "m.py", PY)
    assert len(chunks) == 4
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 1)
    assert (chunks[1].start_line, chunks[1].end_line) == (3, 5)  # comment attached
    assert "def a" in chunks[1].text
    assert chunks[2].text.startswith("@decorator")
    assert chunks[3].text.startswith("class C")
    assert all(c.language == "python" and c.repo == "o/r" for c in chunks)


def test_small_pieces_are_merged_by_default():
    chunks = chunk_file("o/r", "m.py", PY)
    assert len(chunks) == 1
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 15)


def test_python_syntax_error_falls_back(monkeypatch):
    no_merge(monkeypatch)
    chunks = chunk_file("o/r", "old.py", "def f(:\n    pass\n\ndef g():\n    pass\n")
    assert len(chunks) == 2


def test_javascript_boundaries(monkeypatch):
    no_merge(monkeypatch)
    chunks = chunk_file("o/r", "a.js", JS)
    assert len(chunks) == 4
    assert chunks[1].text.startswith("export function foo")
    assert chunks[2].text.startswith("export const bar")
    assert chunks[0].language == "javascript"


def test_markdown_ignores_headings_inside_code_fences(monkeypatch):
    no_merge(monkeypatch)
    chunks = chunk_file("o/r", "README.md", MD)
    assert len(chunks) == 3
    assert "# not a heading" in chunks[1].text


def test_text_file_uses_overlapping_line_windows():
    content = "\n".join(f"line {i} " + "x" * 80 for i in range(200))
    chunks = chunk_file("o/r", "notes.txt", content)
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHARS for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 200
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line <= a.end_line + 1  # no gaps


def test_single_huge_line_is_cut_by_characters():
    chunks = chunk_file("o/r", "a.txt", "x" * 7000)
    assert len(chunks) == 3
    assert all(c.start_line == 1 and c.end_line == 1 for c in chunks)
    assert all(len(c.text) <= MAX_CHARS for c in chunks)


def test_big_python_class_is_split_by_method(monkeypatch):
    no_merge(monkeypatch)
    methods = "".join(
        f"    def m{i}(self):\n        return {i}\n        # {'x' * 200}\n\n" for i in range(30)
    )
    chunks = chunk_file("o/r", "big.py", "class Big:\n" + methods)
    assert all(len(c.text) <= MAX_CHARS for c in chunks)
    assert any(c.text.startswith("    def m5(self)") for c in chunks)


def test_skip_reason():
    assert skip_reason("") == "empty"
    assert skip_reason("a\x00b") == "binary"
    assert skip_reason("x" * 6000) == "minified_or_generated"
    assert skip_reason("ok") is None


def test_chunk_documents_collects_skips():
    docs = [
        {"path": "a.py", "sha": "s1", "content": "def f():\n    return 1\n"},
        {"path": "b.bin", "sha": "s2", "content": "\x00\x01"},
        {"path": "c.md", "sha": "s3", "content": ""},
    ]
    result = chunk_documents("o/r", docs)
    assert len(result.chunks) == 1
    assert result.chunks[0].file_sha == "s1"
    assert result.skipped == [
        {"path": "b.bin", "reason": "binary"},
        {"path": "c.md", "reason": "empty"},
    ]


def test_metadata_has_no_text():
    c = chunk_file("o/r", "a.py", "def f():\n    pass\n", "sha1")[0]
    assert c.metadata() == {
        "repo": "o/r", "path": "a.py", "language": "python",
        "start_line": 1, "end_line": 2, "chunk_index": 0, "file_sha": "sha1",
    }
