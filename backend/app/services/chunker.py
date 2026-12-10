"""Code-aware chunking.

Find "boundary" lines (start of a function/class/heading), cut the file there,
merge tiny pieces, and split oversized pieces into overlapping line windows.
Line numbers are 1-based and inclusive, like GitHub shows them.
"""
import ast
import re
from dataclasses import dataclass, field

from app.services.language import CODE_LANGUAGES, detect_language

MAX_CHARS = 3000            # roughly 750 tokens
MIN_CHARS = 400             # pieces smaller than this get merged with the next one
OVERLAP_LINES = 3           # used only when a piece must be split into windows
MAX_FILE_CHARS = 500_000    # larger files are skipped
MAX_LINE_CHARS = 5000       # a longer line means minified/generated code: skip
MAX_CHUNKS_PER_FILE = 200

_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_DECL = re.compile(
    r"^(export\s+|default\s+|pub\s+|pub\(\w+\)\s+|async\s+|abstract\s+|public\s+|"
    r"private\s+|protected\s+|static\s+|final\s+|unsafe\s+)*"
    r"(function|class|interface|enum|struct|impl|trait|fn|fun|func|def|type|mod|"
    r"module|namespace|object)\b"
)
_ARROW = re.compile(r"^(export\s+)?(const|let|var)\s+\w+\s*=\s*(async\s*)?(\(|function|\w+\s*=>)")


@dataclass(frozen=True)
class Chunk:
    repo: str
    path: str
    language: str
    start_line: int
    end_line: int
    chunk_index: int
    file_sha: str
    text: str

    def metadata(self) -> dict:
        """Everything except the text (what we will store next to the vector)."""
        return {
            "repo": self.repo,
            "path": self.path,
            "language": self.language,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_index": self.chunk_index,
            "file_sha": self.file_sha,
        }


@dataclass
class ChunkingResult:
    chunks: list = field(default_factory=list)
    skipped: list = field(default_factory=list)          # [{"path", "reason"}]
    truncated_files: list = field(default_factory=list)  # paths cut at MAX_CHUNKS_PER_FILE


def split_lines(content: str) -> list:
    return content.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def skip_reason(content: str):
    if not content.strip():
        return "empty"
    if "\x00" in content:
        return "binary"
    if len(content) > MAX_FILE_CHARS:
        return "too_large"
    if max(len(line) for line in split_lines(content)) > MAX_LINE_CHARS:
        return "minified_or_generated"
    return None


# ---------- boundary finders (return 0-based line indexes where a new piece starts) ----------

def _is_leading_comment(line: str) -> bool:
    s = line.strip()
    if s.startswith("*"):  # javadoc / block comment continuation
        return True
    return not line[:1].isspace() and s.startswith(("//", "#", "/*", "@"))


def _attach_leading(lines: list, idx: int) -> int:
    """Pull comment/decorator lines directly above a declaration into its piece."""
    while idx > 0 and _is_leading_comment(lines[idx - 1]):
        idx -= 1
    return idx


def _first_line(node) -> int:
    decorators = [d.lineno for d in getattr(node, "decorator_list", [])]
    return min([node.lineno] + decorators) - 1


def _python_boundaries(content: str, lines: list):
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        return None
    starts = []
    for node in tree.body:
        if isinstance(node, _FUNC_TYPES + (ast.ClassDef,)):
            starts.append(_first_line(node))
            if isinstance(node, ast.ClassDef):
                class_chars = sum(len(l) + 1 for l in lines[node.lineno - 1:node.end_lineno])
                if class_chars > MAX_CHARS:  # big class: also cut at each method
                    starts += [_first_line(c) for c in node.body if isinstance(c, _FUNC_TYPES)]
    return starts


def _generic_code_boundaries(lines: list) -> list:
    return [i for i, l in enumerate(lines) if _DECL.match(l) or _ARROW.match(l)]


def _markdown_boundaries(lines: list) -> list:
    starts, in_fence = [], False
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and re.match(r"#{1,6}\s", line):
            starts.append(i)
    return starts


def _find_boundaries(language: str, content: str, lines: list) -> list:
    if language == "python":
        starts = _python_boundaries(content, lines)
        if starts is not None:
            return [_attach_leading(lines, s) for s in starts]
        # syntax error (e.g. Python 2 file): fall through to the generic patterns
    if language in CODE_LANGUAGES:
        return [_attach_leading(lines, s) for s in _generic_code_boundaries(lines)]
    if language == "markdown":
        return _markdown_boundaries(lines)
    return []  # config, text, unknown: line windows only


# ---------- cutting, merging, splitting ----------

def _partition(n: int, starts: list) -> list:
    cuts = sorted({0, *[s for s in starts if 0 <= s < n]})
    cuts.append(n)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _size(lines: list, a: int, b: int) -> int:
    return sum(len(l) + 1 for l in lines[a:b])


def _make(lines: list, a: int, b: int):
    """Trim blank edge lines so start/end lines point at real content."""
    while a < b and not lines[a].strip():
        a += 1
    while b > a and not lines[b - 1].strip():
        b -= 1
    if a >= b:
        return None
    return a, b, "\n".join(lines[a:b])


def _split_by_lines(lines: list, a: int, b: int) -> list:
    pieces, i = [], a
    while i < b:
        j, size = i, 0
        while j < b and (j == i or size + len(lines[j]) + 1 <= MAX_CHARS):
            size += len(lines[j]) + 1
            j += 1
        if j == i + 1 and len(lines[i]) > MAX_CHARS:  # one huge line: cut by characters
            line = lines[i]
            for k in range(0, len(line), MAX_CHARS):
                pieces.append((i, i + 1, line[k:k + MAX_CHARS]))
        else:
            piece = _make(lines, i, j)
            if piece:
                pieces.append(piece)
        if j >= b:
            break
        i = max(j - OVERLAP_LINES, i + 1)
    return pieces


def _pack(lines: list, segments: list) -> list:
    pieces, cur = [], None

    def flush():
        nonlocal cur
        if cur is not None:
            piece = _make(lines, cur[0], cur[1])
            if piece:
                pieces.append(piece)
            cur = None

    for a, b in segments:
        seg_size = _size(lines, a, b)
        if seg_size > MAX_CHARS:
            flush()
            pieces.extend(_split_by_lines(lines, a, b))
            continue
        if cur is not None:
            cur_size = _size(lines, cur[0], cur[1])
            if cur_size < MIN_CHARS and cur_size + seg_size <= MAX_CHARS:
                cur = (cur[0], b)
                continue
            flush()
        cur = (a, b)
    flush()
    return pieces


# ---------- public API ----------

def chunk_file(repo: str, path: str, content: str, file_sha: str = "") -> list:
    if not content.strip():
        return []
    language = detect_language(path)
    lines = split_lines(content)
    starts = _find_boundaries(language, content, lines)
    pieces = _pack(lines, _partition(len(lines), starts))
    return [
        Chunk(repo, path, language, a + 1, b, i, file_sha, text)
        for i, (a, b, text) in enumerate(pieces)
    ]


def chunk_documents(repo: str, documents: list) -> ChunkingResult:
    result = ChunkingResult()
    for doc in documents:
        reason = skip_reason(doc["content"])
        if reason:
            result.skipped.append({"path": doc["path"], "reason": reason})
            continue
        file_chunks = chunk_file(repo, doc["path"], doc["content"], doc.get("sha", ""))
        if len(file_chunks) > MAX_CHUNKS_PER_FILE:
            file_chunks = file_chunks[:MAX_CHUNKS_PER_FILE]
            result.truncated_files.append(doc["path"])
        result.chunks.extend(file_chunks)
    return result
