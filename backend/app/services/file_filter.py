from collections import Counter
from pathlib import PurePosixPath

MAX_FILE_BYTES = 200_000

IGNORED_DIRS = {
    ".git", ".github", "node_modules", "vendor", "dist", "build", "out", "target",
    "__pycache__", ".venv", "venv", "env", ".tox", ".idea", ".vscode", ".next",
    ".nuxt", ".vite", "coverage", "htmlcov", ".pytest_cache", ".mypy_cache",
    "bower_components", "site-packages",
}

IGNORED_FILENAMES = {
    "package-lock.json", "pnpm-lock.yaml", "go.sum", "composer.lock", ".ds_store",
}

IGNORED_SUFFIXES = (".min.js", ".min.css", ".map", ".lock")

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg", ".psd",
    ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".7z", ".rar", ".jar", ".war",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".pyc", ".pyd",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".mp3", ".mp4", ".wav", ".mov", ".avi", ".webm",
    ".db", ".sqlite", ".sqlite3", ".pkl", ".npy", ".onnx", ".pt", ".h5",
}


def skip_reason(path: str, size: int) -> str | None:
    """Return why a file should be skipped, or None if it should be indexed."""
    if size == 0:
        return "empty"

    pure = PurePosixPath(path)
    name = pure.name.lower()

    if any(part.lower() in IGNORED_DIRS for part in pure.parts[:-1]):
        return "ignored_directory"
    if name in IGNORED_FILENAMES or name.endswith(IGNORED_SUFFIXES):
        return "lockfile_or_generated"
    if pure.suffix.lower() in BINARY_EXTENSIONS:
        return "binary_or_media"
    if size > MAX_FILE_BYTES:
        return "too_large"
    return None


def filter_files(files: list[dict]) -> tuple[list[dict], Counter]:
    """Split tree entries into (files to index, Counter of skip reasons)."""
    kept: list[dict] = []
    skipped: Counter = Counter()
    for f in files:
        reason = skip_reason(f["path"], f["size"])
        if reason is None:
            kept.append(f)
        else:
            skipped[reason] += 1
    return kept, skipped
