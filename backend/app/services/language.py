"""Detect a file's language from its path (extension or well-known filename)."""
from pathlib import PurePosixPath

EXTENSIONS = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript", ".java": "java",
    ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp",
    ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".kt": "kotlin",
    ".swift": "swift", ".scala": "scala", ".sh": "shell", ".bash": "shell",
    ".ps1": "powershell", ".sql": "sql", ".html": "html", ".css": "css",
    ".scss": "css", ".md": "markdown", ".markdown": "markdown", ".rst": "text",
    ".txt": "text", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".ini": "config", ".cfg": "config",
}

FILENAMES = {"makefile": "makefile", "jenkinsfile": "groovy"}

# Languages where top-level declarations can be found with simple line patterns.
CODE_LANGUAGES = {
    "python", "javascript", "typescript", "java", "go", "rust", "c", "cpp",
    "csharp", "ruby", "php", "kotlin", "swift", "scala",
}


def detect_language(path: str) -> str:
    p = PurePosixPath(path)
    name = p.name.lower()
    if name.startswith("dockerfile"):
        return "dockerfile"
    if name in FILENAMES:
        return FILENAMES[name]
    return EXTENSIONS.get(p.suffix.lower(), "unknown")
