import pytest

from app.services.file_filter import MAX_FILE_BYTES, filter_files, skip_reason


@pytest.mark.parametrize(
    "path,size",
    [
        ("src/main.py", 1200),
        ("README.md", 500),
        ("Dockerfile", 300),
        ("Makefile", 200),
        ("docs/guide.md", 4000),
        ("frontend/src/App.jsx", 900),
        (".env.example", 400),
    ],
)
def test_files_we_keep(path, size):
    assert skip_reason(path, size) is None


@pytest.mark.parametrize(
    "path,size,reason",
    [
        ("empty.py", 0, "empty"),
        ("node_modules/react/index.js", 800, "ignored_directory"),
        ("frontend/dist/app.js", 800, "ignored_directory"),
        ("a/b/.venv/lib/x.py", 800, "ignored_directory"),
        ("package-lock.json", 5000, "lockfile_or_generated"),
        ("poetry.lock", 5000, "lockfile_or_generated"),
        ("static/app.min.js", 900, "lockfile_or_generated"),
        ("static/app.js.map", 900, "lockfile_or_generated"),
        ("assets/logo.PNG", 900, "binary_or_media"),
        ("docs/manual.pdf", 900, "binary_or_media"),
        ("data/huge.py", MAX_FILE_BYTES + 1, "too_large"),
    ],
)
def test_files_we_skip(path, size, reason):
    assert skip_reason(path, size) == reason


def test_filter_files_counts_reasons():
    files = [
        {"path": "app.py", "size": 100, "sha": "a"},
        {"path": "logo.png", "size": 100, "sha": "b"},
        {"path": "icon.png", "size": 100, "sha": "c"},
        {"path": "yarn.lock", "size": 100, "sha": "d"},
    ]
    kept, skipped = filter_files(files)
    assert [f["path"] for f in kept] == ["app.py"]
    assert skipped == {"binary_or_media": 2, "lockfile_or_generated": 1}
