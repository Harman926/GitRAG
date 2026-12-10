from collections import Counter

import pytest

from app.services import ingest
from app.services.github_url import InvalidRepoURLError

META = {"default_branch": "main", "full_name": "o/r"}


def patch_pipeline(monkeypatch, tree, kept, downloaded):
    """Replace network and filtering steps with canned results."""
    calls = {}
    monkeypatch.setattr(ingest.github_client, "get_repo_metadata", lambda o, r: META)
    monkeypatch.setattr(
        ingest.github_client, "get_repo_tree", lambda o, r, b: (tree, False)
    )
    monkeypatch.setattr(
        ingest, "filter_files", lambda files: (kept, Counter({"lockfile": 1}))
    )

    def fake_download(owner, repo, branch, files):
        calls["files"] = files
        return downloaded, Counter({"http_404": 1})

    monkeypatch.setattr(ingest.github_files, "download_files", fake_download)
    return calls


def test_ingest_happy_path(monkeypatch):
    tree = [{"path": "a.py"}, {"path": "b.py"}, {"path": "uv.lock"}]
    kept = tree[:2]
    docs = [{"path": "a.py", "sha": "1", "content": "x"}]
    calls = patch_pipeline(monkeypatch, tree, kept, docs)

    result = ingest.ingest_repository("https://github.com/o/r")

    assert result.branch == "main"
    assert result.total_files == 3
    assert result.documents == docs
    assert result.skipped == {"lockfile": 1}
    assert result.failed == {"http_404": 1}
    assert result.capped is False
    assert result.truncated_tree is False
    assert calls["files"] == kept


def test_ingest_caps_files(monkeypatch):
    kept = [{"path": f"f{i}.py"} for i in range(5)]
    calls = patch_pipeline(monkeypatch, kept, kept, [])

    result = ingest.ingest_repository("https://github.com/o/r", max_files=2)

    assert result.capped is True
    assert calls["files"] == kept[:2]


def test_ingest_invalid_url_fails_before_network():
    with pytest.raises(InvalidRepoURLError):
        ingest.ingest_repository("https://evil.com/o/r")
