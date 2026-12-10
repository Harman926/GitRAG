import httpx
import pytest

from app.services import github_files
from app.services.github_client import RateLimitError


def raw(path):
    return f"{github_files.RAW_BASE}/o/r/main/{path}"


class FakeClient:
    """Stands in for httpx.Client: returns canned responses by URL."""

    def __init__(self, routes):
        self.routes = routes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url):
        result = self.routes[url]
        if isinstance(result, Exception):
            raise result
        return result


def use_fake_client(monkeypatch, routes):
    monkeypatch.setattr(
        github_files.httpx, "Client", lambda **kwargs: FakeClient(routes)
    )


def test_decode_text():
    assert github_files.decode_text(b"print('hi')") == "print('hi')"
    assert github_files.decode_text(b"ab\x00cd") is None
    assert github_files.decode_text(b"\xff\xfe\xfa") is None


def test_download_files_mixed_results(monkeypatch):
    routes = {
        raw("a.py"): httpx.Response(200, content=b"print(1)"),
        raw("docs/my%20file.md"): httpx.Response(200, content=b"# hello"),
        raw("missing.py"): httpx.Response(404),
        raw("bin.dat"): httpx.Response(200, content=b"ab\x00cd"),
        raw("net.py"): httpx.ConnectError("boom"),
    }
    use_fake_client(monkeypatch, routes)
    files = [
        {"path": "a.py", "sha": "1"},
        {"path": "docs/my file.md", "sha": "2"},
        {"path": "missing.py", "sha": "3"},
        {"path": "bin.dat", "sha": "4"},
        {"path": "net.py", "sha": "5"},
    ]

    documents, failed = github_files.download_files("o", "r", "main", files)

    assert [d["path"] for d in documents] == ["a.py", "docs/my file.md"]
    assert documents[0]["content"] == "print(1)"
    assert documents[0]["sha"] == "1"
    assert dict(failed) == {"http_404": 1, "not_text": 1, "network_error": 1}


def test_download_files_rate_limit(monkeypatch):
    use_fake_client(monkeypatch, {raw("a.py"): httpx.Response(429)})

    with pytest.raises(RateLimitError):
        github_files.download_files("o", "r", "main", [{"path": "a.py", "sha": "1"}])
