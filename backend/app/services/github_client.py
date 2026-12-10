import httpx

from app.core.config import settings

GITHUB_API = "https://api.github.com"
TIMEOUT_SECONDS = 15


class GitHubError(Exception):
    """Base class for GitHub API problems."""


class RepoNotFoundError(GitHubError):
    """Repository does not exist or is not public."""


class RateLimitError(GitHubError):
    """GitHub rate limit reached. `reset_at` is a Unix timestamp, if known."""

    def __init__(self, message: str, reset_at: int | None = None):
        super().__init__(message)
        self.reset_at = reset_at


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "GitRAG",
    }
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    return headers


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    if response.status_code == 404:
        raise RepoNotFoundError("Repository not found or not public.")
    if response.status_code in (403, 429):
        remaining = response.headers.get("x-ratelimit-remaining")
        if remaining == "0" or response.status_code == 429:
            reset = response.headers.get("x-ratelimit-reset")
            raise RateLimitError(
                "GitHub rate limit reached.", int(reset) if reset else None
            )
    raise GitHubError(f"GitHub API returned status {response.status_code}.")


def get_repo_metadata(owner: str, repo: str) -> dict:
    """Fetch the repository details we care about."""
    try:
        with httpx.Client(timeout=TIMEOUT_SECONDS, headers=_headers()) as client:
            response = client.get(f"{GITHUB_API}/repos/{owner}/{repo}")
    except httpx.HTTPError as exc:
        raise GitHubError(f"Could not reach GitHub: {exc}") from exc

    _raise_for_status(response)
    data = response.json()

    if data.get("private"):
        raise RepoNotFoundError("Repository not found or not public.")

    return {
        "full_name": data["full_name"],
        "description": data.get("description"),
        "default_branch": data["default_branch"],
        "language": data.get("language"),
        "size_kb": data["size"],
    }


def _get(path: str) -> httpx.Response:
    try:
        with httpx.Client(timeout=TIMEOUT_SECONDS, headers=_headers()) as client:
            response = client.get(f"{GITHUB_API}{path}")
    except httpx.HTTPError as exc:
        raise GitHubError(f"Could not reach GitHub: {exc}") from exc
    _raise_for_status(response)
    return response


def get_repo_tree(owner: str, repo: str, branch: str) -> tuple[list[dict], bool]:
    """Return (files, truncated). Files are blobs only: path, size, sha."""
    data = _get(f"/repos/{owner}/{repo}/git/trees/{branch}?recursive=1").json()
    files = [
        {"path": item["path"], "size": item.get("size", 0), "sha": item["sha"]}
        for item in data.get("tree", [])
        if item["type"] == "blob"
    ]
    return files, bool(data.get("truncated", False))
