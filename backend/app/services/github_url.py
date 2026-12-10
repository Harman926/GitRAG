import re
from urllib.parse import urlparse


class InvalidRepoURLError(ValueError):
    """Raised when a string is not a valid public GitHub repository URL."""


# GitHub usernames: letters, digits, hyphens; cannot start with a hyphen; max 39 chars.
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
# Repository names: letters, digits, dots, underscores, hyphens; max 100 chars.
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
# Comparing the whole netloc rejects ports, credentials and lookalike hosts.
_ALLOWED_HOSTS = {"github.com", "www.github.com"}


def parse_github_url(url: str) -> tuple[str, str]:
    """Return (owner, repo) from a GitHub repository URL, or raise InvalidRepoURLError."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidRepoURLError("Repository URL is empty.")

    parsed = urlparse(url.strip())

    if parsed.scheme not in ("http", "https"):
        raise InvalidRepoURLError("URL must start with http:// or https://.")
    if parsed.netloc.lower() not in _ALLOWED_HOSTS:
        raise InvalidRepoURLError("Only github.com repositories are supported.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise InvalidRepoURLError("URL must look like https://github.com/owner/repo.")

    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _OWNER_RE.match(owner):
        raise InvalidRepoURLError(f"Invalid repository owner: {owner!r}.")
    if repo in (".", "..") or not _REPO_RE.match(repo):
        raise InvalidRepoURLError(f"Invalid repository name: {repo!r}.")

    return owner, repo
