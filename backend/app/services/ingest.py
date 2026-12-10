from dataclasses import dataclass

from app.services import github_client, github_files
from app.services.file_filter import filter_files
from app.services.github_url import parse_github_url

MAX_FILES = 500


@dataclass
class IngestResult:
    repo: dict
    branch: str
    documents: list[dict]
    total_files: int
    skipped: dict
    failed: dict
    truncated_tree: bool
    capped: bool


def ingest_repository(url: str, max_files: int = MAX_FILES) -> IngestResult:
    """Validate a repo URL, fetch its text files, and report what was left out."""
    owner, repo = parse_github_url(url)
    metadata = github_client.get_repo_metadata(owner, repo)
    branch = metadata["default_branch"]

    files, truncated_tree = github_client.get_repo_tree(owner, repo, branch)
    kept, skipped = filter_files(files)

    capped = len(kept) > max_files
    if capped:
        kept = kept[:max_files]

    documents, failed = github_files.download_files(owner, repo, branch, kept)

    return IngestResult(
        repo=metadata,
        branch=branch,
        documents=documents,
        total_files=len(files),
        skipped=dict(skipped),
        failed=dict(failed),
        truncated_tree=truncated_tree,
        capped=capped,
    )
