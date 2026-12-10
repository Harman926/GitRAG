from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.github_client import GitHubError, RateLimitError, RepoNotFoundError
from app.services.github_url import InvalidRepoURLError
from app.services.ingest import ingest_repository

router = APIRouter(prefix="/ingest", tags=["ingest"])


class IngestRequest(BaseModel):
    url: str


@router.post("")
def ingest(request: IngestRequest) -> dict:
    """Fetch a public repo's text files and return a summary (not the contents)."""
    try:
        result = ingest_repository(request.url)
    except InvalidRepoURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RepoNotFoundError:
        raise HTTPException(
            status_code=404, detail="Repository not found or is not public."
        )
    except RateLimitError:
        raise HTTPException(
            status_code=429, detail="GitHub rate limit reached. Try again later."
        )
    except GitHubError:
        raise HTTPException(status_code=502, detail="GitHub request failed.")

    return {
        "repo": result.repo.get("full_name"),
        "branch": result.branch,
        "total_files": result.total_files,
        "document_count": len(result.documents),
        "skipped": result.skipped,
        "failed": result.failed,
        "truncated_tree": result.truncated_tree,
        "capped": result.capped,
    }
