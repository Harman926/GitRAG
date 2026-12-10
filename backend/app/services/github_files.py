import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import httpx

from app.core.config import settings
from app.services.github_client import TIMEOUT_SECONDS, RateLimitError

RAW_BASE = "https://raw.githubusercontent.com"
MAX_WORKERS = 8


def decode_text(data: bytes) -> str | None:
    """Return the text if `data` is valid UTF-8 without null bytes, else None."""
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def download_files(
    owner: str,
    repo: str,
    branch: str,
    files: list[dict],
    max_workers: int = MAX_WORKERS,
) -> tuple[list[dict], Counter]:
    """Download text content for each file in parallel.

    Returns (documents, failure counts). Documents keep the input order.
    Raises RateLimitError if GitHub answers 429.
    """
    headers = {"User-Agent": "GitRAG"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"

    stop = threading.Event()

    def fetch(client: httpx.Client, f: dict) -> tuple[dict | None, str | None]:
        if stop.is_set():
            return None, "cancelled"
        url = (
            f"{RAW_BASE}/{owner}/{repo}/"
            f"{quote(branch, safe='/')}/{quote(f['path'], safe='/')}"
        )
        try:
            response = client.get(url)
        except httpx.HTTPError:
            return None, "network_error"

        if response.status_code == 429:
            stop.set()
            return None, "rate_limited"
        if response.status_code != 200:
            return None, f"http_{response.status_code}"

        text = decode_text(response.content)
        if text is None:
            return None, "not_text"
        return {"path": f["path"], "sha": f["sha"], "content": text}, None

    with httpx.Client(timeout=TIMEOUT_SECONDS, headers=headers) as client:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(lambda f: fetch(client, f), files))

    if stop.is_set():
        raise RateLimitError("GitHub download limit reached.")

    documents: list[dict] = []
    failed: Counter = Counter()
    for document, reason in results:
        if document is not None:
            documents.append(document)
        else:
            failed[reason] += 1

    return documents, failed
