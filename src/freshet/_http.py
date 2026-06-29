"""Shared HTTP-with-retries for the hosted Cohere boundary (embeddings + chat).

Exponential backoff with jitter on 429 / 5xx and transport errors; non-retryable
4xx (e.g. 401 bad key) raise immediately. Returns the 200 response plus the number
of retries it cost, so callers can record that to the control plane.
"""

from __future__ import annotations

import random
import time
from typing import Callable

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class HostedHTTPError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None):
        self.status = status
        super().__init__(message)


def _backoff_delay(attempt: int, base: float, cap: float) -> float:
    delay = min(base * (2**attempt), cap)
    return delay + random.uniform(0, delay * 0.5)  # full-ish jitter


def post_json_with_retries(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    json: dict,
    max_retries: int,
    base_backoff: float = 0.5,
    max_backoff: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[httpx.Response, int]:
    """Returns (200 response, retries_used). Raises HostedHTTPError on a
    non-retryable status or once retries are exhausted."""
    last_status: int | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, json=json, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            if attempt >= max_retries:
                raise HostedHTTPError(f"transport error after {max_retries} retries: {type(e).__name__}") from e
            sleep(_backoff_delay(attempt, base_backoff, max_backoff))
            continue

        if resp.status_code == 200:
            return resp, attempt
        if resp.status_code in RETRYABLE_STATUS:
            last_status = resp.status_code
            if attempt >= max_retries:
                raise HostedHTTPError(f"exhausted {max_retries} retries (last http {resp.status_code})", status=resp.status_code)
            sleep(_backoff_delay(attempt, base_backoff, max_backoff))
            continue
        raise HostedHTTPError(f"non-retryable http {resp.status_code}: {resp.text[:200]}", status=resp.status_code)

    raise HostedHTTPError(f"exhausted retries (last status {last_status})", status=last_status)  # pragma: no cover
