"""HTTP error classification and exponential backoff retry helpers."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Literal, TypeVar

import httpx

T = TypeVar("T")

HttpOutcomeCategory = Literal[
    "ok",
    "not_modified_304",
    "forbidden_403",
    "not_found_404",
    "rate_limited_429",
    "server_error_5xx",
    "other_http_error",
    "timeout",
    "network_error",
    "robots_disallowed",
    "captcha_or_bot_block",
]

RETRYABLE_CATEGORIES: frozenset[HttpOutcomeCategory] = frozenset(
    {"rate_limited_429", "server_error_5xx", "timeout", "network_error"}
)


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for exponential backoff with optional jitter."""

    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 30.0
    backoff_factor: float = 2.0
    jitter_seconds: float = 0.25


def classify_http_status(status_code: int) -> HttpOutcomeCategory:
    """Map an HTTP status code into an explicit handling category."""
    if 200 <= status_code < 300:
        return "ok"
    if status_code == 304:
        return "not_modified_304"
    if status_code == 403:
        return "forbidden_403"
    if status_code == 404:
        return "not_found_404"
    if status_code == 429:
        return "rate_limited_429"
    if 500 <= status_code < 600:
        return "server_error_5xx"
    return "other_http_error"


def classify_exception(exc: Exception) -> HttpOutcomeCategory:
    """Map an httpx transport exception into timeout vs network_error."""
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    return "network_error"


def compute_backoff_delay(
    attempt: int,
    policy: RetryPolicy,
    retry_after_header: str | None = None,
) -> float:
    """Compute delay in seconds before the next retry attempt."""
    if retry_after_header:
        try:
            header_seconds = float(retry_after_header.strip())
            if header_seconds >= 0:
                return min(header_seconds, policy.max_delay_seconds)
        except ValueError:
            pass

    raw_delay = policy.base_delay_seconds * (policy.backoff_factor ** max(0, attempt))
    jitter = random.uniform(0.0, policy.jitter_seconds) if policy.jitter_seconds > 0 else 0.0
    return min(raw_delay + jitter, policy.max_delay_seconds)


def run_with_retry(
    operation: Callable[[int], tuple[T, HttpOutcomeCategory, str | None]],
    *,
    policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, int]:
    """Execute `operation(attempt)` with exponential backoff on retryable failures.

    `operation` must return `(result, category, retry_after_header)`.
    Returns `(final_result, total_attempts_used)`.
    """
    cfg = policy or RetryPolicy()
    attempts = 0

    while True:
        result, category, retry_after = operation(attempts)
        attempts += 1
        if category not in RETRYABLE_CATEGORIES or attempts > cfg.max_retries:
            return result, attempts

        delay = compute_backoff_delay(attempts - 1, cfg, retry_after_header=retry_after)
        sleep_fn(delay)
