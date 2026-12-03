"""Polite HTTP fetcher with robots.txt checks, rate limiting, concurrency bounds, and disk caching."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from src.utils.logger import get_logger
from src.utils.retry import (
    HttpOutcomeCategory,
    RetryPolicy,
    classify_exception,
    classify_http_status,
    run_with_retry,
)

logger = get_logger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_BOT_GATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"verify you are human", re.IGNORECASE),
    re.compile(r"cf-turnstile|g-recaptcha|hcaptcha", re.IGNORECASE),
    re.compile(r"attention required!\s*\|\s*cloudflare", re.IGNORECASE),
    re.compile(r"enable javascript and cookies to continue", re.IGNORECASE),
)


@dataclass(frozen=True)
class FetchResult:
    """Outcome of fetching a public web page (from network or local cache)."""

    requested_url: str
    final_url: str
    status_code: int | None
    category: HttpOutcomeCategory
    html: str
    retrieved_at: str
    from_cache: bool
    attempts: int
    cache_html_path: Path | None = None
    cache_meta_path: Path | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.category == "ok" and bool(self.html)


@dataclass(frozen=True)
class BinaryFetchResult:
    """Outcome of fetching a binary asset (such as an official PDF brochure)."""

    requested_url: str
    final_url: str
    status_code: int | None
    category: HttpOutcomeCategory
    content: bytes
    content_type: str
    retrieved_at: str
    from_cache: bool
    attempts: int
    cache_file_path: Path | None = None
    cache_meta_path: Path | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.category == "ok" and bool(self.content)


def _slugify_url_for_cache(url: str) -> str:
    """Build a short deterministic filename stem for a URL under a college cache directory."""
    parsed = urlparse(url)
    path_part = parsed.path.strip("/").replace("/", "_") or "root"
    path_part = re.sub(r"[^A-Za-z0-9_.-]+", "_", path_part)[:70]
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{path_part}_{url_hash}"


def detect_bot_or_captcha_block(html: str, status_code: int) -> bool:
    """Detect common CAPTCHA or anti-bot challenge pages so we stop without bypassing."""
    if not html:
        return False
    # Only flag challenge pages on small/challenge responses or explicit challenge widgets
    head_sample = html[:15000]
    if status_code in (403, 429, 503):
        return any(p.search(head_sample) for p in _BOT_GATE_PATTERNS)
    return bool(re.search(r"attention required!\s*\|\s*cloudflare|verify you are human", head_sample, re.IGNORECASE))


class RobotsChecker:
    """Caches and evaluates robots.txt directives (including wildcard `*` query patterns) per host."""

    def __init__(self, user_agent: str = "*") -> None:
        self.user_agent = user_agent
        self._parsers: dict[str, tuple[RobotFileParser | None, list[re.Pattern[str]]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _compile_wildcard_disallows(lines: list[str], target_agent: str) -> list[re.Pattern[str]]:
        """Compile `Disallow:` rules that use `*` or `$` globs (which RobotFileParser ignores)."""
        patterns: list[re.Pattern[str]] = []
        active_agent = False
        target_lower = target_agent.lower()

        for raw_line in lines:
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            directive, value = line.split(":", 1)
            key = directive.strip().lower()
            val = value.strip()

            if key == "user-agent":
                ua = val.lower()
                active_agent = ua == "*" or ua in target_lower
            elif key == "disallow" and active_agent and val and ("*" in val or val.endswith("$")):
                anchor_end = val.endswith("$")
                core = val[:-1] if anchor_end else val
                regex_str = "^" + re.escape(core).replace(r"\*", ".*") + ("$" if anchor_end else "")
                patterns.append(re.compile(regex_str))
        return patterns

    def is_allowed(self, url: str, client: httpx.Client) -> tuple[bool, str | None]:
        """Return `(True, None)` if allowed by robots.txt, or `(False, reason)` if disallowed."""
        parsed = urlparse(url)
        host_key = f"{parsed.scheme}://{parsed.netloc}"

        with self._lock:
            if host_key not in self._parsers:
                robots_url = f"{host_key}/robots.txt"
                parser = RobotFileParser()
                parser.set_url(robots_url)
                try:
                    resp = client.get(robots_url)
                    if resp.status_code == 200:
                        lines = resp.text.splitlines()
                        parser.parse(lines)
                        wildcards = self._compile_wildcard_disallows(lines, self.user_agent)
                        self._parsers[host_key] = (parser, wildcards)
                    elif resp.status_code == 404:
                        self._parsers[host_key] = (None, [])
                    else:
                        logger.warning("robots.txt returned HTTP %s for %s", resp.status_code, host_key)
                        self._parsers[host_key] = (None, [])
                except httpx.HTTPError as exc:
                    logger.warning("Could not fetch robots.txt for %s: %s", host_key, exc)
                    self._parsers[host_key] = (None, [])

            cached_parser, wildcard_patterns = self._parsers[host_key]

        if cached_parser is None:
            return True, None

        path_with_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        if any(pat.search(path_with_query) for pat in wildcard_patterns):
            return False, f"Disallowed by wildcard robots.txt rule on {host_key}"

        allowed_star = cached_parser.can_fetch("*", url)
        allowed_ua = cached_parser.can_fetch(self.user_agent, url)
        if not (allowed_star and allowed_ua):
            return False, f"Disallowed by robots.txt on {host_key}"
        return True, None


class HostRateLimiter:
    """Ensures polite per-host request spacing across threads."""

    def __init__(self, min_delay_seconds: float = 1.5, max_concurrency: int = 2) -> None:
        self.min_delay_seconds = max(0.0, min_delay_seconds)
        self._semaphore = threading.Semaphore(max(1, max_concurrency))
        self._last_request_by_host: dict[str, float] = {}
        self._lock = threading.Lock()

    def acquire_slot(self, url: str, sleep_fn: Callable[[float], None] = time.sleep) -> threading.Semaphore:
        host = urlparse(url).netloc
        self._semaphore.acquire()
        with self._lock:
            now = time.monotonic()
            last = self._last_request_by_host.get(host)
            if last is not None:
                wait = self.min_delay_seconds - (now - last)
                if wait > 0:
                    sleep_fn(wait)
            self._last_request_by_host[host] = time.monotonic()
        return self._semaphore


class PoliteHttpFetcher:
    """Reusable HTTP client combining robots checks, retries, rate limits, and local HTML cache."""

    def __init__(
        self,
        cache_pages_dir: Path,
        *,
        timeout_seconds: float = 20.0,
        rate_limit_delay_seconds: float = 1.5,
        max_concurrency: int = 2,
        cache_ttl_hours: int = 24,
        retry_policy: RetryPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_pages_dir = cache_pages_dir
        self.cache_ttl_hours = cache_ttl_hours
        self.retry_policy = retry_policy or RetryPolicy()
        self.sleep_fn = sleep_fn
        self.robots = RobotsChecker(user_agent="CollegeDuniaCourseAuditor")
        self.rate_limiter = HostRateLimiter(
            min_delay_seconds=rate_limit_delay_seconds,
            max_concurrency=max_concurrency,
        )
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
            transport=transport,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "PoliteHttpFetcher":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _cache_paths(self, college_id: int | None, url: str) -> tuple[Path, Path]:
        folder = (
            self.cache_pages_dir / str(college_id)
            if college_id is not None
            else self.cache_pages_dir / "_shared"
        )
        folder.mkdir(parents=True, exist_ok=True)
        stem = _slugify_url_for_cache(url)
        return folder / f"{stem}.html", folder / f"{stem}.meta.json"

    def _load_fresh_cache(
        self,
        html_path: Path,
        meta_path: Path,
        use_cache: bool,
    ) -> tuple[FetchResult | None, dict[str, str]]:
        """Return a cached FetchResult if fresh, plus conditional headers for revalidation."""
        if not use_cache or not html_path.exists() or not meta_path.exists():
            return None, {}

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None, {}

        cond_headers: dict[str, str] = {}
        if meta.get("etag"):
            cond_headers["If-None-Match"] = str(meta["etag"])
        if meta.get("last_modified"):
            cond_headers["If-Modified-Since"] = str(meta["last_modified"])

        if meta.get("status_code") != 200 or not meta.get("retrieved_at"):
            return None, cond_headers

        try:
            retrieved_dt = datetime.fromisoformat(str(meta["retrieved_at"]))
            age = datetime.now(timezone.utc) - retrieved_dt
            if age <= timedelta(hours=self.cache_ttl_hours):
                html = html_path.read_text(encoding="utf-8")
                return (
                    FetchResult(
                        requested_url=str(meta.get("requested_url", "")),
                        final_url=str(meta.get("final_url", meta.get("requested_url", ""))),
                        status_code=200,
                        category="ok",
                        html=html,
                        retrieved_at=str(meta["retrieved_at"]),
                        from_cache=True,
                        attempts=0,
                        cache_html_path=html_path,
                        cache_meta_path=meta_path,
                    ),
                    cond_headers,
                )
        except ValueError:
            pass
        return None, cond_headers

    def fetch(
        self,
        url: str,
        *,
        college_id: int | None = None,
        use_cache: bool = True,
        check_robots: bool = True,
    ) -> FetchResult:
        """Fetch a public URL with caching, robots.txt enforcement, rate limits, and retries."""
        html_path, meta_path = self._cache_paths(college_id, url)
        cached, cond_headers = self._load_fresh_cache(html_path, meta_path, use_cache=use_cache)
        if cached is not None:
            return cached

        if check_robots:
            allowed, reason = self.robots.is_allowed(url, self.client)
            if not allowed:
                now_iso = datetime.now(timezone.utc).isoformat()
                return FetchResult(
                    requested_url=url,
                    final_url=url,
                    status_code=None,
                    category="robots_disallowed",
                    html="",
                    retrieved_at=now_iso,
                    from_cache=False,
                    attempts=0,
                    error_message=reason,
                )

        def _single_attempt(_attempt: int) -> tuple[FetchResult, HttpOutcomeCategory, str | None]:
            sem = self.rate_limiter.acquire_slot(url, sleep_fn=self.sleep_fn)
            now_iso = datetime.now(timezone.utc).isoformat()
            try:
                resp = self.client.get(url, headers=cond_headers)
            except httpx.HTTPError as exc:
                cat = classify_exception(exc)
                res = FetchResult(
                    requested_url=url,
                    final_url=url,
                    status_code=None,
                    category=cat,
                    html="",
                    retrieved_at=now_iso,
                    from_cache=False,
                    attempts=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
                return res, cat, None
            finally:
                sem.release()

            cat = classify_http_status(resp.status_code)
            retry_after = resp.headers.get("Retry-After")

            # Handle 304 Not Modified by reusing cached body and refreshing retrieved_at
            if cat == "not_modified_304" and html_path.exists():
                cached_html = html_path.read_text(encoding="utf-8")
                self._write_cache(
                    html_path=html_path,
                    meta_path=meta_path,
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=200,
                    retrieved_at=now_iso,
                    html=cached_html,
                    etag=resp.headers.get("ETag") or cond_headers.get("If-None-Match"),
                    last_modified=resp.headers.get("Last-Modified") or cond_headers.get("If-Modified-Since"),
                )
                res = FetchResult(
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=200,
                    category="ok",
                    html=cached_html,
                    retrieved_at=now_iso,
                    from_cache=True,
                    attempts=1,
                    cache_html_path=html_path,
                    cache_meta_path=meta_path,
                )
                return res, "ok", None

            body = resp.text if cat == "ok" or resp.status_code in (403, 429, 503) else ""
            if detect_bot_or_captcha_block(body, resp.status_code):
                cat = "captcha_or_bot_block"
                res = FetchResult(
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    category=cat,
                    html="",
                    retrieved_at=now_iso,
                    from_cache=False,
                    attempts=1,
                    error_message=f"CAPTCHA/anti-bot gate detected (HTTP {resp.status_code}); stopping without bypass.",
                )
                return res, cat, None

            if cat == "ok":
                self._write_cache(
                    html_path=html_path,
                    meta_path=meta_path,
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    retrieved_at=now_iso,
                    html=resp.text,
                    etag=resp.headers.get("ETag"),
                    last_modified=resp.headers.get("Last-Modified"),
                )
                res = FetchResult(
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    category="ok",
                    html=resp.text,
                    retrieved_at=now_iso,
                    from_cache=False,
                    attempts=1,
                    cache_html_path=html_path,
                    cache_meta_path=meta_path,
                )
                return res, "ok", None

            # Non-200 HTTP failure (403, 404, 429, 500, etc.)
            self._write_meta_only(
                meta_path=meta_path,
                requested_url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                category=cat,
                retrieved_at=now_iso,
            )
            res = FetchResult(
                requested_url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                category=cat,
                html="",
                retrieved_at=now_iso,
                from_cache=False,
                attempts=1,
                cache_meta_path=meta_path,
                error_message=f"HTTP {resp.status_code} ({cat}) for {url}",
            )
            return res, cat, retry_after

        final_res, total_attempts = run_with_retry(
            _single_attempt,
            policy=self.retry_policy,
            sleep_fn=self.sleep_fn,
        )
        return FetchResult(
            requested_url=final_res.requested_url,
            final_url=final_res.final_url,
            status_code=final_res.status_code,
            category=final_res.category,
            html=final_res.html,
            retrieved_at=final_res.retrieved_at,
            from_cache=final_res.from_cache,
            attempts=total_attempts,
            cache_html_path=final_res.cache_html_path,
            cache_meta_path=final_res.cache_meta_path,
            error_message=final_res.error_message,
        )

    def fetch_bytes(
        self,
        url: str,
        *,
        college_id: int | None = None,
        extension: str = ".pdf",
        use_cache: bool = True,
        check_robots: bool = True,
        max_bytes: int = 25 * 1024 * 1024,
    ) -> BinaryFetchResult:
        """Fetch a binary file (e.g. PDF) politely with robots.txt, retries, and disk caching."""
        folder = (
            self.cache_pages_dir / str(college_id)
            if college_id is not None
            else self.cache_pages_dir / "_shared"
        )
        folder.mkdir(parents=True, exist_ok=True)
        stem = _slugify_url_for_cache(url)
        ext = extension if extension.startswith(".") else f".{extension}"
        bin_path = folder / f"{stem}{ext}"
        meta_path = folder / f"{stem}{ext}.meta.json"

        if use_cache and bin_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("status_code") == 200 and meta.get("retrieved_at"):
                    retrieved_dt = datetime.fromisoformat(str(meta["retrieved_at"]))
                    if datetime.now(timezone.utc) - retrieved_dt <= timedelta(hours=self.cache_ttl_hours):
                        return BinaryFetchResult(
                            requested_url=str(meta.get("requested_url", url)),
                            final_url=str(meta.get("final_url", url)),
                            status_code=200,
                            category="ok",
                            content=bin_path.read_bytes(),
                            content_type=str(meta.get("content_type", "")),
                            retrieved_at=str(meta["retrieved_at"]),
                            from_cache=True,
                            attempts=0,
                            cache_file_path=bin_path,
                            cache_meta_path=meta_path,
                        )
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        if check_robots:
            allowed, reason = self.robots.is_allowed(url, self.client)
            if not allowed:
                return BinaryFetchResult(
                    requested_url=url,
                    final_url=url,
                    status_code=None,
                    category="robots_disallowed",
                    content=b"",
                    content_type="",
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    from_cache=False,
                    attempts=0,
                    error_message=reason,
                )

        def _single_attempt(_attempt: int) -> tuple[BinaryFetchResult, HttpOutcomeCategory, str | None]:
            sem = self.rate_limiter.acquire_slot(url, sleep_fn=self.sleep_fn)
            now_iso = datetime.now(timezone.utc).isoformat()
            try:
                resp = self.client.get(url)
            except httpx.HTTPError as exc:
                cat = classify_exception(exc)
                return (
                    BinaryFetchResult(
                        requested_url=url,
                        final_url=url,
                        status_code=None,
                        category=cat,
                        content=b"",
                        content_type="",
                        retrieved_at=now_iso,
                        from_cache=False,
                        attempts=1,
                        error_message=f"{type(exc).__name__}: {exc}",
                    ),
                    cat,
                    None,
                )
            finally:
                sem.release()

            cat = classify_http_status(resp.status_code)
            retry_after = resp.headers.get("Retry-After")
            ctype = resp.headers.get("Content-Type", "")

            if cat != "ok":
                self._write_meta_only(
                    meta_path=meta_path,
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    category=cat,
                    retrieved_at=now_iso,
                )
                return (
                    BinaryFetchResult(
                        requested_url=url,
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        category=cat,
                        content=b"",
                        content_type=ctype,
                        retrieved_at=now_iso,
                        from_cache=False,
                        attempts=1,
                        cache_meta_path=meta_path,
                        error_message=f"HTTP {resp.status_code} ({cat}) for {url}",
                    ),
                    cat,
                    retry_after,
                )

            raw_bytes = resp.content
            if len(raw_bytes) > max_bytes:
                return (
                    BinaryFetchResult(
                        requested_url=url,
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        category="other_http_error",
                        content=b"",
                        content_type=ctype,
                        retrieved_at=now_iso,
                        from_cache=False,
                        attempts=1,
                        error_message=f"Binary response exceeded max_bytes ({len(raw_bytes)} > {max_bytes}).",
                    ),
                    "other_http_error",
                    None,
                )

            bin_path.write_bytes(raw_bytes)
            meta = {
                "requested_url": url,
                "final_url": str(resp.url),
                "status_code": resp.status_code,
                "content_type": ctype,
                "retrieved_at": now_iso,
                "size_bytes": len(raw_bytes),
                "content_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return (
                BinaryFetchResult(
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    category="ok",
                    content=raw_bytes,
                    content_type=ctype,
                    retrieved_at=now_iso,
                    from_cache=False,
                    attempts=1,
                    cache_file_path=bin_path,
                    cache_meta_path=meta_path,
                ),
                "ok",
                None,
            )

        final_res, total_attempts = run_with_retry(
            _single_attempt,
            policy=self.retry_policy,
            sleep_fn=self.sleep_fn,
        )
        return BinaryFetchResult(
            requested_url=final_res.requested_url,
            final_url=final_res.final_url,
            status_code=final_res.status_code,
            category=final_res.category,
            content=final_res.content,
            content_type=final_res.content_type,
            retrieved_at=final_res.retrieved_at,
            from_cache=final_res.from_cache,
            attempts=total_attempts,
            cache_file_path=final_res.cache_file_path,
            cache_meta_path=final_res.cache_meta_path,
            error_message=final_res.error_message,
        )

    def _write_cache(
        self,
        *,
        html_path: Path,
        meta_path: Path,
        requested_url: str,
        final_url: str,
        status_code: int,
        retrieved_at: str,
        html: str,
        etag: str | None,
        last_modified: str | None,
    ) -> None:
        html_path.write_text(html, encoding="utf-8")
        meta = {
            "requested_url": requested_url,
            "final_url": final_url,
            "status_code": status_code,
            "retrieved_at": retrieved_at,
            "etag": etag,
            "last_modified": last_modified,
            "content_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _write_meta_only(
        self,
        *,
        meta_path: Path,
        requested_url: str,
        final_url: str,
        status_code: int,
        category: HttpOutcomeCategory,
        retrieved_at: str,
    ) -> None:
        meta = {
            "requested_url": requested_url,
            "final_url": final_url,
            "status_code": status_code,
            "category": category,
            "retrieved_at": retrieved_at,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
