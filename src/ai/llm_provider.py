"""Provider-independent LLM interface with Gemini implementation, mock provider, disk cache, and budget guard."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.utils.logger import get_logger
from src.utils.retry import RetryPolicy, compute_backoff_delay

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

# Approximate public reference pricing (USD per 1M tokens) for cost estimation only.
# Actual billing depends on your Google AI Studio / Vertex tier.
# Note: gemini-3.8-flash is omitted until official pricing is verified (returns None / N/A).
_APPROX_PRICE_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


@dataclass(frozen=True)
class TokenUsage:
    """Token consumption and estimated USD cost for a single LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimate call cost in USD from published token rates, or None if model rate is unknown."""
    key = model_name.strip().lower()
    rates = next((v for k, v in _APPROX_PRICE_PER_1M_USD.items() if k in key), None)
    if rates is None:
        return None
    in_rate, out_rate = rates
    cost = (max(0, input_tokens) / 1_000_000.0) * in_rate + (max(0, output_tokens) / 1_000_000.0) * out_rate
    return round(cost, 6)


class LLMBudgetExceededError(RuntimeError):
    """Raised when a run reaches its configured maximum live LLM call limit."""


@dataclass
class LLMBudgetTracker:
    """Tracks live API calls, cache hits, retries, tokens, errors, and cost with optional SQLite ledger."""

    max_calls: int = 20
    live_calls: int = 0
    cache_hits: int = 0
    failed_calls: int = 0
    retries_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    ledger: Any | None = None
    ledger_scope: str = "stage8_live"
    per_run_max_calls: int | None = None
    run_live_calls: int = field(default=0, init=False)
    run_retries_count: int = field(default=0, init=False)
    _requested_max_calls: int = field(default=20, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        self._requested_max_calls = max(0, int(self.max_calls))
        if self.per_run_max_calls is not None:
            self.per_run_max_calls = max(0, int(self.per_run_max_calls))
        if self.ledger is not None:
            row = self.ledger.get_or_init_budget_ledger(self.ledger_scope, max_calls=self._requested_max_calls)
            self._sync_from_row(row)

    def _sync_from_row(self, row: dict[str, Any]) -> None:
        persisted_cap = int(row.get("max_calls", self._requested_max_calls))
        # Enforce the stricter of the persisted global cap and the caller-requested cap (never inflate above SQLite).
        self.max_calls = (
            min(self._requested_max_calls, persisted_cap)
            if self._requested_max_calls > 0
            else persisted_cap
        )
        self.live_calls = int(row.get("live_calls", 0))
        self.cache_hits = int(row.get("cache_hits", 0))
        self.retries_count = int(row.get("retries_count", 0))
        self.failed_calls = int(row.get("failed_calls", 0))
        self.total_input_tokens = int(row.get("input_tokens", 0))
        self.total_output_tokens = int(row.get("output_tokens", 0))
        self.total_estimated_cost_usd = round(float(row.get("estimated_cost_usd", 0.0)), 6)
        raw_errs = row.get("errors_json") or "[]"
        try:
            self.errors = [str(e) for e in json.loads(str(raw_errs))]
        except (TypeError, json.JSONDecodeError):
            self.errors = []

    def sync_from_ledger(self) -> None:
        with self._lock:
            if self.ledger is not None:
                row = self.ledger.get_or_init_budget_ledger(
                    self.ledger_scope, max_calls=self._requested_max_calls
                )
                self._sync_from_row(row)

    @property
    def global_budget_remaining(self) -> int:
        with self._lock:
            self.sync_from_ledger()
            return max(0, self.max_calls - self.live_calls)

    @property
    def per_run_budget_remaining(self) -> int | None:
        with self._lock:
            if self.per_run_max_calls is None:
                return None
            return max(0, self.per_run_max_calls - self.run_live_calls)

    @property
    def budget_remaining(self) -> int:
        with self._lock:
            global_rem = self.global_budget_remaining
            run_rem = self.per_run_budget_remaining
            return min(global_rem, run_rem) if run_rem is not None else global_rem

    def check_can_call(self) -> None:
        with self._lock:
            self.sync_from_ledger()
            if self.per_run_max_calls is not None and self.run_live_calls >= self.per_run_max_calls:
                raise LLMBudgetExceededError(
                    f"Reached per-run LLM call budget limit ({self.per_run_max_calls} calls in this run; "
                    f"global={self.live_calls}/{self.max_calls}). Stopping to prevent overspend."
                )
            if self.live_calls >= self.max_calls:
                raise LLMBudgetExceededError(
                    f"Reached LLM call budget limit ({self.max_calls} live calls). Stopping to prevent overspend."
                )

    def reserve_call(self, *, is_retry: bool = False) -> None:
        """Atomically consume 1 live API call slot against BOTH per-run and global budgets before HTTP."""
        with self._lock:
            if self.per_run_max_calls is not None and self.run_live_calls >= self.per_run_max_calls:
                raise LLMBudgetExceededError(
                    f"Reached per-run LLM call budget limit ({self.per_run_max_calls} calls in this run; "
                    f"global={self.live_calls}/{self.max_calls}). Stopping to prevent overspend."
                )
            if self.ledger is not None:
                allowed, row = self.ledger.reserve_budget_slot(
                    self.ledger_scope,
                    max_calls=self.max_calls,
                    is_retry=is_retry,
                )
                self._sync_from_row(row)
                if not allowed:
                    raise LLMBudgetExceededError(
                        f"Reached persistent LLM call budget limit ({self.max_calls} live calls for scope={self.ledger_scope!r}). Stopping to prevent overspend."
                    )
                self.run_live_calls += 1
                if is_retry:
                    self.run_retries_count += 1
                return

            if self.live_calls >= self.max_calls:
                raise LLMBudgetExceededError(
                    f"Reached LLM call budget limit ({self.max_calls} live calls). Stopping to prevent overspend."
                )
            self.live_calls += 1
            self.run_live_calls += 1
            if is_retry:
                self.retries_count += 1
                self.run_retries_count += 1

    def record_retry(self) -> None:
        self.retries_count += 1

    def record(
        self,
        *,
        from_cache: bool,
        usage: TokenUsage,
        failed: bool = False,
        error: str | None = None,
        already_reserved: bool = False,
    ) -> None:
        if self.ledger is not None:
            row = self.ledger.record_budget_outcome(
                self.ledger_scope,
                from_cache=from_cache,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                estimated_cost_usd=usage.estimated_cost_usd,
                failed=failed,
                error=error,
                max_calls=self.max_calls,
            )
            self._sync_from_row(row)
            return

        if from_cache:
            self.cache_hits += 1
            return
        if not already_reserved:
            self.live_calls += 1
        if failed:
            self.failed_calls += 1
        if error:
            self.errors.append(error)
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens
        if usage.estimated_cost_usd is not None:
            self.total_estimated_cost_usd = round(self.total_estimated_cost_usd + usage.estimated_cost_usd, 6)

    def snapshot(self) -> dict[str, Any]:
        """Capture cumulative counters so per-college deltas can be measured accurately."""
        self.sync_from_ledger()
        return {
            "live_calls": self.live_calls,
            "cache_hits": self.cache_hits,
            "failed_calls": self.failed_calls,
            "retries_count": self.retries_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_estimated_cost_usd": self.total_estimated_cost_usd,
            "errors_len": len(self.errors),
        }

    def delta_since(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Compute delta usage since `snapshot()` while reporting cumulative global `budget_remaining`."""
        with self._lock:
            self.sync_from_ledger()
            return {
                "api_calls": max(0, self.live_calls - int(snap.get("live_calls", 0))),
                "cache_hits": max(0, self.cache_hits - int(snap.get("cache_hits", 0))),
                "failed_calls": max(0, self.failed_calls - int(snap.get("failed_calls", 0))),
                "retries_count": max(0, self.retries_count - int(snap.get("retries_count", 0))),
                "input_tokens": max(0, self.total_input_tokens - int(snap.get("total_input_tokens", 0))),
                "output_tokens": max(0, self.total_output_tokens - int(snap.get("total_output_tokens", 0))),
                "estimated_cost_usd": round(
                    max(0.0, self.total_estimated_cost_usd - float(snap.get("total_estimated_cost_usd", 0.0))),
                    6,
                ),
                "budget_remaining": self.global_budget_remaining,
                "per_run_budget_remaining": self.per_run_budget_remaining,
                "errors": list(self.errors[int(snap.get("errors_len", 0)) :]),
            }


@dataclass(frozen=True)
class LLMCallResult(Generic[T]):
    """Structured outcome returned by any LLMProvider implementation."""

    parsed: T | None
    raw_text: str
    usage: TokenUsage
    from_cache: bool
    provider_name: str
    model_name: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.parsed is not None and self.error is None


class LLMDiskCache:
    """Content-hashed JSON cache under `cache/llm/` so identical prompts never double-charge."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_key(
        *,
        provider_name: str,
        model_name: str,
        prompt_version: str,
        schema_name: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        payload = "|".join(
            (provider_name, model_name, prompt_version, schema_name, system_prompt, user_prompt)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str, response_schema: type[T]) -> LLMCallResult[T] | None:
        path = self.cache_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            parsed = response_schema.model_validate(data["parsed"])
            usage_dict = data.get("usage", {})
            return LLMCallResult(
                parsed=parsed,
                raw_text=str(data.get("raw_text", "")),
                usage=TokenUsage(
                    input_tokens=int(usage_dict.get("input_tokens", 0)),
                    output_tokens=int(usage_dict.get("output_tokens", 0)),
                    total_tokens=int(usage_dict.get("total_tokens", 0)),
                    estimated_cost_usd=usage_dict.get("estimated_cost_usd"),
                ),
                from_cache=True,
                provider_name=str(data.get("provider_name", "")),
                model_name=str(data.get("model_name", "")),
            )
        except (OSError, json.JSONDecodeError, ValidationError, KeyError):
            return None

    def put(self, cache_key: str, result: LLMCallResult[T]) -> None:
        if result.parsed is None:
            return
        path = self.cache_dir / f"{cache_key}.json"
        payload = {
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider_name": result.provider_name,
            "model_name": result.model_name,
            "parsed": result.parsed.model_dump(mode="json"),
            "raw_text": result.raw_text,
            "usage": {
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "total_tokens": result.usage.total_tokens,
                "estimated_cost_usd": result.usage.estimated_cost_usd,
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class LLMProvider(ABC):
    """Abstract base class so extraction and matching stay independent of any vendor SDK."""

    provider_name: str
    model_name: str
    _reserves_per_attempt: bool = False

    def __init__(
        self,
        *,
        cache: LLMDiskCache | None = None,
        budget: LLMBudgetTracker | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.cache = cache
        self.budget = budget or LLMBudgetTracker()
        self.temperature = temperature

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
        prompt_version: str = "v1",
    ) -> LLMCallResult[T]:
        """Run cached, budget-checked structured JSON generation validated against `response_schema`."""
        cache_key = None
        if self.cache is not None:
            cache_key = LLMDiskCache.build_key(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                schema_name=response_schema.__name__,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            cached = self.cache.get(cache_key, response_schema)
            if cached is not None:
                self.budget.record(from_cache=True, usage=cached.usage)
                return cached

        if self._reserves_per_attempt:
            self.budget.check_can_call()
        else:
            self.budget.reserve_call(is_retry=False)
        result = self._invoke_model(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=response_schema,
        )
        self.budget.record(
            from_cache=False,
            usage=result.usage,
            failed=not result.ok,
            error=result.error,
            already_reserved=True,
        )

        if result.ok and self.cache is not None and cache_key is not None:
            self.cache.put(cache_key, result)

        if not result.ok:
            logger.warning(
                "LLM call failed (%s/%s): %s",
                self.provider_name,
                self.model_name,
                result.error,
            )
        else:
            logger.info(
                "LLM call ok (%s/%s): in=%d out=%d est_usd=%s",
                self.provider_name,
                self.model_name,
                result.usage.input_tokens,
                result.usage.output_tokens,
                result.usage.estimated_cost_usd,
            )
        return result

    @abstractmethod
    def _invoke_model(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> LLMCallResult[T]:
        """Provider-specific implementation returning validated `LLMCallResult`."""


def _parse_json_into_schema(raw_text: str, response_schema: type[T]) -> tuple[T | None, str | None]:
    """Safely parse raw LLM text (stripping optional markdown fences) into a Pydantic model."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    if not cleaned:
        return None, "Model returned an empty response."

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from model: {exc}"

    try:
        parsed = response_schema.model_validate(payload)
        return parsed, None
    except ValidationError as exc:
        return None, f"JSON failed schema validation ({response_schema.__name__}): {exc}"


class GeminiProvider(LLMProvider):
    """Google Gemini API adapter using the `google-genai` SDK with retries and safe error handling."""

    provider_name = "gemini"
    _reserves_per_attempt = True

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-3.8-flash",
        temperature: float = 0.0,
        timeout_seconds: int = 45,
        retry_policy: RetryPolicy | None = None,
        cache: LLMDiskCache | None = None,
        budget: LLMBudgetTracker | None = None,
        client_factory: Callable[[str, int], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is missing or unset. Configure it in .env before live calls.")
        super().__init__(cache=cache, budget=budget, temperature=temperature)
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.retry_policy = retry_policy or RetryPolicy(max_retries=2, base_delay_seconds=2.0)
        self.sleep_fn = sleep_fn
        self._api_key = api_key
        self._client = (
            client_factory(api_key, timeout_seconds)
            if client_factory is not None
            else self._build_default_client(api_key, timeout_seconds)
        )

    @staticmethod
    def _build_default_client(api_key: str, timeout_seconds: int) -> Any:
        from google import genai  # Lazy import so tests without SDK config remain fast

        return genai.Client(api_key=api_key, http_options={"timeout": timeout_seconds * 1000})

    @staticmethod
    def _is_retryable_api_error(exc: Exception) -> bool:
        msg = f"{type(exc).__name__} {exc}".lower()
        return any(tok in msg for tok in ("429", "rate", "quota", "resource_exhausted", "500", "503", "504", "timeout", "timed out"))

    def _invoke_model(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> LLMCallResult[T]:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        last_err: str = ""
        for attempt in range(self.retry_policy.max_retries + 1):
            try:
                self.budget.reserve_call(is_retry=(attempt > 0))
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
            except LLMBudgetExceededError:
                if attempt > 0 and last_err:
                    self.budget.record(
                        from_cache=False,
                        usage=TokenUsage(),
                        failed=True,
                        error=last_err,
                        already_reserved=True,
                    )
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.retry_policy.max_retries and self._is_retryable_api_error(exc):
                    delay = compute_backoff_delay(attempt, self.retry_policy)
                    self.sleep_fn(delay)
                    continue
                return LLMCallResult(
                    parsed=None,
                    raw_text="",
                    usage=TokenUsage(),
                    from_cache=False,
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    error=last_err,
                )

            usage_meta = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
            tot_tok = int(getattr(usage_meta, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                estimated_cost_usd=estimate_cost_usd(self.model_name, in_tok, out_tok),
            )

            raw_text = str(getattr(response, "text", "") or "")
            parsed, parse_err = _parse_json_into_schema(raw_text, response_schema)
            if parse_err is not None:
                return LLMCallResult(
                    parsed=None,
                    raw_text=raw_text,
                    usage=usage,
                    from_cache=False,
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    error=parse_err,
                )

            return LLMCallResult(
                parsed=parsed,
                raw_text=raw_text,
                usage=usage,
                from_cache=False,
                provider_name=self.provider_name,
                model_name=self.model_name,
            )

        return LLMCallResult(
            parsed=None,
            raw_text="",
            usage=TokenUsage(),
            from_cache=False,
            provider_name=self.provider_name,
            model_name=self.model_name,
            error=last_err or "Gemini call failed after retries.",
        )


class MockLLMProvider(LLMProvider):
    """Deterministic zero-cost LLM provider for offline unit tests and dry runs."""

    provider_name = "mock"
    _reserves_per_attempt = True

    def __init__(
        self,
        *,
        model_name: str = "mock-deterministic-v1",
        responder: Callable[[str, str, type[BaseModel]], str | BaseModel | Exception] | None = None,
        responses: list[str | BaseModel | Exception] | None = None,
        cache: LLMDiskCache | None = None,
        budget: LLMBudgetTracker | None = None,
    ) -> None:
        super().__init__(cache=cache, budget=budget, temperature=0.0)
        self.model_name = model_name
        self._responder = responder
        self._queue: list[str | BaseModel | Exception] = list(responses or [])
        self.calls_seen: list[dict[str, Any]] = []

    def _invoke_model(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> LLMCallResult[T]:
        self.budget.reserve_call(is_retry=False)
        self.calls_seen.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema": response_schema.__name__,
            }
        )

        # Rough token approximation (~4 chars/token) so tests verify token accounting too
        in_tok = max(1, (len(system_prompt) + len(user_prompt)) // 4)

        try:
            if self._responder is not None:
                reply = self._responder(system_prompt, user_prompt, response_schema)
            elif self._queue:
                reply = self._queue.pop(0)
            else:
                reply = "{}"

            if isinstance(reply, Exception):
                raise reply
        except Exception as exc:
            return LLMCallResult(
                parsed=None,
                raw_text="",
                usage=TokenUsage(input_tokens=in_tok, output_tokens=0, total_tokens=in_tok, estimated_cost_usd=0.0),
                from_cache=False,
                provider_name=self.provider_name,
                model_name=self.model_name,
                error=f"{type(exc).__name__}: {exc}",
            )

        raw_text = reply.model_dump_json() if isinstance(reply, BaseModel) else str(reply)
        out_tok = max(1, len(raw_text) // 4)
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_cost_usd=0.0,
        )
        parsed, parse_err = _parse_json_into_schema(raw_text, response_schema)
        return LLMCallResult(
            parsed=parsed,
            raw_text=raw_text,
            usage=usage,
            from_cache=False,
            provider_name=self.provider_name,
            model_name=self.model_name,
            error=parse_err,
        )


def create_llm_provider(
    settings: Settings,
    *,
    budget: LLMBudgetTracker | None = None,
    use_cache: bool = True,
    ledger: Any | None = None,
    ledger_scope: str = "stage8_live",
) -> LLMProvider:
    """Instantiate the configured LLM provider without tying callers to Gemini directly."""
    cache = LLMDiskCache(settings.llm_cache_dir) if use_cache else None
    budget_tracker = budget or LLMBudgetTracker(
        max_calls=settings.llm_max_calls_per_run,
        ledger=ledger,
        ledger_scope=ledger_scope,
    )
    provider = settings.llm_provider.strip().lower()

    if provider == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
            cache=cache,
            budget=budget_tracker,
        )
    if provider == "mock":
        return MockLLMProvider(cache=cache, budget=budget_tracker)
    raise ValueError(
        f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. "
        "Supported now: 'gemini', 'mock' (extend LLMProvider for 'openai' or 'ollama')."
    )
