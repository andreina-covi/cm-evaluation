"""Bounded retries for transient API failures."""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

from cm_evaluation.models.base import PermanentInferenceError, UnsupportedInputError

T = TypeVar("T")

_RETRYABLE_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "ServiceUnavailableError",
    "TimeoutError",
}
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (PermanentInferenceError, UnsupportedInputError)):
        return False
    if type(exc).__name__ in _RETRYABLE_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    try:
        return int(status) in _RETRYABLE_STATUS
    except (TypeError, ValueError):
        return False


def call_with_retry(
    fn: Callable[[], T],
    *,
    retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    last: BaseException | None = None
    attempts = max(0, retries) + 1
    for attempt in range(attempts):
        try:
            return fn()
        except (PermanentInferenceError, UnsupportedInputError):
            raise
        except Exception as exc:
            last = exc
            if not is_retryable(exc) or attempt >= attempts - 1:
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            delay *= 0.5 + random.random() * 0.5
            sleep(delay)
    assert last is not None
    raise last
