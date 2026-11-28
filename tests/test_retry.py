from cm_evaluation.models.base import PermanentInferenceError, UnsupportedInputError
from cm_evaluation.models.retry import call_with_retry, is_retryable
import pytest


class RateLimitError(Exception):
    status_code = 429


class AuthError(PermanentInferenceError):
    pass


def test_retryable_status() -> None:
    assert is_retryable(RateLimitError())
    assert not is_retryable(AuthError("no"))
    assert not is_retryable(UnsupportedInputError("too many images"))


def test_retries_then_succeeds() -> None:
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RateLimitError("slow")
        return "ok"

    slept: list[float] = []
    assert call_with_retry(fn, retries=3, base_delay=0.01, sleep=slept.append) == "ok"
    assert calls["n"] == 3
    assert len(slept) == 2


def test_does_not_retry_auth() -> None:
    def fn():
        raise AuthError("bad key")

    with pytest.raises(PermanentInferenceError):
        call_with_retry(fn, retries=5)
