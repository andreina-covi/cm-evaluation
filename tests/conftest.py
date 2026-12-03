import socket
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def tiny_items_json() -> Path:
    return FIXTURES / "items_house_tiny.json"


@pytest.fixture(autouse=True)
def no_paid_api(monkeypatch) -> None:
    """No test can spend tokens: drop credentials and refuse every connection."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def _blocked(*args, **kwargs):
        raise RuntimeError("Network access is blocked in tests.")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
