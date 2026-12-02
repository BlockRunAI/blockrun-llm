"""Test-wide fixtures.

``BLOCKRUN_API_KEY`` is cleared for every test. Without this, every test that
asserts "no credential configured" — and every test that expects a wallet
client — fails on the machine of anyone who actually has a key exported, which
is every developer working on the API-key rail. Tests that want the variable
set it explicitly with ``monkeypatch.setenv``, which overrides this.

``virtual_clock`` (opt-in) runs a poll loop's waits instantly; see VirtualClock.
"""

import asyncio
import time
from typing import Any

import pytest

from blockrun_llm.apikey import ENV_API_KEY, ENV_API_KEY_URL


@pytest.fixture(autouse=True)
def _clear_api_key_env(monkeypatch):
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEY_URL, raising=False)


class VirtualClock:
    """Patched ``time.monotonic`` / ``time.sleep`` / ``asyncio.sleep``: a sleep
    returns at once and moves the clock forward by what it asked for, so a
    900-second poll loop runs in milliseconds. ``elapsed`` is the time since
    the fixture started as the poll loop sees it (virtual sleeps plus the
    little real time that passes)."""

    def __init__(self) -> None:
        self.slept = 0.0
        self.base = 0.0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.base


@pytest.fixture
def virtual_clock(monkeypatch):
    vc = VirtualClock()
    real_monotonic = time.monotonic
    real_asleep = asyncio.sleep

    def fake_sleep(seconds: float) -> None:
        vc.slept += max(0.0, seconds)

    async def fake_asleep(seconds: float, result: Any = None) -> Any:
        vc.slept += max(0.0, seconds)
        await real_asleep(0)
        return result

    # Forward-only, so the event loop's own timers stay sane.
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + vc.slept)
    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(asyncio, "sleep", fake_asleep)
    vc.base = time.monotonic()
    return vc
