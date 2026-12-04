"""A gateway failure frame mid-stream raises StreamError; it is never output.

Once a stream has sent ``200 text/event-stream`` the gateway can only report a
failure in-band: one last SSE frame, then ``[DONE]``. The frames below are the
gateways' real shapes:

- ``SOL_FRAME`` is byte-for-byte what sol's ``sseError`` emits since C28
  (2026-11-22): an OpenAI ``error`` object plus the legacy ``[Error: ...]``
  content and ``model: "error"``.
- ``LEGACY_FRAME`` is what Base still emits: no ``error`` object, only
  ``model: "error"`` and the ``[Error: ...]`` content.
- ``SETTLE_REFUSAL_FRAME`` is sol's chat settle-gate refusal.

Before this change all three were yielded as an ordinary chunk, so the caller
got the error text appended to the answer, and a paid stream's archive saved it
as the model's reply.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from blockrun_llm import APIError, AsyncLLMClient, LLMClient, StreamError
from blockrun_llm.types import stream_failure

from ..helpers import TEST_PRIVATE_KEY, build_payment_required_response

SOL_MESSAGE = "The upstream provider failed before completing the response."

SOL_FRAME: dict[str, Any] = {
    "id": "error-1764720000000",
    "object": "chat.completion.chunk",
    "created": 1764720000,
    "model": "error",
    "error": {
        "message": SOL_MESSAGE,
        "type": "server_error",
        "param": None,
        "code": "upstream_error",
    },
    "choices": [
        {
            "index": 0,
            "delta": {"content": f"\n\n[Error: {SOL_MESSAGE} (code: upstream_error)]"},
            "finish_reason": "stop",
        }
    ],
}

LEGACY_FRAME: dict[str, Any] = {
    "id": "error-1764720000000",
    "object": "chat.completion.chunk",
    "created": 1764720000,
    "model": "error",
    "choices": [
        {
            "index": 0,
            "delta": {"content": "\n\n[Error: stream stalled: no token for 120s]"},
            "finish_reason": "stop",
        }
    ],
}

SETTLE_REFUSAL_FRAME: dict[str, Any] = {
    **SOL_FRAME,
    "error": {
        "message": "Payment settlement failed; nothing was charged.",
        "type": "payment_error",
        "param": None,
        "code": "settlement_failed",
    },
    "choices": [
        {
            "index": 0,
            "delta": {"content": "\n\n[Error: Payment settlement failed; nothing was charged.]"},
            "finish_reason": "stop",
        }
    ],
}


def _chunk(content: str | None = None, role: str | None = None) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1764720000,
        "model": "deepseek/deepseek-v4-flash",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


def _sse(*frames: dict[str, Any]) -> bytes:
    """Frames as the gateway writes them, ending with [DONE] like sseError does."""
    body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
    return body.encode()


def _partial_then(frame: dict[str, Any]) -> bytes:
    return _sse(_chunk(role="assistant"), _chunk("Hello"), _chunk(" wor"), frame)


def _free_transport(body: bytes, calls: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return httpx.MockTransport(handler)


def _paid_transport(body: bytes, calls: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if "PAYMENT-SIGNATURE" not in request.headers:
            return httpx.Response(
                402,
                headers={
                    "content-type": "application/json",
                    "payment-required": build_payment_required_response(),
                },
                json={"error": "Payment Required"},
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return httpx.MockTransport(handler)


def _text(chunks: list[Any]) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


@pytest.fixture
def archived(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every save_to_cache call: the paid-call ledger row (chat is never cached)."""
    rows: list[dict[str, Any]] = []

    def fake_save(endpoint: str, body: dict, response: dict, **kw: Any) -> None:
        rows.append({"endpoint": endpoint, "response": response, **kw})

    monkeypatch.setattr("blockrun_llm.cache.save_to_cache", fake_save)
    return rows


# ---------------------------------------------------------------------------
# stream_failure(): which frames are failures
# ---------------------------------------------------------------------------


class TestStreamFailure:
    def test_sol_frame_carries_the_error_object(self) -> None:
        err = stream_failure(SOL_FRAME)
        assert isinstance(err, StreamError)
        assert str(err) == SOL_MESSAGE
        assert (err.code, err.error_type, err.status_code) == (
            "upstream_error",
            "server_error",
            200,
        )

    def test_legacy_frame_is_recognised_by_model_error(self) -> None:
        err = stream_failure(LEGACY_FRAME)
        assert isinstance(err, StreamError)
        assert str(err) == "stream stalled: no token for 120s"
        assert err.code is None

    def test_settle_refusal(self) -> None:
        err = stream_failure(SETTLE_REFUSAL_FRAME)
        assert err is not None
        assert (err.code, err.error_type) == ("settlement_failed", "payment_error")

    def test_bare_string_error(self) -> None:
        err = stream_failure({"error": "upstream exploded"})
        assert err is not None and str(err) == "upstream exploded"

    @pytest.mark.parametrize(
        "frame",
        [
            _chunk("Hello"),
            {**_chunk("ok"), "error": None},
            {**_chunk("ok"), "error": ""},
            # The literal text alone is not a marker: a model may say "[Error: x]".
            {**_chunk("\n\n[Error: quoted by the model]")},
            [],
            "not a dict",
        ],
    )
    def test_ordinary_frames_are_not_failures(self, frame: Any) -> None:
        assert stream_failure(frame) is None

    def test_is_an_api_error_that_never_triggers_fallback(self) -> None:
        from blockrun_llm.client import _should_fallback

        err = stream_failure(SOL_FRAME)
        assert isinstance(err, APIError)
        assert _should_fallback(err) is False


# ---------------------------------------------------------------------------
# LLMClient / AsyncLLMClient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frame", [SOL_FRAME, LEGACY_FRAME], ids=["sol", "legacy"])
class TestBaseClient:
    def test_free_stream_yields_partial_then_raises(self, frame: dict) -> None:
        calls: list[httpx.Request] = []
        client = LLMClient(private_key=TEST_PRIVATE_KEY)
        client._client = httpx.Client(transport=_free_transport(_partial_then(frame), calls))

        got: list[Any] = []
        with pytest.raises(StreamError) as info:
            for c in client.chat_completion_stream(
                "nvidia/deepseek-v4-flash", [{"role": "user", "content": "hi"}]
            ):
                got.append(c)  # noqa: PERF402 (keep chunks yielded before the raise)

        assert _text(got) == "Hello wor"  # the error text was never yielded
        assert "[Error:" not in _text(got)
        assert info.value.status_code == 200
        assert len(calls) == 1

    def test_paid_stream_archives_then_raises(self, frame: dict, archived: list) -> None:
        calls: list[httpx.Request] = []
        client = LLMClient(private_key=TEST_PRIVATE_KEY)
        client._client = httpx.Client(transport=_paid_transport(_partial_then(frame), calls))

        got: list[Any] = []
        with pytest.raises(StreamError) as info:
            for c in client.chat_completion_stream(
                "openai/gpt-5.5",
                [{"role": "user", "content": "hi"}],
                fallback_models=["openai/gpt-5.4-mini"],
            ):
                got.append(c)  # noqa: PERF402 (keep chunks yielded before the raise)

        err = info.value
        assert _text(got) == "Hello wor"
        assert err.partial_content == "Hello wor"
        assert err.cost_usd == client._last_call_cost and err.cost_usd > 0
        # One 402 probe + one paid request: no fallback re-payment.
        assert len(calls) == 2
        # The paid call is still on the ledger, marked as the failure it was.
        assert len(archived) == 1
        row = archived[0]["response"]
        assert row["choices"][0]["message"]["content"] == "Hello wor"
        assert row["choices"][0]["finish_reason"] == "error"
        assert row["error"]["message"] == str(err)
        assert archived[0]["cost_usd"] == err.cost_usd

    @pytest.mark.asyncio
    async def test_async_paid_stream_archives_then_raises(
        self, frame: dict, archived: list
    ) -> None:
        calls: list[httpx.Request] = []
        client = AsyncLLMClient(private_key=TEST_PRIVATE_KEY)
        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=_paid_transport(_partial_then(frame), calls))

        got: list[Any] = []
        with pytest.raises(StreamError) as info:
            async for c in client.chat_completion_stream(
                "openai/gpt-5.5", [{"role": "user", "content": "hi"}]
            ):
                got.append(c)
        await client.close()

        assert _text(got) == "Hello wor"
        assert info.value.partial_content == "Hello wor"
        assert len(archived) == 1
        assert archived[0]["response"]["choices"][0]["finish_reason"] == "error"

    @pytest.mark.asyncio
    async def test_async_free_stream_raises(self, frame: dict) -> None:
        calls: list[httpx.Request] = []
        client = AsyncLLMClient(private_key=TEST_PRIVATE_KEY)
        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=_free_transport(_partial_then(frame), calls))

        got: list[Any] = []
        with pytest.raises(StreamError):
            async for c in client.chat_completion_stream(
                "nvidia/deepseek-v4-flash", [{"role": "user", "content": "hi"}]
            ):
                got.append(c)
        await client.close()
        assert _text(got) == "Hello wor"


def test_successful_paid_stream_is_unchanged(archived: list) -> None:
    """Control: no failure frame, no exception, ledger row as before."""
    calls: list[httpx.Request] = []
    client = LLMClient(private_key=TEST_PRIVATE_KEY)
    client._client = httpx.Client(
        transport=_paid_transport(
            _sse(_chunk(role="assistant"), _chunk("Hello"), _chunk(" world")), calls
        )
    )
    got = list(client.chat_completion_stream("openai/gpt-5.5", [{"role": "user", "content": "hi"}]))
    assert _text(got) == "Hello world"
    assert len(archived) == 1
    assert "error" not in archived[0]["response"]
    assert archived[0]["response"]["choices"][0]["finish_reason"] != "error"


# ---------------------------------------------------------------------------
# SolanaLLMClient (sync + async)
# ---------------------------------------------------------------------------

solana = pytest.importorskip("solders")


@pytest.fixture
def solana_client(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("x402")
    from unittest import mock

    from blockrun_llm import SolanaLLMClient

    with (
        mock.patch("blockrun_llm.solana_client.register_exact_svm_client"),
        mock.patch("blockrun_llm.solana_client._create_signer"),
    ):
        client = SolanaLLMClient(
            private_key="bogus_not_used_because_signer_is_patched",
            api_url="https://sol.blockrun.ai/api",
            rpc_url="http://test",
        )

    class _FakePayload:
        class accepted:
            amount = "1000"

    client._x402_client = mock.MagicMock()
    client._x402_client.create_payment_payload.return_value = _FakePayload()
    # The bogus key cannot derive a wallet, and the archive swallows that error.
    client._billing_meta = dict
    monkeypatch.setattr(
        "blockrun_llm.solana_client.decode_payment_required_header", lambda header: {"stub": True}
    )
    monkeypatch.setattr(
        "blockrun_llm.solana_client.encode_payment_signature_header", lambda payload: "stub"
    )
    return client


def _sol_paid_transport(body: bytes, calls: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if "PAYMENT-SIGNATURE" not in request.headers:
            return httpx.Response(
                402,
                headers={"content-type": "application/json", "payment-required": "stub"},
                json={"error": "Payment Required"},
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("frame", [SOL_FRAME, LEGACY_FRAME], ids=["sol", "legacy"])
class TestSolanaClient:
    def test_paid_stream_archives_then_raises(
        self, solana_client: Any, frame: dict, archived: list
    ) -> None:
        calls: list[httpx.Request] = []
        solana_client._client = httpx.Client(
            transport=_sol_paid_transport(_partial_then(frame), calls)
        )
        got: list[Any] = []
        with pytest.raises(StreamError) as info:
            for c in solana_client.chat_completion_stream(
                "openai/gpt-5.5",
                [{"role": "user", "content": "hi"}],
                fallback_models=["openai/gpt-5.4-mini"],
            ):
                got.append(c)  # noqa: PERF402 (keep chunks yielded before the raise)
        assert _text(got) == "Hello wor"
        assert info.value.partial_content == "Hello wor"
        assert info.value.cost_usd and info.value.cost_usd > 0
        assert len(calls) == 2  # no fallback re-payment
        assert len(archived) == 1
        assert archived[0]["response"]["choices"][0]["finish_reason"] == "error"

    def test_free_stream_raises(self, solana_client: Any, frame: dict) -> None:
        calls: list[httpx.Request] = []
        solana_client._client = httpx.Client(transport=_free_transport(_partial_then(frame), calls))
        got: list[Any] = []
        with pytest.raises(StreamError):
            for c in solana_client.chat_completion_stream(
                "nvidia/deepseek-v4-flash", [{"role": "user", "content": "hi"}]
            ):
                got.append(c)  # noqa: PERF402 (keep chunks yielded before the raise)
        assert _text(got) == "Hello wor"

    @pytest.mark.asyncio
    async def test_async_paid_stream_archives_then_raises(
        self, frame: dict, archived: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("x402")
        from unittest import mock

        from blockrun_llm import AsyncSolanaLLMClient

        with (
            mock.patch("blockrun_llm.solana_client.register_exact_svm_client"),
            mock.patch("blockrun_llm.solana_client._create_signer"),
        ):
            client = AsyncSolanaLLMClient(
                private_key="bogus_not_used_because_signer_is_patched",
                api_url="https://sol.blockrun.ai/api",
                rpc_url="http://test",
            )

        class _FakePayload:
            class accepted:
                amount = "1000"

        client._x402_client = mock.MagicMock()
        # The async client awaits the signer.
        client._x402_client.create_payment_payload = mock.AsyncMock(return_value=_FakePayload())
        client._billing_meta = dict
        monkeypatch.setattr(
            "blockrun_llm.solana_client.decode_payment_required_header",
            lambda header: {"stub": True},
        )
        monkeypatch.setattr(
            "blockrun_llm.solana_client.encode_payment_signature_header", lambda payload: "stub"
        )
        calls: list[httpx.Request] = []
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            transport=_sol_paid_transport(_partial_then(frame), calls)
        )
        got: list[Any] = []
        with pytest.raises(StreamError) as info:
            async for c in client.chat_completion_stream(
                "openai/gpt-5.5", [{"role": "user", "content": "hi"}]
            ):
                got.append(c)
        assert _text(got) == "Hello wor"
        assert info.value.partial_content == "Hello wor"
        assert len(archived) == 1
        assert archived[0]["response"]["choices"][0]["finish_reason"] == "error"
