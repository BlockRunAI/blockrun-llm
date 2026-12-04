"""Unit tests for the Solana media surface added in #16 (video/music/speech/
sound-effects/price/list_voices) plus the mid-poll re-sign payment-terms guard.

Payment flow is mocked at the httpx transport level (402 on the unsigned probe,
success once a PAYMENT-SIGNATURE is present); the x402 codec + signer are
stubbed so no wallet or network is needed — same approach as
test_solana_timeout_routing.py.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest import mock

import httpx
import pytest

# Solana x402 extras (x402[svm]) require Python >= 3.10; skip the whole module
# on 3.9, where they aren't installed and the codec stubs below have nothing to
# patch. Mirrors test_solana_timeout_routing.py.
pytest.importorskip("x402")
pytest.importorskip("solders")

from blockrun_llm.solana_client import (
    AsyncSolanaLLMClient,
    SolanaLLMClient,
    _assert_same_payment_terms,
)
from blockrun_llm.types import (
    APIError,
    MusicResponse,
    PaymentError,
    SpeechResponse,
)

# ---------------------------------------------------------------------------
# _assert_same_payment_terms — the mid-poll re-sign guard
# ---------------------------------------------------------------------------


def _payload(amount: str, pay_to: str) -> SimpleNamespace:
    return SimpleNamespace(accepted=SimpleNamespace(amount=amount, pay_to=pay_to))


class TestPaymentTermsGuard:
    def test_same_terms_pass(self) -> None:
        # Identical amount + recipient (the normal stale-blockhash re-sign) is
        # allowed through with no exception.
        _assert_same_payment_terms(_payload("1000000", "WALLET_A"), "1000000", "WALLET_A")

    def test_amount_change_rejected(self) -> None:
        with pytest.raises(PaymentError, match="changed the payment terms"):
            _assert_same_payment_terms(_payload("9999999", "WALLET_A"), "1000000", "WALLET_A")

    def test_recipient_change_rejected(self) -> None:
        with pytest.raises(PaymentError, match="changed the payment terms"):
            _assert_same_payment_terms(_payload("1000000", "ATTACKER"), "1000000", "WALLET_A")

    def test_amount_type_coerced_before_compare(self) -> None:
        # int vs str for the same value must not trip the guard.
        _assert_same_payment_terms(_payload(1000000, "WALLET_A"), "1000000", "WALLET_A")


# ---------------------------------------------------------------------------
# Media dispatch — body construction + response parsing over the mocked flow
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _stub_x402_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "blockrun_llm.solana_client.decode_payment_required_header",
        lambda header: {"stub": True},
    )
    monkeypatch.setattr(
        "blockrun_llm.solana_client.encode_payment_signature_header",
        lambda payload: "stub-signature",
    )


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("blockrun_llm.cache.get_cached", lambda *a, **k: None)
    monkeypatch.setattr("blockrun_llm.cache.save_to_cache", lambda *a, **k: None)


def _make_client(handler: Any) -> SolanaLLMClient:
    with (
        mock.patch("blockrun_llm.solana_client.register_exact_svm_client"),
        mock.patch("blockrun_llm.solana_client._create_signer"),
    ):
        client = SolanaLLMClient(
            private_key="bogus_signer_is_patched",
            api_url="https://sol.blockrun.ai/api",
            rpc_url="http://test",
        )

    class _FakePayload:
        class accepted:
            amount = "1000000"
            pay_to = "GsbwXfJraMomNxBcpR3DBNxnKwZbyq7YCoDdSLDwzxdV"

    client._x402_client = mock.MagicMock()
    client._x402_client.create_payment_payload.return_value = _FakePayload()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    client._address = "11111111111111111111111111111111"
    return client


def _paid_flow(calls: list[httpx.Request], ok_body: dict[str, Any]):
    """402 on the unsigned probe, then ``ok_body`` once signed. Captures the
    signed request so tests can assert the forwarded JSON body + path."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "PAYMENT-SIGNATURE" not in request.headers:
            return httpx.Response(
                402,
                headers={"content-type": "application/json", "payment-required": "stub"},
                json={"error": "Payment Required"},
            )
        calls.append(request)
        return httpx.Response(200, json=ok_body, headers={"content-type": "application/json"})

    return handler


_MUSIC_OK = {"created": 1, "model": "minimax/music-2.5+", "data": [{"url": "https://cdn/x.mp3"}]}
_SPEECH_OK = {
    "created": 1,
    "model": "elevenlabs/flash-v2.5",
    "data": [{"url": "https://cdn/x.wav"}],
}


class TestMediaDispatch:
    def test_music_body_and_response(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _MUSIC_OK))
        resp = client.music("lo-fi beats")
        assert isinstance(resp, MusicResponse)
        assert resp.data[0].url == "https://cdn/x.mp3"
        assert calls[-1].url.path == "/api/v1/audio/generations"
        sent = json.loads(calls[-1].content)
        assert sent["model"] == "minimax/music-2.5+"
        assert sent["instrumental"] is True

    def test_music_duration_seconds_is_sent_only_when_given(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _MUSIC_OK))
        client.music("indie pop", model="google/lyria-3.5", duration_seconds=90)
        sent = json.loads(calls[-1].content)
        assert sent["model"] == "google/lyria-3.5"
        assert sent["duration_seconds"] == 90

        calls.clear()
        client = _make_client(_paid_flow(calls, _MUSIC_OK))
        client.music("jingle", model="google/lyria-3-clip")
        assert "duration_seconds" not in json.loads(calls[-1].content)

    def test_speech_body_and_response(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _SPEECH_OK))
        resp = client.speech("hello world", voice="sarah")
        assert isinstance(resp, SpeechResponse)
        assert resp.data[0].url == "https://cdn/x.wav"
        assert calls[-1].url.path == "/api/v1/audio/speech"
        sent = json.loads(calls[-1].content)
        assert sent["input"] == "hello world"
        assert sent["voice"] == "sarah"

    def test_sound_effect_endpoint(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _SPEECH_OK))
        client.sound_effect("thunder clap")
        assert calls[-1].url.path == "/api/v1/audio/sound-effects"

    def test_list_voices_returns_list_not_envelope(self) -> None:
        # Regression: the gateway returns {"data": [...]}, and list_voices must
        # return the list, not the whole dict.
        voices = [{"id": "sarah"}, {"id": "adam"}]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": voices})

        client = _make_client(handler)
        assert client.list_voices() == voices


# ---------------------------------------------------------------------------
# Local validation — must reject before any HTTP / payment
# ---------------------------------------------------------------------------


class TestLocalValidation:
    def test_music_lyrics_with_instrumental_rejected(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))  # never reached
        with pytest.raises(ValueError, match="lyrics"):
            client.music("pop", instrumental=True, lyrics="la la la")

    @pytest.mark.parametrize("bad", [4, 241, 30.5, True])
    def test_music_duration_seconds_out_of_range_rejected(self, bad: object) -> None:
        client = _make_client(lambda r: httpx.Response(500))  # never reached
        with pytest.raises(ValueError, match="duration_seconds"):
            client.music("pop", duration_seconds=bad)  # type: ignore[arg-type]

    def test_video_mutually_exclusive_image_and_face(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(ValueError, match="mutually exclusive"):
            client.video("a cat", image_url="https://x/y.png", real_face_asset_id="ta_abc")

    def test_video_bad_face_id_prefix(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(ValueError, match="ta_"):
            client.video("a cat", real_face_asset_id="not_a_valid_id")

    def test_portrait_enroll_requires_http_url(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(ValueError, match="image_url"):
            client.portrait_enroll("Alice", "ftp://bad/url")


# ---------------------------------------------------------------------------
# price() — missing "price" in a paid body must not raise a raw KeyError
# ---------------------------------------------------------------------------


class TestPriceRobustness:
    def test_missing_price_field_is_clean_error_not_keyerror(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "PAYMENT-SIGNATURE" not in request.headers:
                return httpx.Response(
                    402,
                    headers={"content-type": "application/json", "payment-required": "stub"},
                    json={"error": "Payment Required"},
                )
            # Paid 200 but the body is missing "price" — must surface as a
            # pydantic validation error, not a bare KeyError.
            return httpx.Response(200, json={"symbol": "BTCUSD"})

        client = _make_client(handler)
        with pytest.raises(Exception) as exc_info:
            client.price("crypto", "BTCUSD")
        assert not isinstance(exc_info.value, KeyError)


# ---------------------------------------------------------------------------
# Path-segment guard — LLM-controlled values can't escape the URL path
# ---------------------------------------------------------------------------


class TestPathSegmentGuard:
    def test_symbol_with_slash_rejected(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(ValueError, match="symbol"):
            client.price("crypto", "../../secret")

    def test_network_with_traversal_rejected(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(ValueError, match="network"):
            client.rpc("../evil", "eth_blockNumber")


# ---------------------------------------------------------------------------
# poll_url host pinning — the signed PAYMENT-SIGNATURE must not go off-host
# ---------------------------------------------------------------------------


class TestPollUrlHostPin:
    def test_relative_poll_url_resolved_to_api_host(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        assert (
            client._absolute_url("/api/v1/videos/generations/JOB")
            == "https://sol.blockrun.ai/api/v1/videos/generations/JOB"
        )

    def test_absolute_same_host_passes(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        url = "https://sol.blockrun.ai/api/v1/videos/generations/JOB"
        assert client._absolute_url(url) == url

    def test_absolute_cross_host_rejected(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(APIError, match="off-host"):
            client._absolute_url("https://evil.example.com/api/v1/videos/generations/JOB")

    def test_absolute_http_downgrade_rejected(self) -> None:
        client = _make_client(lambda r: httpx.Response(500))
        with pytest.raises(APIError, match="off-host"):
            client._absolute_url("http://sol.blockrun.ai/api/v1/videos/generations/JOB")


# ---------------------------------------------------------------------------
# Mid-poll re-sign — end-to-end through the poll loop (sync + async parity)
# ---------------------------------------------------------------------------


def _make_async_client(handler: Any) -> AsyncSolanaLLMClient:
    with (
        mock.patch("blockrun_llm.solana_client.register_exact_svm_client"),
        mock.patch("blockrun_llm.solana_client._create_signer"),
    ):
        client = AsyncSolanaLLMClient(
            private_key="bogus_signer_is_patched",
            api_url="https://sol.blockrun.ai/api",
            rpc_url="http://test",
        )

    class _FakePayload:
        class accepted:
            amount = "1000000"
            pay_to = "GsbwXfJraMomNxBcpR3DBNxnKwZbyq7YCoDdSLDwzxdV"

    client._x402_client = mock.MagicMock()
    # Async _sign_payment awaits create_payment_payload — must return a coroutine.
    client._x402_client.create_payment_payload = mock.AsyncMock(return_value=_FakePayload())
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client._address = "11111111111111111111111111111111"
    return client


def _resign_handler(signed_poll_codes: list[int]):
    """Drive a video job through the mid-poll re-sign path.

    probe → 402; signed POST → 202 + poll_url; each *signed* GET poll returns
    the next code from ``signed_poll_codes`` (402 = settlement failed, 200 =
    completed); an *unsigned* GET is the re-challenge and always hands back a
    fresh 402 payment-required so the client re-signs.
    """
    pr = {"content-type": "application/json", "payment-required": "stub"}
    completed = {
        "status": "completed",
        "created": 1,
        "model": "xai/grok-imagine-video",
        "data": [{"url": "https://cdn/v.mp4"}],
    }
    state = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        has_sig = "PAYMENT-SIGNATURE" in request.headers
        if request.method == "POST":
            if not has_sig:  # unsigned probe
                return httpx.Response(402, headers=pr, json={"error": "Payment Required"})
            return httpx.Response(  # signed submit
                202,
                json={
                    "id": "JOB",
                    "poll_url": "/api/v1/videos/generations/JOB",
                    "status": "queued",
                },
            )
        if not has_sig:  # unsigned re-challenge → trigger a re-sign
            return httpx.Response(402, headers=pr, json={"error": "Payment Required"})
        code = signed_poll_codes[min(state["i"], len(signed_poll_codes) - 1)]
        state["i"] += 1
        if code == 200:
            return httpx.Response(200, json=completed, headers={"content-type": "application/json"})
        return httpx.Response(402, headers=pr, json={"error": "settlement failed"})

    return handler


_HELPER_KW: dict[str, Any] = {
    "poll_budget_seconds": 5.0,
    "poll_interval_seconds": 0.001,
    "max_resigns": 2,
    "label": "Video generation",
}
_VIDEO_BODY = {"model": "xai/grok-imagine-video", "prompt": "a cat"}


class TestResignEndToEnd:
    def test_sync_resign_same_terms_then_completes(self) -> None:
        # poll 402 (stale blockhash) → re-challenge → re-sign (same terms, guard
        # passes) → next poll 200 completed.
        client = _make_client(_resign_handler([402, 200]))
        data = client._request_image_with_payment(
            "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
        )
        assert data["data"][0]["url"] == "https://cdn/v.mp4"

    def test_sync_resign_reprice_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A guard rejection on the re-signed challenge must propagate, NOT be
        # swallowed by the re-sign try/except and masked as a generic 402.
        monkeypatch.setattr(
            "blockrun_llm.solana_client._assert_same_payment_terms",
            mock.Mock(side_effect=PaymentError("repriced")),
        )
        client = _make_client(_resign_handler([402, 200]))
        with pytest.raises(PaymentError, match="repriced"):
            client._request_image_with_payment(
                "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
            )

    async def test_async_resign_same_terms_then_completes(self) -> None:
        client = _make_async_client(_resign_handler([402, 200]))
        try:
            data = await client._request_image_with_payment(
                "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
            )
            assert data["data"][0]["url"] == "https://cdn/v.mp4"
        finally:
            await client._client.aclose()

    async def test_async_resign_reprice_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Async parity with the sync guard: a re-price is rejected and the
        # PaymentError propagates out of the poll loop.
        monkeypatch.setattr(
            "blockrun_llm.solana_client._assert_same_payment_terms",
            mock.Mock(side_effect=PaymentError("repriced")),
        )
        client = _make_async_client(_resign_handler([402, 200]))
        try:
            with pytest.raises(PaymentError, match="repriced"):
                await client._request_image_with_payment(
                    "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
                )
        finally:
            await client._client.aclose()


# ---------------------------------------------------------------------------
# Proactive per-poll re-sign — keeps the settlement blockhash fresh even when
# NO poll ever 402s (the 1080p Seedance case: upstream status flaps
# completed<->in_progress for minutes and would otherwise settle a stale
# signature). Distinct from the on-402 re-sign guard tested above.
# ---------------------------------------------------------------------------


def _fresh_sig_handler(n_in_progress: int, poll_sigs: list[str]):
    """Video job that NEVER 402s on a poll: n_in_progress in-progress polls,
    then completed. Records the PAYMENT-SIGNATURE seen on every signed poll so a
    test can assert the proactive re-sign refreshed it each time."""
    completed = {
        "status": "completed",
        "created": 1,
        "model": "xai/grok-imagine-video",
        "data": [{"url": "https://cdn/v.mp4"}],
    }
    state = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            if "PAYMENT-SIGNATURE" not in request.headers:
                return httpx.Response(
                    402,
                    headers={"content-type": "application/json", "payment-required": "stub"},
                    json={"error": "Payment Required"},
                )
            return httpx.Response(
                202,
                json={
                    "id": "JOB",
                    "poll_url": "/api/v1/videos/generations/JOB",
                    "status": "queued",
                },
            )
        poll_sigs.append(request.headers.get("PAYMENT-SIGNATURE"))
        state["i"] += 1
        if state["i"] <= n_in_progress:
            return httpx.Response(
                202, json={"status": "in_progress"}, headers={"content-type": "application/json"}
            )
        return httpx.Response(200, json=completed, headers={"content-type": "application/json"})

    return handler


@pytest.mark.usefixtures("virtual_clock")
class TestProactiveResign:
    # Re-signs are spaced at max(MEDIA_RESIGN_FRESH_SECONDS, budget / 8), and a
    # payment older than MEDIA_RESIGN_FRESH_SECONDS is never sent: with the
    # window at 0 every poll still carries a payment signed for it, but each
    # poll waits budget / 8 (0.625s here) for it. The virtual clock keeps that
    # instant.
    def test_sync_refreshes_signature_every_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import itertools

        counter = itertools.count()
        monkeypatch.setattr(
            "blockrun_llm.solana_client.encode_payment_signature_header",
            lambda payload: f"sig-{next(counter)}",
        )
        # Fire the proactive re-sign on every poll (0s freshness window).
        monkeypatch.setattr(SolanaLLMClient, "MEDIA_RESIGN_FRESH_SECONDS", 0.0)

        poll_sigs: list[str] = []
        client = _make_client(_fresh_sig_handler(3, poll_sigs))
        data = client._request_image_with_payment(
            "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
        )
        assert data["data"][0]["url"] == "https://cdn/v.mp4"
        # 3 in-progress + 1 completed, and every signed poll carried a DISTINCT
        # (freshly re-signed) signature — the completed poll never reused the
        # stale submit-time one.
        assert len(poll_sigs) == 4
        assert len(set(poll_sigs)) == 4, poll_sigs

    @pytest.mark.asyncio
    async def test_async_refreshes_signature_every_poll(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import itertools

        counter = itertools.count()
        monkeypatch.setattr(
            "blockrun_llm.solana_client.encode_payment_signature_header",
            lambda payload: f"sig-{next(counter)}",
        )
        monkeypatch.setattr(SolanaLLMClient, "MEDIA_RESIGN_FRESH_SECONDS", 0.0)

        poll_sigs: list[str] = []
        client = _make_async_client(_fresh_sig_handler(3, poll_sigs))
        try:
            data = await client._request_image_with_payment(
                "/v1/videos/generations", dict(_VIDEO_BODY), **_HELPER_KW
            )
            assert data["data"][0]["url"] == "https://cdn/v.mp4"
            assert len(poll_sigs) == 4
            assert len(set(poll_sigs)) == 4, poll_sigs
        finally:
            await client._client.aclose()

    # max_resigns == 0 (the image path) must NOT proactively re-sign, even with a
    # 0s freshness window: every poll reuses the single submit-time signature so
    # the image flow is provably untouched by the video-only fix.
    _IMAGE_KW: dict[str, Any] = {
        "poll_budget_seconds": 5.0,
        "poll_interval_seconds": 0.001,
        "max_resigns": 0,
        "label": "Image generation",
    }

    def test_sync_image_path_never_resigns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import itertools

        counter = itertools.count()
        monkeypatch.setattr(
            "blockrun_llm.solana_client.encode_payment_signature_header",
            lambda payload: f"sig-{next(counter)}",
        )
        monkeypatch.setattr(SolanaLLMClient, "MEDIA_RESIGN_FRESH_SECONDS", 0.0)

        poll_sigs: list[str] = []
        client = _make_client(_fresh_sig_handler(3, poll_sigs))
        data = client._request_image_with_payment(
            "/v1/images/generations", dict(_VIDEO_BODY), **self._IMAGE_KW
        )
        assert data["data"][0]["url"] == "https://cdn/v.mp4"
        # 3 in-progress + 1 completed, every poll carrying the SAME submit-time
        # signature — the proactive re-sign never fired for max_resigns == 0.
        assert len(poll_sigs) == 4
        assert len(set(poll_sigs)) == 1, poll_sigs

    @pytest.mark.asyncio
    async def test_async_image_path_never_resigns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import itertools

        counter = itertools.count()
        monkeypatch.setattr(
            "blockrun_llm.solana_client.encode_payment_signature_header",
            lambda payload: f"sig-{next(counter)}",
        )
        monkeypatch.setattr(SolanaLLMClient, "MEDIA_RESIGN_FRESH_SECONDS", 0.0)

        poll_sigs: list[str] = []
        client = _make_async_client(_fresh_sig_handler(3, poll_sigs))
        try:
            data = await client._request_image_with_payment(
                "/v1/images/generations", dict(_VIDEO_BODY), **self._IMAGE_KW
            )
            assert data["data"][0]["url"] == "https://cdn/v.mp4"
            assert len(poll_sigs) == 4
            assert len(set(poll_sigs)) == 1, poll_sigs
        finally:
            await client._client.aclose()


_IMAGE_OK = {"created": 1, "model": "openai/gpt-image-2", "data": [{"url": "https://cdn/x.png"}]}
_VIDEO_OK = {
    "created": 1,
    "model": "xai/grok-imagine-video",
    "data": [{"url": "https://cdn/x.mp4"}],
}
_DATA_URI = "data:image/png;base64,AA=="


class TestSolanaImageQuality:
    """`quality` is a Solana-only latency/fidelity knob (openai/gpt-image-* on
    the gateway). The Base gateway has no such field and zod would silently
    strip it, which is why ImageClient deliberately rejects it — see
    test_image_parameter_validation.test_generate_rejects_quality_parameter.
    """

    def test_image_forwards_quality(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        client.image("a cat", model="openai/gpt-image-2", quality="low")
        sent = json.loads(calls[-1].content)
        assert sent["quality"] == "low"

    def test_image_omits_quality_when_unset(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        client.image("a cat")
        assert "quality" not in json.loads(calls[-1].content)

    def test_image_edit_forwards_quality(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        client.image_edit("make it green", _DATA_URI, quality="high")
        sent = json.loads(calls[-1].content)
        assert sent["quality"] == "high"
        assert calls[-1].url.path == "/api/v1/images/image2image"

    @pytest.mark.parametrize("value", ["low", "medium", "high", "auto"])
    def test_image_accepts_every_gateway_quality(self, value: str) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        client.image("a cat", model="openai/gpt-image-2", quality=value)
        assert json.loads(calls[-1].content)["quality"] == value

    def test_image_rejects_unknown_quality_before_paying(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        with pytest.raises(ValueError, match="quality must be one of"):
            client.image("a cat", model="openai/gpt-image-2", quality="hd")
        assert calls == []  # rejected locally — no request, no payment

    def test_image_edit_rejects_unknown_quality_before_paying(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _IMAGE_OK))
        with pytest.raises(ValueError, match="quality must be one of"):
            client.image_edit("make it green", _DATA_URI, quality="ultra")
        assert calls == []


class TestSolanaVideoInputType:
    def test_video_forwards_input_type(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        client.video(
            "the flower blooms",
            image_url="https://example.com/bud.jpg",
            last_frame_url="https://example.com/bloom.jpg",
            input_type="first_last_frame",
        )
        assert json.loads(calls[-1].content)["input_type"] == "first_last_frame"

    def test_video_omits_input_type_when_unset(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        client.video("a calm lake")
        assert "input_type" not in json.loads(calls[-1].content)

    def test_video_rejects_unknown_input_type_before_paying(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        with pytest.raises(ValueError, match="input_type must be one of"):
            client.video("x", input_type="img")
        assert calls == []


class TestSharedVideoBodyBuilder:
    """Sync and async video() share _build_video_body so they can't drift."""

    def test_input_type_reaches_body(self) -> None:
        body = SolanaLLMClient._build_video_body(
            "x",
            model=None,
            image_url=None,
            last_frame_url=None,
            reference_image_urls=None,
            reference_videos=None,
            reference_audios=None,
            bitrate_mode=None,
            output_format=None,
            camera_fixed=None,
            safety_identifier=None,
            real_face_asset_id=None,
            duration_seconds=None,
            aspect_ratio=None,
            resolution=None,
            generate_audio=None,
            seed=None,
            watermark=None,
            return_last_frame=None,
            input_type="text",
            api_key_mode=False,
        )
        assert body["input_type"] == "text"


class TestAsyncMediaParamParity:
    """The async client duplicates the sync call shape, so it needs the same
    body assertions. A signature check would pass even if the param were
    accepted and then never forwarded — the regression worth catching.
    """

    @pytest.mark.asyncio
    async def test_async_video_forwards_input_type(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _VIDEO_OK))
        await client.video("a calm lake", input_type="text")
        assert json.loads(calls[-1].content)["input_type"] == "text"

    @pytest.mark.asyncio
    async def test_async_video_rejects_unknown_input_type_before_paying(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _VIDEO_OK))
        with pytest.raises(ValueError, match="input_type must be one of"):
            await client.video("x", input_type="img")
        assert calls == []

    @pytest.mark.asyncio
    async def test_async_image_forwards_quality(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _IMAGE_OK))
        await client.image("a cat", model="openai/gpt-image-2", quality="low")
        assert json.loads(calls[-1].content)["quality"] == "low"

    @pytest.mark.asyncio
    async def test_async_image_edit_forwards_quality(self) -> None:
        import json

        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _IMAGE_OK))
        await client.image_edit("make it green", _DATA_URI, quality="high")
        assert json.loads(calls[-1].content)["quality"] == "high"
        assert calls[-1].url.path == "/api/v1/images/image2image"

    @pytest.mark.asyncio
    async def test_async_image_rejects_unknown_quality_before_paying(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _IMAGE_OK))
        with pytest.raises(ValueError, match="quality must be one of"):
            await client.image("a cat", quality="hd")
        assert calls == []


# ---------------------------------------------------------------------------
# Solana image routes settle at POST (unlike video). The 202 has already been
# charged, so spend is booked at submit, a failed/timed-out job must not claim
# "no payment was taken", and polls must re-sign — the gateway verifies each
# poll's signature to bind the payer, and a slow render outlives the blockhash.
# ---------------------------------------------------------------------------


def _image_handler(signed_polls: list[dict[str, Any]]):
    """probe → 402; signed POST → 202; each signed GET poll returns the next
    ``{"code", "json"}``; an unsigned GET is the re-challenge (402)."""
    pr = {"content-type": "application/json", "payment-required": "stub"}
    state = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        has_sig = "PAYMENT-SIGNATURE" in request.headers
        if request.method == "POST":
            if not has_sig:
                return httpx.Response(402, headers=pr, json={"error": "Payment Required"})
            return httpx.Response(
                202,
                json={
                    "id": "IMG",
                    "poll_url": "/api/v1/images/generations/IMG",
                    "status": "queued",
                },
            )
        if not has_sig:
            return httpx.Response(402, headers=pr, json={"error": "Payment Required"})
        step = signed_polls[min(state["i"], len(signed_polls) - 1)]
        state["i"] += 1
        return httpx.Response(
            step["code"], json=step["json"], headers=pr if step["code"] == 402 else {}
        )

    return handler


_STALE = {"code": 402, "json": {"error": "Payment verification failed"}}


class TestSolanaImageSettlesAtPost:
    @pytest.fixture(autouse=True)
    def _fast_polls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(SolanaLLMClient, "IMAGE_POLL_INTERVAL_SECONDS", 0.001)

    def test_failed_job_is_booked_and_says_charged(self) -> None:
        failed = {"code": 200, "json": {"status": "failed", "error": "content policy"}}
        client = _make_client(_image_handler([_STALE, failed]))
        with pytest.raises(APIError, match="settled at submit"):
            client.image("a cat", model="openai/gpt-image-2")
        assert client._session_calls == 1
        assert client._session_total_usd == pytest.approx(1.0)

    def test_stale_poll_resigns_and_completes_without_double_booking(self) -> None:
        done = {
            "code": 200,
            "json": {"status": "completed", "created": 1, "data": [{"url": "https://cdn/i.png"}]},
        }
        client = _make_client(_image_handler([_STALE, done]))
        resp = client.image("a cat", model="openai/gpt-image-2")
        assert resp.data[0].url == "https://cdn/i.png"
        assert client._session_calls == 1

    async def test_async_failed_job_is_booked(self) -> None:
        failed = {"code": 200, "json": {"status": "failed", "error": "content policy"}}
        client = _make_async_client(_image_handler([_STALE, failed]))
        try:
            with pytest.raises(APIError, match="settled at submit"):
                await client.image("a cat", model="openai/gpt-image-2")
            assert client._session_calls == 1
        finally:
            await client._client.aclose()


# ---------------------------------------------------------------------------
# Account rail (brk_ key). The first POST carries the key, so it IS the billed
# submit: a 202 there is the accepted job, which must be polled — not handed
# back as the result (that crashed VideoResponse after the charge). Reference
# media is account-rail only, so this is the path every reference job takes.
# ---------------------------------------------------------------------------

_ACCOUNT_KEY = "brk_live_solana_video_fixture"
_SEEDANCE_DONE = {
    "status": "completed",
    "created": 1,
    "model": "bytedance/seedance-2.0",
    "data": [{"url": "https://cdn/v.mp4", "last_frame_url": "https://cdn/last.png"}],
}


def _account_handler(posts: list[httpx.Request], polls: list[httpx.Request], *, first: int = 202):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            if first != 202:
                return httpx.Response(first, json={"error": "upstream"})
            return httpx.Response(
                202,
                json={"id": "V1", "poll_url": "/api/v1/videos/generations/V1", "status": "queued"},
            )
        polls.append(request)
        if len(polls) == 1:
            return httpx.Response(202, json={"status": "in_progress"})
        return httpx.Response(200, json=_SEEDANCE_DONE)

    return handler


def _account_client(handler: Any) -> SolanaLLMClient:
    client = SolanaLLMClient(private_key=_ACCOUNT_KEY)
    client._client = httpx.Client(
        transport=httpx.MockTransport(handler), headers={"Authorization": f"Bearer {_ACCOUNT_KEY}"}
    )
    return client


def _async_account_client(handler: Any) -> AsyncSolanaLLMClient:
    client = AsyncSolanaLLMClient(private_key=_ACCOUNT_KEY)
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), headers={"Authorization": f"Bearer {_ACCOUNT_KEY}"}
    )
    return client


_REFS = {
    "model": "bytedance/seedance-2.0",
    "reference_image_urls": ["https://example.com/person.png"],
    "reference_videos": [{"url": "https://example.com/motion.mp4"}],
    "reference_audios": [{"url": "https://example.com/music.mp3"}],
    "bitrate_mode": "high",
    "safety_identifier": "test",
    "return_last_frame": True,
}


class TestSolanaAccountRailVideo:
    @pytest.fixture(autouse=True)
    def _fast_polls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(SolanaLLMClient, "VIDEO_POLL_INTERVAL_SECONDS", 0.001)

    def test_accepted_job_is_polled_to_completion_with_one_post(self) -> None:
        import json

        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _account_client(_account_handler(posts, polls))
        resp = client.video("follow the motion", **_REFS)
        assert resp.data[0].url == "https://cdn/v.mp4"
        assert resp.data[0].last_frame_url == "https://cdn/last.png"
        assert len(posts) == 1
        assert len(polls) == 2
        assert all("PAYMENT-SIGNATURE" not in r.headers for r in posts + polls)
        body = json.loads(posts[0].content)
        assert body["reference_videos"] == [{"url": "https://example.com/motion.mp4"}]
        assert body["reference_audios"] == [{"url": "https://example.com/music.mp3"}]
        assert body["bitrate_mode"] == "high"

    @pytest.mark.parametrize("status", [502, 503])
    def test_billed_submit_is_never_replayed_on_5xx(self, status: int) -> None:
        posts: list[httpx.Request] = []
        client = _account_client(_account_handler(posts, [], first=status))
        with pytest.raises(APIError):
            client.video("x", model="bytedance/seedance-2.0")
        assert len(posts) == 1

    def test_timeout_says_credit_is_reserved_until_completion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SolanaLLMClient, "VIDEO_POLL_BUDGET_SECONDS", 0.0)
        client = _account_client(_account_handler([], []))
        with pytest.raises(APIError, match="reserved when the job was accepted") as exc:
            client.video("x", model="bytedance/seedance-2.0")
        assert exc.value.response["id"] == "V1"

    def test_failed_job_says_the_credit_hold_is_released(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    202,
                    json={"id": "V1", "poll_url": "/api/v1/videos/generations/V1"},
                )
            return httpx.Response(200, json={"status": "failed", "error": "upstream refused"})

        client = _account_client(handler)
        with pytest.raises(APIError) as exc:
            client.video("x", model="bytedance/seedance-2.0")
        assert "released, not charged" in str(exc.value)
        assert "settled at submit" not in str(exc.value)

    async def test_async_accepted_job_is_polled_to_completion(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _async_account_client(_account_handler(posts, polls))
        try:
            resp = await client.video("follow the motion", **_REFS)
            assert resp.data[0].url == "https://cdn/v.mp4"
            assert len(posts) == 1
            assert all("PAYMENT-SIGNATURE" not in r.headers for r in posts + polls)
        finally:
            await client._client.aclose()


class TestSolanaWalletVideoGuards:
    """sol.blockrun.ai quotes reference media and seedance-2.5 first-and-last
    frame since 2026-10-25 (blockrun-sol #501, #502). The SDK used to refuse both
    locally, so a request the gateway would serve never left the client."""

    def test_reference_media_is_sent(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        client.video("x", **_REFS)
        body = json.loads(calls[0].content)
        assert body["reference_image_urls"] == _REFS["reference_image_urls"]
        assert body["reference_videos"] == _REFS["reference_videos"]

    async def test_async_reference_media_is_sent(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_async_client(_paid_flow(calls, _VIDEO_OK))
        try:
            await client.video("x", **_REFS)
            assert json.loads(calls[0].content)["reference_videos"] == _REFS["reference_videos"]
        finally:
            await client._client.aclose()

    def test_seedance_25_last_frame_is_sent(self) -> None:
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        client.video(
            "x",
            model="bytedance/seedance-2.5",
            image_url="https://example.com/a.png",
            last_frame_url="https://example.com/b.png",
        )
        assert json.loads(calls[0].content)["last_frame_url"] == "https://example.com/b.png"

    def test_reference_audio_alone_is_still_refused(self) -> None:
        # The gateway still 400s audio with no image or video reference.
        calls: list[httpx.Request] = []
        client = _make_client(_paid_flow(calls, _VIDEO_OK))
        with pytest.raises(ValueError):
            client.video(
                "x",
                model="bytedance/seedance-2.0",
                reference_audios=[{"url": "https://example.com/a.mp3"}],
            )
        assert calls == []


# ---------------------------------------------------------------------------
# Account rail audio (music / speech / sound effects). Same contract as video
# above: the keyed first POST is the billed submit, so it is never replayed on
# a 5xx, and a 202 is the accepted job — polled unsigned, never returned as the
# result (that crashed MusicResponse after the charge).
# ---------------------------------------------------------------------------

_MUSIC_DONE = {
    "id": "M1",
    "status": "completed",
    "created": 1,
    "model": "minimax/music-2.5+",
    "data": [{"url": "https://cdn/x.mp3"}],
}


def _audio_account_handler(
    posts: list[httpx.Request],
    polls: list[httpx.Request],
    *,
    first: int = 202,
    done: dict[str, Any] | None = None,
    poll_url: str = "/api/v1/audio/generations/M1",
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            if first == 200:
                return httpx.Response(200, json=done)
            if first != 202:
                return httpx.Response(first, json={"error": "upstream"})
            return httpx.Response(202, json={"id": "M1", "poll_url": poll_url, "status": "queued"})
        polls.append(request)
        if len(polls) == 1:
            return httpx.Response(202, json={"status": "in_progress"})
        return httpx.Response(200, json=done or _MUSIC_DONE)

    return handler


_AUDIO_CALLS = [
    ("music", ("lo-fi beats",), "/v1/audio/generations"),
    ("speech", ("hello world",), "/v1/audio/speech"),
    ("sound_effect", ("thunder clap",), "/v1/audio/sound-effects"),
]


class TestSolanaAccountRailAudio:
    @pytest.fixture(autouse=True)
    def _fast_polls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(SolanaLLMClient, "AUDIO_POLL_INTERVAL_SECONDS", 0.001)

    def test_music_202_is_polled_to_completion_with_one_post(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _account_client(_audio_account_handler(posts, polls))
        resp = client.music("lo-fi beats")
        assert isinstance(resp, MusicResponse)
        assert resp.data[0].url == "https://cdn/x.mp3"
        assert len(posts) == 1
        assert len(polls) == 2
        # api.blockrun.ai serves the gateway's /api/v1/... poll route at /v1/...
        assert polls[0].url.path == "/v1/audio/generations/M1"
        assert all("PAYMENT-SIGNATURE" not in r.headers for r in posts + polls)
        assert polls[0].headers["authorization"] == f"Bearer {_ACCOUNT_KEY}"

    def test_speech_202_is_polled_to_completion(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _account_client(
            _audio_account_handler(posts, polls, done={**_SPEECH_OK, "status": "completed"})
        )
        resp = client.speech("hello world")
        assert isinstance(resp, SpeechResponse)
        assert resp.data[0].url == "https://cdn/x.wav"
        assert len(posts) == 1

    def test_inline_200_is_returned_as_is(self) -> None:
        posts: list[httpx.Request] = []
        client = _account_client(_audio_account_handler(posts, [], first=200, done=_SPEECH_OK))
        assert client.speech("hello world").data[0].url == "https://cdn/x.wav"
        assert len(posts) == 1

    @pytest.mark.parametrize("method, args, path", _AUDIO_CALLS)
    @pytest.mark.parametrize("status", [502, 503])
    def test_billed_submit_is_never_replayed_on_5xx(
        self, method: str, args: tuple, path: str, status: int
    ) -> None:
        posts: list[httpx.Request] = []
        client = _account_client(_audio_account_handler(posts, [], first=status))
        with pytest.raises(APIError):
            getattr(client, method)(*args)
        assert len(posts) == 1
        assert posts[0].url.path == path

    def test_timeout_carries_the_poll_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(SolanaLLMClient, "AUDIO_POLL_BUDGET_SECONDS", 0.0)
        client = _account_client(_audio_account_handler([], []))
        with pytest.raises(APIError, match="did not complete") as exc:
            client.music("x")
        assert exc.value.response["id"] == "M1"
        assert exc.value.response["poll_url"].endswith("/v1/audio/generations/M1")

    def test_foreign_poll_origin_is_refused_without_a_request(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _account_client(
            _audio_account_handler(posts, polls, poll_url="https://evil.example/x")
        )
        with pytest.raises(APIError, match="different polling origin") as exc:
            client.music("x")
        assert polls == []
        assert exc.value.response == {"id": "M1", "poll_url": "https://evil.example/x"}

    def test_wallet_rail_still_replays_the_unsigned_probe(self) -> None:
        # Wallet rail unchanged: the unsigned probe is not billed, so a 5xx on
        # it is still retried once before the 402 is answered.
        probes: list[httpx.Request] = []
        calls: list[httpx.Request] = []
        paid = _paid_flow(calls, _MUSIC_OK)

        def handler(request: httpx.Request) -> httpx.Response:
            if "PAYMENT-SIGNATURE" not in request.headers:
                probes.append(request)
                if len(probes) == 1:
                    return httpx.Response(502, json={"error": "upstream"})
            return paid(request)

        with mock.patch("time.sleep"):
            resp = _make_client(handler).music("lo-fi beats")
        assert resp.data[0].url == "https://cdn/x.mp3"
        assert len(probes) == 2
        assert len(calls) == 1

    @pytest.mark.parametrize("method, args, path", _AUDIO_CALLS)
    async def test_async_billed_submit_is_never_replayed_on_5xx(
        self, method: str, args: tuple, path: str
    ) -> None:
        posts: list[httpx.Request] = []
        client = _async_account_client(_audio_account_handler(posts, [], first=502))
        try:
            with pytest.raises(APIError):
                await getattr(client, method)(*args)
            assert len(posts) == 1
        finally:
            await client._client.aclose()

    async def test_async_music_202_is_polled_to_completion(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _async_account_client(_audio_account_handler(posts, polls))
        try:
            resp = await client.music("lo-fi beats")
            assert isinstance(resp, MusicResponse)
            assert len(posts) == 1
            assert len(polls) == 2
            assert all("PAYMENT-SIGNATURE" not in r.headers for r in posts + polls)
        finally:
            await client._client.aclose()

    async def test_async_music_sends_duration_seconds(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _async_account_client(_audio_account_handler(posts, polls))
        try:
            await client.music("indie pop", model="google/lyria-3.5", duration_seconds=60)
            assert json.loads(posts[0].content)["duration_seconds"] == 60
            with pytest.raises(ValueError, match="duration_seconds"):
                await client.music("indie pop", duration_seconds=300)
            assert len(posts) == 1
        finally:
            await client._client.aclose()

    async def test_async_speech_202_is_polled_to_completion(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _async_account_client(
            _audio_account_handler(posts, polls, done={**_SPEECH_OK, "status": "completed"})
        )
        try:
            resp = await client.speech("hello world")
            assert isinstance(resp, SpeechResponse)
            assert len(posts) == 1
        finally:
            await client._client.aclose()


class TestSolanaAccountRailImageAndVideo:
    @pytest.fixture(autouse=True)
    def _fast_polls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(SolanaLLMClient, "IMAGE_POLL_INTERVAL_SECONDS", 0.001)
        monkeypatch.setattr(SolanaLLMClient, "VIDEO_POLL_INTERVAL_SECONDS", 0.001)

    def test_image_202_is_polled_to_completion_with_one_post(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        done = {"status": "completed", "created": 1, "data": [{"url": "https://cdn/i.png"}]}
        client = _account_client(_audio_account_handler(posts, polls, done=done))
        resp = client.image("a cat", model="openai/gpt-image-2")
        assert resp.data[0].url == "https://cdn/i.png"
        assert len(posts) == 1
        assert len(polls) == 2
        assert all("PAYMENT-SIGNATURE" not in r.headers for r in posts + polls)

    @pytest.mark.parametrize("status", [502, 503])
    async def test_async_video_billed_submit_is_never_replayed_on_5xx(self, status: int) -> None:
        posts: list[httpx.Request] = []
        client = _async_account_client(_account_handler(posts, [], first=status))
        try:
            with pytest.raises(APIError):
                await client.video("x", model="bytedance/seedance-2.0")
            assert len(posts) == 1
        finally:
            await client._client.aclose()

    def test_video_foreign_poll_origin_is_refused_without_a_request(self) -> None:
        posts: list[httpx.Request] = []
        polls: list[httpx.Request] = []
        client = _account_client(
            _audio_account_handler(posts, polls, poll_url="https://evil.example/x")
        )
        with pytest.raises(APIError, match="different polling origin"):
            client.video("x", model="bytedance/seedance-2.0")
        assert polls == []


# ---------------------------------------------------------------------------
# Account rail, non-media endpoints. search, Exa, pm, chat and the stream probe
# still go through the raw helpers, whose first request carries the key and is
# the billed one. A 502/503 there used to be replayed once, which on this rail
# is a second charge. It must raise instead, saying the call may be billed.
# ---------------------------------------------------------------------------

_SEARCH_OK = {"query": "q", "summary": "s"}
_CHAT_OK = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "openai/gpt-4o",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}
    ],
}


def _counting_handler(requests: list[httpx.Request], status: int):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json={"error": "upstream"})

    return handler


_SOLANA_ACCOUNT_CALLS = {
    "search": lambda c: c.search("q"),
    "exa_search": lambda c: c.exa_search("q"),
    "exa": lambda c: c.exa("contents", {"urls": ["https://example.com"]}),
    "pm_get": lambda c: c.pm("polymarket/markets"),
    "pm_query": lambda c: c.pm_query("polymarket/markets", {"limit": 1}),
    "chat": lambda c: c.chat("openai/gpt-4o", "2+2?"),
    "chat_stream": lambda c: list(
        c.chat_completion_stream("openai/gpt-4o", [{"role": "user", "content": "hi"}])
    ),
}


async def _drain(agen: Any) -> list[Any]:
    return [chunk async for chunk in agen]


_ASYNC_SOLANA_ACCOUNT_CALLS = {
    "search": lambda c: c.search("q"),
    "exa_search": lambda c: c.exa_search("q"),
    "exa": lambda c: c.exa("contents", {"urls": ["https://example.com"]}),
    "pm_get": lambda c: c.pm("polymarket/markets"),
    "pm_query": lambda c: c.pm_query("polymarket/markets", {"limit": 1}),
    "chat": lambda c: c.chat("openai/gpt-4o", "2+2?"),
    "chat_stream": lambda c: _drain(
        c.chat_completion_stream("openai/gpt-4o", [{"role": "user", "content": "hi"}])
    ),
}


class TestSolanaAccountRailNoReplay:
    @pytest.fixture(autouse=True)
    def _no_sleep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # If a replay sneaks back in, fail on the count, not on a slow sleep.
        monkeypatch.setattr("time.sleep", lambda _s: None)

    @pytest.mark.parametrize("status", [502, 503])
    @pytest.mark.parametrize("call", sorted(_SOLANA_ACCOUNT_CALLS))
    def test_billed_first_request_is_never_replayed(self, call: str, status: int) -> None:
        requests: list[httpx.Request] = []
        client = _account_client(_counting_handler(requests, status))
        with pytest.raises(APIError) as exc:
            _SOLANA_ACCOUNT_CALLS[call](client)
        assert len(requests) == 1
        assert exc.value.status_code == status
        assert "may already have been accepted and billed" in str(exc.value)
        assert "retrying may bill it again" in str(exc.value)
        assert all("PAYMENT-SIGNATURE" not in r.headers for r in requests)

    @pytest.mark.parametrize("status", [502, 503])
    @pytest.mark.parametrize("call", sorted(_ASYNC_SOLANA_ACCOUNT_CALLS))
    async def test_async_billed_first_request_is_never_replayed(
        self, call: str, status: int
    ) -> None:
        requests: list[httpx.Request] = []
        client = _async_account_client(_counting_handler(requests, status))
        try:
            with pytest.raises(APIError) as exc:
                await _ASYNC_SOLANA_ACCOUNT_CALLS[call](client)
            assert len(requests) == 1
            assert exc.value.status_code == status
            assert "may already have been accepted and billed" in str(exc.value)
        finally:
            await client._client.aclose()

    def test_image_probe_5xx_says_it_may_be_billed(self) -> None:
        requests: list[httpx.Request] = []
        client = _account_client(_counting_handler(requests, 502))
        with pytest.raises(APIError, match="may already have been accepted and billed"):
            client.image("a cat", model="openai/gpt-image-2")
        assert len(requests) == 1

    def test_account_success_still_one_request(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=_SEARCH_OK)

        client = _account_client(handler)
        assert client.search("q").summary == "s"
        assert len(requests) == 1


def _wallet_probe_retry_handler(unsigned: list[httpx.Request], signed: list[httpx.Request]):
    """First unsigned probe 502s, the replayed probe gets the 402, the signed
    request succeeds: the wallet rail's free probe retry, which must survive."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "PAYMENT-SIGNATURE" in request.headers:
            signed.append(request)
            return httpx.Response(200, json=_SEARCH_OK)
        unsigned.append(request)
        if len(unsigned) == 1:
            return httpx.Response(502, json={"error": "upstream"})
        return httpx.Response(
            402,
            headers={"content-type": "application/json", "payment-required": "stub"},
            json={"error": "Payment Required"},
        )

    return handler


class TestSolanaWalletProbeRetryKept:
    def test_unsigned_probe_is_still_retried_on_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda _s: None)
        unsigned: list[httpx.Request] = []
        signed: list[httpx.Request] = []
        client = _make_client(_wallet_probe_retry_handler(unsigned, signed))
        assert client.search("q").summary == "s"
        assert len(unsigned) == 2
        assert len(signed) == 1

    async def test_async_unsigned_probe_is_still_retried_on_502(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _no_sleep(_s: float) -> None:
            return None

        monkeypatch.setattr("blockrun_llm.solana_client.asyncio.sleep", _no_sleep)
        unsigned: list[httpx.Request] = []
        signed: list[httpx.Request] = []
        client = _make_async_client(_wallet_probe_retry_handler(unsigned, signed))
        try:
            assert (await client.search("q")).summary == "s"
            assert len(unsigned) == 2
            assert len(signed) == 1
        finally:
            await client._client.aclose()
