"""A Solana media job's polls sign a bounded number of payments.

Every payment a poll signs is a complete SPL transfer the gateway could submit;
the only thing standing between a pending poll's signature and a charge is the
gateway's promise to verify it and not settle it. When the gateway refused the
free ownership proof, the poll loop used to re-sign a fresh transfer every
``MEDIA_RESIGN_FRESH_SECONDS`` (25s) until the deadline, with no count: ~36
signatures over a 900s video budget.

The rule (shared with the Go and TS SDKs): at most ``MAX_POLL_SIGNATURES_PER_JOB``
(8) payment signatures per job, paid polls spaced at least ``budget / 8`` apart,
the free proof retried between them (dated on the gateway's clock, read from
its ``Date`` header), one signature held back for the payment that settles a
finished clip, and a failure that says exactly how to resume the job by hand.

The gateway below is sol.blockrun.ai's video poll route on a virtual clock:
``time.monotonic`` / ``time.sleep`` / ``asyncio.sleep`` are patched so a
900-second job runs in milliseconds (the shared ``virtual_clock`` fixture). The x402 codec and payment signer are
stubbed (each signature gets an id and the virtual time it was signed at); the
poll keypair is a real ``solders`` Keypair and proofs are verified for real.
"""

from __future__ import annotations

import email.utils
import math
import time
from types import SimpleNamespace
from typing import Any
from unittest import mock

import httpx
import pytest

pytest.importorskip("x402")
pytest.importorskip("solders")

from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.signature import Signature

from blockrun_llm.solana_client import AsyncSolanaLLMClient, SolanaLLMClient
from blockrun_llm.types import APIError, PaymentError

from ..conftest import VirtualClock

# The cap the Go (4) and TS (8) SDKs settled on; pinned here so a change to the
# SDK's constant has to change this test too.
CAP = 8
JOB = "vid_1"
POLL_PATH = "/api/v1/videos/generations/vid_1"
POLL_URL = f"https://sol.blockrun.ai{POLL_PATH}"
BUDGET = 900.0
INTERVAL = 5.0
# What a paid fallback poll waits for: max(MEDIA_RESIGN_FRESH_SECONDS, budget / cap).
SPACING = max(25.0, BUDGET / CAP)

_DONE = {
    "status": "completed",
    "created": 1,
    "model": "xai/grok-imagine-video",
    "data": [{"url": "https://cdn/v.mp4"}],
}
_KW: dict[str, Any] = {
    "poll_budget_seconds": BUDGET,
    "poll_interval_seconds": INTERVAL,
    "max_resigns": 2,
    "label": "Video generation",
}
_BODY = {"model": "xai/grok-imagine-video", "prompt": "a cat"}


# ---------------------------------------------------------------------------
# Stubbed codec and signer: each signature is identifiable and timestamped
# ---------------------------------------------------------------------------


class Signer:
    """The wallet's payment signer. Records every signature: its id, the
    virtual time it was made, and the challenge it answered."""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.signed: list[tuple[str, float, str]] = []
        self.amount_for: dict[int, str] = {}

    def __call__(self, challenge: Any) -> SimpleNamespace:
        sig = f"sig{len(self.signed)}"
        self.signed.append((sig, self.clock.elapsed, str(challenge.get("challenge"))))
        amount = self.amount_for.get(len(self.signed) - 1, "1000000")
        return SimpleNamespace(accepted=SimpleNamespace(amount=amount, pay_to="TREASURY"), sig=sig)

    def signed_at(self, sig: str) -> float:
        return next(t for s, t, _ in self.signed if s == sig)

    @property
    def poll_signatures(self) -> list[tuple[str, float, str]]:
        """Everything signed after the submit's own payment (the first)."""
        return self.signed[1:]


@pytest.fixture(autouse=True)
def _stub_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "blockrun_llm.solana_client.decode_payment_required_header",
        lambda header: {"challenge": header},
    )
    monkeypatch.setattr(
        "blockrun_llm.solana_client.encode_payment_signature_header",
        lambda payload: payload.sig,
    )
    monkeypatch.setattr("blockrun_llm.cache.get_cached", lambda *a, **k: None)
    monkeypatch.setattr("blockrun_llm.cache.save_to_cache", lambda *a, **k: None)


# ---------------------------------------------------------------------------
# The gateway
# ---------------------------------------------------------------------------


def _json(status: int, body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
    return httpx.Response(
        status, json=body, headers={"content-type": "application/json", **headers}
    )


class SolVideoGateway:
    """sol's video poll route on the virtual clock.

    - A proof poll (x-poll-*) is answered only when signed by the submitting
      wallet over a timestamp within 300s of the GATEWAY's clock (this
      machine's clock plus ``skew_s``), and only from ``proofs_from`` on;
      otherwise it gets the route's "no such job" 400. It reports status and
      never charges; a finished, unpaid job answers 402 + the completion
      challenge.
    - A payment-signed poll is verified: refused with 402 once the signature is
      older than ``stale_after_s`` (its blockhash died). On a pending job it is
      only verified; on a finished one it settles, once.
    """

    def __init__(
        self,
        clock: VirtualClock,
        signer: Signer,
        wallet: str,
        *,
        complete_at: float = math.inf,
        proofs_from: float = 0.0,
        skew_s: float = 0.0,
        date_on_submit: bool = True,
        stale_after_s: float | None = None,
    ) -> None:
        self.clock = clock
        self.signer = signer
        self.wallet = wallet
        self.complete_at = complete_at
        self.proofs_from = proofs_from
        self.skew_s = skew_s
        self.date_on_submit = date_on_submit
        self.stale_after_s = stale_after_s
        self.proof_polls: list[tuple[float, httpx.Request]] = []
        self.paid_polls: list[tuple[float, str]] = []
        self.settled_by: str | None = None

    def _date(self) -> dict[str, str]:
        return {"date": email.utils.formatdate(time.time() + self.skew_s, usegmt=True)}

    def _proof_ok(self, request: httpx.Request) -> bool:
        wallet = request.headers.get("x-poll-wallet")
        ts = request.headers.get("x-poll-timestamp", "")
        sig = request.headers.get("x-poll-signature")
        if wallet != self.wallet or not ts.isdigit() or not sig:
            return False
        if abs(time.time() + self.skew_s - int(ts)) > 300:
            return False
        message = f"blockrun-poll:v1:video:{JOB}:{ts}".encode()
        return Signature.from_string(sig).verify(Pubkey.from_string(wallet), message)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        now = self.clock.elapsed
        sig = request.headers.get("PAYMENT-SIGNATURE")
        if request.method == "POST":
            if sig is None:
                return _json(
                    402, {"error": "Payment Required"}, {"payment-required": "submit-challenge"}
                )
            return _json(
                202,
                {"id": JOB, "poll_url": POLL_PATH, "status": "queued"},
                self._date() if self.date_on_submit else {},
            )
        assert request.url.path == POLL_PATH
        date = self._date()
        if sig is not None:
            assert "x-poll-signature" not in request.headers
            self.paid_polls.append((now, sig))
            if (
                self.stale_after_s is not None
                and now - self.signer.signed_at(sig) > self.stale_after_s
            ):
                return _json(402, {"error": "Payment verification failed"}, date)
            if now < self.complete_at:
                return _json(202, {"status": "in_progress", "payment_status": "verified"}, date)
            if self.settled_by is None:
                self.settled_by = sig
            return _json(200, dict(_DONE), {**date, "x-payment-receipt": "SETTLE_TX"})
        if "x-poll-signature" in request.headers:
            self.proof_polls.append((now, request))
            if now < self.proofs_from or not self._proof_ok(request):
                return _json(
                    400,
                    {
                        "error": "Invalid job id",
                        "details": "Pass the job id from POST back verbatim",
                    },
                    date,
                )
            if now < self.complete_at:
                return _json(202, {"status": "in_progress", "payment_status": "not_charged"}, date)
            if self.settled_by is not None:
                return _json(
                    200, {**_DONE, "payment": {"status": "already_settled", "tx_hash": "TX"}}, date
                )
            return _json(
                402,
                {"status": "completed", "error": "Payment Required", "job_id": JOB},
                {**date, "payment-required": "completion-challenge"},
            )
        return _json(
            402, {"error": "Payment Required"}, {**date, "payment-required": "bare-challenge"}
        )


def _client(gateway: Any, signer: Signer, *, keypair: Keypair | None, use_async: bool) -> Any:
    cls = AsyncSolanaLLMClient if use_async else SolanaLLMClient
    with (
        mock.patch("blockrun_llm.solana_client.register_exact_svm_client"),
        mock.patch("blockrun_llm.solana_client._create_signer"),
    ):
        client = cls(
            private_key="bogus_signer_is_patched",
            api_url="https://sol.blockrun.ai/api",
            rpc_url="http://test",
        )
    client._x402_client = mock.MagicMock()
    if use_async:
        client._x402_client.create_payment_payload = mock.AsyncMock(side_effect=signer)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(gateway))
    else:
        client._x402_client.create_payment_payload.side_effect = signer
        client._client = httpx.Client(transport=httpx.MockTransport(gateway))
    client._address = "11111111111111111111111111111111"
    client._poll_keypair = keypair
    return client


async def _video(client: Any, use_async: bool, **overrides: Any) -> dict[str, Any]:
    kw = {**_KW, **overrides}
    if not use_async:
        result: dict[str, Any] = client._request_image_with_payment(
            "/v1/videos/generations", dict(_BODY), **kw
        )
        return result
    try:
        return await client._request_image_with_payment("/v1/videos/generations", dict(_BODY), **kw)
    finally:
        await client._client.aclose()


def _setup(
    clock: VirtualClock, *, use_async: bool, keypair: Keypair | None = None, **gateway_kw: Any
) -> tuple[Any, SolVideoGateway, Signer]:
    kp = keypair if keypair is not None else Keypair()
    signer = Signer(clock)
    gw = SolVideoGateway(clock, signer, str(kp.pubkey()), **gateway_kw)
    return _client(gw, signer, keypair=kp, use_async=use_async), gw, signer


both = pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])


# ---------------------------------------------------------------------------
# The cap, the spacing, and the failure that says how to resume
# ---------------------------------------------------------------------------


@both
async def test_a_long_pending_job_behind_a_refused_proof_signs_at_most_the_cap(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # The gateway refuses every proof and the job never finishes: the old loop
    # signed a fresh transfer every 25s for the whole 900s (~36 of them).
    client, gw, signer = _setup(virtual_clock, use_async=use_async, proofs_from=math.inf)

    with pytest.raises(APIError) as info:
        await _video(client, use_async)

    assert info.value.status_code == 504
    assert len(signer.poll_signatures) <= CAP
    # One signature is held back for the payment that settles a finished clip,
    # so a job that never finished spent at most CAP - 1.
    assert len(signer.poll_signatures) == CAP - 1
    # Every paid poll carried a signature made for it; none was made and not sent.
    assert sorted(s for _, s in gw.paid_polls) == sorted(s for s, _, _ in signer.poll_signatures)
    # Between paid polls the free proof kept being retried, up to the deadline.
    assert len(gw.proof_polls) > 100
    assert gw.proof_polls[-1][0] >= BUDGET - 2 * INTERVAL


@both
async def test_paid_polls_are_spaced_by_the_budget_over_the_cap(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    client, _gw, signer = _setup(virtual_clock, use_async=use_async, proofs_from=math.inf)

    with pytest.raises(APIError):
        await _video(client, use_async)

    times = [t for _, t, _ in signer.poll_signatures]
    assert len(times) >= 2
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert min(gaps) >= SPACING - 1e-6, gaps
    # ...and the signature cap, spread that way, still covers most of the budget.
    assert times[-1] >= BUDGET * 0.6


@both
async def test_the_cap_exhausted_failure_says_how_to_resume(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    client, _gw, _signer = _setup(virtual_clock, use_async=use_async, proofs_from=math.inf)

    with pytest.raises(APIError) as info:
        await _video(client, use_async)

    message = str(info.value)
    assert JOB in message
    assert POLL_URL in message
    # The gateway refused the proof for this job, so the way back is a payment
    # poll: the exact terms to sign, not the proof that was just refused.
    resume = info.value.response["resume"]
    assert resume in message
    assert "PAYMENT-SIGNATURE" in resume and "same wallet" in resume
    assert "1000000" in resume and "TREASURY" in resume
    assert "x-poll-signature" not in resume
    # Machine-readable, too.
    assert info.value.response["id"] == JOB
    assert info.value.response["job_id"] == JOB
    assert info.value.response["poll_url"] == POLL_URL
    # Nothing was charged: no payment reached a finished job.
    assert "no payment was taken" in message


@both
async def test_a_job_whose_proof_was_answered_resumes_with_the_proof(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # The proof works; the job just outlives the budget. The exact proof to
    # fetch it by hand is the way back.
    client, _gw, signer = _setup(virtual_clock, use_async=use_async)

    with pytest.raises(APIError) as info:
        await _video(client, use_async)

    assert signer.poll_signatures == []
    resume = info.value.response["resume"]
    assert JOB in resume and POLL_URL in resume
    for header in ("x-poll-wallet", "x-poll-timestamp", "x-poll-signature"):
        assert header in resume
    assert f"blockrun-poll:v1:video:{JOB}:<unix seconds>" in resume
    assert "pay it once" in resume


# ---------------------------------------------------------------------------
# The free proof is retried, and dated on the gateway's clock
# ---------------------------------------------------------------------------


@both
async def test_a_proof_refused_at_first_then_answered_completes_with_fewer_signatures(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # The gateway refuses the first proofs (say its verifier lagged the
    # submit), then answers them. The old loop never went back to proofs and
    # paid a fresh transfer every 25s until the clip finished at 600s.
    client, gw, signer = _setup(
        virtual_clock, use_async=use_async, proofs_from=12.0, complete_at=600.0
    )

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    # One fallback paid poll while the proof was refused, then the one payment
    # that settles the finished clip.
    # (A poll payment re-signs the submit's own challenge.)
    assert [c for _, _, c in signer.poll_signatures] == [
        "submit-challenge",
        "completion-challenge",
    ]
    assert gw.settled_by == signer.poll_signatures[-1][0]


@both
async def test_clock_skew_is_corrected_from_the_submit_date_header(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # This machine's clock is 400s behind the gateway's: every proof dated on
    # the local clock is outside the gateway's 300s window and refused. The
    # submit's Date header carries the gateway's clock, so the first proof is
    # already dated right and nothing but the completion payment is signed.
    client, gw, signer = _setup(virtual_clock, use_async=use_async, skew_s=400.0, complete_at=120.0)

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    assert [c for _, _, c in signer.poll_signatures] == ["completion-challenge"]
    assert all(gw._proof_ok(r) for _, r in gw.proof_polls)


@both
async def test_a_refusal_whose_date_moves_the_clock_retries_the_proof_at_once(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # No Date on the submit: the first proof is dated locally and refused, but
    # the refusal's Date shows the skew. The proof is re-dated and re-sent at
    # once, before any payment is signed.
    client, gw, signer = _setup(
        virtual_clock, use_async=use_async, skew_s=-400.0, date_on_submit=False, complete_at=60.0
    )

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    assert [c for _, _, c in signer.poll_signatures] == ["completion-challenge"]
    refused, retried = gw.proof_polls[0], gw.proof_polls[1]
    assert not gw._proof_ok(refused[1]) and gw._proof_ok(retried[1])
    assert retried[0] - refused[0] < 1.0  # no poll interval in between


def test_poll_clock_ignores_small_offsets_and_bad_dates() -> None:
    from blockrun_llm.poll_auth import PollClock

    def date(offset_s: float) -> httpx.Headers:
        return httpx.Headers({"date": email.utils.formatdate(time.time() + offset_s, usegmt=True)})

    clock = PollClock()
    assert clock.observe(date(30)) is False  # under a minute: noise, ignored
    assert abs(clock.now_s() - time.time()) <= 2
    assert clock.observe(httpx.Headers({"date": "not a date"})) is False
    assert clock.observe(httpx.Headers({})) is False
    assert clock.observe(None) is False
    assert clock.observe(date(400)) is True
    assert abs(clock.now_s() - (time.time() + 400)) <= 2
    assert clock.observe(date(410)) is False  # the same correction, give or take
    assert clock.observe(date(0)) is True  # the clock was fixed: back to local time
    assert abs(clock.now_s() - time.time()) <= 2


# ---------------------------------------------------------------------------
# Delivery within the cap, and a finished clip is never stranded by it
# ---------------------------------------------------------------------------


@both
async def test_a_gateway_that_rejects_stale_signatures_still_delivers_within_the_cap(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # The proof is refused throughout, and the gateway refuses any payment
    # signed more than 60s earlier (its blockhash died). Every paid poll is
    # signed for that poll, so it is fresh, and the clip still arrives.
    client, gw, signer = _setup(
        virtual_clock,
        use_async=use_async,
        proofs_from=math.inf,
        stale_after_s=60.0,
        complete_at=500.0,
    )

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    assert len(signer.poll_signatures) <= CAP
    assert gw.settled_by is not None
    settled_at = next(t for t, s in gw.paid_polls if s == gw.settled_by)
    assert settled_at - signer.signed_at(gw.settled_by) <= 60.0


@both
async def test_without_a_poll_keypair_payment_polls_stay_fresh_and_within_the_cap(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # A signer that exposes no keypair can only poll by payment. It used to
    # re-sign every 25s for the whole job; now re-signs are spaced and capped,
    # and it never sends a signature old enough for the gateway to refuse.
    client, gw, signer = _setup(
        virtual_clock, use_async=use_async, stale_after_s=60.0, complete_at=500.0
    )
    client._poll_keypair = None

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    assert gw.proof_polls == []
    assert len(signer.poll_signatures) <= CAP
    assert all(t - signer.signed_at(s) <= 60.0 for t, s in gw.paid_polls)
    times = [t for _, t, _ in signer.poll_signatures]
    assert all(b - a >= SPACING - 1e-6 for a, b in zip(times, times[1:]))


def test_the_completion_reserve_exists_only_where_a_completion_is_paid() -> None:
    from blockrun_llm.solana_client import _PollSignatureBudget

    # A video is charged on completion: speculative payments stop one short of
    # the cap, and the last signature still pays the finished clip.
    video = _PollSignatureBudget(
        900.0,
        25.0,
        now=0.0,
        deadline=900.0,
        interval=5.0,
        holding_one=False,
        completion_reserve=True,
    )
    for _ in range(CAP - 1):
        assert not video.speculative_spent
        video.record_poll_payment(0.0)
    assert video.speculative_spent and not video.poll_payment_due(1e9)
    assert video.completion_allowed()
    video.record_completion_payment()
    assert not video.completion_allowed()

    # An image or track was paid at submit: no completion payment exists, so
    # its delivery polls may use the whole cap.
    image = _PollSignatureBudget(
        300.0,
        25.0,
        now=0.0,
        deadline=300.0,
        interval=5.0,
        holding_one=False,
        completion_reserve=False,
    )
    for _ in range(CAP):
        assert not image.speculative_spent
        image.record_poll_payment(0.0)
    assert image.speculative_spent


@both
async def test_a_refused_proof_video_finishing_in_the_budgets_tail_is_delivered(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # The last fallback payment is kept for the budget's tail (deadline -
    # interval), so a clip finishing at 880s of 900 is still collected.
    client, gw, signer = _setup(
        virtual_clock, use_async=use_async, proofs_from=math.inf, complete_at=880.0
    )

    data = await _video(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/v.mp4"
    assert len(signer.poll_signatures) <= CAP - 1
    assert gw.settled_by == signer.poll_signatures[-1][0]


# ---------------------------------------------------------------------------
# Images and music: paid at submit, so there is no completion payment
# ---------------------------------------------------------------------------

IMAGE_JOB = "img_1"
IMAGE_POLL_PATH = "/api/v1/images/generations/img_1"
IMAGE_BUDGET = 300.0
_IMAGE_DONE = {"status": "completed", "created": 1, "data": [{"url": "https://cdn/i.png"}]}


class SolImageGateway:
    """sol's image poll route on the virtual clock: the job was paid at POST; a
    proof is refused ("Job not found") unless ``proofs_ok``; a payment-signed
    poll is only verified (refused once older than ``stale_after_s``) and
    returns the image once the job is done."""

    def __init__(
        self,
        clock: VirtualClock,
        signer: Signer,
        *,
        complete_at: float,
        proofs_ok: bool = False,
        stale_after_s: float | None = 60.0,
    ) -> None:
        self.clock = clock
        self.signer = signer
        self.complete_at = complete_at
        self.proofs_ok = proofs_ok
        self.stale_after_s = stale_after_s
        self.paid_polls: list[tuple[float, str]] = []
        self.proof_polls: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        now = self.clock.elapsed
        sig = request.headers.get("PAYMENT-SIGNATURE")
        if request.method == "POST":
            if sig is None:
                return _json(
                    402, {"error": "Payment Required"}, {"payment-required": "submit-challenge"}
                )
            return _json(
                202,
                {"id": IMAGE_JOB, "poll_url": IMAGE_POLL_PATH, "status": "queued"},
                {"x-payment-receipt": "SUBMIT_TX"},
            )
        if sig is not None:
            self.paid_polls.append((now, sig))
            if (
                self.stale_after_s is not None
                and now - self.signer.signed_at(sig) > self.stale_after_s
            ):
                return _json(402, {"error": "Payment verification failed"}, {})
        elif "x-poll-signature" in request.headers:
            self.proof_polls.append(now)
            if not self.proofs_ok:
                return _json(404, {"error": "Job not found"}, {})
        else:
            return _json(402, {"error": "Payment Required"}, {"payment-required": "bare-challenge"})
        if now < self.complete_at:
            return _json(202, {"status": "in_progress"}, {})
        return _json(200, dict(_IMAGE_DONE), {})


async def _image(client: Any, use_async: bool) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "poll_budget_seconds": IMAGE_BUDGET,
        "poll_interval_seconds": INTERVAL,
        "max_resigns": 2,
        "label": "Image",
        "settled_at_submit": True,
    }
    body = {"model": "openai/gpt-image-2", "prompt": "a cat"}
    if not use_async:
        result: dict[str, Any] = client._request_image_with_payment(
            "/v1/images/generations", body, **kw
        )
        return result
    try:
        return await client._request_image_with_payment("/v1/images/generations", body, **kw)
    finally:
        await client._client.aclose()


@both
@pytest.mark.parametrize("finishes_at", [255.0, 270.0, 290.0])
async def test_a_refused_proof_image_finishing_in_the_budgets_tail_is_delivered(
    virtual_clock: VirtualClock, use_async: bool, finishes_at: float
) -> None:
    # The image was paid at POST and its proof is refused: delivery depends on
    # the paid polls alone. They may use the whole cap (there is no completion
    # payment to hold one back for), and the last lands at deadline - interval.
    kp = Keypair()
    signer = Signer(virtual_clock)
    gw = SolImageGateway(virtual_clock, signer, complete_at=finishes_at)
    client = _client(gw, signer, keypair=kp, use_async=use_async)

    data = await _image(client, use_async)

    assert data["data"][0]["url"] == "https://cdn/i.png"
    assert len(signer.poll_signatures) <= CAP
    assert gw.proof_polls  # the proof was tried
    assert client._session_calls == 1  # the POST, booked once


@both
@pytest.mark.parametrize(
    ("kind", "finishes_at"), [("image", 290.0), ("video", 880.0)], ids=["image", "video"]
)
async def test_without_a_poll_keypair_a_job_finishing_in_the_tail_is_delivered(
    virtual_clock: VirtualClock, use_async: bool, kind: str, finishes_at: float
) -> None:
    # Polled by payment throughout: the re-signs are spread to the deadline
    # instead of running out (and giving up) a fifth of the budget early.
    signer = Signer(virtual_clock)
    if kind == "image":
        gw: Any = SolImageGateway(virtual_clock, signer, complete_at=finishes_at)
        client = _client(gw, signer, keypair=None, use_async=use_async)
        data = await _image(client, use_async)
        assert data["data"][0]["url"] == "https://cdn/i.png"
        assert len(signer.poll_signatures) <= CAP
    else:
        gw = SolVideoGateway(
            virtual_clock, signer, "unused", complete_at=finishes_at, stale_after_s=60.0
        )
        client = _client(gw, signer, keypair=None, use_async=use_async)
        data = await _video(client, use_async)
        assert data["data"][0]["url"] == "https://cdn/v.mp4"
        assert len(signer.poll_signatures) <= CAP - 1
    # No poll ever carried a payment old enough to be refused.
    assert all(t - signer.signed_at(s) <= 60.0 for t, s in gw.paid_polls)


@both
async def test_a_lost_answer_to_a_paid_fallback_poll_is_tagged_possibly_charged(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    # A paid video poll may land on the finished clip and settle it; if its
    # answer is lost, no caller may treat the call as unpaid and buy another.
    client, gw, _signer = _setup(
        virtual_clock, use_async=use_async, proofs_from=math.inf, complete_at=0.0
    )

    def lose_paid_polls(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "PAYMENT-SIGNATURE" in request.headers:
            raise httpx.ReadTimeout("answer lost", request=request)
        return gw(request)

    transport = httpx.MockTransport(lose_paid_polls)
    client._client = (httpx.AsyncClient if use_async else httpx.Client)(transport=transport)

    with pytest.raises(httpx.ReadTimeout) as info:
        await _video(client, use_async)

    assert getattr(info.value, "blockrun_payment_settled", False)


# ---------------------------------------------------------------------------
# Every poll signature is pinned to the submit's terms
# ---------------------------------------------------------------------------


@both
async def test_a_fallback_poll_payment_with_other_terms_is_never_sent(
    virtual_clock: VirtualClock, use_async: bool
) -> None:
    client, gw, signer = _setup(virtual_clock, use_async=use_async, proofs_from=math.inf)
    signer.amount_for[1] = "99000000"  # the first payment signed on a poll

    with pytest.raises(PaymentError, match="changed the payment terms"):
        await _video(client, use_async)

    assert gw.paid_polls == []
