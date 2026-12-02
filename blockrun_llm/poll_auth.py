"""Proof of job ownership for Solana media polls, without a payment.

A Solana x402 payment is a transaction pinned to a recent blockhash that dies
in ~60-90s, so polling a multi-minute video by re-signing a payment meant a
fresh signature on almost every poll. sol.blockrun.ai also accepts a short
ed25519 signature over the job id from the wallet that submitted it:

    message  = "blockrun-poll:v1:<kind>:<job id>:<unix seconds>"
    headers  x-poll-wallet:    base58 public key of the submitting wallet
             x-poll-timestamp: the <unix seconds> in the message
             x-poll-signature: base58 ed25519 signature over the UTF-8 message

``<kind>`` is ``video``, ``audio`` (music) or ``image``; ``<job id>`` is the
last path segment of the ``poll_url`` the POST returned, URL-decoded, which is
the value the gateway verifies against. The gateway accepts a timestamp within
300s of its clock, so the headers are signed fresh for every poll, dated on the
gateway's clock as its ``Date`` header reports it (:class:`PollClock`).

Server contract: blockrun-sol ``src/lib/poll-ownership.ts``. Base never sees
these headers: an EIP-3009 authorization lives for hours, so the Base clients
keep polling with their payment signature.
"""

from __future__ import annotations

import email.utils
import time
from collections.abc import Mapping
from datetime import timezone
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

PollKind = Literal["video", "audio", "image"]

POLL_WALLET_HEADER = "x-poll-wallet"
POLL_TIMESTAMP_HEADER = "x-poll-timestamp"
POLL_SIGNATURE_HEADER = "x-poll-signature"

# sol's POLL_AUTH_MAX_SKEW_S: how far a proof's timestamp may sit from the
# gateway's clock, either way.
POLL_AUTH_MAX_SKEW_S = 300

# The smallest clock offset PollClock corrects for. A Date header has one-second
# resolution and arrives after a network trip, so a smaller offset is noise, and
# anything under it is far inside POLL_AUTH_MAX_SKEW_S. A well-synced machine
# therefore dates its proofs exactly as before.
POLL_CLOCK_MIN_CORRECTION_S = 60

# The gateway's poll routes, by the <kind> its signature must name. Matched on
# the path the POST returned, so an unknown route never gets a proof.
_KIND_BY_ROUTE: dict[str, PollKind] = {
    "videos": "video",
    "audio": "audio",
    "images": "image",
}

# What each poll route answers a refused proof with: the same bytes as a job id
# that does not exist (wrong wallet, bad signature, stale timestamp, a job bound
# to no wallet).
_REFUSAL_BY_KIND: dict[PollKind, tuple[int, str]] = {
    "video": (400, "Invalid job id"),
    "audio": (404, "Job not found"),
    "image": (404, "Job not found"),
}


def poll_kind_for_url(poll_url: str) -> PollKind | None:
    """The ``<kind>`` for a ``.../v1/<route>/generations/<id>`` poll URL, or
    ``None`` for any other path (no proof is sent there)."""
    segments = [s for s in urlsplit(poll_url).path.split("/") if s]
    if len(segments) < 4 or segments[-2] != "generations" or segments[-4] != "v1":
        return None
    return _KIND_BY_ROUTE.get(segments[-3])


def poll_job_id(poll_url: str) -> str:
    """The job id the gateway verifies: the poll URL's last path segment,
    URL-decoded (the route reads ``decodeURIComponent(params.id)``)."""
    path = urlsplit(poll_url).path.rstrip("/")
    return unquote(path.rsplit("/", 1)[-1])


def poll_auth_message(kind: PollKind, job_id: str, timestamp_s: int) -> str:
    """The exact text the wallet signs."""
    return f"blockrun-poll:v1:{kind}:{job_id}:{timestamp_s}"


def poll_auth_headers(
    keypair: Any, kind: PollKind, job_id: str, *, now_s: int | None = None
) -> dict[str, str]:
    """Sign a fresh ownership proof for one poll.

    ``keypair`` is the wallet's ``solders.keypair.Keypair`` — the same key that
    signed the submit payment, which is the payer the gateway bound the job to.
    """
    timestamp_s = int(time.time()) if now_s is None else int(now_s)
    message = poll_auth_message(kind, job_id, timestamp_s).encode("utf-8")
    return {
        POLL_WALLET_HEADER: str(keypair.pubkey()),
        POLL_TIMESTAMP_HEADER: str(timestamp_s),
        POLL_SIGNATURE_HEADER: str(keypair.sign_message(message)),
    }


class PollClock:
    """Dates ownership proofs on the gateway's clock rather than this machine's.

    A local clock more than :data:`POLL_AUTH_MAX_SKEW_S` off makes the gateway
    refuse every proof as stale, which would push a job onto paid polling for
    nothing. Every gateway answer carries its clock in the ``Date`` header (the
    paid submit's included), so the first proof can already be corrected.

    Only proof timestamps are corrected: payment signatures keep the x402
    signer's own clock. Mirrors the Go SDK's pollClock and the TS SDK's
    ``PollClock``.
    """

    def __init__(self) -> None:
        self.offset_s = 0

    def now_s(self) -> int:
        """Unix seconds on the gateway's clock, as far as it is known."""
        return int(time.time()) + self.offset_s

    def observe(self, headers: Mapping[str, str] | None) -> bool:
        """Read an answer's ``Date`` header; True when the correction changed.

        Offsets under :data:`POLL_CLOCK_MIN_CORRECTION_S` count as none, and a
        reading within half that of the current correction changes nothing, so
        an unreadable or noisy header never moves the clock.
        """
        raw = headers.get("date") if headers is not None else None
        if not raw:
            return False
        try:
            served = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError, OverflowError):
            return False
        if served.tzinfo is None:  # "-0000": UTC with no zone named
            served = served.replace(tzinfo=timezone.utc)
        offset = round(served.timestamp() - time.time())
        if abs(offset) < POLL_CLOCK_MIN_CORRECTION_S:
            offset = 0
        if abs(offset - self.offset_s) < POLL_CLOCK_MIN_CORRECTION_S / 2:
            return False
        self.offset_s = offset
        return True


def poll_resume_steps(kind: PollKind, job_id: str, poll_url: str) -> str:
    """How to fetch a job by hand once the SDK has stopped following it: the
    poll URL, the job id the proof signs, and the exact proof. The SDK has no
    public resume call, so this is the way back to a job already paid for."""
    steps = (
        f"To resume job {job_id}: GET {poll_url} with headers {POLL_WALLET_HEADER} "
        f"(the paying wallet's base58 public key), {POLL_TIMESTAMP_HEADER} (unix seconds, "
        f"within {POLL_AUTH_MAX_SKEW_S}s of the gateway's clock: check this machine's clock) "
        f"and {POLL_SIGNATURE_HEADER} (base58 ed25519 signature by that wallet over "
        f'"{poll_auth_message(kind, job_id, 0)[:-1]}<unix seconds>"); '
        f'blockrun_llm.poll_auth.poll_auth_headers(keypair, "{kind}", "{job_id}") builds '
        'them. Repeat until it answers status "completed" or "failed".'
    )
    if kind == "video":
        steps += (
            " When the clip is ready that GET answers 402: pay it once, from the same "
            "wallet, to receive it."
        )
    return steps


def payment_poll_resume_steps(
    kind: PollKind, job_id: str, poll_url: str, amount: Any = None, pay_to: Any = None
) -> str:
    """How to fetch a job by hand when the gateway refused the ownership proof
    for it: poll by payment instead, for exactly the submit's terms."""
    terms = (
        f"for the submit's amount ({amount} USDC base units) to {pay_to}"
        if amount is not None and pay_to is not None
        else "for the same amount and payee as the submit"
    )
    steps = (
        f"To resume job {job_id}: the gateway refused the {POLL_WALLET_HEADER} ownership "
        f"proof for it, so poll by payment. GET {poll_url} with no headers to get its 402 "
        f"challenge, then GET it again with a PAYMENT-SIGNATURE header holding a fresh x402 "
        f"payment signed by the same wallet {terms}; refuse a challenge with other terms."
    )
    if kind == "video":
        steps += (
            " While the job is pending that payment is only verified; once the clip is "
            "ready the poll settles it, once, and returns the clip."
        )
    else:
        steps += (
            " The job was paid at submit: that payment is only verified, to show the job "
            "is yours."
        )
    return steps + ' Repeat until it answers status "completed" or "failed".'


def is_poll_ownership_refusal(kind: PollKind, status_code: int, body: Any) -> bool:
    """True when a poll carrying x-poll-* got the route's "no such job" answer."""
    expected_status, expected_error = _REFUSAL_BY_KIND[kind]
    return (
        status_code == expected_status
        and isinstance(body, Mapping)
        and body.get("error") == expected_error
    )


def poll_keypair_of(signer: Any) -> Any:
    """The ``solders`` Keypair behind an x402 ``KeypairSigner``, or ``None``
    when the signer does not expose one (then polls keep the payment path)."""
    try:
        from solders.keypair import Keypair
    except ImportError:  # pragma: no cover - solders ships with x402[svm]
        return None
    keypair = getattr(signer, "keypair", None)
    return keypair if isinstance(keypair, Keypair) else None


__all__ = [
    "POLL_AUTH_MAX_SKEW_S",
    "POLL_CLOCK_MIN_CORRECTION_S",
    "POLL_SIGNATURE_HEADER",
    "POLL_TIMESTAMP_HEADER",
    "POLL_WALLET_HEADER",
    "PollClock",
    "PollKind",
    "is_poll_ownership_refusal",
    "payment_poll_resume_steps",
    "poll_auth_headers",
    "poll_auth_message",
    "poll_job_id",
    "poll_keypair_of",
    "poll_kind_for_url",
    "poll_resume_steps",
]
