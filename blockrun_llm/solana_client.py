"""
BlockRun Solana LLM Client.

Usage:
    from blockrun_llm import SolanaLLMClient

    # SOLANA_WALLET_KEY env var (bs58-encoded Solana secret key)
    client = SolanaLLMClient()

    # Or pass key directly
    client = SolanaLLMClient(private_key="your-bs58-key")

    # Same API as LLMClient
    response = client.chat("openai/gpt-5.2", "gm Solana")
    print(response)
"""

from __future__ import annotations

import asyncio
import json as _json
import logging
import os
import re
import sys
import threading
from collections.abc import Iterator
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

import httpx
from typing_extensions import Self

from .apikey import (
    api_key_base_url,
    auth_headers,
    missing_credential_error,
    payment_mode,
    raise_for_api_key_5xx,
    raise_for_api_key_402,
    resolve_api_key,
    wallet_only,
)

# Shared with the Base client: signing is settlement on either chain, so the
# "already paid, do not retry on another model" tag has to mean the same thing
# in both fallback chains. client.py does not import this module, so there is
# no cycle.
from .client import _SETTLED_ATTR, _enforce_spend_limits, _mark_settled
from .decisions import build_decisions_body
from .jobs import absolute_poll_url
from .poll_auth import (
    PollClock,
    is_poll_ownership_refusal,
    payment_poll_resume_steps,
    poll_auth_headers,
    poll_job_id,
    poll_keypair_of,
    poll_kind_for_url,
    poll_resume_steps,
)
from .price import Category, Market, Resolution, Session
from .realface import _GROUP_ID_RE
from .router_adapter import (
    SOLANA_MINIMUM_PAYMENT_USD,
    build_model_pricing,
    requests_search,
    require_search_model,
    route_with_catalog,
    routing_profile_for_model,
    routing_text,
)
from .solana_wallet import get_solana_public_key
from .tx_log import (
    TransactionLogger,
    _resolve_log_dir,
    booked_cost_usd,
    decode_settlement_header,
    paid_request_error_prefix,
    read_settlement_header,
)
from .types import (
    APIError,
    BlockrunError,
    ChatCompletionChunk,
    ChatResponse,
    DecisionsResponse,
    ImageResponse,
    MusicResponse,
    PaymentError,
    PortraitEnrollment,
    PortraitList,
    PriceHistoryResponse,
    PricePoint,
    RealFaceEnrollment,
    RealFaceInit,
    RealFaceList,
    RealFaceStatus,
    RetiredEndpointError,
    RoutingDecision,
    RoutingProfile,
    RpcResponse,
    SearchResult,
    SmartChatCompletionResponse,
    SmartChatResponse,
    SpeechResponse,
    StreamError,
    SymbolListResponse,
    VideoResponse,
    chunk_meta,
    chunk_usage_dict,
    retry_after_of,
    stream_choice_content,
    stream_choice_finish_reason,
    stream_failure,
)
from .validation import (
    build_payment_rejected_error,
    payment_facts_note,
    resolve_spend_limit,
    sanitize_error_response,
    validate_api_url,
    validate_image_quality,
    validate_max_tokens,
    validate_music_duration_seconds,
    validate_video_input_type,
    validate_video_request,
)

try:
    from x402 import x402ClientSync
    from x402.http.utils import decode_payment_required_header, encode_payment_signature_header
    from x402.mechanisms.svm import KeypairSigner
    from x402.mechanisms.svm.exact.register import register_exact_svm_client

    _HAS_X402 = True
except ImportError:
    _HAS_X402 = False

SOLANA_API_URL = "https://sol.blockrun.ai/api"

logger = logging.getLogger(__name__)


def _create_signer(private_key: str) -> KeypairSigner:
    """Create a KeypairSigner, handling both full keypair and seed-only formats."""
    try:
        return KeypairSigner.from_base58(private_key)
    except (ValueError, Exception):
        # Fallback: might be a 32-byte seed (agentcash, etc.). Decoded with
        # solders (a 32-byte base58 string parses as a Pubkey) rather than the
        # `base58` package, which is not a declared dependency: a clean install
        # refused every seed-only key as invalid.
        from solders.keypair import Keypair
        from solders.pubkey import Pubkey

        # Anything that is not 32 bytes of base58 raises; the caller turns it
        # into "Invalid Solana private key".
        seed = bytes(Pubkey.from_string(private_key.strip()))
        return KeypairSigner.from_base58(str(Keypair.from_seed(seed)))


DEFAULT_MAX_TOKENS = 1024

# Per-use-case HTTP timeouts (seconds). The Base SDK splits these across
# multiple clients (LLMClient=120s, ImageClient=200s, MusicClient=210s,
# VideoClient=360s, ...); the Solana mega-class needs the same separation
# so a long chat or slow image generation does not silently die at 60s
# (the historical single-value default).
#
# Public callers can also override per-call via ``timeout=`` on
# ``chat_completion`` / ``image`` / ``image_edit`` / ``search``.
DEFAULT_CHAT_TIMEOUT = float(
    os.environ.get("BLOCKRUN_CHAT_TIMEOUT", "600")
)  # was 120; reasoning models need 200–300s+
DEFAULT_IMAGE_TIMEOUT = 200.0
DEFAULT_SEARCH_TIMEOUT = 300.0
DEFAULT_FAST_TIMEOUT = 30.0  # pyth / x_user_info / quick lookups

# Kept as a single fallback so old callers that pass a flat ``timeout=``
# to ``SolanaLLMClient(...)`` continue to work — but the value now matches
# the chat client's budget so a 120s chat doesn't die under the old 60s.
DEFAULT_TIMEOUT = DEFAULT_CHAT_TIMEOUT


# ---------------------------------------------------------------------------
# Permanent payment errors — don't retry, don't fall back
# ---------------------------------------------------------------------------
#
# Mirrors the gateway-side classification at
# blockrun-sol/src/lib/x402-solana.ts PERMANENT_ERRORS. These reasons are
# deterministic on the SIGNED AUTHORIZATION level — re-signing without
# fixing the root cause produces the same failure within seconds. Surfacing
# the first failure immediately drops worst-case wall-clock from ~5min
# (3 generation attempts) to one attempt's worth.
_PERMANENT_PAYMENT_PATTERNS = (
    "insufficient",  # insufficient_funds, "insufficient balance"
    "invalid signature",  # bad signing key / malformed payload
    "invalid_payload",  # gateway rejected payload shape
    "expired",  # payment_expired
    "authorization is used",  # replay-nonce hit
    "transaction_simulation_failed",  # CDP svm sim rejected (often blockhash window)
    "blockhash not found",  # blockhash already aged out — same class
    "block height exceeded",  # past slot lifetime — same class
)


def _is_permanent_payment_error(reason: str) -> bool:
    """True iff the payment reason matches a permanent-failure pattern.

    Used by both the streaming fallback decision and the raw retry
    classifier so the same policy applies to every Solana code path.
    Case-insensitive substring match — patterns above are the BlockRun
    gateway's own enums, and CDP returns the long form
    (``invalid_exact_svm_payload_transaction_simulation_failed``) which
    still contains the short form as a substring.
    """
    if not reason:
        return False
    low = reason.lower()
    return any(p in low for p in _PERMANENT_PAYMENT_PATTERNS)


# Payment failures a FRESH payment genuinely can't fix — re-running the whole
# request (new nonce, new 402 probe, new blockhash) won't help, so fail fast.
# Deliberately NARROWER than _PERMANENT_PAYMENT_PATTERNS: replay
# ("authorization is used"), amount mismatch, expired, blockhash/simulation
# errors ARE recoverable with a fresh signature and so are OMITTED here — they
# are exactly the concurrent-load failures the whole-request retry exists to fix.
_UNRECOVERABLE_PAYMENT_PATTERNS = (
    "insufficient",  # wallet has no USDC
    "invalid signature",  # bad signing key
    "invalid_payload",  # structurally malformed payload
    "denied",  # payer denylisted
)

# The gateway's `invalidMessage` (x402 VerifyResponse) names the simulation-level
# cause that `invalidReason` collapses into transaction_simulation_failed — which
# is deliberately absent above because it usually IS recoverable. These messages
# are the exception: the payer's USDC token account does not exist, so no fresh
# nonce/probe/blockhash will ever make the payment pass. Without them a wallet
# that can never pay burned all _MAX_PAYMENT_RETRIES + 1 attempts, every one of
# which cost the gateway its own verify retries.
#
# NOTE the asymmetry with the gateway's list (blockrun-sol x402-solana.ts): it
# ALSO fails fast on BlockhashNotFound, because retrying the SAME dead header is
# futile there. Here the opposite holds — re-signing with a FRESH blockhash is
# precisely what a pre-broadcast retry does, and it fixes it — so blockhash
# messages must stay OUT of this list.
_UNRECOVERABLE_INVALID_MESSAGES = (
    "invalidaccountdata",
    "accountnotfound",
    "couldnotfindaccount",
)


def _normalize_reason(reason: str) -> str:
    """Lowercase and strip non-alphanumerics so one pattern matches every
    spelling of a cause ("InvalidAccountData", "invalid account data",
    "invalid_account_data"). Mirrors NORMALIZE in blockrun-sol x402-solana.ts."""
    return re.sub(r"[^a-z0-9]", "", reason.lower())


def _is_unrecoverable_payment_error(reason: str) -> bool:
    """True iff retrying with a brand-new payment cannot possibly succeed.

    Used by the whole-request payment retry to decide fail-fast vs retry. Unlike
    :func:`_is_permanent_payment_error` (which classifies re-signing the SAME
    authorization), a fresh nonce/probe/blockhash recovers replay, amount-
    mismatch, expiry and blockhash-window failures, so only truly terminal
    conditions (no funds, bad key, denylisted, no token account) short-circuit
    the retry.
    """
    if not reason:
        return False
    low = reason.lower()
    if any(p in low for p in _UNRECOVERABLE_PAYMENT_PATTERNS):
        return True
    return any(p in _normalize_reason(reason) for p in _UNRECOVERABLE_INVALID_MESSAGES)


# --- Paid-leg re-sign policy -------------------------------------------------
#
# The safe/unsafe line is the PAYMENT PHASE, not the specific cause.
#
#   pre-broadcast  — the gateway rejected the authorization before any transfer
#                    was submitted on-chain. Nothing settled, so re-running the
#                    whole request with a fresh nonce/amount/blockhash costs the
#                    payer nothing and is the documented cure.
#   settlement     — settle was attempted. If its acknowledgement was lost,
#                    re-signing pays twice for one request. Never re-signed.
#
# The gateway (blockrun-sol) emits two 402 body families and the policy has to
# read both:
#
#   /v1/chat/completions   {error, message, code, reason}
#   the other paid routes  {error, reason}      — no `code`, no `message`
#
# `error` is the phase-bearing field in BOTH; validation.sanitize_error_response
# promotes it into `message` for the flat shape, which is why the title match
# below is against `message`. Titles are matched by PREFIX, never by substring:
# `_normalize_reason` strips separators, so a substring test can straddle word
# boundaries ("...verification failed before settlement; failed..." contains
# "settlementfailed"). blockrun-sol/src/lib/payment-rejection.ts documents that
# same over-match hazard and avoids it for the same reason.

# Gateway `code` values that prove the rejection landed before any broadcast.
#   PAYMENT_UNDERPAID — pre-verify amount-binding rejection
#   PAYMENT_REPLAY    — nonce claim rejected after verify, before inference
#   PAYMENT_INVALID   — facilitator verify rejection
_PRE_BROADCAST_CODES = frozenset({"paymentunderpaid", "paymentreplay", "paymentinvalid"})

# Normalized `error` titles for the same three, for the routes that send no code.
_PRE_BROADCAST_TITLES = (
    "paymentverificationfailed",
    "paymentauthorizationalreadyused",
    "paymentbelowquotedprice",
)

_SETTLEMENT_CODE = "settlementfailed"
_SETTLEMENT_TITLE = "paymentsettlementfailed"

# Verify-phase `reason` values a fresh signature can never satisfy.
_TERMINAL_VERIFY_REASONS = frozenset({"insufficientfunds"})


def _is_safe_resign_error(exc: PaymentError) -> bool:
    """Return whether a paid-leg 402 is safe to retry with a fresh signature.

    Retry iff the gateway proves the rejection was PRE-BROADCAST. Settlement
    failures are terminal: settle has attempted an irreversible transfer, so a
    lost acknowledgement must never authorize a second payment.

    Pre-broadcast rejections are exactly the concurrent single-wallet failures
    the whole-request retry exists to fix, and each one's own gateway message
    asks for the retry:

    * ``PAYMENT_UNDERPAID`` — "Re-fetch the 402 quote and sign the amount it
      specifies." Emitted before verify runs.
    * ``PAYMENT_REPLAY`` — "Sign a new payment for each request." The nonce
      claim is taken after verify and before the result is served.
    * ``PAYMENT_INVALID`` / ``Payment verification failed`` — every verify-phase
      rejection, including ``expired_signature`` (stale blockhash),
      ``verification_unavailable`` (the gateway's own docs: "Retry the request;
      the signed payment was not rejected") and the ``verification_failed``
      catch-all that carries facilitator timeouts. Verify never broadcasts.

    ``insufficient_funds`` and the unrecoverable ``invalidMessage`` causes
    (no USDC token account, bad signing key, denylisted payer) stay terminal —
    no fresh signature makes them pass, and each wasted attempt costs the
    gateway its own verify retries.
    """
    # Raised after this signature already drew a 5xx (see
    # _refused_after_paid_5xx): that earlier attempt may have settled, so
    # whatever the refusal says about the RESEND, a new signature can pay twice.
    if getattr(exc, _SETTLED_ATTR, False):
        return False
    body = exc.response if isinstance(exc.response, dict) else {}
    # A replay that names the earlier request's result (poll_url / job_id /
    # recoverable / wallet_auth) says that request owns the authorization and
    # may be charged: collect it, never pay again. Only sol's bare
    # "Sign a new payment for each request" replay (a concurrent nonce
    # collision on another request) is re-signed below.
    if any(body.get(k) for k in ("poll_url", "job_id", "recoverable", "wallet_auth")):
        return False
    code = _normalize_reason(str(body.get("code") or ""))
    reason = _normalize_reason(str(body.get("reason") or ""))
    message = _normalize_reason(str(body.get("message") or str(exc)))

    # Settlement phase is never re-signed. Checked first, and on all three
    # fields, so no single missing field can turn a broadcast into a re-sign.
    if code == _SETTLEMENT_CODE or reason == _SETTLEMENT_CODE:
        return False
    if message.startswith(_SETTLEMENT_TITLE):
        return False

    # Fail fast on causes a fresh payment cannot cure (#23: payer has no USDC
    # token account). These arrive as `reason` on newer routes and as folded
    # `invalidMessage` text on older ones, so check both.
    if reason in _TERMINAL_VERIFY_REASONS or _is_unrecoverable_payment_error(str(exc)):
        return False

    # Positive pre-broadcast proof required — silence is terminal.
    if code in _PRE_BROADCAST_CODES:
        return True
    return message.startswith(_PRE_BROADCAST_TITLES)


# --- A paid leg that answered 5xx ---------------------------------------------
#
# sol settles in parallel with the upstream call (and Fable 5.2 at a 45s bound),
# so a paid request can be CHARGED and still answer 5xx ("CHARGED BUT REQUEST
# FAILED" in the gateway log). The paid legs re-send the SAME signed payment
# once on a 5xx: one signature settles at most once, so that resend can never
# pay twice, and it is the only recovery from a 5xx the gateway itself never
# saw (a load-balancer 502). But if the first attempt did settle, the gateway
# still holds its nonce claim and answers the resend with a bare 402
# PAYMENT_REPLAY, which the whole-request retry used to read as a concurrent
# nonce collision and re-sign: a second payment for one call. A refusal of a
# resend therefore says nothing about the FIRST attempt and is never re-signed,
# unless that first 5xx itself proved nothing was charged.

_GATEWAY_REQUEST_ID_HEADER = "x-blockrun-gateway-request-id"

# The one payment_status a gateway 5xx uses to say no money moved (sol's
# pre-settle refusals: upstream cooldown, verifier outage). "settlement_failed"
# is deliberately NOT here: a failed settle result cannot prove the transfer
# did not land.
_PAID_5XX_NOT_CHARGED = "not_charged"


def _json_object(response: Any) -> dict[str, Any]:
    try:
        body = response.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _paid_5xx_proves_no_charge(response: Any) -> bool:
    return _json_object(response).get("payment_status") == _PAID_5XX_NOT_CHARGED


def _paid_5xx_reports_payment(response: Any) -> bool:
    """Does a paid leg's 5xx itself say the payment did or may have moved?

    Then it is surfaced as is, never re-sent: the resend could only come back
    as a replay refusal, and the receipt in this answer would be lost.
    """
    body = _json_object(response)
    status = body.get("payment_status")
    if isinstance(status, str) and status and status != _PAID_5XX_NOT_CHARGED:
        return True
    if body.get("tx_hash") or body.get("code") == "CHARGED_UPSTREAM_FAILED":
        return True
    headers = getattr(response, "headers", None) or {}
    return bool(headers.get("X-Payment-Receipt") or headers.get("PAYMENT-RESPONSE"))


def _refused_after_paid_5xx(response: Any, first_5xx: Any | None) -> PaymentError:
    """The error for a paid leg's 402, given the 5xx (if any) that preceded it.

    Without a prior 5xx this is exactly :func:`build_payment_rejected_error`.
    After one, the 402 refused a RESEND of a signature the gateway already
    received once, so the error says the first attempt may have been charged,
    names that attempt's gateway request id and receipt, and is tagged
    settled so no retry loop signs again.
    """
    exc = build_payment_rejected_error(response)
    if first_5xx is None or _paid_5xx_proves_no_charge(first_5xx):
        return exc
    detail: dict[str, Any] = dict(exc.response) if isinstance(exc.response, dict) else {}
    first_body = _json_object(first_5xx)
    prior: dict[str, Any] = {"status_code": first_5xx.status_code}
    for key in ("code", "payment_status", "tx_hash"):
        if isinstance(first_body.get(key), str):
            prior[key] = first_body[key]
    headers = getattr(first_5xx, "headers", None) or {}
    receipt = headers.get("X-Payment-Receipt")
    if receipt and "tx_hash" not in prior:
        prior["tx_hash"] = receipt
    request_id = headers.get(_GATEWAY_REQUEST_ID_HEADER)
    if request_id:
        prior["gateway_request_id"] = request_id
    detail["prior_attempt"] = prior
    where = f" (gateway request id {request_id})" if request_id else ""
    tx = f" tx {prior['tx_hash']}." if prior.get("tx_hash") else ""
    message = (
        f"{exc} This signed payment first got HTTP {first_5xx.status_code}{where}, "
        "and that attempt may already have been charged, so no new payment was "
        f"signed.{tx} Check your wallet before paying for this request again."
    )
    wrapped = type(exc)(message, status_code=exc.status_code, response=detail)
    setattr(wrapped, _SETTLED_ATTR, True)
    return wrapped


def _get_user_agent() -> str:
    from . import __version__

    return f"blockrun-python/{__version__}"


DEFAULT_SOLANA_RPC_URL = "https://sol.blockrun.ai/api/v1/solana/rpc"


def _resolve_rpc_config(
    rpc_url: str | None,
    rpc_headers: dict[str, str] | None,
) -> tuple[str, dict[str, str] | None]:
    """Resolve the effective RPC URL + headers from explicit args, env vars,
    or defaults — in that priority order.

    Since 0.24.0 the default is ``https://sol.blockrun.ai/api/v1/solana/rpc``
    — BlockRun's own multi-region Tatum-backed proxy. Free for anyone
    using the BlockRun SDK; the cost is bundled into LLM inference fees
    you already pay. Method-aware caching on the server side
    (``getLatestBlockhash`` at 30s TTL) collapses bursty signing traffic
    to a handful of upstream RPC calls, so partners no longer need to
    register Helius / Tatum / QuickNode for typical loads. The public
    ``api.mainnet-beta.solana.com`` is still reachable via explicit
    config but is no longer the default — too aggressive a rate limit
    for any real concurrency.

    Env vars (since 0.23.0):
      * ``SOLANA_RPC_URL`` — full RPC URL. Override to point at your
        own Helius / Tatum / QuickNode account, or to bypass the
        BlockRun proxy entirely.
      * ``SOLANA_RPC_API_KEY`` — convenience shortcut for the common
        ``x-api-key: <value>`` header style (Tatum, some QuickNode
        setups). Not needed when using the BlockRun default (the
        proxy handles its own upstream auth server-side).
      * ``SOLANA_RPC_HEADERS`` — JSON dict for arbitrary headers
        (``'{"x-api-key":"...", "x-rate-limit-tier":"pro"}'``).

    Helius style (key embedded in URL) needs ``SOLANA_RPC_URL`` only.
    Tatum style (header auth) needs ``SOLANA_RPC_URL`` + one of
    ``SOLANA_RPC_API_KEY`` / ``SOLANA_RPC_HEADERS``.
    """
    import json as _json

    resolved_url = rpc_url or os.environ.get("SOLANA_RPC_URL") or DEFAULT_SOLANA_RPC_URL

    resolved_headers: dict[str, str] | None = None
    if rpc_headers is not None:
        resolved_headers = dict(rpc_headers)
    else:
        env_headers_json = os.environ.get("SOLANA_RPC_HEADERS")
        env_api_key = os.environ.get("SOLANA_RPC_API_KEY")
        if env_headers_json:
            try:
                parsed = _json.loads(env_headers_json)
                if isinstance(parsed, dict):
                    resolved_headers = {str(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass
        elif env_api_key:
            resolved_headers = {"x-api-key": env_api_key}

    return resolved_url, resolved_headers


_quoted_blockhash_warned = False


def _warn_if_x402_ignores_quoted_blockhash() -> None:
    """Warn once when the installed ``x402`` signs on its own blockhash.

    A 402 can quote the blockhash to sign on (``extra.recentBlockhash``).
    sol.blockrun.ai's Modal create only checks that a payment has enough
    blocks of validity left when it is signed on that hash, so a client that
    fetches its own can still pay with a near-expired one, get a sandbox, and
    fail settlement. ``x402`` 2.17.0 (the declared floor) signs on the quote;
    an older install survives an upgrade of this package without the
    ``[solana]`` extra. Detected by behaviour, not version string.
    """
    global _quoted_blockhash_warned
    if _quoted_blockhash_warned:
        return
    _quoted_blockhash_warned = True
    try:
        from x402.mechanisms.svm.exact import client as _svm_exact_client
    except Exception:
        return
    if not hasattr(_svm_exact_client, "resolve_blockhash"):
        logger.warning(
            "The installed x402 package signs Solana payments on its own blockhash "
            "and ignores the one the 402 quotes. Upgrade: pip install -U 'blockrun-llm[solana]'"
        )
        # Not `pip install -U 'x402[svm]>=2.17.0'`: resolved without this
        # package, pip takes the latest x402 (2.28 pulls solders 0.29), outside
        # what our `solana>=0.36,<0.40` pin co-installs with (x402 2.26,
        # solders 0.27), and leaves a mixed install.


# Fields of a 402's `extra` that describe the blockhash it QUOTES. A signer on
# x402 >= 2.17 signs on `recentBlockhash` whenever it is present.
_QUOTED_BLOCKHASH_KEYS = ("recentBlockhash", "lastValidBlockHeight", "blockrunCreateProof")


def _without_quoted_blockhash(payment_required: Any) -> Any:
    """A copy of a challenge with its quoted blockhash removed.

    For re-signing a challenge that was issued earlier (the media poll's
    keep-fresh re-sign): the quote ages with the challenge, so re-signing it
    reproduces the same aging hash. Without the quote the signer fetches the
    latest one, which is what the re-sign is for. Amount, payTo and the rest of
    `extra` are untouched. Anything not shaped like a challenge is returned as is.
    """
    accepts = getattr(payment_required, "accepts", None)
    if not isinstance(accepts, list):
        return payment_required
    stripped: list[Any] = []
    changed = False
    for requirement in accepts:
        extra = getattr(requirement, "extra", None)
        if isinstance(extra, dict) and any(k in extra for k in _QUOTED_BLOCKHASH_KEYS):
            requirement = requirement.model_copy(
                update={
                    "extra": {k: v for k, v in extra.items() if k not in _QUOTED_BLOCKHASH_KEYS}
                }
            )
            changed = True
        stripped.append(requirement)
    if not changed:
        return payment_required
    return payment_required.model_copy(update={"accepts": stripped})


# CAIP-2 ids of the Solana clusters (genesis-hash prefixes; fixed by the chain).
_SOLANA_CAIP2_NETWORKS = (
    "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp",  # mainnet-beta
    "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1",  # devnet
    "solana:4uhcVJyU9pJkvQyS88uRDiswHXSCkY3z",  # testnet
)


def _register_svm_with_headers(
    x402_client: Any,
    signer: Any,
    rpc_url: str,
    rpc_headers: dict[str, str] | None,
) -> None:
    """Register the SVM exact scheme on an x402 client, with optional
    extra HTTP headers for the underlying Solana RPC.

    The x402 SDK's :func:`register_exact_svm_client` doesn't pass headers
    through to ``solana.rpc.api.Client``, so when the user picks a gateway
    that authenticates by header (Tatum, some Triton setups) we need a
    pre-populated client cache. This function wires that up.

    If ``rpc_headers`` is ``None`` we delegate to the upstream helper so
    behavior is unchanged for users on Helius-URL-style auth.
    """
    _warn_if_x402_ignores_quoted_blockhash()
    if not rpc_headers:
        register_exact_svm_client(x402_client, signer, rpc_url=rpc_url)
        return

    # Header-auth path — pre-build SolanaClients with extra_headers and
    # populate the scheme's _clients cache so it never falls back to the
    # header-less default.
    from solana.rpc.api import Client as SolanaClient
    from x402.mechanisms.svm.exact.client import ExactSvmScheme
    from x402.mechanisms.svm.exact.register import V1_NETWORKS
    from x402.mechanisms.svm.exact.v1.client import ExactSvmSchemeV1

    pre_client = SolanaClient(rpc_url, extra_headers=rpc_headers)

    def _populated(scheme):
        # Every x402 2.x scheme looks its client up by the CAIP-2 id
        # (``normalize_network``), so those are the keys that matter: with
        # only the legacy names below, every mainnet payment got a fresh
        # header-less client and the headers never reached the RPC. The
        # legacy names stay for any release that looks up by them. One client
        # serves every network, as x402 does itself for a custom ``rpc_url``.
        for net in _SOLANA_CAIP2_NETWORKS + (
            "solana",
            "solana:mainnet",
            "solana-mainnet",
            "solana:devnet",
        ):
            scheme._clients[net] = pre_client
        return scheme

    v2 = _populated(ExactSvmScheme(signer, rpc_url))
    v1 = _populated(ExactSvmSchemeV1(signer, rpc_url))

    x402_client.register("solana:*", v2)
    for network in V1_NETWORKS:
        x402_client.register_v1(network, v1)


def _should_fallback_solana(exc: Exception) -> bool:
    """Whether an exception during Solana streaming is retriable enough to
    warrant trying the next ``fallback_models`` entry. Matches the Base
    :func:`blockrun_llm.client._should_fallback` semantics:

    - Timeouts and network errors → fall back
    - APIError with 5xx-ish status → fall back
    - 4xx and PaymentError → propagate

    Defensive guard for issue #6: even when the exception is a transient
    type (Timeout/Network), if the underlying reason is a permanent
    payment classification (``transaction_simulation_failed``, etc.) we
    do NOT fall back — re-signing a fresh request hits the same wall in
    seconds. The first failure surfaces immediately.

    Also refuses anything already tagged by
    :func:`blockrun_llm.client._mark_settled`: SPL USDC has left the wallet, and
    the next model would sign a second transfer for the same call.
    """
    if getattr(exc, _SETTLED_ATTR, False):
        return False
    # PaymentError always carries the gateway reason now (v0.32.0+).
    if isinstance(exc, PaymentError):
        return False
    # Even for "transient" types, sniff the message for a permanent reason.
    if _is_permanent_payment_error(str(exc)):
        return False
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.NetworkError):
        return True
    # 429 is retriable here for the same reason the TypeScript adapter treats it
    # as transient: it means THIS upstream is saturated, and the next model in
    # the chain is a different upstream. Observed live on the free tier — a
    # rate-limited free model returned 429 and the three remaining free models
    # in the ranked chain were never tried. Permanent payment failures and
    # settled calls are refused above, before this line.
    return bool(isinstance(exc, APIError) and exc.status_code in (429, 502, 503, 504, 522, 524))


# Characters safe to interpolate into a single URL path segment. network /
# symbol / market / wallet address all get f-string'd into a paid endpoint
# path; a '/', '..', '?' or '#' would silently re-target the payment-signing
# request. These values often come from LLM output in agent use, so validate
# before building the URL.
_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_path_segment(value: str, field: str) -> str:
    """Return ``value`` if it is a single safe URL path segment, else raise."""
    if not value or not _SAFE_PATH_SEGMENT_RE.match(value):
        raise ValueError(
            f"{field} must contain only letters, digits, '.', '_' or '-' " f"(got {value!r})"
        )
    return value


def _receipt_from_headers(headers: Any) -> str | None:
    """Pull the x402 settlement tx hash from a paid response's headers."""
    if headers is None:
        return None
    return headers.get("x-payment-receipt") or headers.get("X-Payment-Receipt")


def _is_pending_media_job(data: Any) -> bool:
    """A paid POST answered with an accepted job (``202 + poll_url``) rather
    than the finished media."""
    return (
        isinstance(data, dict)
        and bool(data.get("poll_url"))
        and data.get("status") in ("queued", "in_progress")
    )


def _quoted_cost_usd(payment_required: Any) -> float | None:
    """The USD a 402 challenge can cost this wallet, read BEFORE signing.

    The highest amount among the challenge's Solana ``exact`` accepts (the only
    scheme this client registers), so a spend limit checked against it can
    never be exceeded by the accept the signer then picks. ``None`` when the
    challenge has no such accept to read; the caller then checks the signed
    payload's amount before anything is sent.
    """
    amounts: list[int] = []
    for req in getattr(payment_required, "accepts", None) or ():
        network = str(getattr(req, "network", "") or "")
        if getattr(req, "scheme", None) != "exact" or not network.startswith("solana"):
            continue
        raw = getattr(req, "amount", None)
        if raw is None:  # x402 v1 names it max_amount_required
            raw = getattr(req, "max_amount_required", None)
        try:
            amounts.append(int(str(raw)))
        except (TypeError, ValueError):
            return None
    return max(amounts) / 1e6 if amounts else None


def _retry_after_seconds(response: Any, cap: float = 120.0) -> float | None:
    """A response's ``Retry-After`` in seconds (delta-seconds only), capped."""
    raw = retry_after_of(response)
    if raw is None or not str(raw).strip().isdigit():
        return None
    return min(float(str(raw).strip()), cap)


def _assert_same_payment_terms(signed_payload: Any, orig_amount: Any, orig_pay_to: Any) -> None:
    """Guard a mid-poll re-sign: the fresh 402 challenge must charge the same
    amount to the same recipient as the payment originally authorized for this
    job. A gateway (buggy or hostile) that reprices or redirects the re-challenge
    would otherwise extract an unbounded, unrelated payment from the wallet.
    Raises :class:`PaymentError` on any mismatch so no signature is submitted."""
    accepted = signed_payload.accepted
    if str(accepted.amount) != str(orig_amount) or accepted.pay_to != orig_pay_to:
        raise PaymentError(
            "Mid-poll re-sign challenge changed the payment terms "
            f"(amount {orig_amount!r} -> {accepted.amount!r}, "
            f"pay_to {orig_pay_to!r} -> {accepted.pay_to!r}); refusing to "
            "authorize a different payment for the same job."
        )


# The most payment signatures one media job's polls may sign, counting every
# kind: the fallback payment signed when the gateway refuses the ownership
# proof, the keep-fresh re-signs, the re-signs that answer a refused payment
# poll, and the payment(s) that settle a finished clip. Each is a complete SPL
# transfer the gateway could submit, and nothing but the gateway's promise to
# only verify a pending poll's payment stops it being settled; without a count,
# re-signing every MEDIA_RESIGN_FRESH_SECONDS signed ~36 transfers over a 900s
# video budget. 8 matches the TS SDK (Go uses 4): proof polling needs 1 (the
# completion payment) and at most 1 + MEDIA_POLL_MAX_RESIGNS when that payment
# has to be retried, and a job whose proof stays refused gets 7 paid polls
# (8 for a job paid at submit) spread across its budget, at least budget / 8
# apart and the last at its tail, enough to see a finished job without a fresh
# transfer every 25 seconds.
MAX_POLL_SIGNATURES_PER_JOB = 8


class _PollSignatureBudget:
    """Counts and schedules the payment signatures one media job's polls sign.

    Accounting: a payment signed while the job's state is unknown (a fallback
    paid poll, a keep-fresh re-sign, a re-sign answering a refused payment
    poll) is speculative. A job charged on completion (a video) may sign at most
    ``cap - 1`` of those: the last signature is held in reserve for the payment
    that settles a clip a proof poll reported finished (its 402 challenge), so
    spending every speculative slot can never strand a finished, unpaid clip.
    Completion payments may use any slot up to ``cap``. A job paid at submit
    (an image, a track) has no completion payment, so there is nothing to hold
    back: its delivery polls may use the whole cap. After ``cap`` nothing more
    is signed for the job.

    Schedule: the speculative slots left are spread evenly over the time left,
    never closer than ``spacing`` (``max(fresh_seconds, budget / cap)``),
    except that the last one is always kept for the budget's tail,
    ``deadline - interval``, so a job finishing just before the deadline is
    still seen (and, for a video, paid) by a paid poll.
    """

    def __init__(
        self,
        budget_seconds: float,
        fresh_seconds: float,
        *,
        now: float,
        deadline: float,
        interval: float,
        holding_one: bool,
        completion_reserve: bool,
    ) -> None:
        self.cap = MAX_POLL_SIGNATURES_PER_JOB
        self.speculative_slots = self.cap - 1 if completion_reserve else self.cap
        self.spacing = max(fresh_seconds, budget_seconds / self.cap)
        self.final_at = max(now, deadline - interval)
        self.signed = 0
        self.next_due = now
        if holding_one:
            # Polled by payment from the start: the submit's own signature,
            # signed just now, covers the first stretch.
            self._schedule(now)
        # Polled by proof: no payment is held, so the first fallback paid poll
        # may go out as soon as a proof is refused.

    def _schedule(self, now: float) -> None:
        left = self.speculative_slots - self.signed
        if left <= 0:
            self.next_due = float("inf")
            return
        due = now + max(self.spacing, (self.final_at - now) / left)
        if now < self.final_at < due:
            due = self.final_at
        self.next_due = due

    @property
    def speculative_spent(self) -> bool:
        return self.signed >= self.speculative_slots

    def poll_payment_due(self, now: float) -> bool:
        """A scheduled speculative payment (fallback paid poll, keep-fresh
        re-sign) may be signed now."""
        return not self.speculative_spent and now >= self.next_due

    def completion_allowed(self) -> bool:
        return self.signed < self.cap

    def record_poll_payment(self, now: float) -> None:
        self.signed += 1
        self._schedule(now)

    def record_completion_payment(self) -> None:
        self.signed += 1


class SolanaLLMClient:
    """
    BlockRun LLM Client for Solana — pays via Solana USDC x402.

    Connects to sol.blockrun.ai by default.
    """

    SOLANA_API_URL = SOLANA_API_URL

    # Image generation slow-path polling. Models like ``openai/gpt-image-2``
    # or ``openai/dall-e-3`` routinely exceed the gateway's 30s inline window
    # and come back as 202 + ``poll_url`` instead of the finished image. Unlike
    # video, Solana image routes settle at POST (the signed transaction expires
    # with its blockhash long before a slow render ends), so the poll only
    # delivers: a timeout or upstream failure after the 202 has already been
    # charged. Polls re-sign on the media cadence, since the gateway verifies
    # each poll's signature to bind the payer. Most upstreams finish in 1-3 min.
    IMAGE_POLL_INTERVAL_SECONDS = 5.0
    IMAGE_POLL_BUDGET_SECONDS = 300.0

    # Video generation slow-path polling. Video always comes back as
    # 202 + ``poll_url`` and can run far past the 600s x402 authorization
    # window, so the poll loop re-signs a fresh PAYMENT-SIGNATURE (same
    # wallet) when a poll 402s mid-flight. Settlement still only happens on
    # the first completed poll, so a poll-loop timeout = zero spend.
    VIDEO_DEFAULT_MODEL = "xai/grok-imagine-video"
    VIDEO_POLL_INTERVAL_SECONDS = 5.0
    VIDEO_POLL_BUDGET_SECONDS = 900.0
    # Matches Base VideoClient.MAX_POLL_RESIGNS (2) — each re-sign is only used
    # to refresh an expired blockhash, and every fresh signature is validated
    # against the original payment terms before use.
    MEDIA_POLL_MAX_RESIGNS = 2
    # Proactively re-sign the settlement authorization every N seconds during the
    # poll loop so its recent-blockhash never ages out. The gateway settles only
    # when upstream flips to "completed", and slow/flaky-status models (1080p
    # Seedance) can bounce completed<->in_progress for minutes — long enough that
    # a signature made earlier goes stale (blockhash lifetime ~60-90s) before the
    # settling poll lands. 25s keeps every signature comfortably fresh: a payment
    # older than this is not sent on a poll. Re-signs are spaced at
    # max(MEDIA_RESIGN_FRESH_SECONDS, budget / MAX_POLL_SIGNATURES_PER_JOB) and
    # capped per job (see _PollSignatureBudget), so a poll may wait for the next
    # re-sign rather than sign a fresh transfer every 25s.
    MEDIA_RESIGN_FRESH_SECONDS = 25.0

    # Audio jobs (music, speech, sound effects) on the account rail. With a key
    # the first POST is the billed submit, and a track answers 202 + poll_url
    # at once, so the wait happens poll by poll. Mirrors the Base MusicClient.
    AUDIO_POLL_INTERVAL_SECONDS = 5.0
    AUDIO_POLL_BUDGET_SECONDS = 300.0

    # Media generation defaults (mirror the Base MusicClient/SpeechClient).
    MUSIC_DEFAULT_MODEL = "minimax/music-2.5+"
    SPEECH_DEFAULT_MODEL = "elevenlabs/flash-v2.5"
    SOUNDFX_DEFAULT_MODEL = "elevenlabs/sound-effects"

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str = SOLANA_API_URL,
        rpc_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        image_timeout: float = DEFAULT_IMAGE_TIMEOUT,
        search_timeout: float = DEFAULT_SEARCH_TIMEOUT,
        rpc_headers: dict[str, str] | None = None,
        transaction_log: bool | str | os.PathLike[str] | None = None,
        max_cost_per_call: float | None = None,
        max_session_cost: float | None = None,
    ) -> None:
        """Initialise the Solana client.

        ``timeout`` is the baseline (chat) HTTP timeout; ``image_timeout``
        and ``search_timeout`` tune the slower workloads independently —
        mirroring the per-client tuning the Base SDK gets from having
        separate ``LLMClient`` / ``ImageClient`` classes. Every public
        method also takes a per-call ``timeout=`` override that wins over
        all three. The historical single ``timeout=`` keyword still works
        and now governs chat.

        ``rpc_url`` / ``rpc_headers`` fall back to the env vars
        ``SOLANA_RPC_URL`` / ``SOLANA_RPC_HEADERS`` / ``SOLANA_RPC_API_KEY``
        when not passed explicitly (see :func:`_resolve_rpc_config`).
        Default is the public mainnet-beta RPC if nothing is configured —
        fine for low QPS, will 429 under burst load (~10-40 RPS).

        For production traffic point this at Helius / Tatum / QuickNode /
        Triton. Tatum uses header-auth (``x-api-key``), which the upstream
        x402 SDK doesn't pass through — we handle it here via
        :func:`_register_svm_with_headers`.

        ``transaction_log`` mirrors :class:`LLMClient` — opt-in per-call
        log written to a project folder (default ``./log/``) containing
        the request, response, USD cost, and the on-chain settlement
        signature returned by the facilitator.
        """
        # An API key answers the chain question rather than being answered by
        # it: api.blockrun.ai settles from credit, so there is no Solana
        # transfer to sign, no wallet to load, and no reason to require the
        # x402 SDK at all. Checked before the import guard for exactly that
        # reason.
        api_key = resolve_api_key(private_key)
        if not api_key and not _HAS_X402:
            raise ImportError(
                "Solana payment requires the x402 SDK. "
                "Install with: pip install blockrun-llm[solana]"
            )
        from .solana_wallet import load_solana_wallet

        key = (
            None
            if api_key
            else (
                private_key
                or os.environ.get("SOLANA_WALLET_KEY")
                or load_solana_wallet()  # disk: newest ~/.*/solana-wallet.json, else ~/.blockrun/.solana-session
            )
        )
        if not api_key and not key:
            raise missing_credential_error(
                extra="Set SOLANA_WALLET_KEY, or keep a Solana wallet on disk "
                "(~/.<provider>/solana-wallet.json or ~/.blockrun/.solana-session)"
            )
        self.api_key = api_key
        self._private_key = key
        if api_key:
            # A key is answered by api.blockrun.ai, never by sol.blockrun.ai —
            # so the Solana default must not reach the account rail. An
            # api_url the caller actually typed still wins, as it does on
            # every other client.
            override = None if api_url == SOLANA_API_URL else api_url
            self._api_url = api_key_base_url(override)
            validate_api_url(self._api_url)
        else:
            validate_api_url(api_url)
            self._api_url = api_url.rstrip("/")
        # Model pricing cache for smart routing
        self._model_pricing_cache: dict[str, dict[str, float]] | None = None

        # Resolve effective RPC URL + headers (explicit args > env vars > default).
        resolved_url, resolved_headers = _resolve_rpc_config(rpc_url, rpc_headers)
        self._rpc_url = resolved_url
        self._rpc_headers = resolved_headers

        self._timeout = timeout
        self._image_timeout = image_timeout
        self._search_timeout = search_timeout
        # httpx.Client carries the chat baseline as its default; image /
        # search / per-call overrides are applied per request below.
        self._client = httpx.Client(timeout=timeout, headers=auth_headers(api_key))
        self._session_total_usd = 0.0
        # Opt-in spend limits. None (the default) means unlimited, which is the
        # behavior every release before 1.9.0 had: every 402 quote was signed
        # automatically with nothing compared against anything.
        self._max_cost_per_call = resolve_spend_limit(
            max_cost_per_call, "BLOCKRUN_MAX_COST_PER_CALL"
        )
        self._max_session_cost = resolve_spend_limit(max_session_cost, "BLOCKRUN_MAX_SESSION_COST")
        self._session_calls = 0
        self._last_call_cost: float = 0.0
        self._address: str | None = None

        log_dir = _resolve_log_dir(transaction_log)
        self._tx_logger: TransactionLogger | None = (
            TransactionLogger(log_dir) if log_dir is not None else None
        )
        self._last_settlement: dict[str, Any] | None = None
        # Response headers from the most recent raw paid POST — consumed by
        # rpc()/music()/speech() to surface the settlement receipt + gateway
        # metadata the shared JSON-only helper would otherwise drop. Read it
        # immediately after the helper returns (no intervening await).
        self._last_raw_headers: httpx.Headers | None = None
        # (challenge, signed payload) of the most recent raw paid POST: music
        # polls a slow track against the terms it paid. Held per thread / per
        # asyncio task (see the property), never on the shared client.
        self._raw_payment_var: ContextVar[tuple[Any, Any] | None] = ContextVar(
            f"blockrun_raw_payment_{id(self)}", default=None
        )

        # The wallet's ed25519 key, for signing poll ownership proofs
        # (poll_auth.py). None on the account rail and for a signer that does
        # not expose one; those polls keep the payment-signature path.
        self._poll_keypair: Any = None

        # Account calls need neither an x402 client nor a local signer. Keep
        # all shared request/receipt state above this branch initialized.
        if api_key:
            self._x402_client = None
            self._payment_lock = threading.Lock()
            return

        # Initialize x402 SDK client for Solana payment signing.
        self._x402_client = x402ClientSync()
        try:
            signer = _create_signer(self._private_key)
        except Exception as e:
            # Parity with the Base client, which validates the resolved key up
            # front: turn a malformed key (incl. one auto-loaded from disk) into
            # a clean error instead of a raw base58/solders exception.
            raise ValueError(
                "Invalid Solana private key (expected a base58-encoded keypair " "or 32-byte seed)."
            ) from e
        _register_svm_with_headers(self._x402_client, signer, resolved_url, resolved_headers)
        self._poll_keypair = poll_keypair_of(signer)
        # x402ClientSync is NOT thread-safe: concurrent payment signing on one
        # shared client races on nonce/authorization state. This lock serializes
        # just the (fast) signing step so a single client can be shared across
        # threads — see _sign_payment.
        self._payment_lock = threading.Lock()

    @property
    def _last_raw_payment(self) -> tuple[Any, Any] | None:
        """(challenge, signed payload) of the raw paid POST made by THIS thread
        or asyncio task. A shared client's concurrent music calls must never
        poll (or fall back to paying) against another call's challenge."""
        return self._raw_payment_var.get()

    @_last_raw_payment.setter
    def _last_raw_payment(self, value: tuple[Any, Any] | None) -> None:
        self._raw_payment_var.set(value)

    def _sign_payment(self, payment_required: Any) -> Any:
        """Thread-safe wrapper around ``x402_client.create_payment_payload``.

        Without this, sharing one ``SolanaLLMClient`` across threads (e.g. a
        ThreadPoolExecutor issuing many concurrent paid requests from one wallet)
        produces gateway rejections under load — ``authorization already used``
        (duplicate replay nonce) and ``invalid_exact_svm_payload_amount_mismatch``
        — because the underlying x402 client's nonce/auth state is mutated
        concurrently. Serializing only this brief signing critical section fixes
        it while the upstream streaming continues to run fully concurrently.
        """
        with self._payment_lock:
            return self._x402_client.create_payment_payload(payment_required)

    def _capture_settlement(self, response: httpx.Response) -> dict[str, Any] | None:
        """Decode the x402 settlement header on a Solana paid response.

        Solana facilitators put the on-chain transaction signature in the
        same ``PAYMENT-RESPONSE`` header EVM does — different chain id, same
        wire format. ``None`` when no header is returned.

        Absence does NOT mean the call was free: this gateway's paid chat
        path settles in parallel with the upstream call and re-raises at
        once, so a charged-but-failed request answers before settlement
        lands. See ``paid_request_error_prefix``.
        """
        header = read_settlement_header(response.headers)
        settlement = decode_settlement_header(header)
        self._last_settlement = settlement
        return settlement

    def _attach_receipt(self, data: Any) -> None:
        """Inject the settlement tx hash from the most recent paid POST into a
        raw response dict under ``txHash`` (mirrors the Base Music/Speech
        clients). No-op on free responses (no receipt header)."""
        tx_hash = _receipt_from_headers(self._last_raw_headers)
        if tx_hash and isinstance(data, dict) and not data.get("txHash"):
            data["txHash"] = tx_hash

    @property
    def payment_mode(self) -> str:
        """Which rail this client pays on: ``"apikey"`` or ``"wallet"``.

        Worth checking once at startup when both a key and a wallet are
        configured in the environment: it is the difference between
        spending credit and spending USDC."""
        return payment_mode(self)

    def get_wallet_address(self) -> str:
        # No address on the account rail: payment comes from prepaid
        # credit, so there is nothing to return but the empty string.
        if self.api_key:
            return ""
        if not self._address:
            self._address = get_solana_public_key(self._private_key)
        return self._address

    def is_solana(self) -> bool:
        return "sol.blockrun.ai" in self._api_url

    def get_balance(self) -> float:
        # Returning 0 would be the worst available answer: it is
        # indistinguishable from an empty wallet, and an agent gating on it
        # would stop calling a well-funded account.
        if self.api_key:
            raise wallet_only("get_balance")
        """Get USDC balance on Solana (matches LLMClient.get_balance() API)."""
        from .solana_wallet import get_solana_usdc_balance

        return get_solana_usdc_balance(self.get_wallet_address(), rpc_url=self._rpc_url)

    def get_spending(self) -> dict[str, Any]:
        return {"total_usd": self._session_total_usd, "calls": self._session_calls}

    def _billing_meta(self) -> dict[str, str | None]:
        """Billing metadata for cost-log entries."""
        return {
            "wallet": self.get_wallet_address(),
            "network": "solana-mainnet" if self.is_solana() else "solana-other",
            "client_kind": type(self).__name__,
        }

    def _log_transaction(
        self,
        endpoint: str,
        body: dict[str, Any],
        response: Any,
        cost_usd: float,
    ) -> None:
        """Append one row to the project-local transaction log when the
        sync Solana client is constructed with ``transaction_log=…``.

        Consumes ``self._last_settlement`` so the on-chain Solana signature
        captured from the paid retry is written exactly once per call."""
        logger = self._tx_logger
        if logger is None:
            return
        settlement = self._last_settlement
        self._last_settlement = None
        try:
            logger.log(
                endpoint=endpoint,
                request=body,
                response=response,
                cost_usd=cost_usd,
                model=(body.get("model") if isinstance(body, dict) else None),
                wallet=self.get_wallet_address(),
                network="solana-mainnet" if self.is_solana() else "solana-other",
                client_kind=type(self).__name__,
                settlement=settlement,
            )
        except Exception:
            pass

    def _get_model_pricing(self) -> dict[str, dict[str, float]]:
        """Model pricing for smart routing (cached for the client's lifetime)."""
        if self._model_pricing_cache is not None:
            return self._model_pricing_cache
        pricing = build_model_pricing(self.list_models())
        self._model_pricing_cache = pricing
        return pricing

    def route(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        routing_profile: RoutingProfile = "auto",
        requires_structured_output: bool = False,
    ) -> RoutingDecision:
        """Inspect a Solana routing decision without making or paying for a call.

        Identical routing to the Base client — same Router Core engine, same
        catalog — with the Solana x402 minimum applied to the cost estimate.
        """
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=requires_structured_output,
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        return RoutingDecision(**decision)

    def smart_chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        routing_profile: RoutingProfile = "auto",
        timeout: float | None = None,
    ) -> SmartChatResponse:
        """Smart chat with automatic model routing, paid on Solana.

        Uses BlockRun's Router Core portfolio strategy — the same engine the
        Base client, the TypeScript SDK and the gateway run. Routing is local
        (<1ms, no extra model call); only the payment leg differs by chain.

        Example:
            result = client.smart_chat("What is 2+2?")
            print(result.model)            # 'google/gemini-3.6-flash'
            print(result.routing.method)   # 'portfolio'
        """
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        response = self.chat(
            decision["model"],
            prompt,
            system=system,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            temperature=temperature,
            timeout=timeout,
            fallback_models=decision.get("fallbacks") or None,
        )
        return SmartChatResponse(
            response=response,
            model=decision["model"],
            routing=RoutingDecision(**decision),
        )

    def smart_chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        routing_profile: RoutingProfile = "auto",
    ) -> SmartChatCompletionResponse:
        """Smart routing for a full message list, paid on Solana.

        Tools, tool_choice and response_format are part of the routing
        decision, and capacity is checked against the whole transcript — see
        :meth:`blockrun_llm.LLMClient.smart_chat_completion`.
        """
        view = routing_text(messages)
        decision = route_with_catalog(
            view["prompt"],
            view["system_prompt"],
            max_tokens or DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=response_format is not None,
            tools=tools,
            tool_choice=tool_choice,
            conversation_chars=view["conversation_chars"],
            has_vision=view["has_vision"],
            search=requests_search(search, search_parameters or None, tools),
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        response = self.chat_completion(
            decision["model"],
            messages,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            temperature=temperature,
            top_p=top_p,
            search=search,
            search_parameters=search_parameters,
            tools=tools,
            tool_choice=tool_choice,
            timeout=timeout,
            response_format=response_format,
            stop=stop,
            # An explicit caller-supplied chain wins over the routed one.
            fallback_models=fallback_models or decision.get("fallbacks") or None,
        )
        return SmartChatCompletionResponse(
            response=response,
            model=decision["model"],
            routing=RoutingDecision(**decision),
        )

    def chat(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        search: bool = False,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
    ) -> str:
        """Simple 1-line chat."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        result = self.chat_completion(
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            search=search,
            timeout=timeout,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models,
        )
        return result.choices[0].message.content or ""

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
    ) -> ChatResponse:
        """Full chat completion (OpenAI-compatible).

        Supports OpenAI-style function calling via ``tools`` /
        ``tool_choice`` — the BlockRun gateway forwards them to the
        upstream model unchanged (Base and Solana use the same backend
        schema; the only chain difference is the payment leg).

        ``timeout`` overrides the per-call HTTP timeout (defaults to the
        client's chat baseline, ``DEFAULT_CHAT_TIMEOUT``). Raise it for
        large ``max_tokens`` runs against slow models.
        """
        # `blockrun/auto` | `blockrun/eco` | `blockrun/premium` are routing
        # profiles rather than models — hand the turn to the routed path.
        virtual_profile = routing_profile_for_model(model)
        if virtual_profile is not None:
            return self.smart_chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                search=search,
                search_parameters=search_parameters,
                tools=tools,
                tool_choice=tool_choice,
                timeout=timeout,
                response_format=response_format,
                stop=stop,
                fallback_models=fallback_models,
                routing_profile=virtual_profile,  # type: ignore[arg-type]
            ).response

        validate_max_tokens(max_tokens)
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        require_search_model(
            [model, *(fallback_models or [])], search, search_parameters or None, tools
        )
        if search_parameters:
            body["search_parameters"] = search_parameters
        elif search:
            body["search_parameters"] = {"mode": "on"}
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Walk [model, *fallback_models] on retriable errors (timeouts, 5xx,
        # network) exactly as the streaming path and the Base client do. A
        # settled payment is never retried — _should_fallback_solana refuses
        # anything tagged as settled, so the next model cannot sign a second
        # transfer for the same call.
        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None
        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            try:
                return self._request_with_payment("/v1/chat/completions", body, timeout=timeout)
            except Exception as exc:
                if not _should_fallback_solana(exc) or i + 1 >= len(attempts):
                    raise
                last_exc = exc
                sys.stderr.write(
                    f"[blockrun_llm] solana {attempt_model} -> {attempts[i + 1]} "
                    f"({type(exc).__name__}: {str(exc)[:80]})\n"
                )
        assert last_exc is not None
        raise last_exc

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def list_models(self) -> list[dict[str, Any]]:
        resp = self._client.get(f"{self._api_url}/v1/models")
        resp.raise_for_status()
        return resp.json().get("data", [])

    @staticmethod
    def _extract_payment_header(response: httpx.Response) -> str | None:
        """Extract x402 payment header from a 402 response (header or body)."""
        payment_header = response.headers.get("payment-required")
        if not payment_header:
            try:
                import base64
                import json

                resp_body = response.json()
                if resp_body.get("accepts") or resp_body.get("x402Version"):
                    payment_header = base64.b64encode(json.dumps(resp_body).encode()).decode()
            except Exception:
                pass
        return payment_header

    # ------------------------------------------------------------------
    # Streaming (SSE) chat completions
    # ------------------------------------------------------------------

    # Retry policy mirrors LLMClient. ``1 + len(_STREAM_5XX_BACKOFFS)`` tries
    # per phase (probe / paid-retry), exponential backoff in seconds.
    _STREAM_5XX_STATUSES = (500, 502, 503, 504)
    _STREAM_5XX_BACKOFFS = (1.0, 2.0, 4.0)

    # Whole-request payment retry: on a PRE-BROADCAST payment rejection
    # (concurrent single-wallet replay-nonce / underpaid amount binding /
    # verify-phase flake), re-run the ENTIRE paid request — fresh 402 probe +
    # fresh signature (new nonce, correct amount, current blockhash) — but only
    # before the first chunk is yielded. This is what gets concurrent load to
    # ~100% success; the per-call signing lock alone can't recover a transient
    # or amount failure once it has happened.
    #
    # A settlement failure is NEVER retried (see _is_safe_resign_error), so no
    # attempt here can pay twice: every retried rejection is one the gateway
    # refused before broadcasting.
    _MAX_PAYMENT_RETRIES = 4
    _PAYMENT_RETRY_BACKOFFS = (0.25, 0.5, 1.0, 2.0)

    def chat_completion_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        timeout: float | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """
        Stream a chat completion via Server-Sent Events, paid in Solana USDC
        via x402. Mirrors :meth:`LLMClient.chat_completion_stream` semantics:

        - Yields one :class:`ChatCompletionChunk` per ``data:`` line until
          the upstream emits ``data: [DONE]``.
        - Free models stream on the first request; paid models do the
          402 → sign locally with the SVM signer → retry with
          ``PAYMENT-SIGNATURE`` dance before the first chunk.
        - 5xx upstream errors are retried in-band with exponential
          backoff (1s / 2s / 4s).
        - ``fallback_models`` walks the chain on retriable errors, but
          only **before** the first chunk has been yielded (mid-stream
          fallback would concatenate two distinct responses).
        - ``tools`` / ``tool_choice`` work the same as on Base — the
          gateway forwards them to the upstream model regardless of
          chain.

        Note: ``search_parameters`` is rejected by the BlockRun gateway in
        stream mode (HTTP 400). Codex / GPT-5.4-Pro also can't stream.
        """
        validate_max_tokens(max_tokens)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        require_search_model(
            [model, *(fallback_models or [])], search, search_parameters or None, tools
        )
        if search_parameters:
            body["search_parameters"] = search_parameters
        elif search:
            body["search_parameters"] = {"mode": "on"}
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None

        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            inner = self._stream_with_payment("/v1/chat/completions", body, timeout=timeout)
            chunks_yielded = 0
            try:
                for chunk in inner:
                    chunks_yielded += 1
                    yield chunk
                return  # finished cleanly
            except Exception as exc:
                if chunks_yielded > 0:
                    raise  # mid-stream — can't fall back
                if not _should_fallback_solana(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] solana stream {attempt_model} -> "
                        f"{next_model} ({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
        assert last_exc is not None
        raise last_exc

    def _stream_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """Whole-request payment-retry wrapper around :meth:`_stream_once`.

        Re-runs the entire paid request (fresh 402 probe + fresh signature) on a
        PRE-BROADCAST payment rejection (:func:`_is_safe_resign_error`), but only
        before the first chunk is yielded — once the 200 stream starts,
        :meth:`_stream_once` returns without raising, so output is never
        replayed. A settlement failure is terminal. See _MAX_PAYMENT_RETRIES.
        """
        import time

        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            yielded = 0
            try:
                for chunk in self._stream_once(endpoint, body, timeout=timeout):
                    yielded += 1
                    yield chunk
                return
            except PaymentError as exc:
                if (
                    yielded > 0
                    or not _is_safe_resign_error(exc)
                    or payment_attempt >= self._MAX_PAYMENT_RETRIES
                ):
                    raise
                time.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

    def _stream_once(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """402 → sign (SVM) → retry → SSE iter. Same shape as the Base
        :meth:`LLMClient._stream_with_payment`; differs only in the
        signing path (we go through the x402 SDK's SVM client)."""
        url = f"{self._api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        backoffs = self._STREAM_5XX_BACKOFFS

        # ----- Phase 1: probe (no payment header) -----
        payment_headers: dict[str, str] | None = None
        cost_usd = 0.0

        for attempt in range(len(backoffs) + 1):
            with self._client.stream(
                "POST", url, json=body, headers=req_headers, timeout=eff_timeout
            ) as resp1:
                if resp1.status_code == 200:
                    # Free model — stream directly.
                    yield from self._iter_sse_chunks(resp1)
                    return
                resp1.read()
                if resp1.status_code == 402:
                    # Account rail: a 402 is the account being out of credit, not a
                    # challenge to sign. Nothing here can sign, so say so plainly.
                    raise_for_api_key_402(resp1, self.api_key)
                    payment_headers, cost_usd = self._sign_payment_from_response(resp1)
                    break
                # Account rail: this request carried the key and was the billed one,
                # so a 5xx is never replayed (it could bill twice). Only the wallet
                # rail's unsigned probe reaches the retry below.
                raise_for_api_key_5xx(resp1, self.api_key)
                if resp1.status_code in self._STREAM_5XX_STATUSES and attempt < len(backoffs):
                    import time

                    time.sleep(backoffs[attempt])
                    continue
                self._raise_stream_error(resp1, after_payment=False)
        else:
            raise APIError("solana stream probe exhausted retries", 0, None)

        # ----- Phase 2: stream with PAYMENT-SIGNATURE -----
        assert payment_headers is not None
        first_5xx: httpx.Response | None = None
        try:
            for attempt in range(len(backoffs) + 1):
                with self._client.stream(
                    "POST", url, json=body, headers=payment_headers, timeout=eff_timeout
                ) as resp2:
                    if resp2.status_code == 200:
                        if cost_usd > 0:
                            # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
                            # no money moved, so book $0, not the quote.
                            cost_usd = booked_cost_usd(resp2.headers, cost_usd)
                            self._session_calls += 1
                            self._session_total_usd += cost_usd
                            self._last_call_cost = cost_usd
                            self._capture_settlement(resp2)
                        yield from self._iter_and_archive(resp2, body, cost_usd)
                        return
                    resp2.read()
                    if resp2.status_code == 402:
                        # Account rail: a 402 is the account being out of credit, not a
                        # challenge to sign. Nothing here can sign, so say so plainly.
                        raise_for_api_key_402(resp2, self.api_key)
                        raise _refused_after_paid_5xx(resp2, first_5xx)
                    if (
                        resp2.status_code in self._STREAM_5XX_STATUSES
                        and attempt < len(backoffs)
                        and not _paid_5xx_reports_payment(resp2)
                    ):
                        if first_5xx is None:
                            first_5xx = resp2
                        import time

                        time.sleep(backoffs[attempt])
                        continue
                    self._raise_stream_error(resp2, after_payment=True)

        except (httpx.HTTPError, APIError) as exc:
            # Signed above; SPL USDC is gone. Do not let the fallback
            # chain buy a retry on the next model. Re-raise bare so the
            # traceback and __context__ survive.
            _mark_settled(exc)
            raise

    def _iter_and_archive(
        self,
        response: httpx.Response,
        body: dict[str, Any],
        cost_usd: float,
    ) -> Iterator[ChatCompletionChunk]:
        """Yield SSE chunks; on stream completion, archive the assembled
        response to ``~/.blockrun/data/`` and append a row to
        ``~/.blockrun/cost_log.jsonl``. Paid streaming calls now show up
        in the same audit trail as non-stream paid calls.

        ``cost_usd == 0`` skips the archive (free models / unauth probe)."""
        assembled_id: str | None = None
        assembled_model: str | None = None
        assembled_created: int = 0
        content_parts: list[str] = []
        finish_reason: str | None = None
        usage_dict: dict[str, Any] | None = None

        failure: StreamError | None = None
        try:
            for chunk in self._iter_sse_chunks(response):
                if chunk.choices:
                    choice = chunk.choices[0]
                    content = stream_choice_content(choice)
                    if content:
                        content_parts.append(content)
                    fr = stream_choice_finish_reason(choice)
                    if fr:
                        finish_reason = fr
                if assembled_id is None:
                    _id, _model, _created = chunk_meta(chunk)
                    if _id:
                        assembled_id = _id
                        assembled_model = _model
                        assembled_created = _created
                _usage = chunk_usage_dict(chunk)
                if _usage is not None:
                    usage_dict = _usage
                # Race-free per-call x402 charge — see LLMClient._iter_and_archive.
                chunk.cost_usd = cost_usd
                yield chunk
        except StreamError as exc:
            # Archive what was paid for, then raise: the ledger row must not
            # depend on the stream having succeeded.
            failure = exc
            finish_reason = "error"

        if cost_usd > 0:
            from .cache import save_to_cache

            response_data: dict[str, Any] = {
                "id": assembled_id or "stream",
                "object": "chat.completion",
                "created": assembled_created or int(__import__("time").time()),
                "model": assembled_model or body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "".join(content_parts),
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "stream": True,
            }
            if usage_dict:
                response_data["usage"] = usage_dict
            if failure is not None:
                response_data["error"] = {
                    "message": str(failure),
                    "code": failure.code,
                    "type": failure.error_type,
                }
            try:
                save_to_cache(
                    "/v1/chat/completions",
                    body,
                    response_data,
                    cost_usd=cost_usd,
                    **self._billing_meta(),
                )
            except Exception:
                pass
            self._log_transaction("/v1/chat/completions", body, response_data, cost_usd)

        if failure is not None:
            failure.partial_content = "".join(content_parts)
            failure.cost_usd = cost_usd
            raise failure

    @staticmethod
    def _iter_sse_chunks(response: httpx.Response) -> Iterator[ChatCompletionChunk]:
        """OpenAI-format SSE parser. ``data: <json>\\n\\n`` lines, terminated
        by ``data: [DONE]``. Malformed chunks are skipped, not raised."""
        for raw_line in response.iter_lines():
            if not raw_line or not raw_line.startswith("data: "):
                continue
            payload = raw_line[6:].strip()
            if payload == "[DONE]":
                return
            try:
                chunk_dict = _json.loads(payload)
            except Exception:
                continue
            # The gateway's mid-stream failure frame: raise, never yield it as
            # model output (see StreamError).
            failure = stream_failure(chunk_dict)
            if failure is not None:
                raise failure
            try:
                yield ChatCompletionChunk(**chunk_dict)
            except Exception:
                yield ChatCompletionChunk.model_construct(**chunk_dict)

    def _sign_payment_from_response(
        self,
        response: httpx.Response,
    ) -> tuple[dict[str, str], float]:
        """Extract a 402 response's payment requirements, sign locally with
        the SVM x402 client, return ``(headers_with_PAYMENT_SIGNATURE,
        cost_usd)``. Mirrors the inline logic in
        :meth:`_handle_payment_and_retry` but returns headers instead of
        making the retry POST itself — lets the streaming path open an
        SSE connection for the retry."""
        payment_header = self._extract_payment_header(response)
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        payment_required = decode_payment_required_header(payment_header)
        payment_payload = self._sign_payment(payment_required)
        # Before the paid request goes out. Signing alone moves nothing; the
        # gateway submitting the signed authorization does, so refusing here
        # means nothing settles.
        _enforce_spend_limits(self, float(payment_payload.accepted.amount) / 1e6)
        encoded_payment = encode_payment_signature_header(payment_payload)

        cost_usd = float(payment_payload.accepted.amount) / 1e6

        return (
            {
                "Content-Type": "application/json",
                "User-Agent": _get_user_agent(),
                "PAYMENT-SIGNATURE": encoded_payment,
            },
            cost_usd,
        )

    @staticmethod
    def _raise_stream_error(response: httpx.Response, *, after_payment: bool) -> None:
        try:
            error_body = response.json()
        except Exception:
            error_body = {"error": "Stream request failed"}
        prefix = paid_request_error_prefix(response.headers) if after_payment else "API error"
        raise APIError(
            f"{prefix}: {response.status_code}",
            response.status_code,
            sanitize_error_response(error_body),
            retry_after=retry_after_of(response),
        )

    def _request_with_payment(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> ChatResponse:
        """Whole-request payment-retry wrapper around :meth:`_request_once`.

        Re-runs the entire paid request (fresh 402 probe + fresh signature) on a
        PRE-BROADCAST payment rejection — concurrent replay-nonce, underpaid
        amount binding, or a verify-phase flake — so a shared client under
        concurrent load reaches ~100%. Settlement failures are terminal: settle
        may already have broadcast, so re-signing could pay twice for one
        request. See :func:`_is_safe_resign_error` and _MAX_PAYMENT_RETRIES.
        """
        import time

        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return self._request_once(endpoint, body, timeout=timeout)
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                time.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    def _request_once(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> ChatResponse:
        url = f"{self._api_url}{endpoint}"
        headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            # Past this point the SPL USDC transfer has been signed. Tag
            # anything that escapes so no fallback chain can buy a retry.
            try:
                return self._handle_payment_and_retry(url, body, response, timeout=eff_timeout)
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )

        return ChatResponse(**response.json())

    def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
        timeout: float | None = None,
    ) -> ChatResponse:
        eff_timeout = timeout if timeout is not None else self._timeout
        payment_header = self._extract_payment_header(response)
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        # Use x402 SDK to decode 402 response and create signed payment
        payment_required = decode_payment_required_header(payment_header)
        payment_payload = self._sign_payment(payment_required)
        # Before the paid request goes out. Signing alone moves nothing; the
        # gateway submitting the signed authorization does, so refusing here
        # means nothing settles.
        _enforce_spend_limits(self, float(payment_payload.accepted.amount) / 1e6, body.get("model"))
        encoded_payment = encode_payment_signature_header(payment_payload)

        payment_headers = {
            "Content-Type": "application/json",
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": encoded_payment,
        }

        # Retry with payment, with one automatic retry on 502/503
        retry_response = self._client.post(
            url, json=body, headers=payment_headers, timeout=eff_timeout
        )
        # Re-send the SAME signature once; see _refused_after_paid_5xx.
        first_5xx: httpx.Response | None = None
        if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
            retry_response
        ):
            first_5xx = retry_response
            import time

            time.sleep(1)
            retry_response = self._client.post(
                url, json=body, headers=payment_headers, timeout=eff_timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _refused_after_paid_5xx(retry_response, first_5xx)

        if not retry_response.is_success:
            try:
                error_body = retry_response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                retry_response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(retry_response),
            )

        cost_usd = float(payment_payload.accepted.amount) / 1e6
        # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
        # no money moved, so book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        # Save full response locally
        response_data = retry_response.json()
        from .cache import save_to_cache

        save_to_cache(
            "/v1/chat/completions",
            body,
            response_data,
            cost_usd=cost_usd,
            **self._billing_meta(),
        )
        self._log_transaction("/v1/chat/completions", body, response_data, cost_usd)

        return ChatResponse(**response_data)

    def _request_with_payment_raw(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        """Bounded fresh-signature retry wrapper for raw POST endpoints."""
        import time

        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return self._request_with_payment_raw_once(endpoint, body, timeout=timeout)
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                time.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    def _request_with_payment_raw_once(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        """Make a request with Solana x402 payment, returning raw JSON."""
        from .cache import get_cached, save_to_cache

        # Before the cache check: a cached answer must not inherit a prior
        # call's paid challenge (music would poll, or fall back to paying,
        # against it).
        self._last_raw_payment = None

        # Check cache first — don't pay twice for same data
        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        # Reset per-call receipt headers; only a paid retry repopulates them, so
        # a free/cached model can't inherit a prior call's settlement receipt.
        self._last_raw_headers = None

        url = f"{self._api_url}{endpoint}"
        headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            # Past this point the SPL USDC transfer has been signed. Tag
            # anything that escapes so no fallback chain can buy a retry.
            try:
                result = self._handle_payment_and_retry_raw(
                    url, body, response, timeout=eff_timeout
                )
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise
            save_to_cache(
                endpoint,
                body,
                result,
                cost_usd=self._last_call_cost,
                **self._billing_meta(),
            )
            self._log_transaction(endpoint, body, result, self._last_call_cost)
            return result

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )

        return response.json()

    def _handle_payment_and_retry_raw(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Handle 402 for raw endpoints with Solana payment."""
        eff_timeout = timeout if timeout is not None else self._timeout
        payment_header = self._extract_payment_header(response)
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        # Use x402 SDK to decode 402 response and create signed payment
        payment_required = decode_payment_required_header(payment_header)
        payment_payload = self._sign_payment(payment_required)
        # Before the paid request goes out. Signing alone moves nothing; the
        # gateway submitting the signed authorization does, so refusing here
        # means nothing settles.
        _enforce_spend_limits(self, float(payment_payload.accepted.amount) / 1e6, body.get("model"))
        encoded_payment = encode_payment_signature_header(payment_payload)
        self._last_raw_payment = (payment_required, payment_payload)

        payment_headers = {
            "Content-Type": "application/json",
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": encoded_payment,
        }

        # Retry with payment, with one automatic retry on 502/503
        retry_response = self._client.post(
            url, json=body, headers=payment_headers, timeout=eff_timeout
        )
        # Re-send the SAME signature once; see _refused_after_paid_5xx.
        first_5xx: httpx.Response | None = None
        if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
            retry_response
        ):
            first_5xx = retry_response
            import time

            time.sleep(1)
            retry_response = self._client.post(
                url, json=body, headers=payment_headers, timeout=eff_timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _refused_after_paid_5xx(retry_response, first_5xx)

        if not retry_response.is_success:
            try:
                error_body = retry_response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                retry_response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(retry_response),
            )

        cost_usd = float(payment_payload.accepted.amount) / 1e6
        # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
        # no money moved, so book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)
        self._last_raw_headers = retry_response.headers

        return retry_response.json()

    def _get_with_payment_raw(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Bounded fresh-signature retry wrapper for raw GET endpoints."""
        import time

        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return self._get_with_payment_raw_once(endpoint, params=params, timeout=timeout)
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                time.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    def _get_with_payment_raw_once(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """GET with Solana x402 payment, returning raw JSON."""
        from .cache import get_cached, save_to_cache

        cache_key_body = params or {}
        cached = get_cached(endpoint, cache_key_body)
        if cached is not None:
            return cached

        url = f"{self._api_url}{endpoint}"
        headers = {"User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = self._client.get(url, params=params, headers=headers, timeout=eff_timeout)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.get(url, params=params, headers=headers, timeout=eff_timeout)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            result = self._handle_get_payment_and_retry(url, params, response, timeout=eff_timeout)
            save_to_cache(
                endpoint,
                cache_key_body,
                result,
                cost_usd=self._last_call_cost,
                **self._billing_meta(),
            )
            self._log_transaction(endpoint, cache_key_body, result, self._last_call_cost)
            return result

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )

        return response.json()

    def _handle_get_payment_and_retry(
        self,
        url: str,
        params: dict[str, Any] | None,
        response: httpx.Response,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Handle 402 for GET endpoints with Solana payment."""
        eff_timeout = timeout if timeout is not None else self._timeout
        payment_header = self._extract_payment_header(response)
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        payment_required = decode_payment_required_header(payment_header)
        payment_payload = self._sign_payment(payment_required)
        # Before the paid request goes out. Signing alone moves nothing; the
        # gateway submitting the signed authorization does, so refusing here
        # means nothing settles.
        _enforce_spend_limits(self, float(payment_payload.accepted.amount) / 1e6)
        encoded_payment = encode_payment_signature_header(payment_payload)

        payment_headers = {
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": encoded_payment,
        }

        retry_response = self._client.get(
            url, params=params, headers=payment_headers, timeout=eff_timeout
        )
        # Re-send the SAME signature once; see _refused_after_paid_5xx.
        first_5xx: httpx.Response | None = None
        if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
            retry_response
        ):
            first_5xx = retry_response
            import time

            time.sleep(1)
            retry_response = self._client.get(
                url, params=params, headers=payment_headers, timeout=eff_timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _refused_after_paid_5xx(retry_response, first_5xx)

        if not retry_response.is_success:
            try:
                error_body = retry_response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                retry_response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(retry_response),
            )

        cost_usd = float(payment_payload.accepted.amount) / 1e6
        # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
        # no money moved, so book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)
        self._last_raw_headers = retry_response.headers

        return retry_response.json()

    def _absolute_url(self, url: str, job_id: str | None = None) -> str:
        """Resolve a server-supplied relative ``poll_url`` against the API host.

        Poll URLs come back as ``/api/v1/images/generations/<id>``; our
        configured ``api_url`` already includes the trailing ``/api`` so
        we strip it once to avoid ``/api/api/...``.
        """
        if self.api_key:
            # api.blockrun.ai serves these routes at /v1/... and answers
            # /api/v1/... with wrong_host, so the gateway-minted prefix has to
            # come off. Shared with the Base clients, which also pins the
            # Authorization header to the gateway's own origin; a refusal is
            # an APIError (still a ValueError) naming the accepted job.
            return absolute_poll_url(url, self._api_url, self.api_key, job_id)
        base = self._api_url.removesuffix("/api")
        if url.startswith(("http://", "https://")):
            # The poll loop sends (and re-signs) the wallet's PAYMENT-SIGNATURE
            # against this URL, so an absolute poll_url is pinned to the API
            # host+scheme — a gateway response pointing it elsewhere would leak
            # the signed payment off-host.
            poll, api = httpx.URL(url), httpx.URL(base)
            if (poll.scheme, poll.host) != (api.scheme, api.host):
                raise APIError(
                    "Refusing an absolute poll_url on a different host/scheme than "
                    f"the API ({poll.scheme}://{poll.host} != {api.scheme}://{api.host}); "
                    "the signed payment header must not be sent off-host.",
                    502,
                    {"poll_url": url},
                )
            return url
        return f"{base}{url}"

    def _request_image_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
        *,
        poll_budget_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
        max_resigns: int = 0,
        label: str = "Image",
        settled_at_submit: bool = False,
    ) -> dict[str, Any]:
        """Sign + submit + poll wrapper for async media generation.

        Shared by :meth:`image` (5-min budget, ``settled_at_submit`` — Solana
        image routes settle at POST) and :meth:`video` (15-min budget, settles
        on the completed poll), and by the account-rail audio calls via
        :meth:`_request_audio_with_payment`. Both re-sign mid-poll so a
        signature never outlives its blockhash. ``poll_budget_seconds`` /
        ``poll_interval_seconds`` default to the image constants; ``label``
        only tunes error text.

        Why this exists instead of reusing ``_request_with_payment_raw``:
        the gateway falls back to an async ``202 + poll_url`` flow when a
        model exceeds the 30s inline window (gpt-image-2, dall-e-3, slow
        nano-banana-pro 4K, etc.). The raw helper treats 202 as success and
        feeds the job-stub JSON to ``ImageResponse(**data)``, which then
        raises a Pydantic validation error because the ``data`` field
        isn't populated until the upstream finishes.

        Flow:

        1. Probe POST → expect 402 (payment required) from the gateway.
        2. Sign the x402 SVM payload locally; resubmit with PAYMENT-SIGNATURE.
        3. Fast path: 200 with the finished image → settle inline.
        4. Slow path: 202 with ``{id, poll_url, status: queued}`` → loop
           GET poll_url with the PAYMENT-SIGNATURE until status = ``completed``.
           If a poll 402s (settlement failed, e.g. stale blockhash), re-GET
           poll_url for a fresh challenge and re-sign (up to ``max_resigns``).
           Settlement happens on the first completed poll; giving up before
           then costs the caller nothing.

        Returns the raw response JSON from the final completed response.
        """
        import time as _time

        from .cache import get_cached, save_to_cache

        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        url = f"{self._api_url}{endpoint}"
        probe_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._image_timeout

        # Step 1: probe — expect 402 unless the model is free or cached upstream.
        probe = self._client.post(url, json=body, headers=probe_headers, timeout=eff_timeout)
        # Not on the account rail: there the first POST is the billed submit
        # (the key IS the payment), and a 502 can arrive after the charge, so
        # replaying it could bill the job twice; it raises instead, saying so.
        # Mirrors the Base VideoClient.
        raise_for_api_key_5xx(probe, self.api_key)
        if probe.status_code in (502, 503) and not self.api_key:
            _time.sleep(1)
            probe = self._client.post(url, json=body, headers=probe_headers, timeout=eff_timeout)

        # Account rail: a 402 here is "out of credit", not a challenge to sign.
        # Checked before the x402 branch below, which has no signer to reach for
        # and, without the optional SDK installed, no decoder either.
        raise_for_api_key_402(probe, self.api_key)

        # Account rail: the probe carried the API key, so a 202 here is the
        # accepted (and already billed) job, not a free/cached answer. Handing
        # its {id, poll_url, status} stub back as the result crashed the caller
        # (VideoResponse validation) after the charge, with no job id surfaced.
        # Poll it like the wallet rail does, minus the signature.
        account_job = bool(self.api_key) and probe.status_code == 202

        if probe.status_code != 402 and not account_job:
            if not probe.is_success:
                try:
                    error_body = probe.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} request: HTTP {probe.status_code}",
                    probe.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(probe),
                )
            # Free / cached upstream — return whatever the gateway gave us.
            return probe.json()

        if account_job:
            submit_resp = probe
            payment_required = None
            encoded_payment = None
            # The SDK cannot see the account rail's settled cost, so nothing is
            # booked locally (same as every other account-rail call).
            cost_usd = 0.0
            orig_amount = orig_pay_to = None
            max_resigns = 0
        else:
            # Step 2: sign x402 SVM payload.
            payment_header_str = self._extract_payment_header(probe)
            if not payment_header_str:
                raise PaymentError("402 response but no payment requirements found")

            payment_required = decode_payment_required_header(payment_header_str)
            # Spend limits, before signing: image settles at this POST, and a
            # video's completion payment is pinned to these terms.
            quote_usd = _quoted_cost_usd(payment_required)
            if quote_usd is not None:
                _enforce_spend_limits(self, quote_usd, body.get("model"))
            payment_payload_obj = self._sign_payment(payment_required)
            cost_usd = float(payment_payload_obj.accepted.amount) / 1e6
            if quote_usd is None:
                # No readable quote: check the signed amount before it is sent.
                _enforce_spend_limits(self, cost_usd, body.get("model"))
            encoded_payment = encode_payment_signature_header(payment_payload_obj)
            # Terms this job is authorized to pay — any mid-poll re-sign must match.
            orig_amount = payment_payload_obj.accepted.amount
            orig_pay_to = payment_payload_obj.accepted.pay_to

            paid_headers = {
                "Content-Type": "application/json",
                "User-Agent": _get_user_agent(),
                "PAYMENT-SIGNATURE": encoded_payment,
            }

            # Step 3: submit with signature.
            submit_resp = self._client.post(
                url, json=body, headers=paid_headers, timeout=eff_timeout
            )
            # Re-send the SAME signature once; see _refused_after_paid_5xx.
            first_5xx: httpx.Response | None = None
            if submit_resp.status_code in (502, 503) and not _paid_5xx_reports_payment(submit_resp):
                first_5xx = submit_resp
                _time.sleep(1)
                submit_resp = self._client.post(
                    url, json=body, headers=paid_headers, timeout=eff_timeout
                )

            if submit_resp.status_code == 402:
                # Account rail: a 402 is the account being out of credit, not a
                # challenge to sign. Nothing here can sign, so say so plainly.
                raise_for_api_key_402(submit_resp, self.api_key)
                raise _refused_after_paid_5xx(submit_resp, first_5xx)

            if submit_resp.status_code == 200:
                # Fast path — image was produced inline.
                # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
                # no money moved, so book $0, not the quote.
                cost_usd = booked_cost_usd(submit_resp.headers, cost_usd)
                self._session_calls += 1
                self._session_total_usd += cost_usd
                self._last_call_cost = cost_usd
                self._capture_settlement(submit_resp)
                data = submit_resp.json()
                save_to_cache(endpoint, body, data, cost_usd=cost_usd, **self._billing_meta())
                self._log_transaction(endpoint, body, data, cost_usd)
                return data

            if submit_resp.status_code != 202:
                try:
                    error_body = submit_resp.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} request failed: {paid_request_error_prefix(submit_resp.headers)}: HTTP {submit_resp.status_code}",
                    submit_resp.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(submit_resp),
                )

        # A settle-at-submit route that accepted the job without settling it
        # (X-Settlement-Skipped / X-Payment-Waived) moved no money: the poll
        # loop books and logs cost_usd for such a job, so it must be $0.
        if settled_at_submit:
            cost_usd = booked_cost_usd(submit_resp.headers, cost_usd)

        # Step 4: slow path — poll until completed (or budget exhausted).
        try:
            submit_data = submit_resp.json()
        except Exception:
            submit_data = {}

        return self._poll_media_job(
            endpoint,
            body,
            submit_data,
            eff_timeout=eff_timeout,
            poll_budget_seconds=poll_budget_seconds,
            poll_interval_seconds=poll_interval_seconds,
            max_resigns=max_resigns,
            label=label,
            settled_at_submit=settled_at_submit,
            account_job=account_job,
            payment_required=payment_required,
            encoded_payment=encoded_payment,
            cost_usd=cost_usd,
            orig_amount=orig_amount,
            orig_pay_to=orig_pay_to,
            submit_headers=submit_resp.headers,
        )

    def _poll_media_job(
        self, endpoint: str, body: dict[str, Any], submit_data: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Poll an accepted media job; see :meth:`_poll_media_job_impl`.

        Anything that escapes once this job's money moved, or may have moved,
        is tagged settled (:func:`blockrun_llm.client._mark_settled`) so no
        fallback chain buys a second job: an image or music job paid at its
        POST, and a video once its completion payment went out (a paid poll
        lost in transit may still have settled).
        """
        state = SimpleNamespace(completion_sent=False)
        try:
            return self._poll_media_job_impl(endpoint, body, submit_data, state=state, **kwargs)
        except (httpx.HTTPError, BlockrunError) as exc:
            if state.completion_sent or (
                kwargs.get("settled_at_submit") and not kwargs.get("account_job")
            ):
                _mark_settled(exc)
            raise

    def _poll_media_job_impl(
        self,
        endpoint: str,
        body: dict[str, Any],
        submit_data: dict[str, Any],
        *,
        state: Any,
        eff_timeout: float,
        poll_budget_seconds: float | None,
        poll_interval_seconds: float | None,
        max_resigns: int,
        label: str,
        settled_at_submit: bool,
        account_job: bool,
        payment_required: Any,
        encoded_payment: str | None,
        cost_usd: float,
        orig_amount: Any,
        orig_pay_to: Any,
        book_completion: bool = True,
        submit_headers: Any = None,
    ) -> dict[str, Any]:
        """Poll an accepted media job (``202 + poll_url``) to completion.

        Wallet rail, Solana poll routes: each poll carries a fresh x-poll-*
        ownership proof (see :mod:`blockrun_llm.poll_auth`) instead of a payment
        signature, so a pending job costs no signatures at all. Images and music
        were paid at POST, so their polls never pay. A finished, unpaid video
        answers 402 with the x402 challenge and ``status: "completed"``: ONE
        payment is signed from that challenge and the same GET is re-sent with
        it, which settles the clip. Proofs are dated on the gateway's clock,
        read from the ``Date`` header of the submit and of every answer
        (:class:`blockrun_llm.poll_auth.PollClock`); a refusal whose ``Date``
        moves that clock re-sends the proof at once.

        A poll that refuses the proof as "no such job", or answers it with any
        other 402 (a batch-billed image job), is also polled the old way: by a
        payment signed for that poll, at least ``budget / 8`` apart and the last
        kept for the budget's tail (``deadline - interval``), with the
        free proof retried between them; a proof that is answered again ends
        the paid polling.

        Account rail, or a wallet whose signer exposes no keypair: polled by
        payment throughout, the payment re-signed at the same spacing.

        Every payment the polls sign is pinned to the submit's amount and payee
        and counted: at most ``MAX_POLL_SIGNATURES_PER_JOB`` per job; a video
        holds one back for the payment that settles a finished clip, a job paid
        at submit has no such payment and may use them all (see
        :class:`_PollSignatureBudget`). Once the job cannot be followed any
        further, the error carries its id, ``poll_url`` and the exact steps to
        fetch it by hand: the proof, or, when the gateway refused the proof for
        this job, a payment poll for the submit's exact terms.

        ``submit_headers`` are the paid submit's response headers: their
        ``Date`` dates the first proof.

        ``book_completion=False`` is for a caller that already booked and logged
        the paid POST (music on the wallet rail): the completed poll is returned
        without being counted, cached or logged a second time.
        """
        import time as _time

        from .cache import save_to_cache

        poll_url_rel = submit_data.get("poll_url")
        job_id = submit_data.get("id")
        if not poll_url_rel:
            raise APIError(
                "Slow-path 202 missing poll_url",
                202,
                {"response": submit_data},
            )
        poll_url = self._absolute_url(poll_url_rel, job_id)
        # Neither rail books spend on completion here: a settled-at-submit
        # wallet route booked it above, and the account rail has no x402 charge
        # (it reserves credit at accept and settles it when the job completes).
        charged_at_submit = settled_at_submit or account_job
        if settled_at_submit and not account_job and book_completion:
            # Solana image routes settle at POST (a signed transaction dies with
            # its ~60-90s blockhash, so the gateway cannot wait for a long
            # render). The charge has already happened: book it now, or a job
            # that later fails or times out drops out of session accounting.
            self._session_calls += 1
            self._session_total_usd += cost_usd
            self._last_call_cost = cost_usd
        poll_headers = {"User-Agent": _get_user_agent()}
        if encoded_payment is not None:
            poll_headers["PAYMENT-SIGNATURE"] = encoded_payment

        # Ownership polling: wallet rail only (an API key is its own proof), on
        # a route the gateway knows a <kind> for, with a key that can sign.
        poll_kind = None if account_job else poll_kind_for_url(poll_url)
        poll_keypair = self._poll_keypair if poll_kind is not None else None
        proofs = poll_keypair is not None
        poll_job = poll_job_id(poll_url)
        # Payment signatures a finished video may cost under ownership polling:
        # the one that settles it, plus the same re-sign allowance the payment
        # path has for a settle that failed (stale blockhash, a concurrent claim).
        # The job's signature cap (below) bounds these too.
        completion_payments_left = 1 + max_resigns
        completion_paid = False
        # Set when a completed video's 402 was just signed: the next request is
        # that paid GET, sent at once rather than after the poll interval.
        paid_completion_header: str | None = None
        # How long the next poll waits instead of the interval: the gateway's
        # Retry-After on a paid completion poll it could not settle yet (a claim
        # held while an earlier settle's outcome is resolved), or, polling by
        # payment, the wait until the next payment may be signed.
        next_wait: float | None = None

        budget = (
            poll_budget_seconds
            if poll_budget_seconds is not None
            else self.IMAGE_POLL_BUDGET_SECONDS
        )
        interval = (
            poll_interval_seconds
            if poll_interval_seconds is not None
            else self.IMAGE_POLL_INTERVAL_SECONDS
        )
        started = _time.monotonic()
        deadline = started + budget
        last_status = submit_data.get("status", "queued")
        resigns_left = max_resigns
        # Every payment this job's polls sign is counted, spaced and capped
        # (MAX_POLL_SIGNATURES_PER_JOB); a video holds one back for its finished
        # clip, a job paid at submit has no completion payment to hold one for.
        signatures = _PollSignatureBudget(
            budget,
            self.MEDIA_RESIGN_FRESH_SECONDS,
            now=started,
            deadline=deadline,
            interval=interval,
            holding_one=not proofs,
            # A job paid at submit has no completion payment to hold one back for.
            completion_reserve=not settled_at_submit,
        )
        # When the payment on poll_headers was signed (the submit's: just now).
        payment_signed_at = started
        # Proofs are dated on the gateway's clock, from the submit's own Date on.
        clock = PollClock()
        clock.observe(submit_headers)
        # Whether the last proof was refused. While it is, the job is also polled
        # the old way, by a payment signed for that poll, within the cap and its
        # spacing; the free proof is retried between those, and a proof that is
        # answered again ends the paid polling.
        proof_refused = False
        fallback_logged = False
        # The next request re-sends the proof at once: the refusal's Date header
        # moved the clock, so that proof was stale rather than wrong.
        retry_proof_now = False
        # The next request re-sends poll_headers: a payment poll was refused and
        # its payment re-signed (needed only while proofs run between payment
        # polls; polled by payment throughout, every request sends it).
        resend_payment_now = False
        # Whether any poll of this job carried a payment other than the
        # completion's: such a payment may have settled the clip.
        payment_poll_sent = False

        def _note_proof_refused(reason: str) -> None:
            nonlocal proof_refused, fallback_logged
            proof_refused = True
            if not fallback_logged:
                fallback_logged = True
                logger.warning(
                    "%s job %s: %s; falling back to payment-signature polling for this job "
                    "(at most %d payments, %.0fs apart; the proof is retried between them).",
                    label,
                    job_id,
                    reason,
                    signatures.cap - 1,
                    signatures.spacing,
                )

        def _sign_poll_payment() -> str | None:
            """Sign a payment for a poll from the submit's ORIGINAL challenge:
            same amount and pay_to, only a freshly fetched blockhash (the
            challenge's quoted one is dropped first: x402 >= 2.17 signs on a
            quote, and this one is as old as the challenge). Pinned to the
            submit's terms, and counted against the job's cap. None when the
            signer failed (an RPC hiccup): best effort, the loop carries on."""
            try:
                payload = self._sign_payment(_without_quoted_blockhash(payment_required))
            except Exception:
                return None
            signatures.record_poll_payment(_time.monotonic())
            if orig_amount is not None:
                _assert_same_payment_terms(payload, orig_amount, orig_pay_to)
            return encode_payment_signature_header(payload)

        def _proof_headers() -> dict[str, str]:
            assert poll_keypair is not None and poll_kind is not None
            return {
                "User-Agent": _get_user_agent(),
                **poll_auth_headers(poll_keypair, poll_kind, poll_job, now_s=clock.now_s()),
            }

        def _resume_steps() -> str:
            if account_job or poll_kind is None:
                return f"To resume job {job_id}: GET {poll_url} with the same credentials."
            if proof_refused:
                # The gateway refused the proof for this job (not a clock it
                # could be corrected for: a refusal whose Date moved the clock
                # is retried first), so offering it back would not work.
                return payment_poll_resume_steps(
                    poll_kind, poll_job, poll_url, orig_amount, orig_pay_to
                )
            # The proof was answered, or never tried: it is the free way back.
            return poll_resume_steps(poll_kind, poll_job, poll_url)

        def _unfinished_error(headline: str) -> APIError:
            """The job is still claimable but this call stops following it:
            where its money stands, and how to fetch it by hand."""
            billing = (
                (
                    "Credit was reserved when the job was accepted and is charged only "
                    "when it completes; the job stays claimable for ~48h — re-poll "
                    "poll_url with the same API key to fetch the result."
                )
                if account_job
                else (
                    (
                        "Payment was settled at submit; the job stays claimable for ~48h — "
                        "re-poll poll_url with a fresh signature from the same wallet to "
                        "fetch the result."
                    )
                    if settled_at_submit
                    else (
                        (
                            "A payment for the finished job was sent and may still settle: "
                            "re-poll poll_url with the same wallet before submitting again "
                            "(no new charge if it settled)."
                        )
                        if state.completion_sent
                        else (
                            "Settlement only happens on completion, so no payment was taken. "
                            "The job stays claimable for ~48h — re-poll poll_url with a fresh "
                            "signature from the same wallet to fetch (and settle) the "
                            "finished result."
                        )
                    )
                )
            )
            refused_note = (
                f" The gateway refused the poll ownership proof; {signatures.signed} of at "
                f"most {signatures.cap} payments were signed on this job's polls."
                if proof_refused
                else ""
            )
            resume = "" if account_job else _resume_steps()
            return APIError(
                f"{headline} {billing}{refused_note}" + (f" {resume}" if resume else ""),
                504,
                {
                    "id": job_id,
                    "job_id": poll_job,
                    "last_status": last_status,
                    "poll_url": poll_url,
                    **({"resume": resume} if resume else {}),
                },
            )

        def _paid_job_error(why: str) -> PaymentError:
            """Stop following a job whose money may already have moved."""
            return PaymentError(
                f"{why} The payment for the finished job may still settle: re-poll "
                f"{poll_url} with the same wallet before submitting again. {_resume_steps()}"
            )

        # A completion payment signed just before the deadline is still sent:
        # leaving it unsent would strand a finished clip behind a spent signature.
        while paid_completion_header is not None or _time.monotonic() < deadline:
            sending_paid_completion = paid_completion_header is not None
            # Whether this request carries the ownership proof.
            proof_request = False
            # Whether it re-sends a proof the moment the last one was refused.
            immediate_retry = retry_proof_now
            request_headers: dict[str, str]
            if paid_completion_header is not None:
                request_headers = {
                    "User-Agent": _get_user_agent(),
                    "PAYMENT-SIGNATURE": paid_completion_header,
                }
                paid_completion_header = None
                state.completion_sent = True
            else:
                if retry_proof_now:
                    retry_proof_now = False
                else:
                    # A Retry-After never sleeps past the poll budget.
                    _time.sleep(
                        interval
                        if next_wait is None
                        else min(next_wait, max(0.0, deadline - _time.monotonic()))
                    )
                    next_wait = None
                now = _time.monotonic()
                if resend_payment_now:
                    resend_payment_now = False
                    request_headers = poll_headers
                elif proofs and not (
                    proof_refused
                    and payment_required is not None
                    and signatures.poll_payment_due(now)
                ):
                    proof_request = True
                    request_headers = _proof_headers()
                elif proofs:
                    # The proof is refused and a paid poll is due: one poll the
                    # old way, with a payment signed for it, so it is fresh when
                    # the gateway verifies it (or settles it, if the job is done).
                    fresh = _sign_poll_payment()
                    if fresh is None:
                        proof_request = True
                        request_headers = _proof_headers()
                    else:
                        poll_headers["PAYMENT-SIGNATURE"] = fresh
                        payment_signed_at = now
                        request_headers = poll_headers
                else:
                    # Polled by payment throughout (no key to sign a proof with).
                    # Keep the payment fresh by re-signing the ORIGINAL challenge,
                    # so that whenever upstream flips to "completed" the signature
                    # is <MEDIA_RESIGN_FRESH_SECONDS old and settlement can't hit
                    # a stale-blockhash transaction_simulation_failed. Only the
                    # completed poll settles; in-progress polls only verify. The
                    # re-signs are spaced (budget / cap) and capped, and a payment
                    # older than MEDIA_RESIGN_FRESH_SECONDS is not sent: the poll
                    # waits for the next re-sign instead (the last re-sign is kept
                    # for the budget's tail, so this only stops early when a refused
                    # payment used it up). Gated on max_resigns.
                    if max_resigns > 0 and payment_required is not None:
                        if signatures.poll_payment_due(now):
                            fresh = _sign_poll_payment()
                            if fresh is not None:
                                poll_headers["PAYMENT-SIGNATURE"] = fresh
                                payment_signed_at = now
                            # A failed re-sign keeps the prior signature.
                        elif now - payment_signed_at >= self.MEDIA_RESIGN_FRESH_SECONDS:
                            if signatures.speculative_spent:
                                raise _unfinished_error(
                                    f"{label} stopped polling job {job_id}: it signed "
                                    f"{signatures.signed} payments on its polls, the most "
                                    f"it may sign before the job finishes (last status: "
                                    f"{last_status})."
                                )
                            next_wait = max(0.0, signatures.next_due - now)
                            continue
                    request_headers = poll_headers
                if "PAYMENT-SIGNATURE" in request_headers and not proof_request:
                    payment_poll_sent = True

            try:
                poll_resp = self._client.get(poll_url, headers=request_headers, timeout=eff_timeout)
            except httpx.TransportError as exc:
                if not sending_paid_completion:
                    if (
                        not proof_request
                        and "PAYMENT-SIGNATURE" in request_headers
                        and not settled_at_submit
                    ):
                        # A paid poll of a video may have landed on the finished
                        # clip and settled it, with only the answer lost: the
                        # wrapper tags the error so nothing buys the job again.
                        state.completion_sent = True
                    raise
                # The payment may have reached the gateway and settled, with
                # only the answer lost. The next ownership poll reads the job's
                # settlement record: "already settled" (no new charge) or, if
                # it never settled, a fresh challenge.
                if completion_payments_left > 0:
                    continue
                raise PaymentError(
                    f"{label}: the paid poll for the finished job failed in transit "
                    f"({type(exc).__name__}). The payment may have settled: re-poll "
                    f"{poll_url} with the same wallet before submitting again. "
                    f"{_resume_steps()}"
                ) from exc
            clock_moved = clock.observe(poll_resp.headers)
            try:
                poll_data = poll_resp.json()
            except Exception:
                poll_data = {}
            if not isinstance(poll_data, dict):
                poll_data = {}
            last_status = poll_data.get("status", last_status)

            if sending_paid_completion and poll_resp.status_code == 402:
                # The one payment did not settle on this poll: another poll holds
                # the job's settlement claim, the blockhash went stale, or an
                # earlier settle's outcome is still unknown. The next ownership
                # poll answers either "already settled" (no new charge) or a
                # fresh challenge, so go back to polling rather than re-signing
                # blind.
                if completion_payments_left > 0:
                    next_wait = _retry_after_seconds(poll_resp)
                    continue
                refusal = build_payment_rejected_error(poll_resp)
                raise _paid_job_error(str(refusal)) from refusal

            if proof_request:
                # A finished, unpaid video: this 402 is the challenge for the one
                # payment that settles it.
                completion_header = (
                    (self._extract_payment_header(poll_resp) or None)
                    if poll_kind == "video"
                    and poll_resp.status_code == 402
                    and poll_data.get("status") == "completed"
                    else None
                )
                if completion_header is None and poll_kind is not None:
                    refusal_reason = (
                        f"the gateway refused the poll ownership proof "
                        f"(HTTP {poll_resp.status_code} {poll_data.get('error')!r})"
                        if is_poll_ownership_refusal(poll_kind, poll_resp.status_code, poll_data)
                        # Any other 402 on a proof poll (a batch-billed image job
                        # asks for its batch payment): the payment path.
                        else "the poll answered 402" if poll_resp.status_code == 402 else None
                    )
                    if refusal_reason is not None:
                        if clock_moved and not immediate_retry:
                            # This machine's clock is off, as the refusal's Date
                            # shows: the proof was stale, not wrong. Re-date it on
                            # the corrected clock before paying for a poll.
                            retry_proof_now = True
                            continue
                        _note_proof_refused(refusal_reason)
                        continue
                # The proof was answered: no paid poll is needed from here on.
                proof_refused = False
                if completion_header is not None:
                    if completion_payments_left <= 0:
                        raise build_payment_rejected_error(poll_resp)
                    if not signatures.completion_allowed():
                        # Unreachable before a completion payment was sent: one
                        # signature is always held back for it.
                        raise _paid_job_error(
                            f"{label}: stopped after signing {signatures.signed} payments "
                            f"on the polls of job {job_id}, the most one job may sign."
                        )
                    if _time.monotonic() >= deadline:
                        # Out of budget: sign nothing new (the payment a
                        # signature is already out for is the timeout's
                        # concern); the 504 below says how to resume.
                        break
                    completion_payments_left -= 1
                    completion_required = decode_payment_required_header(completion_header)
                    # Spend limits, before signing the one payment that
                    # settles the clip. The terms guard below pins it to the
                    # submit's amount, so that is the quote when the
                    # challenge has none to read.
                    completion_quote = _quoted_cost_usd(completion_required)
                    _enforce_spend_limits(
                        self,
                        completion_quote if completion_quote is not None else cost_usd,
                        body.get("model"),
                    )
                    completion_payload = self._sign_payment(completion_required)
                    signatures.record_completion_payment()
                    if orig_amount is not None:
                        # Same guard as a mid-poll re-sign: the completion
                        # challenge must charge what the submit authorized.
                        _assert_same_payment_terms(completion_payload, orig_amount, orig_pay_to)
                    paid_completion_header = encode_payment_signature_header(completion_payload)
                    completion_paid = True
                    continue

            if poll_resp.status_code == 402:
                # Account rail: a 402 is the account being out of credit, not a
                # challenge to sign. Nothing here can sign, so say so plainly.
                raise_for_api_key_402(poll_resp, self.api_key)
                # Mid-poll 402 = settlement of the signed payment failed. For
                # long jobs this is almost always a stale blockhash: the payment
                # was signed at submit time, but the on-chain settlement only
                # runs once the job completes, and by then the signed
                # transaction's recent-blockhash can be expired — the facilitator
                # reports ``transaction_simulation_failed``. The failing poll
                # response carries NO fresh challenge, so re-GET poll_url WITHOUT
                # the stale signature to solicit a fresh 402 (new blockhash),
                # re-sign, and keep polling. Mirrors the Base VideoClient. A
                # fresh signature that 402s again is a genuine payment problem.
                # Each re-sign counts against the job's signature cap.
                if resigns_left > 0 and not signatures.speculative_spent:
                    resigns_left -= 1
                    resign_payload = None
                    try:
                        challenge = self._client.get(
                            poll_url,
                            headers={"User-Agent": _get_user_agent()},
                            timeout=eff_timeout,
                        )
                        clock.observe(challenge.headers)
                        resign_header = self._extract_payment_header(challenge)
                        if challenge.status_code == 402 and resign_header:
                            resign_required = decode_payment_required_header(resign_header)
                            resign_payload = self._sign_payment(resign_required)
                    except (PaymentError, httpx.HTTPError):
                        # Challenge GET failed, or signing was rejected — fall
                        # through to surface the gateway's real 402 reason rather
                        # than masking it with a network/signing error. Nothing
                        # settled here.
                        resign_payload = None
                    if resign_payload is not None:
                        signatures.record_poll_payment(_time.monotonic())
                        # Refuse a re-challenge that reprices or redirects the
                        # payment vs. what this job originally authorized. This
                        # PaymentError must propagate (NOT fall through to the
                        # generic 402). The guard also pins the amount, so the
                        # submit-time cost_usd stays correct for the ledger.
                        _assert_same_payment_terms(resign_payload, orig_amount, orig_pay_to)
                        poll_headers["PAYMENT-SIGNATURE"] = encode_payment_signature_header(
                            resign_payload
                        )
                        payment_signed_at = _time.monotonic()
                        # Between payment polls a proof is sent: send this one next.
                        resend_payment_now = proofs
                        continue
                elif resigns_left > 0 and proofs:
                    # The cap allows no more poll payments: keep sending the free
                    # proof until the deadline (it may be answered again).
                    continue
                refusal = build_payment_rejected_error(poll_resp)
                if resigns_left > 0 and signatures.speculative_spent:
                    raise PaymentError(
                        f"{refusal} No more payments are signed for job {job_id}: "
                        f"{signatures.signed} were signed on its polls, at most "
                        f"{signatures.cap} per job. {_resume_steps()}"
                    ) from refusal
                raise refusal

            if last_status == "failed":
                raise APIError(
                    f"{label} failed upstream: {poll_data.get('error', 'unknown')}"
                    + (
                        " (credit reserved at accept is released, not charged)"
                        if account_job
                        else " (payment was settled at submit)" if settled_at_submit else ""
                    )
                    + payment_facts_note(poll_data),
                    poll_resp.status_code,
                    sanitize_error_response(poll_data),
                    retry_after=retry_after_of(poll_resp),
                )

            # Whether this request is on the ownership flow (a proof poll, or
            # the paid completion GET). There, success is a 200: the
            # completion 402's body already says status "completed", so the
            # carried-over status alone must never turn an error into a result.
            ownership_request = proof_request or sending_paid_completion
            # Terminal success is keyed on status, NOT the HTTP code — the
            # gateway settles the moment a poll reports completed, so a
            # completed-but-non-200 poll (which the caller was already charged
            # for) must still be treated as success.
            if last_status == "completed" and (
                not ownership_request or poll_resp.status_code == 200
            ):
                tx_hash = poll_resp.headers.get("x-payment-receipt") or poll_resp.headers.get(
                    "X-Payment-Receipt"
                )
                if tx_hash and not poll_data.get("txHash"):
                    poll_data["txHash"] = tx_hash
                if not book_completion:
                    return poll_data
                # An ownership poll can be handed a clip some earlier poll paid
                # for ("already_settled"); only a payment this call signed is
                # booked to this session. A payment poll of this job may have
                # been the one that settled it.
                paid_by_this_call = completion_paid or payment_poll_sent or not proofs
                if not charged_at_submit and paid_by_this_call:
                    # Completed without settling (X-Settlement-Skipped /
                    # X-Payment-Waived): no money moved, book and log $0.
                    cost_usd = booked_cost_usd(poll_resp.headers, cost_usd)
                    self._session_calls += 1
                    self._session_total_usd += cost_usd
                    self._last_call_cost = cost_usd
                # The cost log and transaction log record what this call paid:
                # nothing, for a clip an earlier poll or call already settled.
                logged_cost = cost_usd if charged_at_submit or paid_by_this_call else 0.0
                self._capture_settlement(poll_resp)
                save_to_cache(
                    endpoint, body, poll_data, cost_usd=logged_cost, **self._billing_meta()
                )
                self._log_transaction(endpoint, body, poll_data, logged_cost)
                return poll_data

            if poll_resp.status_code in (202, 504) or (
                # A paid or proof poll answered 503 (the gateway's verifier
                # is briefly down): nothing settled, so it is retriable.
                ownership_request
                and poll_resp.status_code == 503
            ):
                # 202 = still queued/in_progress; 504 = transient upstream
                # hiccup. Both are retriable inside the budget.
                continue

            if poll_resp.status_code != 200:
                try:
                    error_body = poll_resp.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} poll failed: HTTP {poll_resp.status_code}",
                    poll_resp.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(poll_resp),
                )

        raise _unfinished_error(
            f"{label} did not complete within {budget:.0f}s (last status: {last_status})."
        )

    def image(
        self,
        prompt: str,
        *,
        model: str = "google/nano-banana",
        size: str = "1024x1024",
        n: int = 1,
        quality: str | None = None,
        timeout: float | None = None,
    ) -> ImageResponse:
        """Generate an image from a text prompt (Solana payment).

        Supports the same model catalog as ``ImageClient.generate`` on Base:
        ``google/nano-banana``, ``google/nano-banana-pro``,
        ``openai/dall-e-3``, ``openai/gpt-image-1``, ``openai/gpt-image-2``,
        ``zai/cogview-4``, ``xai/grok-imagine-image``,
        ``xai/grok-imagine-image-pro``, ``black-forest/flux-1.1-pro``.

        Slow models (gpt-image-2, dall-e-3) trigger the gateway's async
        202 + poll flow; the client polls transparently until completion.
        On Solana the payment settles at submit, so if the poll budget
        (``IMAGE_POLL_BUDGET_SECONDS``, 5 min) is exhausted the
        :class:`APIError` 504 comes **after** the charge — the job stays
        claimable for ~48h at its ``poll_url``.

        Args:
            quality: ``low`` / ``medium`` / ``high`` / ``auto`` — latency vs
                fidelity, ``openai/gpt-image-*`` only. ``low`` meaningfully
                cuts generation time. Solana only: the Base gateway has no
                such field, so ``ImageClient`` deliberately omits it rather
                than accept a value that would be silently dropped.

        Raises:
            ValueError: If ``quality`` is not one of the four accepted values.
        """
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": n,
        }
        validate_image_quality(quality)
        if quality is not None:
            body["quality"] = quality
        data = self._request_image_with_payment(
            "/v1/images/generations",
            body,
            timeout=timeout,
            max_resigns=self.MEDIA_POLL_MAX_RESIGNS,
            settled_at_submit=True,
        )
        return ImageResponse(**data)

    def image_edit(
        self,
        prompt: str,
        image: str | list[str],
        *,
        model: str = "openai/gpt-image-2",
        mask: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
        quality: str | None = None,
        timeout: float | None = None,
    ) -> ImageResponse:
        """Edit an image using img2img (Solana payment). ``image`` may be a
        single data URI or a list of 1-4 data URIs for multi-image fusion
        (openai/* up to 4, google/* up to 3).

        Like :meth:`image`, this handles the gateway's async 202 + poll
        slow path transparently — settlement only happens on completion.

        Args:
            quality: ``low`` / ``medium`` / ``high`` / ``auto``, as in
                :meth:`image` — ``openai/gpt-image-*`` only, Solana only.

        Raises:
            ValueError: If ``quality`` is not one of the four accepted values.
        """
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "image": image,
            "size": size,
            "n": n,
        }
        if mask is not None:
            body["mask"] = mask
        validate_image_quality(quality)
        if quality is not None:
            body["quality"] = quality

        data = self._request_image_with_payment(
            "/v1/images/image2image",
            body,
            timeout=timeout,
            max_resigns=self.MEDIA_POLL_MAX_RESIGNS,
            settled_at_submit=True,
        )
        return ImageResponse(**data)

    # ------------------------------------------------------------------
    # Video generation (Solana payment) — async 202 + poll, mid-poll re-sign
    # ------------------------------------------------------------------

    def video(
        self,
        prompt: str,
        *,
        model: str | None = None,
        image_url: str | None = None,
        last_frame_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        reference_videos: list[dict[str, str]] | None = None,
        reference_audios: list[dict[str, str]] | None = None,
        bitrate_mode: str | None = None,
        output_format: str | None = None,
        camera_fixed: bool | None = None,
        safety_identifier: str | None = None,
        real_face_asset_id: str | None = None,
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        generate_audio: bool | None = None,
        seed: int | None = None,
        watermark: bool | None = None,
        return_last_frame: bool | None = None,
        input_type: str | None = None,
        budget_seconds: float | None = None,
        timeout: float | None = None,
    ) -> VideoResponse:
        """Generate a video clip from a text prompt (Solana payment).

        Mirrors ``VideoClient.generate`` on Base: submits an async job and
        polls until the clip is ready (typical 60-180s). Settlement only
        happens on the first completed poll, so a poll-budget timeout takes
        **no payment** and leaves the job claimable ~48h. Default model is
        ``xai/grok-imagine-video``.

        Every kwarg is documented on ``VideoClient.generate``. Rail notes:
        reference media (``reference_image_urls`` / ``reference_videos`` /
        ``reference_audios``) needs the account rail (a ``brk_`` key) — the
        Solana wallet gateway refuses it — and seedance-2.5
        first-and-last-frame is not served on the Solana wallet gateway yet.
        Both are refused locally, before any request. On the account rail the
        job's credit is reserved when accepted and charged when it completes.

        Args:
            input_type: Optional assertion of the seed mode — ``text`` /
                ``image`` / ``first_last_frame`` / ``reference``. The gateway
                rejects (400, unbilled) if it disagrees with the seed fields
                sent, turning a silent wrong-mode clip into an error. See
                ``VideoClient.generate``.
        """
        body = self._build_video_body(
            prompt,
            model=model,
            image_url=image_url,
            last_frame_url=last_frame_url,
            reference_image_urls=reference_image_urls,
            reference_videos=reference_videos,
            reference_audios=reference_audios,
            bitrate_mode=bitrate_mode,
            output_format=output_format,
            camera_fixed=camera_fixed,
            safety_identifier=safety_identifier,
            real_face_asset_id=real_face_asset_id,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            generate_audio=generate_audio,
            seed=seed,
            watermark=watermark,
            return_last_frame=return_last_frame,
            input_type=input_type,
            api_key_mode=bool(self.api_key),
        )

        data = self._request_image_with_payment(
            "/v1/videos/generations",
            body,
            timeout=timeout,
            poll_budget_seconds=(
                budget_seconds if budget_seconds is not None else self.VIDEO_POLL_BUDGET_SECONDS
            ),
            poll_interval_seconds=self.VIDEO_POLL_INTERVAL_SECONDS,
            max_resigns=self.MEDIA_POLL_MAX_RESIGNS,
            label="Video generation",
        )
        return VideoResponse(**data)

    def video_from_content(
        self,
        content: list[dict[str, Any]],
        *,
        model: str | None = None,
        budget_seconds: float | None = None,
        timeout: float | None = None,
        **options: Any,
    ) -> VideoResponse:
        """Generate a video from a Seedance ``content[]`` body (Solana payment).

        Targets ``POST /v1/videos`` (the multimodal ``content`` array shape).
        Prefer :meth:`video` for structured kwargs; this exists for migrating
        existing ``content[]`` payloads unchanged.
        """
        if not content:
            raise ValueError("content must be a non-empty list of Seedance content items.")
        body: dict[str, Any] = {"content": content, **options}
        if model is not None:
            body["model"] = model
        data = self._request_image_with_payment(
            "/v1/videos",
            body,
            timeout=timeout,
            poll_budget_seconds=(
                budget_seconds if budget_seconds is not None else self.VIDEO_POLL_BUDGET_SECONDS
            ),
            poll_interval_seconds=self.VIDEO_POLL_INTERVAL_SECONDS,
            max_resigns=self.MEDIA_POLL_MAX_RESIGNS,
            label="Video generation",
        )
        return VideoResponse(**data)

    # ------------------------------------------------------------------
    # Music generation (Solana payment)
    # ------------------------------------------------------------------

    def _request_audio_with_payment(
        self, endpoint: str, body: dict[str, Any], timeout: float | None, label: str
    ) -> dict[str, Any]:
        """POST an audio request (music, speech, sound effect) on either rail.

        Wallet rail: the raw x402 helper. A slow track answers ``202 +
        poll_url`` after its payment settled at POST; it is polled to
        completion with ownership proofs (never another payment) rather than
        returning the ``{id, poll_url}`` stub as the result. Account rail: the
        first POST carries the key and is the billed submit, so it goes through
        the media helper instead, which never replays it on a 502/503 (that
        could bill twice) and polls a 202 job to completion unsigned.
        """
        if not self.api_key:
            data = self._request_with_payment_raw(endpoint, body, timeout=timeout)
            if not _is_pending_media_job(data):
                return data
            # The receipt callers attach is the paid POST's, not a poll's.
            paid_headers = self._last_raw_headers
            required, payload = self._last_raw_payment or (None, None)
            try:
                return self._poll_media_job(
                    endpoint,
                    body,
                    data,
                    eff_timeout=timeout if timeout is not None else self._timeout,
                    poll_budget_seconds=self.AUDIO_POLL_BUDGET_SECONDS,
                    poll_interval_seconds=self.AUDIO_POLL_INTERVAL_SECONDS,
                    max_resigns=self.MEDIA_POLL_MAX_RESIGNS,
                    label=label,
                    settled_at_submit=True,
                    account_job=False,
                    payment_required=required,
                    encoded_payment=(
                        encode_payment_signature_header(payload) if payload is not None else None
                    ),
                    cost_usd=self._last_call_cost,
                    orig_amount=payload.accepted.amount if payload is not None else None,
                    orig_pay_to=payload.accepted.pay_to if payload is not None else None,
                    book_completion=False,
                    submit_headers=paid_headers,
                )
            except (httpx.HTTPError, APIError) as exc:
                # The track was paid for at POST: nothing may buy a retry.
                _mark_settled(exc)
                raise
            finally:
                self._last_raw_headers = paid_headers
        self._last_raw_headers = None
        return self._request_image_with_payment(
            endpoint,
            body,
            timeout=timeout if timeout is not None else self._timeout,
            poll_budget_seconds=self.AUDIO_POLL_BUDGET_SECONDS,
            poll_interval_seconds=self.AUDIO_POLL_INTERVAL_SECONDS,
            label=label,
        )

    def music(
        self,
        prompt: str,
        *,
        model: str | None = None,
        instrumental: bool = True,
        lyrics: str | None = None,
        duration_seconds: int | None = None,
        timeout: float | None = None,
    ) -> MusicResponse:
        """Generate a music track from a text prompt (Solana payment).

        Mirrors ``MusicClient.generate`` on Base. The returned CDN URL is
        valid ~24h. ``model`` is ``minimax/music-2.5+`` (default, ~3 min song,
        takes 1-3 minutes), ``google/lyria-3.5`` (songs up to a few minutes,
        ~15-60s, returns timestamped lyrics), ``google/lyria-3-clip``
        (always 30 seconds, ~15s) or ``elevenlabs/music-v2.5`` (exactly
        ``duration_seconds``, ~3-7s, priced per second of it, no ``lyrics``
        — the gateway answers 400 before any payment). ``duration_seconds``
        (int, 5-240, sent only when given; ElevenLabs defaults to 30) is the
        length ElevenLabs returns and bills, and a target Lyria 3.5 follows
        approximately; the per-track models' price does not change.
        """
        if instrumental and lyrics and lyrics.strip():
            raise ValueError("Cannot specify lyrics when instrumental is True")
        validate_music_duration_seconds(duration_seconds)
        body: dict[str, Any] = {
            "model": model or self.MUSIC_DEFAULT_MODEL,
            "prompt": prompt,
            "instrumental": instrumental,
        }
        if lyrics and lyrics.strip():
            body["lyrics"] = lyrics.strip()
        if duration_seconds is not None:
            body["duration_seconds"] = duration_seconds
        data = self._request_audio_with_payment(
            "/v1/audio/generations", body, timeout, "Music generation"
        )
        self._attach_receipt(data)
        return MusicResponse(**data)

    # ------------------------------------------------------------------
    # Speech / TTS + sound effects (Solana payment)
    # ------------------------------------------------------------------

    def speech(
        self,
        input: str,
        *,
        model: str | None = None,
        voice: str | None = None,
        response_format: str | None = None,
        speed: float | None = None,
        timeout: float | None = None,
    ) -> SpeechResponse:
        """Synthesize speech from text (Solana payment).

        Mirrors ``SpeechClient.generate`` on Base. Synchronous; price scales
        with character count. Default model ``elevenlabs/flash-v2.5``, default
        voice ``sarah``.
        """
        body: dict[str, Any] = {
            "model": model or self.SPEECH_DEFAULT_MODEL,
            "input": input,
        }
        if voice:
            body["voice"] = voice
        if response_format:
            body["response_format"] = response_format
        if speed is not None:
            body["speed"] = speed
        data = self._request_audio_with_payment("/v1/audio/speech", body, timeout, "Speech")
        self._attach_receipt(data)
        return SpeechResponse(**data)

    def sound_effect(
        self,
        text: str,
        *,
        model: str | None = None,
        duration_seconds: float | None = None,
        prompt_influence: float | None = None,
        response_format: str | None = None,
        timeout: float | None = None,
    ) -> SpeechResponse:
        """Generate a cinematic sound effect from a text prompt (Solana
        payment). Mirrors ``SpeechClient.sound_effect``. Flat $0.05, <=22s."""
        body: dict[str, Any] = {
            "model": model or self.SOUNDFX_DEFAULT_MODEL,
            "text": text,
        }
        if duration_seconds is not None:
            body["duration_seconds"] = duration_seconds
        if prompt_influence is not None:
            body["prompt_influence"] = prompt_influence
        if response_format:
            body["response_format"] = response_format
        data = self._request_audio_with_payment(
            "/v1/audio/sound-effects", body, timeout, "Sound effect"
        )
        self._attach_receipt(data)
        return SpeechResponse(**data)

    def list_voices(self) -> list[dict[str, Any]]:
        """List available speech voices (free)."""
        url = f"{self._api_url}/v1/audio/voices"
        resp = self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"List voices failed: HTTP {resp.status_code}",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        data = resp.json()
        # Gateway wraps the voice list under "data" (mirrors SpeechClient.list_voices).
        return data.get("data", []) if isinstance(data, dict) else data

    # ------------------------------------------------------------------
    # Virtual Portrait enrollment (Solana payment)
    # ------------------------------------------------------------------

    def portrait_enroll(self, name: str, image_url: str) -> PortraitEnrollment:
        """Enroll a Virtual Portrait ($0.01 USDC, one-time). Returns the
        ``ta_xxxxxxxx`` asset id usable as ``real_face_asset_id`` in
        :meth:`video`. Mirrors ``PortraitClient.enroll``."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if not image_url or not image_url.lower().startswith(("https://", "http://")):
            raise ValueError("image_url must be an http(s) URL")
        body: dict[str, Any] = {"name": name, "image_url": image_url}
        data = self._request_with_payment_raw("/v1/portrait/enroll", body)
        return PortraitEnrollment(**data)

    def list_portraits(self, wallet_address: str | None = None) -> PortraitList:
        """List Virtual Portraits enrolled by a wallet (free, rate-limited)."""
        addr = _safe_path_segment(wallet_address or self.get_wallet_address(), "wallet_address")
        url = f"{self._api_url}/v1/wallet/{addr}/portraits"
        resp = self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "Portrait listing failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return PortraitList(**resp.json())

    # ------------------------------------------------------------------
    # RealFace enrollment (Solana payment)
    # ------------------------------------------------------------------

    def realface_init(self, name: str, group_id: str | None = None) -> RealFaceInit:
        """Start/refresh a RealFace enrollment (free, rate-limited). Returns
        the ``group_id`` and an ``h5_link`` (render as a QR for the real
        person's phone liveness check)."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if group_id is not None and not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        body: dict[str, Any] = {"name": name}
        if group_id:
            body["groupId"] = group_id
        url = f"{self._api_url}/v1/realface/init"
        resp = self._client.post(
            url,
            json=body,
            headers={"Content-Type": "application/json", "User-Agent": _get_user_agent()},
            timeout=DEFAULT_FAST_TIMEOUT,
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace init failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceInit(**resp.json())

    def realface_status(self, group_id: str) -> RealFaceStatus:
        """Poll a RealFace group's state (free, rate-limited)."""
        if not group_id or not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        url = f"{self._api_url}/v1/realface/status"
        resp = self._client.get(
            url,
            params={"groupId": group_id},
            headers={"User-Agent": _get_user_agent()},
            timeout=DEFAULT_FAST_TIMEOUT,
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace status check failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceStatus(**resp.json())

    def realface_wait_for_active(
        self,
        group_id: str,
        timeout_seconds: float = 180.0,
        poll_interval_seconds: float = 4.0,
    ) -> RealFaceStatus:
        """Block until the RealFace group is active (person finished the phone
        liveness check). Convenience wrapper around :meth:`realface_status`."""
        import time as _time

        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        deadline = _time.monotonic() + timeout_seconds
        while True:
            state = self.realface_status(group_id)
            if state.ready_to_finalize:
                return state
            if _time.monotonic() + poll_interval_seconds >= deadline:
                raise TimeoutError(
                    f"RealFace group {group_id} not active after {timeout_seconds:.0f}s "
                    f"(last status: {state.status!r})."
                )
            _time.sleep(poll_interval_seconds)

    def realface_enroll(self, name: str, image_url: str, group_id: str) -> RealFaceEnrollment:
        """Finalize a RealFace enrollment ($0.01 USDC). Requires the group to
        be active (see :meth:`realface_wait_for_active`)."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if not image_url or not image_url.lower().startswith(("https://", "http://")):
            raise ValueError("image_url must be an http(s) URL")
        if not group_id or not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        body: dict[str, Any] = {"name": name, "image_url": image_url, "group_id": group_id}
        data = self._request_with_payment_raw("/v1/realface/enroll", body)
        return RealFaceEnrollment(**data)

    def list_realfaces(self, wallet_address: str | None = None) -> RealFaceList:
        """List RealFace assets enrolled by a wallet (free, rate-limited)."""
        addr = _safe_path_segment(wallet_address or self.get_wallet_address(), "wallet_address")
        url = f"{self._api_url}/v1/wallet/{addr}/realfaces"
        resp = self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace listing failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceList(**resp.json())

    # ------------------------------------------------------------------
    # Pyth market data (Solana payment for paid categories)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_video_body(
        prompt: str,
        *,
        model: str | None,
        image_url: str | None,
        last_frame_url: str | None,
        reference_image_urls: list[str] | None,
        reference_videos: list[dict[str, str]] | None,
        reference_audios: list[dict[str, str]] | None,
        bitrate_mode: str | None,
        output_format: str | None,
        camera_fixed: bool | None,
        safety_identifier: str | None,
        real_face_asset_id: str | None,
        duration_seconds: int | None,
        aspect_ratio: str | None,
        resolution: str | None,
        generate_audio: bool | None,
        seed: int | None,
        watermark: bool | None,
        return_last_frame: bool | None,
        input_type: str | None,
        api_key_mode: bool,
    ) -> dict[str, Any]:
        """Validate video kwargs and build the request body. Shared by the sync
        and async ``video()`` so their validation and payload never drift.

        Every param is required (pass None to omit) precisely so a caller can't
        silently drop one — the drift this builder exists to prevent."""
        resolved_model = model or SolanaLLMClient.VIDEO_DEFAULT_MODEL
        validate_video_request(
            resolved_model,
            api_key_mode=api_key_mode,
            solana_wallet=not api_key_mode,
            image_url=image_url,
            last_frame_url=last_frame_url,
            reference_image_urls=reference_image_urls,
            reference_videos=reference_videos,
            reference_audios=reference_audios,
            real_face_asset_id=real_face_asset_id,
            bitrate_mode=bitrate_mode,
            output_format=output_format,
            camera_fixed=camera_fixed,
            safety_identifier=safety_identifier,
        )
        validate_video_input_type(input_type)

        body: dict[str, Any] = {
            "model": resolved_model,
            "prompt": prompt,
        }
        if image_url:
            body["image_url"] = image_url
        if last_frame_url:
            body["last_frame_url"] = last_frame_url
        if reference_image_urls:
            body["reference_image_urls"] = reference_image_urls
        if reference_videos:
            body["reference_videos"] = reference_videos
        if reference_audios:
            body["reference_audios"] = reference_audios
        if bitrate_mode is not None:
            body["bitrate_mode"] = bitrate_mode
        if output_format is not None:
            body["output_format"] = output_format
        if camera_fixed is not None:
            body["camera_fixed"] = camera_fixed
        if safety_identifier is not None:
            body["safety_identifier"] = safety_identifier
        if real_face_asset_id:
            body["real_face_asset_id"] = real_face_asset_id
        if duration_seconds is not None:
            body["duration_seconds"] = duration_seconds
        if aspect_ratio is not None:
            body["aspect_ratio"] = aspect_ratio
        if resolution is not None:
            body["resolution"] = resolution
        if generate_audio is not None:
            body["generate_audio"] = generate_audio
        if seed is not None:
            body["seed"] = seed
        if watermark is not None:
            body["watermark"] = watermark
        if return_last_frame is not None:
            body["return_last_frame"] = return_last_frame
        if input_type is not None:
            body["input_type"] = input_type
        return body

    @staticmethod
    def _rpc_response(
        data: Any, headers: httpx.Headers | None, fallback_network: str
    ) -> RpcResponse:
        """Build an RpcResponse, surfacing gateway metadata from the paid
        response headers (canonical network, cache hit, settlement tx) exactly
        like the Base RPCClient. Strips body keys that would collide with those
        metadata kwargs."""
        if not isinstance(data, dict):
            data = {"result": data}
        else:
            data = {k: v for k, v in data.items() if k not in ("network", "cache_hit", "tx_hash")}
        hdrs = headers if headers is not None else httpx.Headers()
        return RpcResponse(
            **data,
            network=hdrs.get("x-network") or fallback_network,
            cache_hit=(hdrs.get("x-cache", "") or "").upper() == "HIT",
            tx_hash=_receipt_from_headers(hdrs),
        )

    @staticmethod
    def _price_category_path(
        category: str, market: str | None, kind: str, symbol: str | None
    ) -> str:
        if category == "stocks":
            if not market:
                raise ValueError("market is required for category='stocks' (e.g. market='us')")
            base = f"/v1/stocks/{_safe_path_segment(market, 'market')}"
        elif category in ("crypto", "fx", "commodity", "usstock"):
            base = f"/v1/{category}"
        else:
            raise ValueError(f"Unknown category: {category}")
        if symbol is None:
            return f"{base}/{kind}"
        return f"{base}/{kind}/{_safe_path_segment(symbol.upper(), 'symbol')}"

    def price(
        self,
        category: Category,
        symbol: str,
        *,
        market: Market | None = None,
        session: Session | None = None,
    ) -> PricePoint:
        """Fetch a realtime Pyth price quote (Solana payment for paid
        categories). ``market`` is required for ``category='stocks'``."""
        endpoint = self._price_category_path(category, market, "price", symbol)
        params: dict[str, Any] = {}
        if session is not None:
            params["session"] = session
        data = self._get_with_payment_raw(
            endpoint, params=params or None, timeout=DEFAULT_FAST_TIMEOUT
        )
        return PricePoint(
            symbol=data.get("symbol", symbol.upper()),
            price=data.get("price"),
            publish_time=data.get("publishTime"),
            confidence=data.get("confidence"),
            feed_id=data.get("feedId"),
            **{
                k: v
                for k, v in data.items()
                if k not in {"symbol", "price", "publishTime", "confidence", "feedId"}
            },
        )

    def price_history(
        self,
        category: Category,
        symbol: str,
        *,
        resolution: Resolution = "D",
        from_ts: int,
        to_ts: int,
        market: Market | None = None,
        session: Session | None = None,
    ) -> PriceHistoryResponse:
        """Fetch OHLC bars between two Unix timestamps (seconds)."""
        endpoint = self._price_category_path(category, market, "history", symbol)
        params: dict[str, Any] = {"resolution": resolution, "from": from_ts, "to": to_ts}
        if session is not None:
            params["session"] = session
        data = self._get_with_payment_raw(endpoint, params=params, timeout=DEFAULT_FAST_TIMEOUT)
        return PriceHistoryResponse(
            symbol=data.get("symbol", symbol.upper()),
            resolution=data.get("resolution", resolution),
            bars=data.get("bars", []),
            **{k: v for k, v in data.items() if k not in {"symbol", "resolution", "bars"}},
        )

    def list_symbols(
        self,
        category: Category,
        *,
        q: str | None = None,
        limit: int = 100,
        market: Market | None = None,
    ) -> SymbolListResponse:
        """List available symbols in a Pyth category (free discovery)."""
        endpoint = self._price_category_path(category, market, "list", None)
        params: dict[str, Any] = {"limit": limit}
        if q:
            params["q"] = q
        data = self._get_with_payment_raw(endpoint, params=params, timeout=DEFAULT_FAST_TIMEOUT)
        if isinstance(data, list):
            return SymbolListResponse(symbols=data, count=len(data))
        return SymbolListResponse(
            symbols=data.get("symbols", data.get("feeds", [])),
            count=data.get("count"),
            **{k: v for k, v in data.items() if k not in {"symbols", "feeds", "count"}},
        )

    # ------------------------------------------------------------------
    # Multi-chain JSON-RPC (Solana payment)
    # ------------------------------------------------------------------

    def rpc(
        self,
        network: str,
        method: str,
        params: list[Any] | None = None,
        *,
        id: str | int = 1,
    ) -> RpcResponse:
        """Make a single JSON-RPC 2.0 call (Solana payment, flat $0.002).

        Mirrors ``RPCClient.call``. ``network`` may be a chain name or alias
        (``eth``, ``sol``, ``base`` …); the gateway resolves it.
        """
        _safe_path_segment(network, "network")
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": id, "method": method}
        if params is not None:
            body["params"] = params
        data = self._request_with_payment_raw(f"/v1/rpc/{network}", body)
        return self._rpc_response(data, self._last_raw_headers, network)

    def rpc_batch(self, network: str, requests: list[dict[str, Any]]) -> list[RpcResponse]:
        """Make a JSON-RPC 2.0 batch call (Solana payment, $0.002 x N)."""
        if not requests:
            raise ValueError("batch requires at least one request")
        _safe_path_segment(network, "network")
        body: list[dict[str, Any]] = []
        for i, req in enumerate(requests):
            if "method" not in req:
                raise ValueError(f"batch request {i} is missing 'method'")
            body.append({"jsonrpc": "2.0", "id": i + 1, **req})
        data = self._request_with_payment_raw(f"/v1/rpc/{network}", body)  # type: ignore[arg-type]
        headers = self._last_raw_headers
        if not isinstance(data, list):
            data = [data]
        return [self._rpc_response(item, headers, network) for item in data]

    def search(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        max_results: int = 10,
        from_date: str | None = None,
        to_date: str | None = None,
        timeout: float | None = None,
    ) -> SearchResult:
        """Standalone search (Solana payment).

        ``timeout`` overrides the per-call HTTP timeout (defaults to
        ``DEFAULT_SEARCH_TIMEOUT`` — deep web/X tool-use can run minutes).
        """
        body: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
        }
        if sources is not None:
            body["sources"] = sources
        if from_date is not None:
            body["from_date"] = from_date
        if to_date is not None:
            body["to_date"] = to_date

        eff_timeout = timeout if timeout is not None else self._search_timeout
        data = self._request_with_payment_raw("/v1/search", body, timeout=eff_timeout)
        return SearchResult(**data)

    def decisions(
        self,
        input: str | list[dict[str, Any]],
        questions: list[dict[str, Any]],
        *,
        model: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> DecisionsResponse:
        """
        Typed judgments (OpenAI Decisions-compatible, ``gpt-6-luna``): one typed
        answer per question instead of text.

        Each question has a fixed answer space: ``predicate`` (probability that
        it holds), ``choice`` (one of your ``choices[].value``, with per-value
        probabilities) or ``score`` (position on ``levels``, lowest first).
        Only input tokens are billed. With a wallet the 402 quotes an
        upper-bound estimate of them plus the $0.001 fee, and that quote
        settles; with an API key the account pays the reported tokens. A request
        over the gateway's limits is refused with a 400 before payment. A
        ``choice`` always picks one of your values: give it a ``none`` value.

        Raises:
            ValueError: on a malformed request, before anything is sent.

        Example:
            result = client.decisions(
                "My card was charged twice for one order.",
                [
                    {"type": "predicate", "name": "urgent",
                     "instructions": "Does this need a reply today?"},
                    {"type": "choice", "name": "team", "instructions": "Which team owns this?",
                     "choices": [{"value": "billing", "description": "payments and refunds"},
                                 {"value": "shipping", "description": "delivery"},
                                 {"value": "none", "description": "fits no team"}]},
                ],
            )
            print(result.answers[0]["probability"], result.answers[1]["choice"])
        """
        body = build_decisions_body(input, questions, model=model, metadata=metadata)
        data = self._request_with_payment_raw("/v1/decisions", body)
        return DecisionsResponse(**data)

    # ── Prediction Markets (Powered by Predexon) ────────────────────────────

    def pm(self, path: str, **params: Any) -> dict[str, Any]:
        """Query Predexon prediction market data (GET, Solana payment). Powered by Predexon."""
        return self._get_with_payment_raw(f"/v1/pm/{path}", params or None)

    def pm_query(self, path: str, query: dict[str, Any]) -> dict[str, Any]:
        """Structured query for Predexon data (POST, Solana payment). Powered by Predexon."""
        return self._request_with_payment_raw(f"/v1/pm/{path}", query)

    def pm_markets(self, **params: Any) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/markets`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; calling it fails immediately
        instead of after a paid round trip.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/markets was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    def pm_listings(self, **params: Any) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/markets/listings`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; calling it fails immediately
        instead of after a paid round trip.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/markets/listings was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    def pm_outcome(self, predexon_id: str) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/outcomes/{predexon_id}`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; calling it fails immediately
        instead of after a paid round trip.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/outcomes/{predexon_id} was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    def pm_polymarket_markets(self, **params: Any) -> dict[str, Any]:
        """List Polymarket markets (Predexon v2). Tier 1 ($0.001/call)."""
        return self.pm("polymarket/markets", **params)

    def pm_polymarket_events(self, **params: Any) -> dict[str, Any]:
        """List Polymarket events (Predexon v2). Tier 1 ($0.001/call)."""
        return self.pm("polymarket/events", **params)

    def pm_polymarket_markets_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket markets with cursor-based keyset pagination. Tier 1 ($0.001/call)."""
        return self.pm("polymarket/markets/keyset", **params)

    def pm_polymarket_events_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket events with cursor-based keyset pagination. Tier 1 ($0.001/call)."""
        return self.pm("polymarket/events/keyset", **params)

    def pm_polymarket_positions(self, **params: Any) -> dict[str, Any]:
        """Polymarket open positions (per-wallet, market-level PnL).
        Tier 1 ($0.001/call)."""
        return self.pm("polymarket/positions", **params)

    def pm_polymarket_trades(self, **params: Any) -> dict[str, Any]:
        """Recent Polymarket trades. Tier 1 ($0.001/call)."""
        return self.pm("polymarket/trades", **params)

    def pm_polymarket_leaderboard(self, **params: Any) -> dict[str, Any]:
        """Polymarket trader leaderboard. Tier 1 ($0.001/call)."""
        return self.pm("polymarket/leaderboard", **params)

    def pm_kalshi_markets(self, **params: Any) -> dict[str, Any]:
        """List Kalshi markets. Tier 1 ($0.001/call)."""
        return self.pm("kalshi/markets", **params)

    def pm_limitless_markets(self, **params: Any) -> dict[str, Any]:
        """List Limitless markets. Tier 1 ($0.001/call)."""
        return self.pm("limitless/markets", **params)

    def pm_sports_categories(self) -> dict[str, Any]:
        """List available sports categories. Tier 1 ($0.001/call).

        .. warning::
           Upstream is returning 500 for every ``sports/*`` path as of
           2026-08-04. The route still resolves, so this keeps working the
           moment Predexon restores it, but do not build on it yet.
        """
        return self.pm("sports/categories")

    def pm_sports_markets(self, **params: Any) -> dict[str, Any]:
        """List sports markets grouped by game. Tier 1 ($0.001/call).

        .. warning::
           Upstream is returning 500 for every ``sports/*`` path as of
           2026-08-04. The route still resolves, so this keeps working the
           moment Predexon restores it, but do not build on it yet.
        """
        return self.pm("sports/markets", **params)

    def pm_wallet_identity(self, wallet: str) -> dict[str, Any]:
        """Identity + profile for one wallet. Tier 2 ($0.005/call)."""
        return self.pm(f"polymarket/wallet/identity/{wallet}")

    def pm_wallet_identities(self, addresses: list[str]) -> dict[str, Any]:
        """Bulk identity for up to 200 wallet addresses. Tier 2 ($0.005/call)."""
        return self.pm_query("polymarket/wallet/identities", {"addresses": addresses})

    def pm_wallet_cluster(self, address: str) -> dict[str, Any]:
        """Wallet-cluster discovery (on-chain transfers + identity proofs).
        Tier 2 ($0.005/call)."""
        return self.pm(f"polymarket/wallet/{address}/cluster")

    # ── Exa Web Search (Powered by Exa) ─────────────────────────────────────

    def exa(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Generic Exa endpoint proxy (POST, Solana payment). Powered by Exa.

        Args:
            path: Exa endpoint — one of: "search", "find-similar", "contents", "answer"
            body: Request body (see Exa API docs)

        Example::

            result = client.exa("search", {"query": "latest AI research", "numResults": 5})
        """
        return self._request_with_payment_raw(f"/v1/exa/{path}", body, timeout=self._search_timeout)

    def exa_search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Neural and keyword web search via Exa (Solana payment, $0.01/request).

        Args:
            query: Search query string
            **kwargs: Additional Exa parameters (numResults, category, useAutoprompt, etc.)

        Example::

            results = client.exa_search("latest AI papers", numResults=5)
        """
        return self._request_with_payment_raw(
            "/v1/exa/search", {"query": query, **kwargs}, timeout=self._search_timeout
        )

    def exa_find_similar(self, url: str, **kwargs: Any) -> dict[str, Any]:
        """Find pages semantically similar to a given URL via Exa (Solana payment, $0.01/request).

        Args:
            url: URL to find similar pages for
            **kwargs: Additional Exa parameters (numResults, etc.)

        Example::

            results = client.exa_find_similar("https://openai.com/research/gpt-4", numResults=5)
        """
        return self._request_with_payment_raw(
            "/v1/exa/find-similar", {"url": url, **kwargs}, timeout=self._search_timeout
        )

    def exa_contents(self, urls: list[str], **kwargs: Any) -> dict[str, Any]:
        """Extract full text content from URLs via Exa (Solana payment, $0.002/URL).

        Args:
            urls: List of URLs to extract content from
            **kwargs: Additional Exa parameters (text, highlights, summary, etc.)

        Example::

            data = client.exa_contents(["https://arxiv.org/abs/2303.08774"])
        """
        return self._request_with_payment_raw(
            "/v1/exa/contents", {"urls": urls, **kwargs}, timeout=self._search_timeout
        )

    def exa_answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """AI-generated answer grounded in live web search via Exa (Solana payment, $0.01/request).

        Args:
            query: Question to answer
            **kwargs: Additional Exa parameters

        Example::

            answer = client.exa_answer("What is the current state of AI safety research?")
        """
        return self._request_with_payment_raw(
            "/v1/exa/answer", {"query": query, **kwargs}, timeout=self._search_timeout
        )

    # ── DefiLlama (DeFi protocols / TVL / yields / prices) ──────────────────

    def defi(self, path: str, **params: Any) -> dict[str, Any]:
        """Query DefiLlama DeFi data (GET, Solana payment). $0.005/call
        ($0.001 for prices/{coins})."""
        return self._get_with_payment_raw(f"/v1/defillama/{path}", params or None)

    def defi_protocols(self) -> dict[str, Any]:
        """All DeFi protocols with TVL ($0.005/call)."""
        return self.defi("protocols")

    def defi_protocol(self, slug: str) -> dict[str, Any]:
        """Single protocol details + historical TVL ($0.005/call)."""
        return self.defi(f"protocol/{slug}")

    def defi_chains(self) -> dict[str, Any]:
        """Current TVL of every chain ($0.005/call)."""
        return self.defi("chains")

    def defi_yields(self, **params: Any) -> dict[str, Any]:
        """Yield pools with APY/TVL ($0.005/call)."""
        return self.defi("yields", **params)

    def defi_prices(self, coins: list[str] | str) -> dict[str, Any]:
        """Token price lookup ($0.001/call)."""
        joined = ",".join(coins) if isinstance(coins, list) else coins
        return self.defi(f"prices/{joined}")

    # ── 0x DEX (swap quotes + gasless) — free passthrough ───────────────────

    def dex(
        self,
        path: str,
        *,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        """Query the 0x Swap / Gasless APIs (free — no x402 payment)."""
        endpoint = f"/v1/zerox/{path}"
        if method.upper() == "POST":
            return self._request_with_payment_raw(endpoint, body or {})
        return self._get_with_payment_raw(endpoint, params or None)

    def dex_price(self, **params: Any) -> dict[str, Any]:
        """Indicative Permit2 swap price — no commitment (free)."""
        return self.dex("price", **params)

    def dex_quote(self, **params: Any) -> dict[str, Any]:
        """Firm Permit2 swap quote with permit2.eip712 + tx data (free)."""
        return self.dex("quote", **params)

    def dex_gasless_price(self, **params: Any) -> dict[str, Any]:
        """Gasless indicative price quote (free)."""
        return self.dex("gasless/price", **params)

    def dex_gasless_quote(self, **params: Any) -> dict[str, Any]:
        """Gasless firm quote — returns trade.eip712 to sign (free)."""
        return self.dex("gasless/quote", **params)

    def dex_gasless_submit(self, body: dict[str, Any]) -> dict[str, Any]:
        """Submit a signed gasless trade; the 0x relayer pays gas (free)."""
        return self.dex("gasless/submit", method="POST", body=body)

    def dex_gasless_status(self, trade_hash: str) -> dict[str, Any]:
        """Poll a gasless trade's status by tradeHash (free)."""
        return self.dex(f"gasless/status/{trade_hash}")

    def dex_chains(self) -> dict[str, Any]:
        """Chains where the Swap API is supported (free)."""
        return self.dex("swap/chains")

    def dex_gasless_chains(self) -> dict[str, Any]:
        """Chains where the Gasless API is supported (free)."""
        return self.dex("gasless/chains")

    # ── Modal Sandbox (pay-per-call cloud compute) ───────────────────────────

    def modal(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call the Modal sandbox compute API (POST, Solana payment)."""
        return self._request_with_payment_raw(f"/v1/modal/{path}", body or {})

    def modal_sandbox_create(self, **body: Any) -> dict[str, Any]:
        """Create a sandboxed compute environment.

        Small sandboxes (up to 300 s, 1 CPU, 1024 MB) pay a flat $0.01 CPU or
        $0.05-$0.40 GPU; larger or longer ones pay the hourly rate for the
        requested lifetime, upfront. The 402 quote is the exact price.
        """
        return self.modal("sandbox/create", body)

    def modal_sandbox_exec(
        self, sandbox_id: str, command: list[str], **body: Any
    ) -> dict[str, Any]:
        """Execute a command in a sandbox; returns stdout/stderr ($0.001)."""
        return self.modal("sandbox/exec", {"sandbox_id": sandbox_id, "command": command, **body})

    def modal_sandbox_status(self, sandbox_id: str) -> dict[str, Any]:
        """Check a sandbox's status ($0.001)."""
        return self.modal("sandbox/status", {"sandbox_id": sandbox_id})

    def modal_sandbox_terminate(self, sandbox_id: str) -> dict[str, Any]:
        """Terminate a sandbox ($0.001)."""
        return self.modal("sandbox/terminate", {"sandbox_id": sandbox_id})


# ===========================================================================
# AsyncSolanaLLMClient — async mirror of SolanaLLMClient (chat only, v0.22.0)
# ===========================================================================
#
# Scope for the first release: chat completions, sync **and** streaming. Image,
# music, video, exa, predexon are sync-only on Solana for now — same as the
# Solana sync class shipped initially. They can be added in follow-up releases.


class AsyncSolanaLLMClient:
    """
    Async BlockRun Solana LLM Client — pays via Solana USDC x402.

    Mirrors :class:`SolanaLLMClient` but exposes ``await``-able methods so
    Python ``asyncio`` callers (FastAPI handlers, LiteLLM Proxy, etc.) don't
    have to thread-pool around blocking I/O.

    Usage::

        client = AsyncSolanaLLMClient()                  # SOLANA_WALLET_KEY env
        resp = await client.chat_completion(
            "openai/gpt-6.2-sol",
            [{"role": "user", "content": "gm Solana"}],
        )
        await client.close()
    """

    SOLANA_API_URL = SOLANA_API_URL
    _STREAM_5XX_STATUSES = SolanaLLMClient._STREAM_5XX_STATUSES
    _STREAM_5XX_BACKOFFS = SolanaLLMClient._STREAM_5XX_BACKOFFS
    _MAX_PAYMENT_RETRIES = SolanaLLMClient._MAX_PAYMENT_RETRIES
    _PAYMENT_RETRY_BACKOFFS = SolanaLLMClient._PAYMENT_RETRY_BACKOFFS

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str = SOLANA_API_URL,
        rpc_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        image_timeout: float = DEFAULT_IMAGE_TIMEOUT,
        search_timeout: float = DEFAULT_SEARCH_TIMEOUT,
        rpc_headers: dict[str, str] | None = None,
        transaction_log: bool | str | os.PathLike[str] | None = None,
        max_cost_per_call: float | None = None,
        max_session_cost: float | None = None,
    ) -> None:
        """Async mirror of :class:`SolanaLLMClient.__init__`. Same env-var
        fallback for ``rpc_url`` / ``rpc_headers`` — see
        :func:`_resolve_rpc_config`. ``transaction_log`` works the same way
        — opt-in per-call log to a project folder (default ``./log/``)."""
        # An API key answers the chain question rather than being answered by
        # it: api.blockrun.ai settles from credit, so there is no Solana
        # transfer to sign, no wallet to load, and no reason to require the
        # x402 SDK at all. Checked before the import guard for exactly that
        # reason.
        api_key = resolve_api_key(private_key)
        if not api_key and not _HAS_X402:
            raise ImportError(
                "Solana payment requires the x402 SDK. "
                "Install with: pip install blockrun-llm[solana]"
            )
        from .solana_wallet import load_solana_wallet

        key = (
            None
            if api_key
            else (
                private_key
                or os.environ.get("SOLANA_WALLET_KEY")
                or load_solana_wallet()  # disk: newest ~/.*/solana-wallet.json, else ~/.blockrun/.solana-session
            )
        )
        if not api_key and not key:
            raise missing_credential_error(
                extra="Set SOLANA_WALLET_KEY, or keep a Solana wallet on disk "
                "(~/.<provider>/solana-wallet.json or ~/.blockrun/.solana-session)"
            )
        self.api_key = api_key
        self._private_key = key
        if api_key:
            # A key is answered by api.blockrun.ai, never by sol.blockrun.ai —
            # so the Solana default must not reach the account rail. An
            # api_url the caller actually typed still wins, as it does on
            # every other client.
            override = None if api_url == SOLANA_API_URL else api_url
            self._api_url = api_key_base_url(override)
            validate_api_url(self._api_url)
        else:
            validate_api_url(api_url)
            self._api_url = api_url.rstrip("/")
        # Model pricing cache for smart routing
        self._model_pricing_cache: dict[str, dict[str, float]] | None = None

        resolved_url, resolved_headers = _resolve_rpc_config(rpc_url, rpc_headers)
        self._rpc_url = resolved_url
        self._rpc_headers = resolved_headers

        self._timeout = timeout
        self._image_timeout = image_timeout
        self._search_timeout = search_timeout
        self._client = httpx.AsyncClient(timeout=timeout, headers=auth_headers(api_key))
        self._session_total_usd = 0.0
        # Opt-in spend limits. None (the default) means unlimited, which is the
        # behavior every release before 1.9.0 had: every 402 quote was signed
        # automatically with nothing compared against anything.
        self._max_cost_per_call = resolve_spend_limit(
            max_cost_per_call, "BLOCKRUN_MAX_COST_PER_CALL"
        )
        self._max_session_cost = resolve_spend_limit(max_session_cost, "BLOCKRUN_MAX_SESSION_COST")
        self._session_calls = 0
        self._last_call_cost: float = 0.0
        self._address: str | None = None

        log_dir = _resolve_log_dir(transaction_log)
        self._tx_logger: TransactionLogger | None = (
            TransactionLogger(log_dir) if log_dir is not None else None
        )
        self._last_settlement: dict[str, Any] | None = None
        # Response headers from the most recent raw paid POST — consumed by
        # rpc()/music()/speech() to surface the settlement receipt + gateway
        # metadata the shared JSON-only helper would otherwise drop. Read it
        # immediately after the helper returns (no intervening await).
        self._last_raw_headers: httpx.Headers | None = None
        # (challenge, signed payload) of the most recent raw paid POST: music
        # polls a slow track against the terms it paid. Held per thread / per
        # asyncio task (see the property), never on the shared client.
        self._raw_payment_var: ContextVar[tuple[Any, Any] | None] = ContextVar(
            f"blockrun_raw_payment_{id(self)}", default=None
        )

        # The wallet's ed25519 key for poll ownership proofs; see the sync class.
        self._poll_keypair: Any = None
        if api_key:
            self._x402_client = None
            self._payment_lock = None
            return

        # Async x402 client + same SVM signer the sync class uses.
        from x402 import x402Client  # local import to keep optional dep clean

        self._x402_client = x402Client()
        try:
            signer = _create_signer(self._private_key)
        except Exception as e:
            # Parity with the Base client, which validates the resolved key up
            # front: turn a malformed key (incl. one auto-loaded from disk) into
            # a clean error instead of a raw base58/solders exception.
            raise ValueError(
                "Invalid Solana private key (expected a base58-encoded keypair " "or 32-byte seed)."
            ) from e
        _register_svm_with_headers(self._x402_client, signer, resolved_url, resolved_headers)
        self._poll_keypair = poll_keypair_of(signer)
        # Lazily created on first sign (avoids binding asyncio.Lock to a loop at
        # construction time). Serializes the async signing critical section so a
        # shared client is safe across concurrent coroutines — see _sign_payment.
        self._payment_lock: asyncio.Lock | None = None

    @property
    def _last_raw_payment(self) -> tuple[Any, Any] | None:
        """(challenge, signed payload) of the raw paid POST made by THIS thread
        or asyncio task. A shared client's concurrent music calls must never
        poll (or fall back to paying) against another call's challenge."""
        return self._raw_payment_var.get()

    @_last_raw_payment.setter
    def _last_raw_payment(self, value: tuple[Any, Any] | None) -> None:
        self._raw_payment_var.set(value)

    async def _sign_payment(self, payment_required: Any) -> Any:
        """Task-safe async wrapper around ``x402_client.create_payment_payload``.

        Mirrors the sync :meth:`SolanaLLMClient._sign_payment`: concurrent
        coroutines sharing one client would otherwise race on the x402 client's
        nonce/auth state and trip replay / amount-mismatch rejections under load.
        """
        if self._payment_lock is None:
            self._payment_lock = asyncio.Lock()
        async with self._payment_lock:
            return await self._x402_client.create_payment_payload(payment_required)

    def _capture_settlement(self, response: httpx.Response) -> dict[str, Any] | None:
        """Async-Solana twin of :meth:`SolanaLLMClient._capture_settlement`."""
        header = read_settlement_header(response.headers)
        settlement = decode_settlement_header(header)
        self._last_settlement = settlement
        return settlement

    def _attach_receipt(self, data: Any) -> None:
        """Inject the settlement tx hash from the most recent paid POST into a
        raw response dict under ``txHash`` (mirrors the Base Music/Speech
        clients). No-op on free responses (no receipt header)."""
        tx_hash = _receipt_from_headers(self._last_raw_headers)
        if tx_hash and isinstance(data, dict) and not data.get("txHash"):
            data["txHash"] = tx_hash

    def _log_transaction(
        self,
        endpoint: str,
        body: dict[str, Any],
        response: Any,
        cost_usd: float,
    ) -> None:
        """Async-Solana twin of :meth:`SolanaLLMClient._log_transaction`."""
        logger = self._tx_logger
        if logger is None:
            return
        settlement = self._last_settlement
        self._last_settlement = None
        try:
            logger.log(
                endpoint=endpoint,
                request=body,
                response=response,
                cost_usd=cost_usd,
                model=(body.get("model") if isinstance(body, dict) else None),
                wallet=self.get_wallet_address(),
                network="solana-mainnet" if self.is_solana() else "solana-other",
                client_kind=type(self).__name__,
                settlement=settlement,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Identity / state
    # ------------------------------------------------------------------

    @property
    def payment_mode(self) -> str:
        """Which rail this client pays on: ``"apikey"`` or ``"wallet"``.

        Worth checking once at startup when both a key and a wallet are
        configured in the environment: it is the difference between
        spending credit and spending USDC."""
        return payment_mode(self)

    def get_wallet_address(self) -> str:
        # No address on the account rail: payment comes from prepaid
        # credit, so there is nothing to return but the empty string.
        if self.api_key:
            return ""
        if not self._address:
            self._address = get_solana_public_key(self._private_key)
        return self._address

    def is_solana(self) -> bool:
        return "sol.blockrun.ai" in self._api_url

    def get_spending(self) -> dict[str, Any]:
        return {"total_usd": self._session_total_usd, "calls": self._session_calls}

    def _billing_meta(self) -> dict[str, str | None]:
        return {
            "wallet": self.get_wallet_address(),
            "network": "solana-mainnet" if self.is_solana() else "solana-other",
            "client_kind": type(self).__name__,
        }

    # ------------------------------------------------------------------
    # Non-streaming chat
    # ------------------------------------------------------------------

    async def _get_model_pricing(self) -> dict[str, dict[str, float]]:
        """Model pricing for smart routing (cached for the client's lifetime)."""
        if self._model_pricing_cache is not None:
            return self._model_pricing_cache
        pricing = build_model_pricing(await self.list_models())
        self._model_pricing_cache = pricing
        return pricing

    async def route(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        routing_profile: RoutingProfile = "auto",
        requires_structured_output: bool = False,
    ) -> RoutingDecision:
        """Inspect a Solana routing decision without making or paying for a call."""
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=requires_structured_output,
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        return RoutingDecision(**decision)

    async def smart_chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        routing_profile: RoutingProfile = "auto",
        timeout: float | None = None,
    ) -> SmartChatResponse:
        """Async smart chat with automatic model routing, paid on Solana."""
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        response = await self.chat(
            decision["model"],
            prompt,
            system=system,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            temperature=temperature,
            timeout=timeout,
            fallback_models=decision.get("fallbacks") or None,
        )
        return SmartChatResponse(
            response=response,
            model=decision["model"],
            routing=RoutingDecision(**decision),
        )

    async def smart_chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        routing_profile: RoutingProfile = "auto",
    ) -> SmartChatCompletionResponse:
        """Async smart routing for a full message list, paid on Solana."""
        view = routing_text(messages)
        decision = route_with_catalog(
            view["prompt"],
            view["system_prompt"],
            max_tokens or DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=response_format is not None,
            tools=tools,
            tool_choice=tool_choice,
            conversation_chars=view["conversation_chars"],
            has_vision=view["has_vision"],
            search=requests_search(search, search_parameters or None, tools),
            minimum_payment_usd=SOLANA_MINIMUM_PAYMENT_USD,
        )
        response = await self.chat_completion(
            decision["model"],
            messages,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            temperature=temperature,
            top_p=top_p,
            search=search,
            search_parameters=search_parameters,
            tools=tools,
            tool_choice=tool_choice,
            timeout=timeout,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models or decision.get("fallbacks") or None,
        )
        return SmartChatCompletionResponse(
            response=response,
            model=decision["model"],
            routing=RoutingDecision(**decision),
        )

    async def chat(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        search: bool = False,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        result = await self.chat_completion(
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            search=search,
            timeout=timeout,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models,
        )
        return result.choices[0].message.content or ""

    async def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        timeout: float | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
    ) -> ChatResponse:
        # `blockrun/auto` | `blockrun/eco` | `blockrun/premium` select a routing
        # profile rather than a model.
        virtual_profile = routing_profile_for_model(model)
        if virtual_profile is not None:
            return (
                await self.smart_chat_completion(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    search=search,
                    search_parameters=search_parameters,
                    tools=tools,
                    tool_choice=tool_choice,
                    timeout=timeout,
                    response_format=response_format,
                    stop=stop,
                    fallback_models=fallback_models,
                    routing_profile=virtual_profile,  # type: ignore[arg-type]
                )
            ).response

        validate_max_tokens(max_tokens)
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        require_search_model(
            [model, *(fallback_models or [])], search, search_parameters or None, tools
        )
        if search_parameters:
            body["search_parameters"] = search_parameters
        elif search:
            body["search_parameters"] = {"mode": "on"}
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Same recovery walk as the sync client: transient upstream failures
        # step to the next ranked model, a settled payment never retries.
        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None
        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            try:
                return await self._request_with_payment(
                    "/v1/chat/completions", body, timeout=timeout
                )
            except Exception as exc:
                if not _should_fallback_solana(exc) or i + 1 >= len(attempts):
                    raise
                last_exc = exc
                sys.stderr.write(
                    f"[blockrun_llm] solana {attempt_model} -> {attempts[i + 1]} "
                    f"({type(exc).__name__}: {str(exc)[:80]})\n"
                )
        assert last_exc is not None
        raise last_exc

    async def list_models(self) -> list[dict[str, Any]]:
        resp = await self._client.get(f"{self._api_url}/v1/models")
        resp.raise_for_status()
        return resp.json().get("data", [])

    # ------------------------------------------------------------------
    # Streaming chat
    # ------------------------------------------------------------------

    async def chat_completion_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool = False,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        timeout: float | None = None,
    ) -> AsyncSolanaIterator:
        """Async streaming. Same protocol semantics as the sync
        :meth:`SolanaLLMClient.chat_completion_stream`; only the iteration
        protocol differs (``async for``)."""
        validate_max_tokens(max_tokens)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        require_search_model(
            [model, *(fallback_models or [])], search, search_parameters or None, tools
        )
        if search_parameters:
            body["search_parameters"] = search_parameters
        elif search:
            body["search_parameters"] = {"mode": "on"}
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None

        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            inner = self._stream_with_payment("/v1/chat/completions", body, timeout=timeout)
            chunks_yielded = 0
            try:
                async for chunk in inner:
                    chunks_yielded += 1
                    yield chunk
                return
            except Exception as exc:
                if chunks_yielded > 0:
                    raise
                if not _should_fallback_solana(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] async solana stream {attempt_model} -> "
                        f"{next_model} ({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
        assert last_exc is not None
        raise last_exc

    async def _stream_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
    ):
        """Whole-request payment-retry wrapper around :meth:`_stream_once`
        (async). Re-runs the paid request on a PRE-BROADCAST payment rejection,
        only before the first chunk is yielded; a settlement failure is
        terminal. See _MAX_PAYMENT_RETRIES."""
        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            yielded = 0
            try:
                async for chunk in self._stream_once(endpoint, body, timeout=timeout):
                    yielded += 1
                    yield chunk
                return
            except PaymentError as exc:
                if (
                    yielded > 0
                    or not _is_safe_resign_error(exc)
                    or payment_attempt >= self._MAX_PAYMENT_RETRIES
                ):
                    raise
                await asyncio.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

    async def _stream_once(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
    ):
        """Async version of :meth:`SolanaLLMClient._stream_once`."""
        url = f"{self._api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout
        backoffs = self._STREAM_5XX_BACKOFFS

        # ----- Phase 1: probe (no payment header) -----
        payment_headers: dict[str, str] | None = None
        cost_usd = 0.0

        for attempt in range(len(backoffs) + 1):
            async with self._client.stream(
                "POST", url, json=body, headers=req_headers, timeout=eff_timeout
            ) as resp1:
                if resp1.status_code == 200:
                    async for chunk in self._aiter_sse_chunks(resp1):
                        yield chunk
                    return
                await resp1.aread()
                if resp1.status_code == 402:
                    # Account rail: a 402 is the account being out of credit, not a
                    # challenge to sign. Nothing here can sign, so say so plainly.
                    raise_for_api_key_402(resp1, self.api_key)
                    payment_headers, cost_usd = await self._sign_payment_from_response(resp1)
                    break
                # Account rail: this request carried the key and was the billed one,
                # so a 5xx is never replayed (it could bill twice). Only the wallet
                # rail's unsigned probe reaches the retry below.
                raise_for_api_key_5xx(resp1, self.api_key)
                if resp1.status_code in self._STREAM_5XX_STATUSES and attempt < len(backoffs):
                    import asyncio

                    await asyncio.sleep(backoffs[attempt])
                    continue
                self._raise_stream_error(resp1, after_payment=False)
        else:
            raise APIError("solana stream probe exhausted retries", 0, None)

        # ----- Phase 2: stream with PAYMENT-SIGNATURE -----
        assert payment_headers is not None
        first_5xx: httpx.Response | None = None
        try:
            for attempt in range(len(backoffs) + 1):
                async with self._client.stream(
                    "POST", url, json=body, headers=payment_headers, timeout=eff_timeout
                ) as resp2:
                    if resp2.status_code == 200:
                        if cost_usd > 0:
                            # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
                            # no money moved, so book $0, not the quote.
                            cost_usd = booked_cost_usd(resp2.headers, cost_usd)
                            self._session_calls += 1
                            self._session_total_usd += cost_usd
                            self._last_call_cost = cost_usd
                            self._capture_settlement(resp2)
                        async for chunk in self._aiter_and_archive(resp2, body, cost_usd):
                            yield chunk
                        return
                    await resp2.aread()
                    if resp2.status_code == 402:
                        # Account rail: a 402 is the account being out of credit, not a
                        # challenge to sign. Nothing here can sign, so say so plainly.
                        raise_for_api_key_402(resp2, self.api_key)
                        raise _refused_after_paid_5xx(resp2, first_5xx)
                    if (
                        resp2.status_code in self._STREAM_5XX_STATUSES
                        and attempt < len(backoffs)
                        and not _paid_5xx_reports_payment(resp2)
                    ):
                        if first_5xx is None:
                            first_5xx = resp2
                        import asyncio

                        await asyncio.sleep(backoffs[attempt])
                        continue
                    self._raise_stream_error(resp2, after_payment=True)

        except (httpx.HTTPError, APIError) as exc:
            # Signed above; SPL USDC is gone. Do not let the fallback
            # chain buy a retry on the next model. Re-raise bare so the
            # traceback and __context__ survive.
            _mark_settled(exc)
            raise

    @staticmethod
    async def _aiter_sse_chunks(response: httpx.Response):
        async for raw_line in response.aiter_lines():
            if not raw_line or not raw_line.startswith("data: "):
                continue
            payload = raw_line[6:].strip()
            if payload == "[DONE]":
                return
            try:
                chunk_dict = _json.loads(payload)
            except Exception:
                continue
            # The gateway's mid-stream failure frame: raise, never yield it as
            # model output (see StreamError).
            failure = stream_failure(chunk_dict)
            if failure is not None:
                raise failure
            try:
                yield ChatCompletionChunk(**chunk_dict)
            except Exception:
                yield ChatCompletionChunk.model_construct(**chunk_dict)

    async def _aiter_and_archive(
        self,
        response: httpx.Response,
        body: dict[str, Any],
        cost_usd: float,
    ):
        """Async version of :meth:`SolanaLLMClient._iter_and_archive`."""
        assembled_id: str | None = None
        assembled_model: str | None = None
        assembled_created: int = 0
        content_parts: list[str] = []
        finish_reason: str | None = None
        usage_dict: dict[str, Any] | None = None

        failure: StreamError | None = None
        try:
            async for chunk in self._aiter_sse_chunks(response):
                if chunk.choices:
                    choice = chunk.choices[0]
                    content = stream_choice_content(choice)
                    if content:
                        content_parts.append(content)
                    fr = stream_choice_finish_reason(choice)
                    if fr:
                        finish_reason = fr
                if assembled_id is None:
                    _id, _model, _created = chunk_meta(chunk)
                    if _id:
                        assembled_id = _id
                        assembled_model = _model
                        assembled_created = _created
                _usage = chunk_usage_dict(chunk)
                if _usage is not None:
                    usage_dict = _usage
                # Race-free per-call x402 charge — see LLMClient._iter_and_archive.
                chunk.cost_usd = cost_usd
                yield chunk
        except StreamError as exc:
            # Archive what was paid for, then raise: the ledger row must not
            # depend on the stream having succeeded.
            failure = exc
            finish_reason = "error"

        if cost_usd > 0:
            from .cache import save_to_cache

            response_data: dict[str, Any] = {
                "id": assembled_id or "stream",
                "object": "chat.completion",
                "created": assembled_created or int(__import__("time").time()),
                "model": assembled_model or body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "".join(content_parts),
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "stream": True,
            }
            if usage_dict:
                response_data["usage"] = usage_dict
            if failure is not None:
                response_data["error"] = {
                    "message": str(failure),
                    "code": failure.code,
                    "type": failure.error_type,
                }
            try:
                save_to_cache(
                    "/v1/chat/completions",
                    body,
                    response_data,
                    cost_usd=cost_usd,
                    **self._billing_meta(),
                )
            except Exception:
                pass
            self._log_transaction("/v1/chat/completions", body, response_data, cost_usd)

        if failure is not None:
            failure.partial_content = "".join(content_parts)
            failure.cost_usd = cost_usd
            raise failure

    # ------------------------------------------------------------------
    # Payment + transport helpers
    # ------------------------------------------------------------------

    async def _sign_payment_from_response(
        self,
        response: httpx.Response,
    ) -> tuple[dict[str, str], float]:
        payment_header = SolanaLLMClient._extract_payment_header(response)
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")
        payment_required = decode_payment_required_header(payment_header)
        payment_payload = await self._sign_payment(payment_required)
        # See the sync path: refusing here means nothing is ever sent.
        _enforce_spend_limits(self, float(payment_payload.accepted.amount) / 1e6)
        encoded_payment = encode_payment_signature_header(payment_payload)
        self._last_raw_payment = (payment_required, payment_payload)
        cost_usd = float(payment_payload.accepted.amount) / 1e6
        return (
            {
                "Content-Type": "application/json",
                "User-Agent": _get_user_agent(),
                "PAYMENT-SIGNATURE": encoded_payment,
            },
            cost_usd,
        )

    # Reuse the sync class's pure helper — it doesn't touch async state. Class
    # attribute access unwraps the staticmethod, so it must be re-wrapped: bare,
    # every call bound `self` into `response` and raised TypeError in place of
    # the gateway's error.
    _raise_stream_error = staticmethod(SolanaLLMClient._raise_stream_error)

    async def _request_with_payment(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> ChatResponse:
        """Whole-request payment-retry wrapper around :meth:`_request_once`
        (async). Same policy as the sync path — a PRE-BROADCAST payment
        rejection re-runs the entire request with a fresh signature; a
        settlement failure is terminal. See _MAX_PAYMENT_RETRIES."""
        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return await self._request_once(endpoint, body, timeout=timeout)
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                await asyncio.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    async def _request_once(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> ChatResponse:
        url = f"{self._api_url}{endpoint}"
        headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = await self._client.post(url, json=body, headers=headers, timeout=eff_timeout)
        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            response = await self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            # Past this point the SPL USDC transfer has been signed. Tag
            # anything that escapes so no fallback chain can buy a retry.
            try:
                return await self._handle_payment_and_retry(
                    url, body, response, timeout=eff_timeout
                )
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )
        return ChatResponse(**response.json())

    async def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
        timeout: float | None = None,
    ) -> ChatResponse:
        eff_timeout = timeout if timeout is not None else self._timeout
        payment_headers, cost_usd = await self._sign_payment_from_response(response)

        retry_response = await self._client.post(
            url, json=body, headers=payment_headers, timeout=eff_timeout
        )
        # Re-send the SAME signature once; see _refused_after_paid_5xx.
        first_5xx: httpx.Response | None = None
        if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
            retry_response
        ):
            first_5xx = retry_response
            import asyncio

            await asyncio.sleep(1)
            retry_response = await self._client.post(
                url, json=body, headers=payment_headers, timeout=eff_timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _refused_after_paid_5xx(retry_response, first_5xx)
        if not retry_response.is_success:
            try:
                error_body = retry_response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                retry_response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(retry_response),
            )

        # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
        # no money moved, so book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        response_data = retry_response.json()
        from .cache import save_to_cache

        save_to_cache(
            "/v1/chat/completions",
            body,
            response_data,
            cost_usd=cost_usd,
            **self._billing_meta(),
        )
        self._log_transaction("/v1/chat/completions", body, response_data, cost_usd)
        return ChatResponse(**response_data)

    # ── Raw passthrough request helpers (async, Solana payment) ─────────────

    async def _request_with_payment_raw(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        """Bounded fresh-signature retry wrapper for raw POST endpoints."""
        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return await self._request_with_payment_raw_once(endpoint, body, timeout=timeout)
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                await asyncio.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    async def _request_with_payment_raw_once(
        self, endpoint: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        """POST with Solana x402 payment, returning raw JSON (async mirror of
        the sync :class:`SolanaLLMClient` helper)."""
        from .cache import get_cached, save_to_cache

        # Before the cache check: see the sync helper.
        self._last_raw_payment = None

        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        # Reset per-call receipt headers; only a paid retry repopulates them, so
        # a free/cached model can't inherit a prior call's settlement receipt.
        self._last_raw_headers = None

        url = f"{self._api_url}{endpoint}"
        headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = await self._client.post(url, json=body, headers=headers, timeout=eff_timeout)
        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            await asyncio.sleep(1)
            response = await self._client.post(url, json=body, headers=headers, timeout=eff_timeout)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            payment_headers, cost_usd = await self._sign_payment_from_response(response)
            retry_response = await self._client.post(
                url, json=body, headers=payment_headers, timeout=eff_timeout
            )
            # Re-send the SAME signature once; see _refused_after_paid_5xx.
            first_5xx: httpx.Response | None = None
            if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
                retry_response
            ):
                first_5xx = retry_response
                await asyncio.sleep(1)
                retry_response = await self._client.post(
                    url, json=body, headers=payment_headers, timeout=eff_timeout
                )
            if retry_response.status_code == 402:
                raise _refused_after_paid_5xx(retry_response, first_5xx)
            if not retry_response.is_success:
                try:
                    error_body = retry_response.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                    retry_response.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(retry_response),
                )
            # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
            # no money moved, so book $0, not the quote.
            cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
            self._session_calls += 1
            self._session_total_usd += cost_usd
            self._last_call_cost = cost_usd
            self._capture_settlement(retry_response)
            self._last_raw_headers = retry_response.headers
            result = retry_response.json()
            save_to_cache(endpoint, body, result, cost_usd=cost_usd, **self._billing_meta())
            self._log_transaction(endpoint, body, result, cost_usd)
            return result

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )
        return response.json()

    async def _get_with_payment_raw(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Bounded fresh-signature retry wrapper for raw GET endpoints."""
        for payment_attempt in range(self._MAX_PAYMENT_RETRIES + 1):
            try:
                return await self._get_with_payment_raw_once(
                    endpoint, params=params, timeout=timeout
                )
            except PaymentError as exc:
                if not _is_safe_resign_error(exc) or payment_attempt >= self._MAX_PAYMENT_RETRIES:
                    raise
                await asyncio.sleep(
                    self._PAYMENT_RETRY_BACKOFFS[
                        min(payment_attempt, len(self._PAYMENT_RETRY_BACKOFFS) - 1)
                    ]
                )

        raise PaymentError(  # pragma: no cover - bounded loop always returns or raises
            "Payment retry loop exhausted without a result."
        )

    async def _get_with_payment_raw_once(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """GET with Solana x402 payment, returning raw JSON (async)."""
        from .cache import get_cached, save_to_cache

        cache_key_body = params or {}
        cached = get_cached(endpoint, cache_key_body)
        if cached is not None:
            return cached

        url = f"{self._api_url}{endpoint}"
        headers = {"User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._timeout

        response = await self._client.get(url, params=params, headers=headers, timeout=eff_timeout)
        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            await asyncio.sleep(1)
            response = await self._client.get(
                url, params=params, headers=headers, timeout=eff_timeout
            )

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            payment_headers, cost_usd = await self._sign_payment_from_response(response)
            retry_response = await self._client.get(
                url, params=params, headers=payment_headers, timeout=eff_timeout
            )
            # Re-send the SAME signature once; see _refused_after_paid_5xx.
            first_5xx: httpx.Response | None = None
            if retry_response.status_code in (502, 503) and not _paid_5xx_reports_payment(
                retry_response
            ):
                first_5xx = retry_response
                await asyncio.sleep(1)
                retry_response = await self._client.get(
                    url, params=params, headers=payment_headers, timeout=eff_timeout
                )
            if retry_response.status_code == 402:
                raise _refused_after_paid_5xx(retry_response, first_5xx)
            if not retry_response.is_success:
                try:
                    error_body = retry_response.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{paid_request_error_prefix(retry_response.headers)}: {retry_response.status_code}",
                    retry_response.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(retry_response),
                )
            # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
            # no money moved, so book $0, not the quote.
            cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
            self._session_calls += 1
            self._session_total_usd += cost_usd
            self._last_call_cost = cost_usd
            self._capture_settlement(retry_response)
            result = retry_response.json()
            save_to_cache(
                endpoint, cache_key_body, result, cost_usd=cost_usd, **self._billing_meta()
            )
            self._log_transaction(endpoint, cache_key_body, result, cost_usd)
            return result

        if not response.is_success:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"API error: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )
        return response.json()

    # ── Standalone search (Grok Live Search) ────────────────────────────────

    async def search(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        max_results: int = 10,
        from_date: str | None = None,
        to_date: str | None = None,
        timeout: float | None = None,
    ) -> SearchResult:
        """Standalone search (Solana payment).

        ``timeout`` overrides the per-call HTTP timeout (defaults to
        ``DEFAULT_SEARCH_TIMEOUT`` — deep web/X tool-use can run minutes).
        """
        body: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
        }
        if sources is not None:
            body["sources"] = sources
        if from_date is not None:
            body["from_date"] = from_date
        if to_date is not None:
            body["to_date"] = to_date

        eff_timeout = timeout if timeout is not None else self._search_timeout
        data = await self._request_with_payment_raw("/v1/search", body, timeout=eff_timeout)
        return SearchResult(**data)

    async def decisions(
        self,
        input: str | list[dict[str, Any]],
        questions: list[dict[str, Any]],
        *,
        model: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> DecisionsResponse:
        """
        Typed judgments (OpenAI Decisions-compatible, ``gpt-6-luna``): one typed
        answer per question instead of text.

        Each question has a fixed answer space: ``predicate`` (probability that
        it holds), ``choice`` (one of your ``choices[].value``, with per-value
        probabilities) or ``score`` (position on ``levels``, lowest first).
        Only input tokens are billed. With a wallet the 402 quotes an
        upper-bound estimate of them plus the $0.001 fee, and that quote
        settles; with an API key the account pays the reported tokens. A request
        over the gateway's limits is refused with a 400 before payment. A
        ``choice`` always picks one of your values: give it a ``none`` value.

        Raises:
            ValueError: on a malformed request, before anything is sent.

        Example:
            result = await client.decisions(
                "My card was charged twice for one order.",
                [
                    {"type": "predicate", "name": "urgent",
                     "instructions": "Does this need a reply today?"},
                    {"type": "choice", "name": "team", "instructions": "Which team owns this?",
                     "choices": [{"value": "billing", "description": "payments and refunds"},
                                 {"value": "shipping", "description": "delivery"},
                                 {"value": "none", "description": "fits no team"}]},
                ],
            )
            print(result.answers[0]["probability"], result.answers[1]["choice"])
        """
        body = build_decisions_body(input, questions, model=model, metadata=metadata)
        data = await self._request_with_payment_raw("/v1/decisions", body)
        return DecisionsResponse(**data)

    # ── Balance ─────────────────────────────────────────────────────────────

    async def get_balance(self) -> float:
        # Returning 0 would be the worst available answer: it is
        # indistinguishable from an empty wallet, and an agent gating on it
        # would stop calling a well-funded account.
        if self.api_key:
            raise wallet_only("get_balance")
        """Get USDC balance on Solana (async; matches the sync client API).

        The underlying RPC read is synchronous, so it runs in a worker thread
        to avoid blocking the event loop.
        """
        from .solana_wallet import get_solana_usdc_balance

        return await asyncio.to_thread(
            get_solana_usdc_balance, self.get_wallet_address(), rpc_url=self._rpc_url
        )

    # ── Image generation + editing ──────────────────────────────────────────

    async def image(
        self,
        prompt: str,
        *,
        model: str = "google/nano-banana",
        size: str = "1024x1024",
        n: int = 1,
        quality: str | None = None,
        timeout: float | None = None,
    ) -> ImageResponse:
        """Generate an image from a text prompt (Solana payment).

        Slow models (gpt-image-2, dall-e-3, nano-banana-pro 4K) trigger the
        gateway's async 202 + poll flow; this polls transparently until
        completion and only settles on the final completed poll. If the poll
        budget is exhausted an :class:`APIError` 504 is raised and **no payment
        is taken**.

        Args:
            quality: ``low`` / ``medium`` / ``high`` / ``auto``,
                ``openai/gpt-image-*`` only. See :meth:`SolanaLLMClient.image`.

        Raises:
            ValueError: If ``quality`` is not one of the four accepted values.
        """
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": n,
        }
        validate_image_quality(quality)
        if quality is not None:
            body["quality"] = quality
        data = await self._request_image_with_payment(
            "/v1/images/generations",
            body,
            timeout=timeout,
            max_resigns=SolanaLLMClient.MEDIA_POLL_MAX_RESIGNS,
            settled_at_submit=True,
        )
        return ImageResponse(**data)

    async def image_edit(
        self,
        prompt: str,
        image: str | list[str],
        *,
        model: str = "openai/gpt-image-2",
        mask: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
        quality: str | None = None,
        timeout: float | None = None,
    ) -> ImageResponse:
        """Edit an image using img2img (Solana payment). ``image`` may be a
        single data URI or a list of 1-4 data URIs for multi-image fusion
        (openai/* up to 4, google/* up to 3). Handles the async 202 + poll
        slow path transparently — settlement only happens on completion.

        Args:
            quality: ``low`` / ``medium`` / ``high`` / ``auto``,
                ``openai/gpt-image-*`` only. See :meth:`SolanaLLMClient.image`.

        Raises:
            ValueError: If ``quality`` is not one of the four accepted values.
        """
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "image": image,
            "size": size,
            "n": n,
        }
        if mask is not None:
            body["mask"] = mask
        validate_image_quality(quality)
        if quality is not None:
            body["quality"] = quality

        data = await self._request_image_with_payment(
            "/v1/images/image2image",
            body,
            timeout=timeout,
            max_resigns=SolanaLLMClient.MEDIA_POLL_MAX_RESIGNS,
            settled_at_submit=True,
        )
        return ImageResponse(**data)

    def _absolute_url(self, url: str, job_id: str | None = None) -> str:
        """Resolve a server-supplied relative ``poll_url`` against the API host
        (``api_url`` already includes the trailing ``/api`` — strip it once)."""
        if self.api_key:
            # api.blockrun.ai serves these routes at /v1/... and answers
            # /api/v1/... with wrong_host, so the gateway-minted prefix has to
            # come off. Shared with the Base clients, which also pins the
            # Authorization header to the gateway's own origin; a refusal is
            # an APIError (still a ValueError) naming the accepted job.
            return absolute_poll_url(url, self._api_url, self.api_key, job_id)
        base = self._api_url.removesuffix("/api")
        if url.startswith(("http://", "https://")):
            # The poll loop sends (and re-signs) the wallet's PAYMENT-SIGNATURE
            # against this URL, so an absolute poll_url is pinned to the API
            # host+scheme — a gateway response pointing it elsewhere would leak
            # the signed payment off-host.
            poll, api = httpx.URL(url), httpx.URL(base)
            if (poll.scheme, poll.host) != (api.scheme, api.host):
                raise APIError(
                    "Refusing an absolute poll_url on a different host/scheme than "
                    f"the API ({poll.scheme}://{poll.host} != {api.scheme}://{api.host}); "
                    "the signed payment header must not be sent off-host.",
                    502,
                    {"poll_url": url},
                )
            return url
        return f"{base}{url}"

    # ── Video / music / speech / enrollment / market data (async) ──────────

    async def video(
        self,
        prompt: str,
        *,
        model: str | None = None,
        image_url: str | None = None,
        last_frame_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        reference_videos: list[dict[str, str]] | None = None,
        reference_audios: list[dict[str, str]] | None = None,
        bitrate_mode: str | None = None,
        output_format: str | None = None,
        camera_fixed: bool | None = None,
        safety_identifier: str | None = None,
        real_face_asset_id: str | None = None,
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        generate_audio: bool | None = None,
        seed: int | None = None,
        watermark: bool | None = None,
        return_last_frame: bool | None = None,
        input_type: str | None = None,
        budget_seconds: float | None = None,
        timeout: float | None = None,
    ) -> VideoResponse:
        """Generate a video clip (Solana payment). Async mirror of
        :meth:`SolanaLLMClient.video`."""
        body = SolanaLLMClient._build_video_body(
            prompt,
            model=model,
            image_url=image_url,
            last_frame_url=last_frame_url,
            reference_image_urls=reference_image_urls,
            reference_videos=reference_videos,
            reference_audios=reference_audios,
            bitrate_mode=bitrate_mode,
            output_format=output_format,
            camera_fixed=camera_fixed,
            safety_identifier=safety_identifier,
            real_face_asset_id=real_face_asset_id,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            generate_audio=generate_audio,
            seed=seed,
            watermark=watermark,
            return_last_frame=return_last_frame,
            input_type=input_type,
            api_key_mode=bool(self.api_key),
        )

        data = await self._request_image_with_payment(
            "/v1/videos/generations",
            body,
            timeout=timeout,
            poll_budget_seconds=(
                budget_seconds
                if budget_seconds is not None
                else SolanaLLMClient.VIDEO_POLL_BUDGET_SECONDS
            ),
            poll_interval_seconds=SolanaLLMClient.VIDEO_POLL_INTERVAL_SECONDS,
            max_resigns=SolanaLLMClient.MEDIA_POLL_MAX_RESIGNS,
            label="Video generation",
        )
        return VideoResponse(**data)

    async def video_from_content(
        self,
        content: list[dict[str, Any]],
        *,
        model: str | None = None,
        budget_seconds: float | None = None,
        timeout: float | None = None,
        **options: Any,
    ) -> VideoResponse:
        """Generate a video from a Seedance ``content[]`` body (Solana payment)."""
        if not content:
            raise ValueError("content must be a non-empty list of Seedance content items.")
        body: dict[str, Any] = {"content": content, **options}
        if model is not None:
            body["model"] = model
        data = await self._request_image_with_payment(
            "/v1/videos",
            body,
            timeout=timeout,
            poll_budget_seconds=(
                budget_seconds
                if budget_seconds is not None
                else SolanaLLMClient.VIDEO_POLL_BUDGET_SECONDS
            ),
            poll_interval_seconds=SolanaLLMClient.VIDEO_POLL_INTERVAL_SECONDS,
            max_resigns=SolanaLLMClient.MEDIA_POLL_MAX_RESIGNS,
            label="Video generation",
        )
        return VideoResponse(**data)

    async def _request_audio_with_payment(
        self, endpoint: str, body: dict[str, Any], timeout: float | None, label: str
    ) -> dict[str, Any]:
        """Async mirror of :meth:`SolanaLLMClient._request_audio_with_payment`:
        on the wallet rail a slow track's ``202 + poll_url`` is polled with
        ownership proofs; on the account rail the keyed first POST is the
        billed submit, so no 5xx replay and a 202 job is polled unsigned."""
        if not self.api_key:
            data = await self._request_with_payment_raw(endpoint, body, timeout=timeout)
            if not _is_pending_media_job(data):
                return data
            # The receipt callers attach is the paid POST's, not a poll's.
            paid_headers = self._last_raw_headers
            required, payload = self._last_raw_payment or (None, None)
            try:
                return await self._poll_media_job(
                    endpoint,
                    body,
                    data,
                    eff_timeout=timeout if timeout is not None else self._timeout,
                    poll_budget_seconds=SolanaLLMClient.AUDIO_POLL_BUDGET_SECONDS,
                    poll_interval_seconds=SolanaLLMClient.AUDIO_POLL_INTERVAL_SECONDS,
                    max_resigns=SolanaLLMClient.MEDIA_POLL_MAX_RESIGNS,
                    label=label,
                    settled_at_submit=True,
                    account_job=False,
                    payment_required=required,
                    encoded_payment=(
                        encode_payment_signature_header(payload) if payload is not None else None
                    ),
                    cost_usd=self._last_call_cost,
                    orig_amount=payload.accepted.amount if payload is not None else None,
                    orig_pay_to=payload.accepted.pay_to if payload is not None else None,
                    book_completion=False,
                    submit_headers=paid_headers,
                )
            except (httpx.HTTPError, APIError) as exc:
                # The track was paid for at POST: nothing may buy a retry.
                _mark_settled(exc)
                raise
            finally:
                self._last_raw_headers = paid_headers
        self._last_raw_headers = None
        return await self._request_image_with_payment(
            endpoint,
            body,
            timeout=timeout if timeout is not None else self._timeout,
            poll_budget_seconds=SolanaLLMClient.AUDIO_POLL_BUDGET_SECONDS,
            poll_interval_seconds=SolanaLLMClient.AUDIO_POLL_INTERVAL_SECONDS,
            label=label,
        )

    async def music(
        self,
        prompt: str,
        *,
        model: str | None = None,
        instrumental: bool = True,
        lyrics: str | None = None,
        duration_seconds: int | None = None,
        timeout: float | None = None,
    ) -> MusicResponse:
        """Generate a music track (Solana payment).

        ``model``: ``minimax/music-2.5+`` (default), ``google/lyria-3.5``,
        ``google/lyria-3-clip`` or ``elevenlabs/music-v2.5`` (per second, no
        lyrics). ``duration_seconds`` as in ``SolanaLLMClient.music``.
        """
        if instrumental and lyrics and lyrics.strip():
            raise ValueError("Cannot specify lyrics when instrumental is True")
        validate_music_duration_seconds(duration_seconds)
        body: dict[str, Any] = {
            "model": model or SolanaLLMClient.MUSIC_DEFAULT_MODEL,
            "prompt": prompt,
            "instrumental": instrumental,
        }
        if lyrics and lyrics.strip():
            body["lyrics"] = lyrics.strip()
        if duration_seconds is not None:
            body["duration_seconds"] = duration_seconds
        data = await self._request_audio_with_payment(
            "/v1/audio/generations", body, timeout, "Music generation"
        )
        self._attach_receipt(data)
        return MusicResponse(**data)

    async def speech(
        self,
        input: str,
        *,
        model: str | None = None,
        voice: str | None = None,
        response_format: str | None = None,
        speed: float | None = None,
        timeout: float | None = None,
    ) -> SpeechResponse:
        """Synthesize speech from text (Solana payment)."""
        body: dict[str, Any] = {
            "model": model or SolanaLLMClient.SPEECH_DEFAULT_MODEL,
            "input": input,
        }
        if voice:
            body["voice"] = voice
        if response_format:
            body["response_format"] = response_format
        if speed is not None:
            body["speed"] = speed
        data = await self._request_audio_with_payment("/v1/audio/speech", body, timeout, "Speech")
        self._attach_receipt(data)
        return SpeechResponse(**data)

    async def sound_effect(
        self,
        text: str,
        *,
        model: str | None = None,
        duration_seconds: float | None = None,
        prompt_influence: float | None = None,
        response_format: str | None = None,
        timeout: float | None = None,
    ) -> SpeechResponse:
        """Generate a cinematic sound effect (Solana payment)."""
        body: dict[str, Any] = {
            "model": model or SolanaLLMClient.SOUNDFX_DEFAULT_MODEL,
            "text": text,
        }
        if duration_seconds is not None:
            body["duration_seconds"] = duration_seconds
        if prompt_influence is not None:
            body["prompt_influence"] = prompt_influence
        if response_format:
            body["response_format"] = response_format
        data = await self._request_audio_with_payment(
            "/v1/audio/sound-effects", body, timeout, "Sound effect"
        )
        self._attach_receipt(data)
        return SpeechResponse(**data)

    async def list_voices(self) -> list[dict[str, Any]]:
        """List available speech voices (free)."""
        url = f"{self._api_url}/v1/audio/voices"
        resp = await self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"List voices failed: HTTP {resp.status_code}",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        data = resp.json()
        # Gateway wraps the voice list under "data" (mirrors SpeechClient.list_voices).
        return data.get("data", []) if isinstance(data, dict) else data

    async def portrait_enroll(self, name: str, image_url: str) -> PortraitEnrollment:
        """Enroll a Virtual Portrait ($0.01 USDC). Returns a ``ta_`` asset id."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if not image_url or not image_url.lower().startswith(("https://", "http://")):
            raise ValueError("image_url must be an http(s) URL")
        data = await self._request_with_payment_raw(
            "/v1/portrait/enroll", {"name": name, "image_url": image_url}
        )
        return PortraitEnrollment(**data)

    async def list_portraits(self, wallet_address: str | None = None) -> PortraitList:
        """List Virtual Portraits enrolled by a wallet (free, rate-limited)."""
        addr = _safe_path_segment(wallet_address or self.get_wallet_address(), "wallet_address")
        url = f"{self._api_url}/v1/wallet/{addr}/portraits"
        resp = await self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "Portrait listing failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return PortraitList(**resp.json())

    async def realface_init(self, name: str, group_id: str | None = None) -> RealFaceInit:
        """Start/refresh a RealFace enrollment (free, rate-limited)."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if group_id is not None and not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        body: dict[str, Any] = {"name": name}
        if group_id:
            body["groupId"] = group_id
        url = f"{self._api_url}/v1/realface/init"
        resp = await self._client.post(
            url,
            json=body,
            headers={"Content-Type": "application/json", "User-Agent": _get_user_agent()},
            timeout=DEFAULT_FAST_TIMEOUT,
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace init failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceInit(**resp.json())

    async def realface_status(self, group_id: str) -> RealFaceStatus:
        """Poll a RealFace group's state (free, rate-limited)."""
        if not group_id or not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        url = f"{self._api_url}/v1/realface/status"
        resp = await self._client.get(
            url,
            params={"groupId": group_id},
            headers={"User-Agent": _get_user_agent()},
            timeout=DEFAULT_FAST_TIMEOUT,
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace status check failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceStatus(**resp.json())

    async def realface_wait_for_active(
        self,
        group_id: str,
        timeout_seconds: float = 180.0,
        poll_interval_seconds: float = 4.0,
    ) -> RealFaceStatus:
        """Block until the RealFace group is active (person finished the phone
        liveness check)."""
        import time as _time

        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        deadline = _time.monotonic() + timeout_seconds
        while True:
            state = await self.realface_status(group_id)
            if state.ready_to_finalize:
                return state
            if _time.monotonic() + poll_interval_seconds >= deadline:
                raise TimeoutError(
                    f"RealFace group {group_id} not active after {timeout_seconds:.0f}s "
                    f"(last status: {state.status!r})."
                )
            await asyncio.sleep(poll_interval_seconds)

    async def realface_enroll(self, name: str, image_url: str, group_id: str) -> RealFaceEnrollment:
        """Finalize a RealFace enrollment ($0.01 USDC)."""
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > 64:
            raise ValueError(f"name must be 64 chars or fewer (got {len(name)})")
        if not image_url or not image_url.lower().startswith(("https://", "http://")):
            raise ValueError("image_url must be an http(s) URL")
        if not group_id or not _GROUP_ID_RE.match(group_id):
            raise ValueError("group_id must look like 'legacy_rf_<digits>'")
        data = await self._request_with_payment_raw(
            "/v1/realface/enroll", {"name": name, "image_url": image_url, "group_id": group_id}
        )
        return RealFaceEnrollment(**data)

    async def list_realfaces(self, wallet_address: str | None = None) -> RealFaceList:
        """List RealFace assets enrolled by a wallet (free, rate-limited)."""
        addr = _safe_path_segment(wallet_address or self.get_wallet_address(), "wallet_address")
        url = f"{self._api_url}/v1/wallet/{addr}/realfaces"
        resp = await self._client.get(
            url, headers={"User-Agent": _get_user_agent()}, timeout=DEFAULT_FAST_TIMEOUT
        )
        if resp.status_code != 200:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                "RealFace listing failed",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        return RealFaceList(**resp.json())

    async def price(
        self,
        category: Category,
        symbol: str,
        *,
        market: Market | None = None,
        session: Session | None = None,
    ) -> PricePoint:
        """Fetch a realtime Pyth price quote (Solana payment for paid categories)."""
        endpoint = SolanaLLMClient._price_category_path(category, market, "price", symbol)
        params: dict[str, Any] = {}
        if session is not None:
            params["session"] = session
        data = await self._get_with_payment_raw(
            endpoint, params=params or None, timeout=DEFAULT_FAST_TIMEOUT
        )
        return PricePoint(
            symbol=data.get("symbol", symbol.upper()),
            price=data.get("price"),
            publish_time=data.get("publishTime"),
            confidence=data.get("confidence"),
            feed_id=data.get("feedId"),
            **{
                k: v
                for k, v in data.items()
                if k not in {"symbol", "price", "publishTime", "confidence", "feedId"}
            },
        )

    async def price_history(
        self,
        category: Category,
        symbol: str,
        *,
        resolution: Resolution = "D",
        from_ts: int,
        to_ts: int,
        market: Market | None = None,
        session: Session | None = None,
    ) -> PriceHistoryResponse:
        """Fetch OHLC bars between two Unix timestamps (seconds)."""
        endpoint = SolanaLLMClient._price_category_path(category, market, "history", symbol)
        params: dict[str, Any] = {"resolution": resolution, "from": from_ts, "to": to_ts}
        if session is not None:
            params["session"] = session
        data = await self._get_with_payment_raw(
            endpoint, params=params, timeout=DEFAULT_FAST_TIMEOUT
        )
        return PriceHistoryResponse(
            symbol=data.get("symbol", symbol.upper()),
            resolution=data.get("resolution", resolution),
            bars=data.get("bars", []),
            **{k: v for k, v in data.items() if k not in {"symbol", "resolution", "bars"}},
        )

    async def list_symbols(
        self,
        category: Category,
        *,
        q: str | None = None,
        limit: int = 100,
        market: Market | None = None,
    ) -> SymbolListResponse:
        """List available symbols in a Pyth category (free discovery)."""
        endpoint = SolanaLLMClient._price_category_path(category, market, "list", None)
        params: dict[str, Any] = {"limit": limit}
        if q:
            params["q"] = q
        data = await self._get_with_payment_raw(
            endpoint, params=params, timeout=DEFAULT_FAST_TIMEOUT
        )
        if isinstance(data, list):
            return SymbolListResponse(symbols=data, count=len(data))
        return SymbolListResponse(
            symbols=data.get("symbols", data.get("feeds", [])),
            count=data.get("count"),
            **{k: v for k, v in data.items() if k not in {"symbols", "feeds", "count"}},
        )

    async def rpc(
        self,
        network: str,
        method: str,
        params: list[Any] | None = None,
        *,
        id: str | int = 1,
    ) -> RpcResponse:
        """Make a single JSON-RPC 2.0 call (Solana payment, flat $0.002)."""
        _safe_path_segment(network, "network")
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": id, "method": method}
        if params is not None:
            body["params"] = params
        data = await self._request_with_payment_raw(f"/v1/rpc/{network}", body)
        return SolanaLLMClient._rpc_response(data, self._last_raw_headers, network)

    async def rpc_batch(self, network: str, requests: list[dict[str, Any]]) -> list[RpcResponse]:
        """Make a JSON-RPC 2.0 batch call (Solana payment, $0.002 x N)."""
        if not requests:
            raise ValueError("batch requires at least one request")
        _safe_path_segment(network, "network")
        body: list[dict[str, Any]] = []
        for i, req in enumerate(requests):
            if "method" not in req:
                raise ValueError(f"batch request {i} is missing 'method'")
            body.append({"jsonrpc": "2.0", "id": i + 1, **req})
        data = await self._request_with_payment_raw(f"/v1/rpc/{network}", body)  # type: ignore[arg-type]
        headers = self._last_raw_headers
        if not isinstance(data, list):
            data = [data]
        return [SolanaLLMClient._rpc_response(item, headers, network) for item in data]

    async def _request_image_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
        timeout: float | None = None,
        *,
        poll_budget_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
        max_resigns: int = 0,
        label: str = "Image",
        settled_at_submit: bool = False,
    ) -> dict[str, Any]:
        """Async sign + submit + poll wrapper for async media generation — the
        async mirror of the sync :class:`SolanaLLMClient` helper. Shared by
        :meth:`image` and :meth:`video` (``max_resigns`` re-signs to survive
        the 600s x402 authorization window on long video polls).
        """

        from .cache import get_cached, save_to_cache

        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        url = f"{self._api_url}{endpoint}"
        probe_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}
        eff_timeout = timeout if timeout is not None else self._image_timeout

        # Step 1: probe — expect 402 unless the model is free or cached upstream.
        probe = await self._client.post(url, json=body, headers=probe_headers, timeout=eff_timeout)
        # Not on the account rail: there the first POST is the billed submit
        # (the key IS the payment), and a 502 can arrive after the charge, so
        # replaying it could bill the job twice; it raises instead, saying so.
        # Mirrors the Base VideoClient.
        raise_for_api_key_5xx(probe, self.api_key)
        if probe.status_code in (502, 503) and not self.api_key:
            await asyncio.sleep(1)
            probe = await self._client.post(
                url, json=body, headers=probe_headers, timeout=eff_timeout
            )

        # Account rail: a 402 here is "out of credit", not a challenge to sign.
        # Checked before the x402 branch below, which has no signer to reach for
        # and, without the optional SDK installed, no decoder either.
        raise_for_api_key_402(probe, self.api_key)

        # Account rail: the probe carried the API key, so a 202 here is the
        # accepted (and already billed) job, not a free/cached answer. Handing
        # its {id, poll_url, status} stub back as the result crashed the caller
        # (VideoResponse validation) after the charge, with no job id surfaced.
        # Poll it like the wallet rail does, minus the signature.
        account_job = bool(self.api_key) and probe.status_code == 202

        if probe.status_code != 402 and not account_job:
            if not probe.is_success:
                try:
                    error_body = probe.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} request: HTTP {probe.status_code}",
                    probe.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(probe),
                )
            return probe.json()

        if account_job:
            submit_resp = probe
            payment_required = None
            encoded_payment = None
            # The SDK cannot see the account rail's settled cost, so nothing is
            # booked locally (same as every other account-rail call).
            cost_usd = 0.0
            orig_amount = orig_pay_to = None
            max_resigns = 0
        else:
            # Step 2: sign x402 SVM payload (reuse the encoded signature on polls).
            # Inlined rather than _sign_payment_from_response so the original payment
            # terms are captured for the mid-poll re-sign guard below.
            probe_payment_header = SolanaLLMClient._extract_payment_header(probe)
            if not probe_payment_header:
                raise PaymentError("402 response but no payment requirements found")
            payment_required = decode_payment_required_header(probe_payment_header)
            # Spend limits, before signing (see the sync helper).
            quote_usd = _quoted_cost_usd(payment_required)
            if quote_usd is not None:
                _enforce_spend_limits(self, quote_usd, body.get("model"))
            payment_payload_obj = await self._sign_payment(payment_required)
            cost_usd = float(payment_payload_obj.accepted.amount) / 1e6
            if quote_usd is None:
                _enforce_spend_limits(self, cost_usd, body.get("model"))
            encoded_payment = encode_payment_signature_header(payment_payload_obj)
            # Terms this job is authorized to pay — any mid-poll re-sign must match.
            orig_amount = payment_payload_obj.accepted.amount
            orig_pay_to = payment_payload_obj.accepted.pay_to
            payment_headers = {
                "Content-Type": "application/json",
                "User-Agent": _get_user_agent(),
                "PAYMENT-SIGNATURE": encoded_payment,
            }

            # Step 3: submit with signature.
            submit_resp = await self._client.post(
                url, json=body, headers=payment_headers, timeout=eff_timeout
            )
            # Re-send the SAME signature once; see _refused_after_paid_5xx.
            first_5xx: httpx.Response | None = None
            if submit_resp.status_code in (502, 503) and not _paid_5xx_reports_payment(submit_resp):
                first_5xx = submit_resp
                await asyncio.sleep(1)
                submit_resp = await self._client.post(
                    url, json=body, headers=payment_headers, timeout=eff_timeout
                )

            if submit_resp.status_code == 402:
                # Account rail: a 402 is the account being out of credit, not a
                # challenge to sign. Nothing here can sign, so say so plainly.
                raise_for_api_key_402(submit_resp, self.api_key)
                raise _refused_after_paid_5xx(submit_resp, first_5xx)

            if submit_resp.status_code == 200:
                # Fast path — image produced inline.
                # Served without settling (X-Settlement-Skipped / X-Payment-Waived):
                # no money moved, so book $0, not the quote.
                cost_usd = booked_cost_usd(submit_resp.headers, cost_usd)
                self._session_calls += 1
                self._session_total_usd += cost_usd
                self._last_call_cost = cost_usd
                self._capture_settlement(submit_resp)
                data = submit_resp.json()
                save_to_cache(endpoint, body, data, cost_usd=cost_usd, **self._billing_meta())
                self._log_transaction(endpoint, body, data, cost_usd)
                return data

            if submit_resp.status_code != 202:
                try:
                    error_body = submit_resp.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} request failed: {paid_request_error_prefix(submit_resp.headers)}: HTTP {submit_resp.status_code}",
                    submit_resp.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(submit_resp),
                )

        # A settle-at-submit route that accepted the job without settling it
        # (X-Settlement-Skipped / X-Payment-Waived) moved no money: the poll
        # loop books and logs cost_usd for such a job, so it must be $0.
        if settled_at_submit:
            cost_usd = booked_cost_usd(submit_resp.headers, cost_usd)

        # Step 4: slow path — poll until completed (or budget exhausted).
        try:
            submit_data = submit_resp.json()
        except Exception:
            submit_data = {}

        return await self._poll_media_job(
            endpoint,
            body,
            submit_data,
            eff_timeout=eff_timeout,
            poll_budget_seconds=poll_budget_seconds,
            poll_interval_seconds=poll_interval_seconds,
            max_resigns=max_resigns,
            label=label,
            settled_at_submit=settled_at_submit,
            account_job=account_job,
            payment_required=payment_required,
            encoded_payment=encoded_payment,
            cost_usd=cost_usd,
            orig_amount=orig_amount,
            orig_pay_to=orig_pay_to,
            submit_headers=submit_resp.headers,
        )

    async def _poll_media_job(
        self, endpoint: str, body: dict[str, Any], submit_data: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Poll an accepted media job; see :meth:`_poll_media_job_impl`.

        Anything that escapes once this job's money moved, or may have moved,
        is tagged settled (:func:`blockrun_llm.client._mark_settled`) so no
        fallback chain buys a second job: an image or music job paid at its
        POST, and a video once its completion payment went out (a paid poll
        lost in transit may still have settled).
        """
        state = SimpleNamespace(completion_sent=False)
        try:
            return await self._poll_media_job_impl(
                endpoint, body, submit_data, state=state, **kwargs
            )
        except (httpx.HTTPError, BlockrunError) as exc:
            if state.completion_sent or (
                kwargs.get("settled_at_submit") and not kwargs.get("account_job")
            ):
                _mark_settled(exc)
            raise

    async def _poll_media_job_impl(
        self,
        endpoint: str,
        body: dict[str, Any],
        submit_data: dict[str, Any],
        *,
        state: Any,
        eff_timeout: float,
        poll_budget_seconds: float | None,
        poll_interval_seconds: float | None,
        max_resigns: int,
        label: str,
        settled_at_submit: bool,
        account_job: bool,
        payment_required: Any,
        encoded_payment: str | None,
        cost_usd: float,
        orig_amount: Any,
        orig_pay_to: Any,
        book_completion: bool = True,
        submit_headers: Any = None,
    ) -> dict[str, Any]:
        """Async mirror of :meth:`SolanaLLMClient._poll_media_job`: poll an
        accepted media job (``202 + poll_url``) to completion.

        Wallet rail, Solana poll routes: each poll carries a fresh x-poll-*
        ownership proof (see :mod:`blockrun_llm.poll_auth`) instead of a payment
        signature, so a pending job costs no signatures at all. Images and music
        were paid at POST, so their polls never pay. A finished, unpaid video
        answers 402 with the x402 challenge and ``status: "completed"``: ONE
        payment is signed from that challenge and the same GET is re-sent with
        it, which settles the clip. Proofs are dated on the gateway's clock
        (its ``Date`` header); a job whose proof is refused is also polled by
        payment, spaced, capped and pinned to the submit's terms, with the proof
        retried between those polls. See the sync method for the full rule.

        Account rail, or a wallet whose signer exposes no keypair: polled by
        payment throughout, the payment re-signed at the same spacing.

        ``book_completion=False`` is for a caller that already booked and logged
        the paid POST (music on the wallet rail): the completed poll is returned
        without being counted, cached or logged a second time.
        """
        import time as _time

        from .cache import save_to_cache

        poll_url_rel = submit_data.get("poll_url")
        job_id = submit_data.get("id")
        if not poll_url_rel:
            raise APIError(
                "Slow-path 202 missing poll_url",
                202,
                {"response": submit_data},
            )
        poll_url = self._absolute_url(poll_url_rel, job_id)
        # Neither rail books spend on completion here: a settled-at-submit
        # wallet route booked it above, and the account rail has no x402 charge
        # (it reserves credit at accept and settles it when the job completes).
        charged_at_submit = settled_at_submit or account_job
        if settled_at_submit and not account_job and book_completion:
            # Solana image routes settle at POST (a signed transaction dies with
            # its ~60-90s blockhash, so the gateway cannot wait for a long
            # render). The charge has already happened: book it now, or a job
            # that later fails or times out drops out of session accounting.
            self._session_calls += 1
            self._session_total_usd += cost_usd
            self._last_call_cost = cost_usd
        poll_headers = {"User-Agent": _get_user_agent()}
        if encoded_payment is not None:
            poll_headers["PAYMENT-SIGNATURE"] = encoded_payment

        # Ownership polling: wallet rail only (an API key is its own proof), on
        # a route the gateway knows a <kind> for, with a key that can sign.
        poll_kind = None if account_job else poll_kind_for_url(poll_url)
        poll_keypair = self._poll_keypair if poll_kind is not None else None
        proofs = poll_keypair is not None
        poll_job = poll_job_id(poll_url)
        # Payment signatures a finished video may cost under ownership polling:
        # the one that settles it, plus the same re-sign allowance the payment
        # path has for a settle that failed (stale blockhash, a concurrent claim).
        # The job's signature cap (below) bounds these too.
        completion_payments_left = 1 + max_resigns
        completion_paid = False
        # Set when a completed video's 402 was just signed: the next request is
        # that paid GET, sent at once rather than after the poll interval.
        paid_completion_header: str | None = None
        # How long the next poll waits instead of the interval: the gateway's
        # Retry-After on a paid completion poll it could not settle yet (a claim
        # held while an earlier settle's outcome is resolved), or, polling by
        # payment, the wait until the next payment may be signed.
        next_wait: float | None = None

        budget = (
            poll_budget_seconds
            if poll_budget_seconds is not None
            else SolanaLLMClient.IMAGE_POLL_BUDGET_SECONDS
        )
        interval = (
            poll_interval_seconds
            if poll_interval_seconds is not None
            else SolanaLLMClient.IMAGE_POLL_INTERVAL_SECONDS
        )
        started = _time.monotonic()
        deadline = started + budget
        last_status = submit_data.get("status", "queued")
        resigns_left = max_resigns
        # Every payment this job's polls sign is counted, spaced and capped
        # (MAX_POLL_SIGNATURES_PER_JOB); a video holds one back for its finished
        # clip, a job paid at submit has no completion payment to hold one for.
        signatures = _PollSignatureBudget(
            budget,
            SolanaLLMClient.MEDIA_RESIGN_FRESH_SECONDS,
            now=started,
            deadline=deadline,
            interval=interval,
            holding_one=not proofs,
            # A job paid at submit has no completion payment to hold one back for.
            completion_reserve=not settled_at_submit,
        )
        # When the payment on poll_headers was signed (the submit's: just now).
        payment_signed_at = started
        # Proofs are dated on the gateway's clock, from the submit's own Date on.
        clock = PollClock()
        clock.observe(submit_headers)
        # Whether the last proof was refused. While it is, the job is also polled
        # the old way, by a payment signed for that poll, within the cap and its
        # spacing; the free proof is retried between those, and a proof that is
        # answered again ends the paid polling.
        proof_refused = False
        fallback_logged = False
        # The next request re-sends the proof at once: the refusal's Date header
        # moved the clock, so that proof was stale rather than wrong.
        retry_proof_now = False
        # The next request re-sends poll_headers: a payment poll was refused and
        # its payment re-signed (needed only while proofs run between payment
        # polls; polled by payment throughout, every request sends it).
        resend_payment_now = False
        # Whether any poll of this job carried a payment other than the
        # completion's: such a payment may have settled the clip.
        payment_poll_sent = False

        def _note_proof_refused(reason: str) -> None:
            nonlocal proof_refused, fallback_logged
            proof_refused = True
            if not fallback_logged:
                fallback_logged = True
                logger.warning(
                    "%s job %s: %s; falling back to payment-signature polling for this job "
                    "(at most %d payments, %.0fs apart; the proof is retried between them).",
                    label,
                    job_id,
                    reason,
                    signatures.cap - 1,
                    signatures.spacing,
                )

        async def _sign_poll_payment() -> str | None:
            """Sign a payment for a poll from the submit's ORIGINAL challenge:
            same amount and pay_to, only a freshly fetched blockhash (the
            challenge's quoted one is dropped first: x402 >= 2.17 signs on a
            quote, and this one is as old as the challenge). Pinned to the
            submit's terms, and counted against the job's cap. None when the
            signer failed (an RPC hiccup): best effort, the loop carries on."""
            try:
                payload = await self._sign_payment(_without_quoted_blockhash(payment_required))
            except Exception:
                return None
            signatures.record_poll_payment(_time.monotonic())
            if orig_amount is not None:
                _assert_same_payment_terms(payload, orig_amount, orig_pay_to)
            return encode_payment_signature_header(payload)

        def _proof_headers() -> dict[str, str]:
            assert poll_keypair is not None and poll_kind is not None
            return {
                "User-Agent": _get_user_agent(),
                **poll_auth_headers(poll_keypair, poll_kind, poll_job, now_s=clock.now_s()),
            }

        def _resume_steps() -> str:
            if account_job or poll_kind is None:
                return f"To resume job {job_id}: GET {poll_url} with the same credentials."
            if proof_refused:
                # The gateway refused the proof for this job (not a clock it
                # could be corrected for: a refusal whose Date moved the clock
                # is retried first), so offering it back would not work.
                return payment_poll_resume_steps(
                    poll_kind, poll_job, poll_url, orig_amount, orig_pay_to
                )
            # The proof was answered, or never tried: it is the free way back.
            return poll_resume_steps(poll_kind, poll_job, poll_url)

        def _unfinished_error(headline: str) -> APIError:
            """The job is still claimable but this call stops following it:
            where its money stands, and how to fetch it by hand."""
            billing = (
                (
                    "Credit was reserved when the job was accepted and is charged only "
                    "when it completes; the job stays claimable for ~48h — re-poll "
                    "poll_url with the same API key to fetch the result."
                )
                if account_job
                else (
                    (
                        "Payment was settled at submit; the job stays claimable for ~48h — "
                        "re-poll poll_url with a fresh signature from the same wallet to "
                        "fetch the result."
                    )
                    if settled_at_submit
                    else (
                        (
                            "A payment for the finished job was sent and may still settle: "
                            "re-poll poll_url with the same wallet before submitting again "
                            "(no new charge if it settled)."
                        )
                        if state.completion_sent
                        else (
                            "Settlement only happens on completion, so no payment was taken. "
                            "The job stays claimable for ~48h — re-poll poll_url with a fresh "
                            "signature from the same wallet to fetch (and settle) the "
                            "finished result."
                        )
                    )
                )
            )
            refused_note = (
                f" The gateway refused the poll ownership proof; {signatures.signed} of at "
                f"most {signatures.cap} payments were signed on this job's polls."
                if proof_refused
                else ""
            )
            resume = "" if account_job else _resume_steps()
            return APIError(
                f"{headline} {billing}{refused_note}" + (f" {resume}" if resume else ""),
                504,
                {
                    "id": job_id,
                    "job_id": poll_job,
                    "last_status": last_status,
                    "poll_url": poll_url,
                    **({"resume": resume} if resume else {}),
                },
            )

        def _paid_job_error(why: str) -> PaymentError:
            """Stop following a job whose money may already have moved."""
            return PaymentError(
                f"{why} The payment for the finished job may still settle: re-poll "
                f"{poll_url} with the same wallet before submitting again. {_resume_steps()}"
            )

        # A completion payment signed just before the deadline is still sent:
        # leaving it unsent would strand a finished clip behind a spent signature.
        while paid_completion_header is not None or _time.monotonic() < deadline:
            sending_paid_completion = paid_completion_header is not None
            # Whether this request carries the ownership proof.
            proof_request = False
            # Whether it re-sends a proof the moment the last one was refused.
            immediate_retry = retry_proof_now
            request_headers: dict[str, str]
            if paid_completion_header is not None:
                request_headers = {
                    "User-Agent": _get_user_agent(),
                    "PAYMENT-SIGNATURE": paid_completion_header,
                }
                paid_completion_header = None
                state.completion_sent = True
            else:
                if retry_proof_now:
                    retry_proof_now = False
                else:
                    # A Retry-After never sleeps past the poll budget.
                    await asyncio.sleep(
                        interval
                        if next_wait is None
                        else min(next_wait, max(0.0, deadline - _time.monotonic()))
                    )
                    next_wait = None
                now = _time.monotonic()
                if resend_payment_now:
                    resend_payment_now = False
                    request_headers = poll_headers
                elif proofs and not (
                    proof_refused
                    and payment_required is not None
                    and signatures.poll_payment_due(now)
                ):
                    proof_request = True
                    request_headers = _proof_headers()
                elif proofs:
                    # The proof is refused and a paid poll is due: one poll the
                    # old way, with a payment signed for it, so it is fresh when
                    # the gateway verifies it (or settles it, if the job is done).
                    fresh = await _sign_poll_payment()
                    if fresh is None:
                        proof_request = True
                        request_headers = _proof_headers()
                    else:
                        poll_headers["PAYMENT-SIGNATURE"] = fresh
                        payment_signed_at = now
                        request_headers = poll_headers
                else:
                    # Polled by payment throughout (no key to sign a proof with).
                    # Keep the payment fresh by re-signing the ORIGINAL challenge,
                    # so that whenever upstream flips to "completed" the signature
                    # is <MEDIA_RESIGN_FRESH_SECONDS old and settlement can't hit
                    # a stale-blockhash transaction_simulation_failed. Only the
                    # completed poll settles; in-progress polls only verify. The
                    # re-signs are spaced (budget / cap) and capped, and a payment
                    # older than MEDIA_RESIGN_FRESH_SECONDS is not sent: the poll
                    # waits for the next re-sign instead (the last re-sign is kept
                    # for the budget's tail, so this only stops early when a refused
                    # payment used it up). Gated on max_resigns.
                    if max_resigns > 0 and payment_required is not None:
                        if signatures.poll_payment_due(now):
                            fresh = await _sign_poll_payment()
                            if fresh is not None:
                                poll_headers["PAYMENT-SIGNATURE"] = fresh
                                payment_signed_at = now
                            # A failed re-sign keeps the prior signature.
                        elif now - payment_signed_at >= SolanaLLMClient.MEDIA_RESIGN_FRESH_SECONDS:
                            if signatures.speculative_spent:
                                raise _unfinished_error(
                                    f"{label} stopped polling job {job_id}: it signed "
                                    f"{signatures.signed} payments on its polls, the most "
                                    f"it may sign before the job finishes (last status: "
                                    f"{last_status})."
                                )
                            next_wait = max(0.0, signatures.next_due - now)
                            continue
                    request_headers = poll_headers
                if "PAYMENT-SIGNATURE" in request_headers and not proof_request:
                    payment_poll_sent = True

            try:
                poll_resp = await self._client.get(
                    poll_url, headers=request_headers, timeout=eff_timeout
                )
            except httpx.TransportError as exc:
                if not sending_paid_completion:
                    if (
                        not proof_request
                        and "PAYMENT-SIGNATURE" in request_headers
                        and not settled_at_submit
                    ):
                        # A paid poll of a video may have landed on the finished
                        # clip and settled it, with only the answer lost: the
                        # wrapper tags the error so nothing buys the job again.
                        state.completion_sent = True
                    raise
                # The payment may have reached the gateway and settled, with
                # only the answer lost. The next ownership poll reads the job's
                # settlement record: "already settled" (no new charge) or, if
                # it never settled, a fresh challenge.
                if completion_payments_left > 0:
                    continue
                raise PaymentError(
                    f"{label}: the paid poll for the finished job failed in transit "
                    f"({type(exc).__name__}). The payment may have settled: re-poll "
                    f"{poll_url} with the same wallet before submitting again. "
                    f"{_resume_steps()}"
                ) from exc
            clock_moved = clock.observe(poll_resp.headers)
            try:
                poll_data = poll_resp.json()
            except Exception:
                poll_data = {}
            if not isinstance(poll_data, dict):
                poll_data = {}
            last_status = poll_data.get("status", last_status)

            if sending_paid_completion and poll_resp.status_code == 402:
                # The one payment did not settle on this poll: another poll holds
                # the job's settlement claim, the blockhash went stale, or an
                # earlier settle's outcome is still unknown. The next ownership
                # poll answers either "already settled" (no new charge) or a
                # fresh challenge, so go back to polling rather than re-signing
                # blind.
                if completion_payments_left > 0:
                    next_wait = _retry_after_seconds(poll_resp)
                    continue
                refusal = build_payment_rejected_error(poll_resp)
                raise _paid_job_error(str(refusal)) from refusal

            if proof_request:
                # A finished, unpaid video: this 402 is the challenge for the one
                # payment that settles it.
                completion_header = (
                    (SolanaLLMClient._extract_payment_header(poll_resp) or None)
                    if poll_kind == "video"
                    and poll_resp.status_code == 402
                    and poll_data.get("status") == "completed"
                    else None
                )
                if completion_header is None and poll_kind is not None:
                    refusal_reason = (
                        f"the gateway refused the poll ownership proof "
                        f"(HTTP {poll_resp.status_code} {poll_data.get('error')!r})"
                        if is_poll_ownership_refusal(poll_kind, poll_resp.status_code, poll_data)
                        # Any other 402 on a proof poll (a batch-billed image job
                        # asks for its batch payment): the payment path.
                        else "the poll answered 402" if poll_resp.status_code == 402 else None
                    )
                    if refusal_reason is not None:
                        if clock_moved and not immediate_retry:
                            # This machine's clock is off, as the refusal's Date
                            # shows: the proof was stale, not wrong. Re-date it on
                            # the corrected clock before paying for a poll.
                            retry_proof_now = True
                            continue
                        _note_proof_refused(refusal_reason)
                        continue
                # The proof was answered: no paid poll is needed from here on.
                proof_refused = False
                if completion_header is not None:
                    if completion_payments_left <= 0:
                        raise build_payment_rejected_error(poll_resp)
                    if not signatures.completion_allowed():
                        # Unreachable before a completion payment was sent: one
                        # signature is always held back for it.
                        raise _paid_job_error(
                            f"{label}: stopped after signing {signatures.signed} payments "
                            f"on the polls of job {job_id}, the most one job may sign."
                        )
                    if _time.monotonic() >= deadline:
                        # Out of budget: sign nothing new (the payment a
                        # signature is already out for is the timeout's
                        # concern); the 504 below says how to resume.
                        break
                    completion_payments_left -= 1
                    completion_required = decode_payment_required_header(completion_header)
                    # Spend limits, before signing the one payment that
                    # settles the clip. The terms guard below pins it to the
                    # submit's amount, so that is the quote when the
                    # challenge has none to read.
                    completion_quote = _quoted_cost_usd(completion_required)
                    _enforce_spend_limits(
                        self,
                        completion_quote if completion_quote is not None else cost_usd,
                        body.get("model"),
                    )
                    completion_payload = await self._sign_payment(completion_required)
                    signatures.record_completion_payment()
                    if orig_amount is not None:
                        # Same guard as a mid-poll re-sign: the completion
                        # challenge must charge what the submit authorized.
                        _assert_same_payment_terms(completion_payload, orig_amount, orig_pay_to)
                    paid_completion_header = encode_payment_signature_header(completion_payload)
                    completion_paid = True
                    continue

            if poll_resp.status_code == 402:
                # Account rail: a 402 is the account being out of credit, not a
                # challenge to sign. Nothing here can sign, so say so plainly.
                raise_for_api_key_402(poll_resp, self.api_key)
                # Mid-poll 402 = settlement of the signed payment failed. For
                # long jobs this is almost always a stale blockhash: the payment
                # was signed at submit time, but the on-chain settlement only
                # runs once the job completes, and by then the signed
                # transaction's recent-blockhash can be expired — the facilitator
                # reports ``transaction_simulation_failed``. The failing poll
                # response carries NO fresh challenge, so re-GET poll_url WITHOUT
                # the stale signature to solicit a fresh 402 (new blockhash),
                # re-sign, and keep polling. Mirrors the Base VideoClient. A
                # fresh signature that 402s again is a genuine payment problem.
                # Each re-sign counts against the job's signature cap.
                if resigns_left > 0 and not signatures.speculative_spent:
                    resigns_left -= 1
                    resign_payload = None
                    try:
                        challenge = await self._client.get(
                            poll_url,
                            headers={"User-Agent": _get_user_agent()},
                            timeout=eff_timeout,
                        )
                        clock.observe(challenge.headers)
                        resign_header = SolanaLLMClient._extract_payment_header(challenge)
                        if challenge.status_code == 402 and resign_header:
                            resign_required = decode_payment_required_header(resign_header)
                            resign_payload = await self._sign_payment(resign_required)
                    except (PaymentError, httpx.HTTPError):
                        # Challenge GET failed, or signing was rejected — fall
                        # through to surface the gateway's real 402 reason rather
                        # than masking it with a network/signing error. Nothing
                        # settled here.
                        resign_payload = None
                    if resign_payload is not None:
                        signatures.record_poll_payment(_time.monotonic())
                        # Refuse a re-challenge that reprices or redirects the
                        # payment vs. what this job originally authorized. This
                        # PaymentError must propagate (NOT fall through to the
                        # generic 402). The guard also pins the amount, so the
                        # submit-time cost_usd stays correct for the ledger.
                        _assert_same_payment_terms(resign_payload, orig_amount, orig_pay_to)
                        poll_headers["PAYMENT-SIGNATURE"] = encode_payment_signature_header(
                            resign_payload
                        )
                        payment_signed_at = _time.monotonic()
                        # Between payment polls a proof is sent: send this one next.
                        resend_payment_now = proofs
                        continue
                elif resigns_left > 0 and proofs:
                    # The cap allows no more poll payments: keep sending the free
                    # proof until the deadline (it may be answered again).
                    continue
                refusal = build_payment_rejected_error(poll_resp)
                if resigns_left > 0 and signatures.speculative_spent:
                    raise PaymentError(
                        f"{refusal} No more payments are signed for job {job_id}: "
                        f"{signatures.signed} were signed on its polls, at most "
                        f"{signatures.cap} per job. {_resume_steps()}"
                    ) from refusal
                raise refusal

            if last_status == "failed":
                raise APIError(
                    f"{label} failed upstream: {poll_data.get('error', 'unknown')}"
                    + (
                        " (credit reserved at accept is released, not charged)"
                        if account_job
                        else " (payment was settled at submit)" if settled_at_submit else ""
                    )
                    + payment_facts_note(poll_data),
                    poll_resp.status_code,
                    sanitize_error_response(poll_data),
                    retry_after=retry_after_of(poll_resp),
                )

            # Whether this request is on the ownership flow (a proof poll, or
            # the paid completion GET). There, success is a 200: the
            # completion 402's body already says status "completed", so the
            # carried-over status alone must never turn an error into a result.
            ownership_request = proof_request or sending_paid_completion
            # Terminal success is keyed on status, NOT the HTTP code — the
            # gateway settles the moment a poll reports completed, so a
            # completed-but-non-200 poll (which the caller was already charged
            # for) must still be treated as success.
            if last_status == "completed" and (
                not ownership_request or poll_resp.status_code == 200
            ):
                tx_hash = poll_resp.headers.get("x-payment-receipt") or poll_resp.headers.get(
                    "X-Payment-Receipt"
                )
                if tx_hash and not poll_data.get("txHash"):
                    poll_data["txHash"] = tx_hash
                if not book_completion:
                    return poll_data
                # An ownership poll can be handed a clip some earlier poll paid
                # for ("already_settled"); only a payment this call signed is
                # booked to this session. A payment poll of this job may have
                # been the one that settled it.
                paid_by_this_call = completion_paid or payment_poll_sent or not proofs
                if not charged_at_submit and paid_by_this_call:
                    # Completed without settling (X-Settlement-Skipped /
                    # X-Payment-Waived): no money moved, book and log $0.
                    cost_usd = booked_cost_usd(poll_resp.headers, cost_usd)
                    self._session_calls += 1
                    self._session_total_usd += cost_usd
                    self._last_call_cost = cost_usd
                # The cost log and transaction log record what this call paid:
                # nothing, for a clip an earlier poll or call already settled.
                logged_cost = cost_usd if charged_at_submit or paid_by_this_call else 0.0
                self._capture_settlement(poll_resp)
                save_to_cache(
                    endpoint, body, poll_data, cost_usd=logged_cost, **self._billing_meta()
                )
                self._log_transaction(endpoint, body, poll_data, logged_cost)
                return poll_data

            if poll_resp.status_code in (202, 504) or (
                # A paid or proof poll answered 503 (the gateway's verifier
                # is briefly down): nothing settled, so it is retriable.
                ownership_request
                and poll_resp.status_code == 503
            ):
                # 202 = still queued/in_progress; 504 = transient upstream
                # hiccup. Both are retriable inside the budget.
                continue

            if poll_resp.status_code != 200:
                try:
                    error_body = poll_resp.json()
                except Exception:
                    error_body = {"error": "Request failed"}
                raise APIError(
                    f"{label} poll failed: HTTP {poll_resp.status_code}",
                    poll_resp.status_code,
                    sanitize_error_response(error_body),
                    retry_after=retry_after_of(poll_resp),
                )

        raise _unfinished_error(
            f"{label} did not complete within {budget:.0f}s (last status: {last_status})."
        )

    # ── Prediction Markets (Powered by Predexon) ────────────────────────────

    async def pm(self, path: str, **params: Any) -> dict[str, Any]:
        """Query Predexon prediction market data (GET, Solana payment). Powered by Predexon."""
        return await self._get_with_payment_raw(f"/v1/pm/{path}", params or None)

    async def pm_query(self, path: str, query: dict[str, Any]) -> dict[str, Any]:
        """Structured query for Predexon data (POST, Solana payment). Powered by Predexon."""
        return await self._request_with_payment_raw(f"/v1/pm/{path}", query)

    async def pm_markets(self, **params: Any) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/markets`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; it raises before any network
        I/O, so you never pay a round trip to learn it is gone.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/markets was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    async def pm_listings(self, **params: Any) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/markets/listings`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; it raises before any network
        I/O, so you never pay a round trip to learn it is gone.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/markets/listings was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    async def pm_outcome(self, predexon_id: str) -> dict[str, Any]:
        """RETIRED — ``/v1/pm/outcomes/{predexon_id}`` no longer exists.

        Predexon sunset market matching on 2026-07-20 and the whole
        canonical layer went with it, so this path returns 410 upstream.
        Use ``pm("markets/search", q=...)`` for cross-venue lookups.

        Kept as a raising stub rather than deleted so upgrading does not
        break imports or attribute access; it raises before any network
        I/O, so you never pay a round trip to learn it is gone.

        :raises RetiredEndpointError: always.
        """
        raise RetiredEndpointError(
            "/v1/pm/outcomes/{predexon_id} was sunset by Predexon on 2026-07-20 (upstream 410). Use pm('markets/search', q=...) for cross-venue lookups."
        )

    async def pm_polymarket_markets(self, **params: Any) -> dict[str, Any]:
        """List Polymarket markets (Predexon v2). Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/markets", **params)

    async def pm_polymarket_events(self, **params: Any) -> dict[str, Any]:
        """List Polymarket events (Predexon v2). Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/events", **params)

    async def pm_polymarket_markets_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket markets with cursor-based keyset pagination. Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/markets/keyset", **params)

    async def pm_polymarket_events_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket events with cursor-based keyset pagination. Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/events/keyset", **params)

    async def pm_polymarket_positions(self, **params: Any) -> dict[str, Any]:
        """Polymarket open positions (per-wallet, market-level PnL). Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/positions", **params)

    async def pm_polymarket_trades(self, **params: Any) -> dict[str, Any]:
        """Recent Polymarket trades. Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/trades", **params)

    async def pm_polymarket_leaderboard(self, **params: Any) -> dict[str, Any]:
        """Polymarket trader leaderboard. Tier 1 ($0.001/call)."""
        return await self.pm("polymarket/leaderboard", **params)

    async def pm_kalshi_markets(self, **params: Any) -> dict[str, Any]:
        """List Kalshi markets. Tier 1 ($0.001/call)."""
        return await self.pm("kalshi/markets", **params)

    async def pm_limitless_markets(self, **params: Any) -> dict[str, Any]:
        """List Limitless markets. Tier 1 ($0.001/call)."""
        return await self.pm("limitless/markets", **params)

    async def pm_sports_categories(self) -> dict[str, Any]:
        """List available sports categories. Tier 1 ($0.001/call).

        .. warning::
           Upstream is returning 500 for every ``sports/*`` path as of
           2026-08-04. The route still resolves, so this keeps working the
           moment Predexon restores it, but do not build on it yet.
        """
        return await self.pm("sports/categories")

    async def pm_sports_markets(self, **params: Any) -> dict[str, Any]:
        """List sports markets grouped by game. Tier 1 ($0.001/call).

        .. warning::
           Upstream is returning 500 for every ``sports/*`` path as of
           2026-08-04. The route still resolves, so this keeps working the
           moment Predexon restores it, but do not build on it yet.
        """
        return await self.pm("sports/markets", **params)

    async def pm_wallet_identity(self, wallet: str) -> dict[str, Any]:
        """Identity + profile for one wallet. Tier 2 ($0.005/call)."""
        return await self.pm(f"polymarket/wallet/identity/{wallet}")

    async def pm_wallet_identities(self, addresses: list[str]) -> dict[str, Any]:
        """Bulk identity for up to 200 wallet addresses. Tier 2 ($0.005/call)."""
        return await self.pm_query("polymarket/wallet/identities", {"addresses": addresses})

    async def pm_wallet_cluster(self, address: str) -> dict[str, Any]:
        """Wallet-cluster discovery (on-chain transfers + identity proofs). Tier 2 ($0.005/call)."""
        return await self.pm(f"polymarket/wallet/{address}/cluster")

    # ── Exa Web Search (Powered by Exa) ─────────────────────────────────────

    async def exa(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Generic Exa endpoint proxy (POST, Solana payment). Powered by Exa.

        Args:
            path: Exa endpoint — one of: "search", "find-similar", "contents", "answer"
            body: Request body (see Exa API docs)
        """
        return await self._request_with_payment_raw(
            f"/v1/exa/{path}", body, timeout=self._search_timeout
        )

    async def exa_search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Neural and keyword web search via Exa (Solana payment, $0.01/request)."""
        return await self._request_with_payment_raw(
            "/v1/exa/search", {"query": query, **kwargs}, timeout=self._search_timeout
        )

    async def exa_find_similar(self, url: str, **kwargs: Any) -> dict[str, Any]:
        """Find pages semantically similar to a given URL via Exa (Solana payment, $0.01/request)."""
        return await self._request_with_payment_raw(
            "/v1/exa/find-similar", {"url": url, **kwargs}, timeout=self._search_timeout
        )

    async def exa_contents(self, urls: list[str], **kwargs: Any) -> dict[str, Any]:
        """Extract full text content from URLs via Exa (Solana payment, $0.002/URL)."""
        return await self._request_with_payment_raw(
            "/v1/exa/contents", {"urls": urls, **kwargs}, timeout=self._search_timeout
        )

    async def exa_answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """AI-generated answer grounded in live web search via Exa (Solana payment, $0.01/request)."""
        return await self._request_with_payment_raw(
            "/v1/exa/answer", {"query": query, **kwargs}, timeout=self._search_timeout
        )

    # ── DefiLlama (DeFi protocols / TVL / yields / prices) ──────────────────

    async def defi(self, path: str, **params: Any) -> dict[str, Any]:
        """Query DefiLlama DeFi data (GET, Solana payment). $0.005/call
        ($0.001 for prices/{coins})."""
        return await self._get_with_payment_raw(f"/v1/defillama/{path}", params or None)

    async def defi_protocols(self) -> dict[str, Any]:
        """All DeFi protocols with TVL ($0.005/call)."""
        return await self.defi("protocols")

    async def defi_protocol(self, slug: str) -> dict[str, Any]:
        """Single protocol details + historical TVL ($0.005/call)."""
        return await self.defi(f"protocol/{slug}")

    async def defi_chains(self) -> dict[str, Any]:
        """Current TVL of every chain ($0.005/call)."""
        return await self.defi("chains")

    async def defi_yields(self, **params: Any) -> dict[str, Any]:
        """Yield pools with APY/TVL ($0.005/call)."""
        return await self.defi("yields", **params)

    async def defi_prices(self, coins: list[str] | str) -> dict[str, Any]:
        """Token price lookup ($0.001/call)."""
        joined = ",".join(coins) if isinstance(coins, list) else coins
        return await self.defi(f"prices/{joined}")

    # ── 0x DEX (swap quotes + gasless) — free passthrough ───────────────────

    async def dex(
        self,
        path: str,
        *,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        """Query the 0x Swap / Gasless APIs (free — no x402 payment)."""
        endpoint = f"/v1/zerox/{path}"
        if method.upper() == "POST":
            return await self._request_with_payment_raw(endpoint, body or {})
        return await self._get_with_payment_raw(endpoint, params or None)

    async def dex_price(self, **params: Any) -> dict[str, Any]:
        """Indicative Permit2 swap price — no commitment (free)."""
        return await self.dex("price", **params)

    async def dex_quote(self, **params: Any) -> dict[str, Any]:
        """Firm Permit2 swap quote with permit2.eip712 + tx data (free)."""
        return await self.dex("quote", **params)

    async def dex_gasless_price(self, **params: Any) -> dict[str, Any]:
        """Gasless indicative price quote (free)."""
        return await self.dex("gasless/price", **params)

    async def dex_gasless_quote(self, **params: Any) -> dict[str, Any]:
        """Gasless firm quote — returns trade.eip712 to sign (free)."""
        return await self.dex("gasless/quote", **params)

    async def dex_gasless_submit(self, body: dict[str, Any]) -> dict[str, Any]:
        """Submit a signed gasless trade; the 0x relayer pays gas (free)."""
        return await self.dex("gasless/submit", method="POST", body=body)

    async def dex_gasless_status(self, trade_hash: str) -> dict[str, Any]:
        """Poll a gasless trade's status by tradeHash (free)."""
        return await self.dex(f"gasless/status/{trade_hash}")

    async def dex_chains(self) -> dict[str, Any]:
        """Chains where the Swap API is supported (free)."""
        return await self.dex("swap/chains")

    async def dex_gasless_chains(self) -> dict[str, Any]:
        """Chains where the Gasless API is supported (free)."""
        return await self.dex("gasless/chains")

    # ── Modal Sandbox (pay-per-call cloud compute) ───────────────────────────

    async def modal(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call the Modal sandbox compute API (POST, Solana payment)."""
        return await self._request_with_payment_raw(f"/v1/modal/{path}", body or {})

    async def modal_sandbox_create(self, **body: Any) -> dict[str, Any]:
        """Create a sandboxed compute environment.

        Small sandboxes (up to 300 s, 1 CPU, 1024 MB) pay a flat $0.01 CPU or
        $0.05-$0.40 GPU; larger or longer ones pay the hourly rate for the
        requested lifetime, upfront. The 402 quote is the exact price.
        """
        return await self.modal("sandbox/create", body)

    async def modal_sandbox_exec(
        self, sandbox_id: str, command: list[str], **body: Any
    ) -> dict[str, Any]:
        """Execute a command in a sandbox; returns stdout/stderr ($0.001)."""
        return await self.modal(
            "sandbox/exec", {"sandbox_id": sandbox_id, "command": command, **body}
        )

    async def modal_sandbox_status(self, sandbox_id: str) -> dict[str, Any]:
        """Check a sandbox's status ($0.001)."""
        return await self.modal("sandbox/status", {"sandbox_id": sandbox_id})

    async def modal_sandbox_terminate(self, sandbox_id: str) -> dict[str, Any]:
        """Terminate a sandbox ($0.001)."""
        return await self.modal("sandbox/terminate", {"sandbox_id": sandbox_id})


# A typing placeholder so the chat_completion_stream return type docs above
# don't reference a name pyright can't resolve.
AsyncSolanaIterator = Any
