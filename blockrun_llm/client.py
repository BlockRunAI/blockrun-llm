"""
BlockRun LLM Client - Main SDK entry point.

SECURITY NOTE - Private Key Handling:
=====================================
Your private key NEVER leaves your machine. Here's what happens:

1. Key stays local - only used to sign an EIP-712 typed data message
2. Only the SIGNATURE is sent in the PAYMENT-SIGNATURE header
3. BlockRun verifies the signature on-chain via Coinbase CDP facilitator
4. Your actual private key is NEVER transmitted to any server

This is the same security model as:
- Signing a MetaMask transaction
- Any on-chain swap or trade
- Standard EIP-3009 TransferWithAuthorization

Usage:
    from blockrun_llm import LLMClient

    # Initialize with private key from env (BLOCKRUN_WALLET_KEY)
    client = LLMClient()

    # Or pass private key directly
    client = LLMClient(private_key="0x...")

    # Simple 1-line chat
    response = client.chat("gpt-5.2", "What is 2+2?")
    print(response)

    # Full chat with messages
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
    result = client.chat_completion("gpt-5.2", messages)
    print(result.choices[0].message.content)
"""

from __future__ import annotations

import json as _json
import os
import re
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, Callable, NamedTuple, NoReturn

import httpx
from dotenv import load_dotenv
from eth_account import Account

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
from .decisions import build_decisions_body
from .router_adapter import (
    BASE_MINIMUM_PAYMENT_USD,
    build_model_pricing,
    requests_search,
    require_search_model,
    route_with_catalog,
    routing_profile_for_model,
    routing_text,
)
from .tx_log import (
    TransactionLogger,
    _resolve_log_dir,
    booked_cost_usd,
    decode_settlement_header,
    paid_request_error_prefix,
    read_settlement_header,
    settlement_skipped,
)
from .types import (
    APIError,
    ChatCompletionChunk,
    ChatResponse,
    DecisionsResponse,
    ImageResponse,
    PaymentError,
    RetiredEndpointError,
    RoutingDecision,
    RoutingProfile,
    SearchResult,
    SmartChatCompletionResponse,
    SmartChatResponse,
    SpendLimitError,
    StreamError,
    chunk_meta,
    chunk_usage_dict,
    retry_after_of,
    stream_choice_content,
    stream_choice_finish_reason,
    stream_failure,
)
from .validation import (
    build_payment_rejected_error,
    check_spend_limits,
    is_payment_replay,
    resolve_spend_limit,
    sanitize_error_response,
    testnet_retired_message,
    validate_api_url,
    validate_eth_address,
    validate_max_tokens,
    validate_model,
    validate_private_key,
    validate_resource_url,
    validate_temperature,
    validate_top_p,
)
from .x402 import (
    EVM_NETWORKS,
    create_payment_payload,
    extract_payment_details,
    parse_payment_required,
)
from .x402_upto import (
    UptoOption,
    UptoPayment,
    atry_upto_payment,
    find_upto_option,
    offers_upto,
    release_no_permit_hold,
    resolve_payment_scheme,
    settled_upto_amount,
    try_upto_payment,
)

# Load environment variables
load_dotenv()

# Default chat HTTP timeout (seconds). Was 120; reasoning models (opus-4.8,
# deepseek-v4-pro) routinely take 200–300s, so 120 timed out non-streaming
# calls. Override via the BLOCKRUN_CHAT_TIMEOUT env var.
DEFAULT_CHAT_TIMEOUT = float(os.environ.get("BLOCKRUN_CHAT_TIMEOUT", "600"))


# User-Agent for client identification in server logs
# Version read lazily to avoid circular import with __init__.py
def _get_user_agent() -> str:
    from . import __version__

    return f"blockrun-python/{__version__}"


# =============================================================================
# Standalone Functions (no wallet required)
# =============================================================================


def list_models(api_url: str | None = None) -> list[dict[str, Any]]:
    """
    List available LLM models with pricing (no wallet required).

    This is a standalone function that queries the public API endpoint.
    No wallet or authentication needed.

    Args:
        api_url: API endpoint (default: https://blockrun.ai/api)

    Returns:
        List of model dicts with id, name, provider, pricing, context window, etc.

    Example:
        from blockrun_llm import list_models
        models = list_models()
        for m in models:
            print(f"{m['id']}: ${m.get('inputPrice', 'N/A')}/M input")
    """
    # No credential parameter, so the environment decides. On the account rail
    # the catalogue lives on another host and needs the key, so honouring one
    # without the other would 404 or 401.
    api_key = resolve_api_key(None)
    api_url = api_url or (api_key_base_url(None) if api_key else "https://blockrun.ai/api")
    with httpx.Client(timeout=30, headers=auth_headers(api_key)) as client:
        # The account rail publishes the catalogue at /v1/models only; /pricing
        # is the x402 gateway's own sheet.
        path = "/v1/models" if api_key else "/pricing"
        response = client.get(f"{api_url.rstrip('/')}{path}")
        if response.status_code != 200:
            raise APIError(
                f"Failed to list models: {response.status_code}",
                response.status_code,
                {},
                retry_after=retry_after_of(response),
            )
        data = response.json()
        return data.get("data", []) if api_key else data.get("models", [])


def list_image_models(api_url: str | None = None) -> list[dict[str, Any]]:
    """
    List available image generation models without requiring a wallet.

    Filters the unified ``/v1/models`` catalog by ``categories: ["image"]``.
    The dedicated ``/v1/images/models`` endpoint was deprecated server-side;
    image models now live alongside chat models under one catalog.
    """
    api_key = resolve_api_key(None)
    api_url = api_url or (api_key_base_url(None) if api_key else "https://blockrun.ai/api")
    with httpx.Client(timeout=30, headers=auth_headers(api_key)) as client:
        response = client.get(f"{api_url.rstrip('/')}/v1/models")
        if response.status_code != 200:
            raise APIError(
                f"Failed to list models: {response.status_code}",
                response.status_code,
                {},
                retry_after=retry_after_of(response),
            )
        models = response.json().get("data", [])
    return [m for m in models if "image" in (m.get("categories") or [])]


# =============================================================================
# Shared helpers
# =============================================================================


_SETTLED_ATTR = "blockrun_payment_settled"


def _mark_settled(exc: BaseException) -> BaseException:
    """Tag an exception raised after the x402 payment for this call was signed.

    Signing is settlement. Once the PAYMENT-SIGNATURE has gone out, a retry on
    another model is not a free retry: it triggers a fresh 402, a fresh
    signature, and a fresh settlement. A six-model fallback chain can therefore
    settle six times and return nothing, which the CHANGELOG already records as
    a live outcome class ("CHARGED BUT REQUEST FAILED"). The tag is an
    attribute rather than a new exception type so callers catching
    ``httpx.TimeoutException`` keep working unchanged.

    Applied to every exception escaping the paid leg, not just timeouts. The
    dominant post-settlement failure is a paid 5xx, which surfaces as
    ``APIError(status_code=503)`` — precisely a status :func:`_should_fallback`
    treats as retriable, so tagging only timeouts left the six-settlement path
    fully open. Over-tagging is the safe direction here: the handlers begin at an
    already-read 402 response and ``create_payment_payload`` is local signing
    with no network I/O, so the only exceptions that can be tagged without a
    settlement are ones :func:`_should_fallback` already refuses.
    """
    setattr(exc, _SETTLED_ATTR, True)
    return exc


def _should_fallback(exc: Exception) -> bool:
    """Whether ``exc`` is the kind of transient failure that warrants trying
    the next model in a fallback chain.

    True for: timeouts, network/connection errors, and APIError with 5xx
    status codes typically associated with upstream availability problems.

    False for: 4xx client errors, PaymentError (wallet/balance issues),
    anything that already cost the caller a settled payment (see
    :func:`_mark_settled`), and everything else — those are not "swap upstream
    and retry" situations.
    """
    if getattr(exc, _SETTLED_ATTR, False):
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


# The gateway states the output-token ceiling it actually quoted in the 402's
# ``resource.description``, e.g. "claude-opus-5.5 ... 128000 max output tokens".
#
# The alternation is bounded on both branches and the leading lookbehind stops a
# match from starting mid-number, so there is no super-linear backtracking. The
# earlier `(\d[\d,]*)` was quadratic on a digit run — measured on CPython 3.13,
# a string of N '9's: 4k 0.13s, 8k 0.49s, 16k 1.95s, and it keeps squaring. This
# runs on a server-controlled string inside the payment path, so a long
# description would have stalled every paid call. Same input, bounded pattern:
# 0.0002s. `test_pattern_itself_is_not_backtracking` pins it.
_QUOTED_MAX_TOKENS_RE = re.compile(
    r"(?<![\d,])(\d{1,3}(?:,\d{3})*|\d{1,9})\s{0,4}max output tokens",
    re.IGNORECASE,
)

# Cap what we hand the regex. The ceiling always appears near the start of the
# description; anything beyond this is not a ceiling, it is a payload.
_DESCRIPTION_SCAN_LIMIT = 512


def _warn_if_clamped(body: dict[str, Any], resource_description: str | None) -> None:
    """Warn when the gateway quoted fewer output tokens than the caller asked for.

    An over-ceiling ``max_tokens`` is not rejected. The gateway silently clamps
    to the model's ceiling and prices the clamped value, so the caller pays for
    a ceiling they never asked for and never hears about it. The 402's
    ``resource.description`` is the only disclosure, and it would otherwise be
    passed straight into the signature and discarded. Surfacing it here is the
    caller's one chance to learn their value was dropped before they pay.

    Best-effort by construction: if the description doesn't carry exactly one
    recognizable ceiling, stay silent rather than guess. A missed warning costs
    the caller nothing beyond today's behavior; a wrong one would erode trust in
    all of them. The whole body is guarded because this runs on server-controlled
    text immediately before signing, and a diagnostic must never be the reason a
    paid request fails.
    """
    try:
        requested = body.get("max_tokens")
        # bool is an int subclass; a stray True is not a token count.
        if not isinstance(requested, int) or isinstance(requested, bool):
            return
        # The gateway sends a string here, but the field is server-controlled and
        # JSON allows anything; a non-string must not reach re.search.
        if not isinstance(resource_description, str) or not resource_description:
            return

        matches = _QUOTED_MAX_TOKENS_RE.findall(resource_description[:_DESCRIPTION_SCAN_LIMIT])
        # Two candidates means the format is not what we think it is (a rate like
        # "per 1000 max output tokens" would otherwise read as the ceiling).
        if len(matches) != 1:
            return
        quoted = int(matches[0].replace(",", ""))

        if quoted < requested:
            sys.stderr.write(
                f"[blockrun_llm] max_tokens clamped by the gateway: you asked for "
                f"{requested}, {body.get('model', 'this model')} tops out at {quoted}. "
                f"You are being quoted for {quoted} output tokens, not {requested}.\n"
            )
    except Exception:
        # A warning that breaks the request it is warning about is worse than no
        # warning. Includes a closed/broken stderr.
        return


def _enforce_spend_limits(client: Any, cost_usd: float, model: str | None = None) -> None:
    """Refuse a quote that breaches a limit the caller configured, before the
    paid request is sent.

    A free function rather than a method because the four client classes (sync
    and async, Base and Solana) do not share a base class, and a spend limit
    that applies to three of them is not a spend limit.

    No-op unless the caller opted in. See
    :func:`blockrun_llm.validation.check_spend_limits`.
    """
    check_spend_limits(
        cost_usd,
        max_cost_per_call=client._max_cost_per_call,
        max_session_cost=client._max_session_cost,
        session_spent_usd=client._session_total_usd,
        model=model,
    )


# ---------------------------------------------------------------------------
# Chat payment signing: exact (EIP-3009) or upto (Permit2)
# ---------------------------------------------------------------------------


# How long a gateway's rejection of an upto payment keeps this client on exact
# for that wallet and network. Long enough not to hammer a gateway that has
# switched upto off, short enough that one transient "verification failed"
# does not cost the discount for the rest of a long-running process.
UPTO_REJECTION_TTL_SECONDS = 600.0


class _ChatPayment(NamedTuple):
    """A signed chat payment: the paid retry's headers, and what to book for it."""

    headers: dict[str, str]
    # exact: the quote, which is what settles. upto: the signed CEILING, which
    # is the most that can settle — never book it as paid when a settled
    # amount is known (see _booked_cost).
    cost_usd: float
    scheme: str  # "exact" | "upto"
    amount_micro: int  # the signed amount, micro-USDC
    # upto only: the network signed on, and how to sign the same 402's exact
    # requirement instead if the gateway rejects the upto payment.
    network: str | None = None
    exact_fallback: Callable[[], _ChatPayment] | None = None
    # upto without a permit: frees its in-flight hold (x402_upto
    # _NO_PERMIT_IN_FLIGHT) once the call is seen settled or is rejected.
    release: Callable[[], None] | None = None


def _rejection_body(response: httpx.Response) -> dict[str, Any] | None:
    """The JSON object body of a refusal, or ``None`` when it has none."""
    try:
        body = response.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


def _rejection_error_text(body: dict[str, Any]) -> str:
    error = body.get("error")
    if isinstance(error, dict):
        error = error.get("message")
    return error if isinstance(error, str) else ""


def _is_payment_rejection(response: httpx.Response) -> bool:
    """Did the gateway refuse the payment itself (before serving anything)?

    A 402 on the paid request, or a 4xx whose body is the gateway's
    payment-verification failure (``error: "Payment verification failed"`` /
    a ``PAYMENT_*`` code).

    This decides how a refusal is RAISED. Whether it may be answered with a
    second, exact payment is narrower: see :func:`_is_verify_failure`.
    """
    status = response.status_code
    if status == 402:
        return True
    if not 400 <= status < 500:
        return False
    body = _rejection_body(response)
    if body is None:
        return False
    code = body.get("code")
    return "payment verification failed" in _rejection_error_text(body).lower() or (
        isinstance(code, str) and code.upper().startswith("PAYMENT_")
    )


# The codes the gateway's chat route puts on a VERIFY-phase refusal
# (blockrun src/app/api/v1/chat/completions/route.ts → verifyFailureFields in
# src/lib/x402.ts). Verify runs before the nonce is claimed and before anything
# is served or settled, so these prove the signed payment was never used.
_VERIFY_FAILURE_CODES = frozenset({"PAYMENT_INVALID", "PAYMENT_UNFUNDED"})


def _is_payment_replay(response: httpx.Response) -> bool:
    """Did the gateway refuse the payment because its authorization was
    ALREADY USED (``code: "PAYMENT_REPLAY"``, or a body pointing at the earlier
    request's result: ``recoverable`` / ``poll_url`` / ``job_id``)?

    That earlier use was served and paid for: a proxy or load balancer may
    have duplicated the first send. Nothing about this request may be paid
    again.
    """
    if response.status_code < 400:
        return False
    body = _rejection_body(response)
    if body is None:
        return False
    if is_payment_replay(body):
        return True
    return any(body.get(k) for k in ("recoverable", "poll_url", "job_id", "wallet_auth"))


def _is_verify_failure(response: httpx.Response) -> bool:
    """Is this a DEFINITE pre-use refusal of the payment — one that proves the
    signed authorization was never consumed?

    An allowlist, not "any 402": the gateway's verify-failure body
    (``error: "Payment verification failed"`` or a verify-failure ``code``), or
    a 402 that answers the paid request with a fresh ``payment-required``
    challenge (the payment was not accepted at all). Never a replay.
    """
    if not 400 <= response.status_code < 500 or _is_payment_replay(response):
        return False
    body = _rejection_body(response)
    if body is not None:
        code = body.get("code")
        if "payment verification failed" in _rejection_error_text(body).lower():
            return True
        if isinstance(code, str) and code.upper() in _VERIFY_FAILURE_CODES:
            return True
    return response.status_code == 402 and bool(response.headers.get("payment-required"))


def _may_fall_back_to_exact(
    payment: _ChatPayment, response: httpx.Response, *, replayed: bool
) -> bool:
    """May this rejection of an upto payment be answered with an exact one?

    Only when the refused send was the FIRST send of that upto signature, and
    the refusal is a definite verification failure (:func:`_is_verify_failure`).

    * Upto settles after the call is served, so if a 5xx made us replay the
      same header, the replay's rejection can mean the first send was served
      and settled (Permit2 nonce used).
    * ``PAYMENT_REPLAY`` on the first send means the authorization was already
      used by an earlier request that completed and was paid for (e.g. a
      duplicated send).

    Paying exact in either case would charge twice.
    """
    return payment.exact_fallback is not None and not replayed and _is_verify_failure(response)


def _payment_rejected_error(response: httpx.Response) -> PaymentError:
    """The error for a paid request whose payment the gateway refused (a 402).

    A ``PAYMENT_REPLAY`` is not a balance problem and must not read as "just
    retry": a retry signs a fresh authorization, and is charged again for a
    request that was already paid for. The shared
    :func:`~blockrun_llm.validation.build_payment_rejected_error` keeps the
    gateway's message and recovery fields; this adds the chat route's wider
    replay evidence (a body pointing at the earlier result).
    """
    return build_payment_rejected_error(response, replay=_is_payment_replay(response) or None)


def _exact_after_upto_rejection(client: Any, payment: _ChatPayment) -> _ChatPayment:
    """The gateway rejected an upto payment: remember that for this wallet and
    network (for the life of the client), and sign the 402's exact requirement.

    Called at most once per request, and only before any response body was
    delivered — a 2xx or a stream in progress is never retried.
    """
    assert payment.exact_fallback is not None
    if payment.release is not None:
        payment.release()  # rejected before serving: this upto never settles
    if client.account is not None and payment.network:
        client._upto_rejected[(client.account.address.lower(), payment.network)] = time.monotonic()
    sys.stderr.write(
        f"[blockrun_llm] upto payment rejected on {payment.network}; retrying once "
        f"with exact, and using exact on that network for {UPTO_REJECTION_TTL_SECONDS:.0f}s\n"
    )
    return payment.exact_fallback()


def _payment_headers(payment_payload: str) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "User-Agent": _get_user_agent(),
        "PAYMENT-SIGNATURE": payment_payload,
    }


def _read_payment_required(response: httpx.Response) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(payment_required, price_info)`` from a 402: the ``payment-required``
    header, else an ``x402`` body (whose ``price`` then rides along)."""
    payment_header: Any = response.headers.get("payment-required")
    price_info: dict[str, Any] = {}
    if not payment_header:
        try:
            resp_body = response.json()
            if "x402" in resp_body:
                payment_header = resp_body
            price_info = resp_body.get("price", {})
        except Exception:
            pass

    if not payment_header:
        raise PaymentError("402 response but no payment requirements found")

    if isinstance(payment_header, str):
        return parse_payment_required(payment_header), price_info
    return payment_header, price_info


def _signed_amount_usd(details: dict[str, Any]) -> float:
    """USD an exact (EIP-3009) signature over this 402 accept will authorize.

    The accept's ``amount`` (USDC micro-units) is what gets signed and what the
    gateway can settle. A 402 body's ``price`` is a separate field, so a spend
    limit checked against ``price`` alone does not bound the signature: a body
    quoting $0.001 over an accept for $10 passed a $1 limit and signed $10.
    Every exact path caps on this, or on the larger of this and ``price``.

    Raises:
        PaymentError: The amount is not a non-negative integer. An amount we
            cannot read is an amount we cannot cap, so nothing is signed.
    """
    raw = details.get("amount", 0)
    try:
        micro = int(str(raw))
    except (TypeError, ValueError):
        micro = -1
    if micro < 0:
        raise PaymentError(
            f"402 payment requirement has an unreadable amount {raw!r}; nothing was signed."
        )
    return micro / 1e6


def _quoted_price_usd(price_info: dict[str, Any], payment_required: dict[str, Any]) -> float | None:
    """The 402 body's ``price.amount`` in USD, or ``None`` when absent or unreadable.

    Also ``None`` when the 402 offers upto: its ``price`` is then the upto
    ceiling, which an exact signature does not authorize (as in
    ``_exact_chat_payment``).
    """
    if not price_info or offers_upto(payment_required):
        return None
    try:
        return float(price_info.get("amount", 0))
    except (TypeError, ValueError):
        return None


def _within_spend_limits(client: Any, body: dict[str, Any]) -> Callable[[float], bool]:
    """A predicate: would signing this much pass the client's spend limits?"""
    model = body.get("model") if isinstance(body, dict) else None

    def ok(cost_usd: float) -> bool:
        try:
            _enforce_spend_limits(client, cost_usd, model)
        except SpendLimitError:
            return False
        return True

    return ok


def _upto_offer(
    client: Any,
    body: dict[str, Any],
    payment_required: dict[str, Any],
    details: dict[str, Any],
) -> tuple[UptoOption, dict[str, Any]] | None:
    """The upto offer worth trying, with ``try_upto_payment``'s keyword
    arguments — or ``None``, meaning sign exact exactly as before."""
    if getattr(client, "_payment_scheme", "exact") != "auto" or client.account is None:
        return None
    option = find_upto_option(payment_required)
    if option is None:
        return None
    rejected_at = getattr(client, "_upto_rejected", {}).get(
        (client.account.address.lower(), option.network)
    )
    if rejected_at is not None and time.monotonic() - rejected_at < UPTO_REJECTION_TTL_SECONDS:
        return None  # this gateway recently refused upto from this wallet
    resource = details.get("resource") or {}
    try:
        resource_url = validate_resource_url(
            resource.get("url", f"{client.api_url}/v1/chat/completions"), client.api_url
        )
    except Exception:
        return None  # the exact path raises the same error, unchanged
    return option, {
        "resource_url": resource_url,
        "resource_description": resource.get("description", "BlockRun AI API call"),
        "within_limits": _within_spend_limits(client, body),
    }


def _upto_chat_payment(
    client: Any,
    body: dict[str, Any],
    payment_required: dict[str, Any],
    price_info: dict[str, Any],
    details: dict[str, Any],
    option: UptoOption,
    signed: UptoPayment,
) -> _ChatPayment:
    _warn_if_clamped(body, (details.get("resource") or {}).get("description"))
    hold_id = signed.hold_id
    owner = client.account.address
    return _ChatPayment(
        _payment_headers(signed.header),
        signed.ceiling_usd,
        "upto",
        signed.amount,
        network=option.network,
        exact_fallback=lambda: _exact_chat_payment(
            client, body, payment_required, price_info, details, upto_refused=True
        ),
        release=(
            (lambda: release_no_permit_hold(option.network, owner, hold_id))
            if hold_id is not None
            else None
        ),
    )


def _exact_chat_payment(
    client: Any,
    body: dict[str, Any],
    payment_required: dict[str, Any],
    price_info: dict[str, Any],
    details: dict[str, Any],
    *,
    upto_refused: bool = False,
) -> _ChatPayment:
    """Sign the exact (EIP-3009) requirement — the path every release has used.

    ``upto_refused``: called as the fallback after the gateway refused an upto
    payment for this same 402 (only the wording of the upto-only refusal).
    """
    if details.get("scheme") == "upto":
        # Chat asks extract_payment_details for the upto entry when no exact
        # one exists (allow_upto=True). Signing an upto requirement as EIP-3009
        # would authorize the whole upto CEILING as a fixed transfer, so refuse
        # instead — with a message that says why upto did not happen.
        if upto_refused:
            raise PaymentError(
                "This 402 offers only the x402 'upto' scheme. An upto payment was "
                "signed and sent, and the gateway refused it before serving the "
                "request; there is no exact option to fall back to, so no exact "
                "payment was signed."
            )
        raise PaymentError(
            "This 402 offers only the x402 'upto' scheme, and upto could not be used "
            "here (payment_scheme='exact', no Permit2 allowance and no gas "
            "sponsoring, insufficient balance, a ceiling over a spend limit, or the "
            "gateway refused an upto payment from this wallet in the last "
            f"{UPTO_REJECTION_TTL_SECONDS / 60:.0f} minutes). Nothing was signed."
        )
    signed_usd = _signed_amount_usd(details)
    # A gateway offering upto quotes its `price` at the upto CEILING, which is
    # not what exact signs; book exact on its own amount then.
    cost_usd = (
        float(price_info.get("amount", 0))
        if price_info and not offers_upto(payment_required)
        else signed_usd
    )
    # Before signing, and on what is SIGNED: the body's `price` is the base
    # price without the transaction fee, so capping on it would let a call
    # through that signs slightly more than the limit. A refused quote is
    # never sent, so nothing settles.
    _enforce_spend_limits(
        client, max(cost_usd, signed_usd), body.get("model") if isinstance(body, dict) else None
    )

    # SECURITY: Signing happens locally - only the signature is sent to server
    resource = details.get("resource") or {}
    _warn_if_clamped(body, resource.get("description"))
    # Pass through extensions from server (for Bazaar discovery)
    extensions = payment_required.get("extensions", {})
    payment_payload = create_payment_payload(
        account=client.account,
        recipient=details["recipient"],
        amount=details["amount"],
        scheme=details.get("scheme"),
        network=details.get("network", "eip155:8453"),
        resource_url=validate_resource_url(
            resource.get("url", f"{client.api_url}/v1/chat/completions"), client.api_url
        ),
        resource_description=resource.get("description", "BlockRun AI API call"),
        max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
        extra=details.get("extra"),
        extensions=extensions,
        asset=details.get("asset"),
    )
    amount_micro = int(str(details.get("amount", 0)))  # validated by _signed_amount_usd
    return _ChatPayment(_payment_headers(payment_payload), cost_usd, "exact", amount_micro)


def _booked_cost(
    payment: _ChatPayment, settlement: dict[str, Any] | None, *, skipped: bool = False
) -> tuple[float, str | None]:
    """What to record as spent for a paid call, and on what basis.

    skipped → 0.0, basis ``"settlement_skipped"``: the gateway served the call
    without settling it (``X-Settlement-Skipped`` / ``X-Payment-Waived``, see
    :func:`blockrun_llm.tx_log.settlement_skipped`), so no money moved.
    exact → the quote, basis ``None`` (records unchanged from earlier releases).
    upto  → the settled amount when ``PAYMENT-RESPONSE`` reports one
    (``"upto_settled"``); otherwise the signed ceiling, labeled
    ``"upto_ceiling"`` — an upper bound, not a confirmed charge.
    """
    if skipped:
        if payment.release is not None:
            payment.release()  # served without settling: this upto never settles
        return 0.0, "settlement_skipped"
    if payment.scheme != "upto":
        return payment.cost_usd, None
    if payment.release is not None and settlement and settlement.get("tx_hash"):
        # The transfer is on chain, so a later permit can no longer strand it.
        payment.release()
    settled = settled_upto_amount(settlement, payment.amount_micro)
    if settled is not None:
        return settled / 1e6, "upto_settled"
    return payment.cost_usd, "upto_ceiling"


def _detect_network(api_url: str) -> str:
    """Map an API URL to the canonical network label used in billing
    records. Returns ``base-mainnet`` / ``solana-mainnet`` / ``unknown``.

    Records written before 1.24.2 can also carry ``base-sepolia``, from the
    testnet that was retired on 2026-10-02; no client can reach it now.
    """
    if not api_url:
        return "unknown"
    if "sol.blockrun" in api_url:
        return "solana-mainnet"
    if "blockrun.ai" in api_url:
        return "base-mainnet"
    return "unknown"


# =============================================================================
# LLM Client Class (requires wallet)
# =============================================================================


class LLMClient:
    """
    BlockRun LLM Gateway Client.

    Provides access to multiple LLM providers (OpenAI, Anthropic, Google, etc.)
    with automatic x402 micropayments on Base chain.

    Security: Your private key is used ONLY for local EIP-712 signing.
    The key NEVER leaves your machine - only signatures are transmitted.

    Network:
        - Mainnet: https://blockrun.ai/api (Base, Chain ID 8453)

    BlockRun's testnet (testnet.blockrun.ai, Base Sepolia) was retired on
    2026-10-02. To develop without spending USDC, call a free model (for
    example ``smart_chat(prompt, routing_profile="free")``): it settles $0,
    so an unfunded wallet works.
    """

    DEFAULT_API_URL = "https://blockrun.ai/api"
    # Deprecated: the testnet was retired on 2026-10-02. Kept so attribute
    # access does not break on upgrade; constructing a client with it raises
    # RetiredEndpointError.
    TESTNET_API_URL = "https://testnet.blockrun.ai/api"
    DEFAULT_MAX_TOKENS = 1024

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str | None = None,
        timeout: float = DEFAULT_CHAT_TIMEOUT,
        search_timeout: float = 300.0,
        transaction_log: bool | str | os.PathLike[str] | None = None,
        max_cost_per_call: float | None = None,
        max_session_cost: float | None = None,
        payment_scheme: str | None = None,
    ):
        """
        Initialize the BlockRun LLM client.

        Args:
            private_key: Base chain wallet private key (or set BLOCKRUN_WALLET_KEY env var)
                         NOTE: Key is used for LOCAL signing only - never transmitted
            api_url: API endpoint URL (default: https://blockrun.ai/api)
            timeout: Request timeout in seconds (default: 600, override via BLOCKRUN_CHAT_TIMEOUT env). Used for regular chat requests.
            search_timeout: Timeout for xAI Live Search requests (default: 300 = 5 minutes).
                           Live Search can be slow as it searches X, web, and news sources.
                           Auto-detected when search_parameters or search=True is passed.
            transaction_log: Opt-in per-call log written to a project folder.
                           ``True`` → ``./log/``; pass a string/Path for a custom dir;
                           ``None`` (default) honors the ``BLOCKRUN_TX_LOG`` env var
                           (set to ``1`` or a path). Each paid call appends one row to
                           ``transactions.jsonl`` (model, input, output, cost_usd,
                           tx_hash, on-chain amount, payer, payee, network) and
                           writes a pretty-printed JSON file next to it.
            payment_scheme: ``"exact"`` (default) or ``"auto"`` (opt-in). With ``"auto"``, a chat
                           call whose 402 also offers x402 ``upto`` pays with a Permit2
                           ceiling and is settled at the ACTUAL cost after the call
                           (prompt-cache discounts included) — but only when the wallet
                           already has a Permit2 allowance or the gateway sponsors the
                           approval gaslessly; otherwise, or on any error, it signs
                           ``exact`` as before. The actual cost can be MORE than the
                           exact quote, which prices output at a tenth of
                           ``max_tokens``; it is never more than the ceiling (the full
                           ``max_tokens``). ``"exact"`` never signs upto and pays the
                           fixed quote. ``None`` honors ``BLOCKRUN_PAYMENT_SCHEME``,
                           else ``"exact"``.

        Raises:
            ValueError: If no wallet is configured. For agent use, call setup_agent_wallet() first.

        Security:
            Your private key NEVER leaves your machine. It is only used to sign
            EIP-712 typed data locally. Only the signature is sent to the server.
        """
        # Get private key from param, environment, or ~/.blockrun/.session file
        # SECURITY: Key is stored in memory only, used for LOCAL signing
        from .wallet import load_wallet

        # Account rail first, and before any wallet variable is read: an API
        # key is a complete credential on its own, so demanding a private key
        # alongside it would make every API-key user invent a wallet they
        # never use. See apikey.py for the precedence rule.
        api_key = resolve_api_key(private_key)
        key = (
            None
            if api_key
            else (
                private_key
                or os.environ.get("BLOCKRUN_WALLET_KEY")
                or os.environ.get("BASE_CHAIN_WALLET_KEY")
                or load_wallet()  # Loads from ~/.blockrun/.session
            )
        )
        if not api_key and not key:
            raise missing_credential_error()

        # Normalize private key format (add 0x prefix if missing)
        if key and not key.startswith("0x"):
            key = "0x" + key

        # Validate private key format
        if key:
            validate_private_key(key)

        # Initialize wallet account
        # SECURITY: Key stays local, only used to sign EIP-712 messages
        # The key is NEVER transmitted - only signatures are sent
        self.api_key = api_key
        # No wallet on the account rail: nothing is signed locally.
        self.account = Account.from_key(key) if key else None

        # Validate and set API URL
        # BLOCKRUN_API_URL names an x402 gateway; an API-key client must not
        # follow it and hand the key to a host set up for another rail.
        api_url_raw = (
            api_key_base_url(api_url)
            if api_key
            else (api_url or os.environ.get("BLOCKRUN_API_URL") or self.DEFAULT_API_URL)
        )
        validate_api_url(api_url_raw)
        self.api_url = api_url_raw.rstrip("/")

        self.timeout = timeout
        self.search_timeout = search_timeout

        self._client = httpx.Client(
            headers=auth_headers(api_key),
            timeout=timeout,
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

        # Session spending tracking
        self._session_total_usd: float = 0.0
        # The part of _session_total_usd that is an upto CEILING the gateway
        # did not report a settled amount for: an upper bound, not a charge.
        self._session_ceiling_usd: float = 0.0
        # Opt-in spend limits. None (the default) means unlimited, which is the
        # behavior every release before 1.9.0 had: every 402 quote was signed
        # automatically with nothing compared against anything.
        self._max_cost_per_call = resolve_spend_limit(
            max_cost_per_call, "BLOCKRUN_MAX_COST_PER_CALL"
        )
        self._max_session_cost = resolve_spend_limit(max_session_cost, "BLOCKRUN_MAX_SESSION_COST")
        # x402 scheme preference (see x402_upto). Resolved eagerly so a typo in
        # the argument or BLOCKRUN_PAYMENT_SCHEME fails at construction.
        self._payment_scheme = resolve_payment_scheme(payment_scheme)
        # (wallet, network) -> monotonic time the gateway last rejected an upto
        # payment: that pair goes straight to exact for UPTO_REJECTION_TTL_SECONDS.
        self._upto_rejected: dict[tuple[str, str], float] = {}
        self._session_calls: int = 0
        self._last_call_cost: float = 0.0

        # Model pricing cache for smart routing
        self._model_pricing_cache: dict[str, dict[str, float]] | None = None

        # Opt-in transaction log + last on-chain settlement payload. The
        # settlement is populated from PAYMENT-RESPONSE on every paid retry
        # and cleared right before save_to_cache fires so it can't bleed
        # across calls when logging is disabled.
        log_dir = _resolve_log_dir(transaction_log)
        self._tx_logger: TransactionLogger | None = (
            TransactionLogger(log_dir) if log_dir is not None else None
        )
        self._last_settlement: dict[str, Any] | None = None

    def _capture_settlement(self, response: httpx.Response) -> dict[str, Any] | None:
        """Decode the x402 settlement header on a successful paid response.

        Returns the decoded settlement dict (also stashed on
        ``self._last_settlement``) so callers can pass it straight into
        ``save_to_cache``. ``None`` when the facilitator didn't include a
        settlement header — older facilitators / cached free responses.
        """
        header = read_settlement_header(response.headers)
        settlement = decode_settlement_header(header)
        self._last_settlement = settlement
        return settlement

    def _get_model_pricing(self) -> dict[str, dict[str, float]]:
        """
        Get model pricing for smart routing (cached for the client's lifetime).

        Returns:
            Dict mapping model_id -> {"input_price": x, "output_price": y,
            "flat_price": z}. ``flat_price`` is 0 for per-token billing and
            non-zero (USD per call) for flat-billed models.
        """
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
        """
        Inspect a routing decision without making or paying for a model call.

        The first invocation may fetch the public model catalog for current
        prices; routing itself is local and costs nothing.

        Example:
            decision = client.route("Prove the Riemann hypothesis")
            print(decision.model)       # 'google/gemini-3.6-flash'
            print(decision.task_type)   # 'reasoning'
            print(decision.candidates)  # ordered fallback chain
        """
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or self.DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=requires_structured_output,
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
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
    ) -> SmartChatResponse:
        """
        Smart chat with automatic model routing.

        Uses BlockRun's product-neutral Router Core portfolio strategy — the
        same engine the TypeScript SDK and the gateway run. It classifies the
        task shape locally (<1ms, no extra model call), enforces capability
        constraints as hard filters, and ranks an ordered candidate portfolio:
        the cheapest model that can handle the request wins, and the rest become
        the transient-error fallback chain.

        Args:
            prompt: User message
            system: Optional system prompt
            max_tokens: Max tokens to generate (default: 1024)
            temperature: Sampling temperature
            routing_profile: "free" | "eco" | "auto" | "premium"
                - free: NVIDIA's $0 models only — no wallet needed
                - eco: Cheapest capable model per tier
                - auto: Best balance of cost/quality (default)
                - premium: Top-tier models (Anthropic, OpenAI, Moonshot)

        Returns:
            SmartChatResponse with response, model, and routing decision

        Example:
            result = client.smart_chat("What is 2+2?")
            print(result.response)         # '4'
            print(result.model)            # 'google/gemini-3.6-flash'
            print(result.routing.method)   # 'portfolio'
            print(f"Saved {result.routing.savings * 100:.0f}%")

            # With routing profile
            result = client.smart_chat(
                "Prove the Riemann hypothesis",
                routing_profile="premium"  # Use top-tier models for complex tasks
            )
        """
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or self.DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
        )

        # Make the chat request with selected model. Pass the remaining ranked
        # candidates as fallbacks so a hung upstream (e.g. NVIDIA NIM) doesn't
        # hard-fail when smart_chat could just walk to the next capable model.
        response = self.chat(
            model=decision["model"],
            prompt=prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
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
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        routing_profile: RoutingProfile = "auto",
        **extra: Any,
    ) -> SmartChatCompletionResponse:
        """
        Smart routing for a full message list (OpenAI-compatible).

        The routing counterpart of ``chat_completion``: tools, tool_choice and
        response_format are part of the routing decision, not just the request.
        A turn that must call a tool routes to a tool-capable model, a JSON
        schema forces a structured-output-capable tier, and image parts route to
        a vision model.

        Capacity is checked against the WHOLE transcript, not the last message —
        an agent conversation can be 100x its final turn, and a context overflow
        is a non-transient error the fallback chain cannot rescue.

        Example:
            result = client.smart_chat_completion(
                [{"role": "user", "content": "Cancel order B-42"}],
                tools=[{"type": "function", "function": {"name": "cancel_order", ...}}],
                tool_choice="required",
            )
            print(result.model)                 # a tool-capable model
            print(result.routing.task_type)     # 'tool_agent'
        """
        view = routing_text(messages)
        decision = route_with_catalog(
            view["prompt"],
            view["system_prompt"],
            max_tokens or self.DEFAULT_MAX_TOKENS,
            self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=response_format is not None,
            tools=tools,
            tool_choice=tool_choice,
            conversation_chars=view["conversation_chars"],
            has_vision=view["has_vision"],
            search=requests_search(search, search_parameters, tools),
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
        )
        response = self.chat_completion(
            decision["model"],
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            search=search,
            search_parameters=search_parameters,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stop=stop,
            # An explicit caller-supplied chain wins over the routed one.
            fallback_models=fallback_models or decision.get("fallbacks") or None,
            **extra,
        )
        return SmartChatCompletionResponse(
            response=response,
            model=decision["model"],
            routing=RoutingDecision(**decision),
        )

    def get_spending(self) -> dict[str, Any]:
        """
        Get current session spending.

        Returns:
            Dict with ``total_usd``, ``calls`` and ``ceiling_usd``. ``ceiling_usd``
            is the part of ``total_usd`` booked at an x402 ``upto`` CEILING because
            the gateway reported no settled amount: an upper bound on what those
            calls cost, not a confirmed charge (0.0 when every call paid ``exact``).

        Example:
            spending = client.get_spending()
            print(f"Spent ${spending['total_usd']:.4f} across {spending['calls']} calls")
        """
        return {
            "total_usd": self._session_total_usd,
            "calls": self._session_calls,
            "ceiling_usd": self._session_ceiling_usd,
        }

    def _book_paid_call(
        self,
        payment: _ChatPayment,
        settlement: dict[str, Any] | None,
        *,
        skipped: bool = False,
    ) -> tuple[float, str | None]:
        """Record a paid call in the session totals; returns ``_booked_cost``'s pair."""
        cost_usd, basis = _booked_cost(payment, settlement, skipped=skipped)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        if basis == "upto_ceiling":
            self._session_ceiling_usd += cost_usd
        self._last_call_cost = cost_usd
        return cost_usd, basis

    def chat(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> str:
        """
        Simple 1-line chat interface.

        Args:
            model: Model ID (e.g., "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.5")
            prompt: User message
            system: Optional system prompt
            max_tokens: Max tokens to generate (default: 1024)
            temperature: Sampling temperature
            search: Enable xAI Live Search (shortcut for search_parameters={"mode": "on"})
            search_parameters: Full xAI Live Search configuration (for search-enabled models)
                See: https://docs.x.ai/docs/guides/live-search

        Returns:
            Assistant's response text

        Example:
            response = client.chat("openai/gpt-5.2", "What is the capital of France?")

            # Check spending after calls
            spending = client.get_spending()
            print(f"Spent ${spending['total_usd']:.4f}")

            # With xAI Live Search (for real-time X/Twitter data)
            response = client.chat(
                "xai/grok-4.7",
                "What are the latest posts from @blockrunai?",
                search=True  # Enable live search
            )
        """
        messages: list[dict[str, str]] = []

        if system:
            messages.append({"role": "system", "content": system})

        messages.append({"role": "user", "content": prompt})

        result = self.chat_completion(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            search=search,
            search_parameters=search_parameters,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models,
            **extra,
        )

        return result.choices[0].message.content

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> ChatResponse:
        """
        Full chat completion interface (OpenAI-compatible).

        Args:
            model: Model ID
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            search: Enable xAI Live Search (shortcut for search_parameters={"mode": "on"})
            search_parameters: Full xAI Live Search configuration (for search-enabled models)
            tools: List of tool definitions for function calling
            tool_choice: Tool selection strategy ("none", "auto", "required", or specific tool)
            response_format: OpenAI response format, e.g. {"type": "json_object"} for JSON mode.
                Works across all providers — the gateway natively forwards it to OpenAI/Azure
                and injects a raw-JSON system instruction (stripping any code fence) for
                Anthropic/Bedrock models.
            stop: Up to 4 stop sequences (str or list of str). The gateway forwards these
                natively to OpenAI and maps them to stop_sequences for Anthropic/Bedrock.

        Returns:
            ChatResponse object with choices, usage, and citations (if search enabled)

        Raises:
            PaymentError: If the gateway rejects the signed payment (most often
                an insufficient USDC balance).
            SpendLimitError: If the quote exceeds ``max_cost_per_call`` or would
                push the client past ``max_session_cost``. Both are opt-in and
                unset by default; when unset, every 402 quote is signed
                automatically. Raised before the request is sent, so a refused
                quote costs nothing. ``SpendLimitError`` subclasses
                ``PaymentError``.

        Example:
            messages = [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello!"}
            ]
            result = client.chat_completion("gpt-5.2", messages)

            # With xAI Live Search
            result = client.chat_completion(
                "xai/grok-4.7",
                [{"role": "user", "content": "Latest news about AI?"}],
                search=True
            )
            print(result.citations)  # URLs of sources used

            # With tool calling
            tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }
                }
            }]
            result = client.chat_completion("gpt-5.2", messages, tools=tools)
            if result.choices[0].message.tool_calls:
                for tc in result.choices[0].message.tool_calls:
                    print(f"Call: {tc.function.name}({tc.function.arguments})")

            # Virtual routing ids pick the model for you
            result = client.chat_completion("blockrun/auto", messages)
        """
        # `blockrun/auto` | `blockrun/eco` | `blockrun/premium` are not models —
        # they select a routing profile. Hand the turn to the routed path, which
        # also supplies the ranked fallback chain.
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
                response_format=response_format,
                stop=stop,
                fallback_models=fallback_models,
                routing_profile=virtual_profile,  # type: ignore[arg-type]
                **extra,
            ).response

        # Validate inputs
        validate_model(model)
        validate_max_tokens(max_tokens)
        validate_temperature(temperature)
        validate_top_p(top_p)

        # Build request body
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
        }

        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p

        # Handle xAI Live Search parameters
        require_search_model([model, *(fallback_models or [])], search, search_parameters, tools)
        if search_parameters is not None:
            body["search_parameters"] = search_parameters
        elif search is True:
            # Simple shortcut: search=True enables live search with defaults
            body["search_parameters"] = {"mode": "on"}

        # Handle tool calling
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        # OpenAI-compatible response shaping (honored by the gateway across providers)
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Passthrough: forward any other caller-supplied params verbatim. Named
        # params above take precedence; `extra` only fills keys not already set.
        for k, v in extra.items():
            if v is not None:
                body.setdefault(k, v)

        # Walk [model, *fallback_models] on retriable errors (timeouts, 5xx,
        # network errors). Default behavior — single attempt — is preserved
        # when fallback_models is None or empty.
        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None
        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            try:
                return self._request_with_payment("/v1/chat/completions", body)
            except Exception as exc:
                if not _should_fallback(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] {attempt_model} -> {next_model} "
                        f"({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
        # Exhausted all attempts — re-raise the last retriable error.
        assert last_exc is not None  # at least one attempt always runs
        raise last_exc

    # ------------------------------------------------------------------
    # Streaming (SSE) chat completions
    # ------------------------------------------------------------------

    def chat_completion_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> Iterator[ChatCompletionChunk]:
        """
        Stream a chat completion via Server-Sent Events.

        Yields one :class:`ChatCompletionChunk` per SSE ``data:`` line until
        the upstream emits ``data: [DONE]``. The first chunk's ``delta`` is
        typically ``{"role": "assistant"}``; subsequent chunks carry
        ``content`` deltas; the final chunk carries ``finish_reason``.

        Payment flow is the same as :meth:`chat_completion`: the first
        request returns 402, the SDK signs an EIP-712 payment locally, then
        re-issues the request with ``stream=true`` and the
        ``PAYMENT-SIGNATURE`` header. Free models (e.g.
        ``nvidia/nemotron-3.5-lightning``) skip the 402 and stream directly.

        Fallback semantics
        ------------------
        ``fallback_models=[...]`` walks the list when the primary upstream
        produces a retriable error (timeouts, network errors, 5xx). Unlike
        the non-streaming :meth:`chat_completion` path, fallback is only
        possible **before the first chunk is yielded** — once any byte has
        reached the caller, switching models would concatenate two distinct
        responses. After-first-chunk failures propagate to the caller.

        Example::

            for chunk in client.chat_completion_stream(
                "nvidia/nemotron-3.5-lightning",
                [{"role": "user", "content": "Hello"}],
                fallback_models=["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"],
            ):
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)

        Note: ``search`` / ``search_parameters`` are not supported in stream
        mode by the BlockRun backend — the server will reject with 400.
        Codex / GPT-5.4 Pro also do not support streaming.
        """
        validate_model(model)
        validate_max_tokens(max_tokens)
        validate_temperature(temperature)
        validate_top_p(top_p)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        require_search_model([model, *(fallback_models or [])], search, search_parameters, tools)
        if search_parameters is not None:
            body["search_parameters"] = search_parameters
        elif search is True:
            body["search_parameters"] = {"mode": "on"}
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Passthrough: forward any other caller-supplied params verbatim.
        for k, v in extra.items():
            if v is not None:
                body.setdefault(k, v)

        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None

        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            inner = self._stream_with_payment("/v1/chat/completions", body)
            chunks_yielded = 0
            try:
                for chunk in inner:
                    chunks_yielded += 1
                    yield chunk
                return  # finished cleanly
            except Exception as exc:
                if chunks_yielded > 0:
                    # Already streamed partial output; can't swap models now.
                    raise
                if not _should_fallback(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] stream {attempt_model} -> {next_model} "
                        f"({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
        # Exhausted all attempts — re-raise the last retriable error.
        assert last_exc is not None  # at least one attempt always runs
        raise last_exc

    # Streaming retry policy. Both the probe (unauthenticated) and the
    # paid-retry (with PAYMENT-SIGNATURE) honor this — total tries per
    # phase is ``1 + len(_STREAM_5XX_BACKOFFS)`` (== 4 here). Exponential
    # backoff so we don't hammer a struggling upstream.
    _STREAM_5XX_STATUSES = (500, 502, 503, 504)
    _STREAM_5XX_BACKOFFS = (1.0, 2.0, 4.0)

    def _stream_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
    ) -> Iterator[ChatCompletionChunk]:
        """
        Run the 402 → sign → retry dance, then yield SSE chunks.

        Free models return 200 + SSE on the first request; paid models
        return JSON 402 first, after which we sign locally and re-stream.
        Transient 5xx responses (NVIDIA NIM hiccups, etc.) are retried
        in-band with exponential backoff before raising.
        """
        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        is_search = "search_parameters" in body or body.get("search") is True
        timeout = self.search_timeout if is_search else self.timeout

        # ----- Phase 1: probe (no payment header) -----
        payment: _ChatPayment | None = None

        backoffs = self._STREAM_5XX_BACKOFFS
        for attempt in range(len(backoffs) + 1):
            with self._client.stream(
                "POST", url, json=body, headers=req_headers, timeout=timeout
            ) as resp1:
                if resp1.status_code == 200:
                    # Free model (or already-authed session) — stream directly.
                    yield from self._iter_sse_chunks(resp1)
                    return
                resp1.read()
                if resp1.status_code == 402:
                    # Account rail: a 402 is the account being out of credit, not a
                    # challenge to sign. Nothing here can sign, so say so plainly.
                    raise_for_api_key_402(resp1, self.api_key)
                    payment = self._sign_chat_payment(body, resp1)
                    break  # advance to phase 2
                # Account rail: this request carried the key and was the billed one,
                # so a 5xx is never replayed (it could bill twice). Only the wallet
                # rail's unsigned probe reaches the retry below.
                raise_for_api_key_5xx(resp1, self.api_key)
                if resp1.status_code in self._STREAM_5XX_STATUSES and attempt < len(backoffs):
                    import time

                    time.sleep(backoffs[attempt])
                    continue
                # Out of retries on 5xx, or non-retriable 4xx.
                self._raise_stream_error(resp1, after_payment=False)
        else:
            # Loop exhausted without 402 or 200 — shouldn't reach here because
            # the final iteration above raises, but defensive.
            raise APIError("stream probe exhausted retries", 0, None)

        # ----- Phase 2: stream with PAYMENT-SIGNATURE -----
        # Signing above was settlement. A timeout here has already been paid
        # for, so tag it: the stream fallback chain must not settle again on
        # the next model just because zero chunks arrived.
        assert payment is not None  # break implies signing succeeded
        try:
            yield from self._stream_paid_phase(
                url, body, payment.headers, payment.cost_usd, timeout, payment=payment
            )
        except (httpx.HTTPError, APIError) as exc:
            _mark_settled(exc)
            raise

    def _stream_paid_phase(
        self,
        url: str,
        body: dict[str, Any],
        payment_headers: dict[str, str],
        cost_usd: float,
        timeout: float | None,
        *,
        payment: _ChatPayment | None = None,
        rejected: httpx.Response | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """Phase 2 of :meth:`_stream_with_payment`: the paid, already-settled leg.

        ``rejected`` is set on the one exact retry after the gateway refused an
        upto payment: if exact is refused too, that original refusal surfaces.
        """
        if payment is None:
            payment = _ChatPayment(payment_headers, cost_usd, "exact", 0)
        upto_refusal: httpx.Response | None = None
        backoffs = self._STREAM_5XX_BACKOFFS
        for attempt in range(len(backoffs) + 1):
            with self._client.stream(
                "POST", url, json=body, headers=payment.headers, timeout=timeout
            ) as resp2:
                if resp2.status_code == 200:
                    basis: str | None = None
                    if cost_usd > 0:
                        # A stream's PAYMENT-RESPONSE arrives before the upto
                        # settle, so an upto stream books its ceiling, labeled,
                        # whatever amount that header carries.
                        settlement = self._capture_settlement(resp2)
                        cost_usd, basis = self._book_paid_call(
                            payment,
                            None if payment.scheme == "upto" else settlement,
                            skipped=settlement_skipped(resp2.headers),
                        )
                    yield from self._iter_and_archive(
                        resp2,
                        body,
                        cost_usd,
                        streaming=True,
                        payment_scheme=payment.scheme,
                        cost_basis=basis,
                    )
                    return
                resp2.read()
                if _is_payment_rejection(resp2):
                    if _may_fall_back_to_exact(payment, resp2, replayed=attempt > 0):
                        upto_refusal = resp2  # nothing streamed yet: retry exact
                        break
                    self._raise_payment_rejection(rejected if rejected is not None else resp2)
                if resp2.status_code in self._STREAM_5XX_STATUSES and attempt < len(backoffs):
                    import time

                    time.sleep(backoffs[attempt])
                    continue
                self._raise_stream_error(resp2, after_payment=True)

        if upto_refusal is not None:
            exact = _exact_after_upto_rejection(self, payment)
            yield from self._stream_paid_phase(
                url,
                body,
                exact.headers,
                exact.cost_usd,
                timeout,
                payment=exact,
                rejected=upto_refusal,
            )

    def _raise_payment_rejection(self, response: httpx.Response) -> NoReturn:
        """Raise for a paid request the gateway refused to accept payment for."""
        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            raise _payment_rejected_error(response)
        self._raise_stream_error(response, after_payment=True)
        raise AssertionError("unreachable: _raise_stream_error always raises")

    def _iter_and_archive(
        self,
        response: httpx.Response,
        body: dict[str, Any],
        cost_usd: float,
        *,
        streaming: bool = True,
        payment_scheme: str | None = None,
        cost_basis: str | None = None,
    ) -> Iterator[ChatCompletionChunk]:
        """Yield each SSE chunk, accumulate content for the local archive,
        then once ``data: [DONE]`` arrives ``save_to_cache`` the assembled
        ``chat.completion`` response so paid streaming calls show up in
        ``~/.blockrun/cost_log.jsonl`` and ``~/.blockrun/data/`` the same
        way non-stream paid calls do."""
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
                # Attach the real per-call x402 charge to every chunk. This is the
                # streaming analogue of ChatResponse.cost_usd: it rides on the
                # per-call chunk object (race-free), unlike self._last_call_cost
                # which goes stale under shared-client concurrency. Consumers
                # (e.g. the blockrun-litellm adapter) read it off the chunk to
                # report the real wallet deduction instead of a list-price estimate.
                chunk.cost_usd = cost_usd
                if payment_scheme is not None:
                    # upto: cost_usd is the signed ceiling unless the gateway
                    # reported the settled amount — say which.
                    setattr(chunk, "payment_scheme", payment_scheme)  # noqa: B010 (extra field)
                    setattr(chunk, "cost_is_ceiling", cost_basis == "upto_ceiling")  # noqa: B010
                yield chunk
        except StreamError as exc:
            # Archive what was paid for, then raise: the ledger row must not
            # depend on the stream having succeeded.
            failure = exc
            finish_reason = "error"

        # Stream ended: [DONE], or a failure frame caught above. Free models
        # have cost_usd == 0; only archive paid calls to mirror the non-stream
        # save_to_cache path.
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
                "stream": streaming,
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
                    cost_basis=cost_basis,
                    **self._billing_meta(),
                )
            except Exception:
                # Logging never breaks the call.
                pass
            self._log_transaction(
                "/v1/chat/completions", body, response_data, cost_usd, cost_basis=cost_basis
            )

        if failure is not None:
            failure.partial_content = "".join(content_parts)
            failure.cost_usd = cost_usd
            raise failure

    @staticmethod
    def _iter_sse_chunks(response: httpx.Response) -> Iterator[ChatCompletionChunk]:
        """Parse a ``text/event-stream`` response into chunk objects.

        OpenAI format: each event is ``data: {json}\\n\\n``; the terminator is
        ``data: [DONE]\\n\\n``. Non-``data:`` lines (comments, heartbeats)
        are ignored, and malformed chunks are skipped rather than abort the
        stream — partial output is still useful.
        """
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
                # Schema drift — surface the raw dict shape via a permissive
                # model construction to avoid silently dropping output.
                yield ChatCompletionChunk.model_construct(**chunk_dict)

    def _post_paid(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        timeout: float | None,
    ) -> tuple[httpx.Response, bool]:
        """The paid POST, with one automatic retry on 502/503.

        Returns ``(response, replayed)``. ``replayed`` means the same signed
        payment went out twice, so a rejection of the second send may only be
        the first one having settled (nonce used): see _may_fall_back_to_exact.
        """
        response = self._client.post(url, json=body, headers=headers, timeout=timeout)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.post(url, json=body, headers=headers, timeout=timeout)
            return response, True
        return response, False

    def _sign_payment_from_response(
        self,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> tuple[dict[str, str], float]:
        """
        Extract a 402's payment requirements, sign locally, and return
        ``(headers_with_PAYMENT_SIGNATURE, cost_usd)``.

        Kept for compatibility; see :meth:`_sign_chat_payment`, which also says
        which scheme was signed (for ``upto``, ``cost_usd`` is the ceiling).
        """
        payment = self._sign_chat_payment(body, response)
        return payment.headers, payment.cost_usd

    def _sign_chat_payment(self, body: dict[str, Any], response: httpx.Response) -> _ChatPayment:
        """Sign a chat 402: ``upto`` when the policy in :mod:`blockrun_llm.x402_upto`
        allows it, else ``exact`` exactly as before. Returns the paid retry's
        headers and what to book.

        SECURITY: Payment signing happens entirely on your machine.
        Only the signature is sent - your private key never leaves.
        """
        payment_required, price_info = _read_payment_required(response)
        details = extract_payment_details(payment_required, allow_upto=True)
        offer = _upto_offer(self, body, payment_required, details)
        if offer is not None:
            option, kwargs = offer
            signed = try_upto_payment(self.account, option, payment_required, **kwargs)
            if signed is not None:
                return _upto_chat_payment(
                    self, body, payment_required, price_info, details, option, signed
                )
        return _exact_chat_payment(self, body, payment_required, price_info, details)

    @staticmethod
    def _raise_stream_error(response: httpx.Response, *, after_payment: bool) -> None:
        """Common error path for unexpected HTTP statuses during streaming."""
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

    def _request_with_payment(self, endpoint: str, body: dict[str, Any]) -> ChatResponse:
        """
        Make a request with automatic x402 payment handling.

        1. Send initial request
        2. If 402, parse payment requirements
        3. Sign payment locally
        4. Retry with X-Payment header
        """
        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        # First attempt (will likely return 402)
        response = self._client.post(url, json=body, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.post(url, json=body, headers=req_headers)

        # Handle 402 Payment Required
        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            # Everything inside signs first, then makes the paid request, so a
            # timeout or network error escaping it already cost a settlement.
            # Tag it so the fallback chain doesn't settle again on the next model.
            try:
                return self._handle_payment_and_retry(url, body, response)
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise

        # Handle other errors
        if response.status_code != 200:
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

        # Parse successful response. A 200 on the first attempt means no payment
        # was required (free model / cached upstream), so the real charge is $0.
        chat_response = ChatResponse(**response.json())
        chat_response.cost_usd = 0.0
        return chat_response

    def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> ChatResponse:
        """
        Handle 402 response: parse requirements, sign payment locally, retry.

        SECURITY: Payment signing happens entirely on your machine.
        Only the signature is sent - your private key never leaves.
        """
        payment = self._sign_chat_payment(body, response)

        # Retry with payment (x402 library expects PAYMENT-SIGNATURE header)
        # Use longer timeout for Live Search requests
        is_search_request = "search_parameters" in body or body.get("search") is True
        request_timeout = self.search_timeout if is_search_request else self.timeout

        retry_response, replayed = self._post_paid(url, body, payment.headers, request_timeout)
        if _may_fall_back_to_exact(payment, retry_response, replayed=replayed):
            # The gateway refused the upto payment before serving anything:
            # one retry with the same 402's exact requirement. If exact is
            # refused too, the original refusal is what surfaces.
            rejected = retry_response
            payment = _exact_after_upto_rejection(self, payment)
            retry_response, _ = self._post_paid(url, body, payment.headers, request_timeout)
            if _is_payment_rejection(retry_response):
                retry_response = rejected

        # Check for errors
        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # Parse response
        response_data = retry_response.json()
        chat_response = ChatResponse(**response_data)

        # Update session spending. For upto this is the settled amount when
        # PAYMENT-RESPONSE reports one, else the signed ceiling, labeled.
        settlement = self._capture_settlement(retry_response)
        cost_usd, cost_basis = self._book_paid_call(
            payment, settlement, skipped=settlement_skipped(retry_response.headers)
        )

        # Attach the real x402 charge (and on-chain settlement) to THIS response
        # object so callers get a per-call, race-free cost. Use the value
        # _capture_settlement returns rather than re-reading self._last_settlement
        # (shared state a concurrent call on the same client could overwrite),
        # and a local cost_usd rather than self._last_call_cost which goes stale.
        chat_response.cost_usd = cost_usd
        chat_response.payment_scheme = payment.scheme
        chat_response.cost_is_ceiling = cost_basis == "upto_ceiling"
        if settlement:
            chat_response.settlement = dict(settlement)

        # Save full response locally (cost log + response archive)
        from .cache import save_to_cache

        save_to_cache(
            "/v1/chat/completions",
            body,
            response_data,
            cost_usd=cost_usd,
            cost_basis=cost_basis,
            **self._billing_meta(),
        )
        self._log_transaction(
            "/v1/chat/completions", body, response_data, cost_usd, cost_basis=cost_basis
        )

        return chat_response

    def _request_with_payment_raw(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        """
        Make a request with automatic x402 payment handling, returning raw JSON.

        Same flow as _request_with_payment() but returns Dict instead of ChatResponse.
        Used for endpoints that don't return the chat completion shape.
        Checks local cache first to avoid paying twice for the same data.
        """
        from .cache import get_cached, save_to_cache

        # Check cache first — don't pay twice for same data
        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        response = self._client.post(url, json=body, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.post(url, json=body, headers=req_headers)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            try:
                result = self._handle_payment_and_retry_raw(url, body, response)
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise
            # Save paid response to cache
            save_to_cache(
                endpoint,
                body,
                result,
                cost_usd=self._last_call_cost,
                **self._billing_meta(),
            )
            self._log_transaction(endpoint, body, result, self._last_call_cost)
            return result

        if response.status_code != 200:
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
    ) -> dict[str, Any]:
        """Handle 402 response for raw endpoints: parse requirements, sign payment, retry."""
        payment_header = response.headers.get("payment-required")
        price_info = {}
        if not payment_header:
            try:
                resp_body = response.json()
                if "x402" in resp_body:
                    payment_header = resp_body
                price_info = resp_body.get("price", {})
            except Exception:
                pass

        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        if isinstance(payment_header, str):
            payment_required = parse_payment_required(payment_header)
        else:
            payment_required = payment_header

        details = extract_payment_details(payment_required)

        # Cap on what is SIGNED (the accept's amount), not only on the body's
        # `price`, which the signature does not read. Before signing: a
        # refused quote is never sent, so nothing settles.
        cost_usd = _signed_amount_usd(details)
        quoted_usd = _quoted_price_usd(price_info, payment_required)
        _enforce_spend_limits(
            self,
            max(cost_usd, quoted_usd or 0.0),
            body.get("model") if isinstance(body, dict) else None,
        )

        resource = details.get("resource") or {}
        _warn_if_clamped(body, resource.get("description"))
        extensions = payment_required.get("extensions", {})
        payment_payload = create_payment_payload(
            account=self.account,
            recipient=details["recipient"],
            amount=details["amount"],
            scheme=details.get("scheme"),
            network=details.get("network", "eip155:8453"),
            resource_url=validate_resource_url(resource.get("url", url), self.api_url),
            resource_description=resource.get("description", "BlockRun AI API call"),
            max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
            extra=details.get("extra"),
            extensions=extensions,
            asset=details.get("asset"),
        )

        payment_headers = {
            "Content-Type": "application/json",
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": payment_payload,
        }

        # Retry with payment, with one automatic retry on 502/503
        retry_response = self._client.post(
            url, json=body, headers=payment_headers, timeout=self.timeout
        )
        if retry_response.status_code in (502, 503):
            import time

            time.sleep(1)
            retry_response = self._client.post(
                url, json=body, headers=payment_headers, timeout=self.timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # A response served without settling (X-Settlement-Skipped /
        # X-Payment-Waived) moved no money: book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        return retry_response.json()

    def _get_with_payment_raw(
        self, endpoint: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        GET with automatic x402 payment handling, returning raw JSON.

        Same flow as _request_with_payment_raw() but uses GET with query params
        instead of POST with JSON body. Used for Predexon prediction market endpoints.
        """
        from .cache import get_cached, save_to_cache

        cache_key_body = params or {}
        cached = get_cached(endpoint, cache_key_body)
        if cached is not None:
            return cached

        url = f"{self.api_url}{endpoint}"
        req_headers = {"User-Agent": _get_user_agent()}

        response = self._client.get(url, params=params, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            import time

            time.sleep(1)
            response = self._client.get(url, params=params, headers=req_headers)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            result = self._handle_get_payment_and_retry(url, params, response)
            save_to_cache(
                endpoint,
                cache_key_body,
                result,
                cost_usd=self._last_call_cost,
                **self._billing_meta(),
            )
            self._log_transaction(endpoint, cache_key_body, result, self._last_call_cost)
            return result

        if response.status_code != 200:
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
    ) -> dict[str, Any]:
        """Handle 402 response for GET endpoints: parse requirements, sign payment, retry with GET."""
        payment_header = response.headers.get("payment-required")
        price_info = {}
        if not payment_header:
            try:
                resp_body = response.json()
                if "x402" in resp_body:
                    payment_header = resp_body
                price_info = resp_body.get("price", {})
            except Exception:
                pass

        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        if isinstance(payment_header, str):
            payment_required = parse_payment_required(payment_header)
        else:
            payment_required = payment_header

        details = extract_payment_details(payment_required)

        # Cap on what is SIGNED (see _handle_payment_and_retry_raw). Before
        # signing: a refused quote is never sent, so nothing settles.
        cost_usd = _signed_amount_usd(details)
        quoted_usd = _quoted_price_usd(price_info, payment_required)
        _enforce_spend_limits(self, max(cost_usd, quoted_usd or 0.0))

        resource = details.get("resource") or {}
        extensions = payment_required.get("extensions", {})
        payment_payload = create_payment_payload(
            account=self.account,
            recipient=details["recipient"],
            amount=details["amount"],
            scheme=details.get("scheme"),
            network=details.get("network", "eip155:8453"),
            resource_url=validate_resource_url(resource.get("url", url), self.api_url),
            resource_description=resource.get("description", "BlockRun AI API call"),
            max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
            extra=details.get("extra"),
            extensions=extensions,
            asset=details.get("asset"),
        )

        payment_headers = {
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": payment_payload,
        }

        retry_response = self._client.get(
            url, params=params, headers=payment_headers, timeout=self.timeout
        )
        if retry_response.status_code in (502, 503):
            import time

            time.sleep(1)
            retry_response = self._client.get(
                url, params=params, headers=payment_headers, timeout=self.timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # A response served without settling (X-Settlement-Skipped /
        # X-Payment-Waived) moved no money: book $0, not the quote.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._session_calls += 1
        self._session_total_usd += cost_usd
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        return retry_response.json()

    def image_edit(
        self,
        prompt: str,
        image: str | list[str],
        *,
        model: str = "openai/gpt-image-2",
        mask: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
    ) -> ImageResponse:
        """
        Edit an image using img2img, or fuse multiple source images.

        Args:
            prompt: Text description of the desired edit
            image: A single base64 "data:image/...;base64,..." data URI, or a
                   list of 1-4 such data URIs to fuse multiple sources. Plain
                   URLs are not accepted — the source must be a data URI.
            model: Model ID (default: "openai/gpt-image-2")
                   Edit-supported: "openai/gpt-image-1", "openai/gpt-image-2",
                                   "google/nano-banana", "google/nano-banana-pro".
                   Multi-image caps: openai/* up to 4, google/* up to 3.
            mask: Optional base64-encoded mask image (OpenAI gpt-image-* only;
                  cannot be combined with multiple source images).
            size: Output image size (default: "1024x1024")
            n: Number of images to generate (default: 1)

        Returns:
            ImageResponse with edited image URLs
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

        data = self._request_with_payment_raw("/v1/images/image2image", body)
        return ImageResponse(**data)

    def search(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        max_results: int = 10,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> SearchResult:
        """
        Standalone search (web, X/Twitter, news).

        Args:
            query: Search query
            sources: Source types to search (e.g. ["web", "x", "news"])
            max_results: Maximum number of results (default: 10)
            from_date: Start date filter (YYYY-MM-DD)
            to_date: End date filter (YYYY-MM-DD)

        Returns:
            SearchResult with summary and citations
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

        data = self._request_with_payment_raw("/v1/search", body)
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

    # ── Exa Web Search (Powered by Exa) ─────────────────────────────────────

    def exa(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Generic Exa endpoint proxy via x402 USDC on Base.

        Args:
            path: Exa endpoint — one of: "search", "find-similar", "contents", "answer"
            body: Request body (see https://docs.exa.ai)

        Example::

            result = client.exa("search", {"query": "latest AI research", "numResults": 5})
        """
        return self._request_with_payment_raw(f"/v1/exa/{path}", body)

    def exa_search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Neural and keyword web search via Exa ($0.01/request, Base USDC).

        Args:
            query: Search query string
            **kwargs: Additional Exa parameters (numResults, category, useAutoprompt, etc.)

        Example::

            results = client.exa_search("latest AI papers", numResults=5)
        """
        return self._request_with_payment_raw("/v1/exa/search", {"query": query, **kwargs})

    def exa_find_similar(self, url: str, **kwargs: Any) -> dict[str, Any]:
        """Find pages semantically similar to a given URL via Exa
        ($0.01/request, Base USDC).

        Args:
            url: URL to find similar pages for
            **kwargs: Additional Exa parameters (numResults, etc.)

        Example::

            similar = client.exa_find_similar("https://openai.com/research/gpt-4", numResults=5)
        """
        return self._request_with_payment_raw("/v1/exa/find-similar", {"url": url, **kwargs})

    def exa_contents(self, urls: list[str], **kwargs: Any) -> dict[str, Any]:
        """Extract full text content from URLs via Exa ($0.002/URL, Base USDC).

        Args:
            urls: List of URLs to extract content from
            **kwargs: Additional Exa parameters (text, highlights, summary, etc.)

        Example::

            data = client.exa_contents(["https://arxiv.org/abs/2303.08774"])
        """
        return self._request_with_payment_raw("/v1/exa/contents", {"urls": urls, **kwargs})

    def exa_answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """AI-generated answer grounded in live web search via Exa
        ($0.01/request, Base USDC).

        Args:
            query: Question to answer
            **kwargs: Additional Exa parameters

        Example::

            answer = client.exa_answer("What is the current state of AI safety research?")
        """
        return self._request_with_payment_raw("/v1/exa/answer", {"query": query, **kwargs})

    # ── Prediction Markets (Powered by Predexon) ────────────────────────────

    def pm(self, path: str, **params: Any) -> dict[str, Any]:
        """
        Query Predexon prediction market data (GET endpoints).

        Access real-time data across Polymarket, Kalshi, Limitless, Opinion,
        Predict.Fun, dFlow, sports, and Binance Futures. Powered by Predexon v2.
        Tier 1 = $0.001/call, Tier 2 = $0.005/call.

        Args:
            path: Endpoint path, e.g. "polymarket/events", "kalshi/markets/12345"
            **params: Query parameters passed to the endpoint

        Returns:
            Raw response dict from Predexon API

        Example:
            events = client.pm("polymarket/events")
            market = client.pm("kalshi/markets/KXBTC-25MAR14")
            results = client.pm("polymarket/search", q="bitcoin")
            # v2 canonical cross-venue
            markets = client.pm("markets", venue="polymarket", status="active")
            # v2 sports
            games = client.pm("sports/markets", league="NBA")
            # v2 wallet identity
            ident = client.pm("polymarket/wallet/identity/0xabc...")
        """
        return self._get_with_payment_raw(f"/v1/pm/{path}", params or None)

    def pm_query(self, path: str, query: dict[str, Any]) -> dict[str, Any]:
        """
        Structured query for Predexon prediction market data (POST endpoints).

        For endpoints that require a JSON body, e.g. bulk wallet identity lookup.
        Tier 1 = $0.001/call, Tier 2 = $0.005/call.

        Args:
            path: Endpoint path, e.g. "polymarket/wallet/identities"
            query: JSON body for the structured query

        Returns:
            Raw response dict from Predexon API

        Example:
            # v2 bulk wallet identity (up to 200 addresses)
            batch = client.pm_query("polymarket/wallet/identities", {
                "addresses": ["0xabc...", "0xdef..."],
            })
        """
        return self._request_with_payment_raw(f"/v1/pm/{path}", query)

    # ── PM convenience helpers (Predexon v2) ────────────────────────────────
    # Thin wrappers over pm() / pm_query() for the most common v2 endpoints.
    # All accept arbitrary keyword filters that are forwarded as query params.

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
        """List Polymarket markets (Predexon v2). Tier 1 ($0.001/call).

        For high-volume traversal use ``pm_polymarket_markets_keyset()``.
        """
        return self.pm("polymarket/markets", **params)

    def pm_polymarket_events(self, **params: Any) -> dict[str, Any]:
        """List Polymarket events (Predexon v2). Tier 1 ($0.001/call).

        For high-volume traversal use ``pm_polymarket_events_keyset()``.
        """
        return self.pm("polymarket/events", **params)

    def pm_polymarket_markets_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket markets with cursor-based keyset pagination
        (use pagination_key=). Tier 1 ($0.001/call)."""
        return self.pm("polymarket/markets/keyset", **params)

    def pm_polymarket_events_keyset(self, **params: Any) -> dict[str, Any]:
        """Polymarket events with cursor-based keyset pagination
        (use pagination_key=). Tier 1 ($0.001/call)."""
        return self.pm("polymarket/events/keyset", **params)

    def pm_polymarket_positions(self, **params: Any) -> dict[str, Any]:
        """Polymarket open positions (per-wallet, market-level PnL).
        Tier 1 ($0.001/call)."""
        return self.pm("polymarket/positions", **params)

    def pm_polymarket_trades(self, **params: Any) -> dict[str, Any]:
        """Recent Polymarket trades (token, side, shares, price, tx_hash).
        Tier 1 ($0.001/call)."""
        return self.pm("polymarket/trades", **params)

    def pm_polymarket_leaderboard(self, **params: Any) -> dict[str, Any]:
        """Polymarket trader leaderboard (rank by window, sort_by).
        Tier 1 ($0.001/call)."""
        return self.pm("polymarket/leaderboard", **params)

    def pm_kalshi_markets(self, **params: Any) -> dict[str, Any]:
        """List Kalshi markets (CFTC-regulated event contracts).
        Tier 1 ($0.001/call)."""
        return self.pm("kalshi/markets", **params)

    def pm_limitless_markets(self, **params: Any) -> dict[str, Any]:
        """List Limitless markets (binary AMM-style outcomes).
        Tier 1 ($0.001/call)."""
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
        """List sports markets grouped by game. Filter with league=,
        sport_type=, status=, venue=. Tier 1 ($0.001/call).

        .. warning::
           Upstream is returning 500 for every ``sports/*`` path as of
           2026-08-04. The route still resolves, so this keeps working the
           moment Predexon restores it, but do not build on it yet.
        """
        return self.pm("sports/markets", **params)

    def pm_wallet_identity(self, wallet: str) -> dict[str, Any]:
        """Fetch identity + profile metadata for one wallet (ENS, Twitter,
        portfolio, etc.). Tier 2 ($0.005/call)."""
        return self.pm(f"polymarket/wallet/identity/{wallet}")

    def pm_wallet_identities(self, addresses: list[str]) -> dict[str, Any]:
        """Bulk identity lookup for up to 200 wallet addresses (POST).
        Tier 2 ($0.005/call)."""
        return self.pm_query("polymarket/wallet/identities", {"addresses": addresses})

    def pm_wallet_cluster(self, address: str) -> dict[str, Any]:
        """Discover wallets connected to a seed address via on-chain transfers
        and identity proofs. Tier 2 ($0.005/call)."""
        return self.pm(f"polymarket/wallet/{address}/cluster")

    # ── DefiLlama (DeFi protocols / TVL / yields / prices) ──────────────────

    def defi(self, path: str, **params: Any) -> dict[str, Any]:
        """
        Query DefiLlama DeFi data (GET passthrough). Powered by DefiLlama.

        $0.005/call for protocols / protocol/{slug} / chains / yields;
        $0.001/call for prices/{coins}.

        Args:
            path: Endpoint path — "protocols", "protocol/{slug}", "chains",
                "yields", or "prices/{coins}" (coins comma-separated, e.g.
                "coingecko:bitcoin,base:0x...").
            **params: Query parameters passed through to DefiLlama.

        Example::

            protocols = client.defi("protocols")
            aave = client.defi("protocol/aave")
        """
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
        """Token price lookup ($0.001/call).

        Args:
            coins: Coin ids like "coingecko:bitcoin" or "{chain}:{address}" —
                a list or a pre-joined comma-separated string.
        """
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
        """
        Query the 0x Swap / Gasless APIs (free — no x402 payment; BlockRun
        takes an on-chain affiliate fee on executed swaps instead).

        Args:
            path: Endpoint path — "price", "quote", "gasless/price",
                "gasless/quote", "gasless/submit" (POST), "gasless/status/{hash}",
                "gasless/approval-tokens", "gasless/chains", "swap/chains".
            method: "GET" (default) or "POST" (gasless/submit only).
            body: JSON body for POST endpoints.
            **params: Query parameters (chainId, sellToken, buyToken,
                sellAmount, taker, ...).

        Example::

            quote = client.dex("quote", chainId=8453,
                               sellToken="0x...", buyToken="0x...",
                               sellAmount="1000000", taker="0x...")
        """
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
        """
        Call the Modal sandbox compute API (POST passthrough).

        Args:
            path: "sandbox/create" (flat $0.01 CPU or $0.05-$0.40 GPU for a
                small sandbox of up to 300 s, 1 CPU and 1024 MB; anything larger
                or longer is billed hourly for the requested lifetime, upfront),
                "sandbox/exec" ($0.001), "sandbox/status" ($0.001),
                "sandbox/terminate" ($0.001). The 402 quote is the exact price.
            body: JSON body for the endpoint.
        """
        return self._request_with_payment_raw(f"/v1/modal/{path}", body or {})

    def modal_sandbox_create(self, **body: Any) -> dict[str, Any]:
        """Create a sandboxed compute environment.

        Small sandboxes (up to 300 s, 1 CPU, 1024 MB) pay a flat $0.01 CPU or
        $0.05-$0.40 GPU; larger or longer ones pay the hourly rate for the
        requested lifetime, upfront. The 402 quote is the exact price.

        Common fields: image ("python:3.11"), gpu (optional GPU type),
        timeout. Returns a sandbox_id for exec/status/terminate.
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

    # ── Coinbase Onramp ──────────────────────────────────────────────────────

    def onramp(self, address: str) -> dict[str, Any]:
        # Onramp funds a wallet, and an API-key account has none: credit is
        # bought with a card at user.blockrun.ai, not minted into an address.
        if self.api_key:
            raise wallet_only("onramp")
        """Mint a one-time Coinbase Onramp link to fund a wallet with fiat (FREE).

        Opens the door to buying Base USDC with a card or bank (60+ fiat
        currencies) via pay.coinbase.com. FREE — the x402 signature only
        authenticates the wallet, so the funding ``address`` MUST equal the
        signing wallet (use ``client.get_wallet_address()``). Base / USDC only.

        The returned URL is single-use and expires in ~5 minutes, so mint it at
        click time and never cache it.

        Args:
            address: Destination wallet (0x-prefixed Base address). Must match
                the signing wallet, since the link funds that exact address.

        Returns:
            Dict with a ``url`` pointing at ``https://pay.coinbase.com/``.

        Example::

            link = client.onramp(client.get_wallet_address())
            print(link["url"])  # open in a browser to buy USDC on Base
        """
        validate_eth_address(address)
        data = self._request_with_payment_raw(
            "/v1/onramp/token",
            {"address": address, "network": "base", "asset": "USDC"},
        )
        url = data.get("url") if isinstance(data, dict) else None
        if not isinstance(url, str) or not url.startswith("https://pay.coinbase.com/"):
            raise APIError("gateway returned no onramp url", 0, None)
        return data

    def list_models(self) -> list[dict[str, Any]]:
        """
        List available LLM models with pricing.

        Returns:
            List of model information dicts
        """
        response = self._client.get(f"{self.api_url}/v1/models")

        if response.status_code != 200:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"Failed to list models: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )

        return response.json().get("data", [])

    def list_image_models(self) -> list[dict[str, Any]]:
        """
        List available image generation models with pricing.

        Returns:
            List of image model information dicts (id, name, pricing, etc.)

        Notes:
            The dedicated ``/v1/images/models`` endpoint was deprecated
            server-side; the catalog now lives in ``/v1/models`` with
            ``categories: ["image", ...]``. This method filters the unified
            catalog so existing callers keep working.
        """
        return [m for m in self.list_models() if "image" in (m.get("categories") or [])]

    def list_all_models(self) -> list[dict[str, Any]]:
        """
        List all available models (chat, image, music, etc.) with pricing.

        Returns:
            List of all model information dicts with a ``type`` field set to
            the first category (``llm`` for chat, ``image`` / ``music`` /
            ``audio`` etc. for media). Backwards-compat: chat models always
            report ``type: "llm"``.
        """
        all_models = self.list_models()
        for m in all_models:
            cats = m.get("categories") or []
            if "chat" in cats:
                m["type"] = "llm"
            elif "image" in cats:
                m["type"] = "image"
            elif "music" in cats or "audio" in cats:
                m["type"] = "music"
            else:
                m["type"] = cats[0] if cats else "llm"
        return all_models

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
        """Get the wallet address being used for payments."""
        return self.account.address

    def is_testnet(self) -> bool:
        """Deprecated: always ``False``.

        BlockRun's testnet was retired on 2026-10-02 and a client can no longer
        be constructed against it. Kept so existing callers do not break.
        """
        return False

    def _billing_meta(self) -> dict[str, str | None]:
        """Return billing metadata (wallet / network / client_kind) for the
        cost log. Used by ``save_to_cache`` call sites."""
        return {
            "wallet": self.account.address,
            "network": _detect_network(self.api_url),
            "client_kind": type(self).__name__,
        }

    def _log_transaction(
        self,
        endpoint: str,
        body: dict[str, Any],
        response: Any,
        cost_usd: float,
        *,
        cost_basis: str | None = None,
    ) -> None:
        """Append one row to the project-local transaction log, if enabled.

        Pulls the on-chain settlement out of ``self._last_settlement``
        (captured from ``PAYMENT-RESPONSE`` on the paid retry) and
        consumes it — so a subsequent free / cached call right after a
        paid one cannot reuse stale tx fields. No-op when the logger is
        disabled; never raises (best-effort logging by design)."""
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
                wallet=self.account.address,
                network=_detect_network(self.api_url),
                client_kind=type(self).__name__,
                settlement=settlement,
                cost_basis=cost_basis,
            )
        except Exception:
            pass

    def get_balance(self) -> float:
        # Returning 0 would be the worst available answer: it is
        # indistinguishable from an empty wallet, and an agent gating on it
        # would stop calling a well-funded account.
        if self.api_key:
            raise wallet_only("get_balance")
        """
        Get USDC balance on Base mainnet (Chain ID 8453).

        Returns:
            float: USDC balance (6 decimal places normalized)

        Example:
            balance = client.get_balance()
            print(f"Balance: ${balance:.2f} USDC")
        """
        # USDC contract + public RPCs from the shared chain table
        # (x402.EVM_NETWORKS), which the upto scheme's allowance reads use too.
        net = EVM_NETWORKS["eip155:8453"]
        usdc_contract = net["usdc"]
        rpcs = list(net["rpcs"])

        # balanceOf(address) function selector
        selector = "0x70a08231"
        # Pad wallet address to 32 bytes
        padded_address = self.account.address[2:].lower().zfill(64)
        data = selector + padded_address

        payload = {
            "jsonrpc": "2.0",
            "method": "eth_call",
            "params": [{"to": usdc_contract, "data": data}, "latest"],
            "id": 1,
        }

        last_error = None
        for rpc in rpcs:
            try:
                response = httpx.post(rpc, json=payload, timeout=10)
                result = response.json().get("result", "0x0")
                # Convert from hex and normalize (USDC has 6 decimals)
                balance_raw = int(result, 16)
                return balance_raw / 1_000_000
            except Exception as e:
                last_error = e
                continue

        # If all RPCs failed, raise the last error
        raise last_error or Exception("All RPCs failed")

    def close(self):
        """Close the HTTP client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Async client for async/await usage
class AsyncLLMClient:
    """
    Async version of BlockRun LLM Client.

    Usage:
        async with AsyncLLMClient() as client:
            response = await client.chat("gpt-5.2", "Hello!")
    """

    DEFAULT_API_URL = "https://blockrun.ai/api"
    # Deprecated: the testnet was retired on 2026-10-02. Kept so attribute
    # access does not break on upgrade; constructing a client with it raises
    # RetiredEndpointError.
    TESTNET_API_URL = "https://testnet.blockrun.ai/api"
    DEFAULT_MAX_TOKENS = 1024

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str | None = None,
        timeout: float = DEFAULT_CHAT_TIMEOUT,
        search_timeout: float = 300.0,
        transaction_log: bool | str | os.PathLike[str] | None = None,
        max_cost_per_call: float | None = None,
        max_session_cost: float | None = None,
        payment_scheme: str | None = None,
    ):
        """
        Initialize the async BlockRun LLM client.

        Args:
            private_key: Base chain wallet private key (or set BLOCKRUN_WALLET_KEY env var)
            api_url: API endpoint URL (default: https://blockrun.ai/api)
            timeout: Request timeout in seconds (default: 600, override via BLOCKRUN_CHAT_TIMEOUT env). Used for regular chat requests.
            search_timeout: Timeout for xAI Live Search requests (default: 300 = 5 minutes).
                           Auto-detected when search_parameters or search=True is passed.
            transaction_log: Same opt-in per-call log as ``LLMClient``. ``True`` →
                           ``./log/``; pass a string/Path for a custom dir; ``None``
                           honors the ``BLOCKRUN_TX_LOG`` env var. See ``LLMClient``
                           for the full record schema.
            payment_scheme: ``"exact"`` (default) or ``"auto"`` (opt-in). With ``"auto"``, a chat
                           call whose 402 also offers x402 ``upto`` pays with a Permit2
                           ceiling and is settled at the ACTUAL cost after the call
                           (prompt-cache discounts included) — but only when the wallet
                           already has a Permit2 allowance or the gateway sponsors the
                           approval gaslessly; otherwise, or on any error, it signs
                           ``exact`` as before. The actual cost can be MORE than the
                           exact quote, which prices output at a tenth of
                           ``max_tokens``; it is never more than the ceiling (the full
                           ``max_tokens``). ``"exact"`` never signs upto and pays the
                           fixed quote. ``None`` honors ``BLOCKRUN_PAYMENT_SCHEME``,
                           else ``"exact"``.

        Raises:
            ValueError: If no wallet is configured
        """
        from .wallet import load_wallet

        # Account rail first, and before any wallet variable is read: an API
        # key is a complete credential on its own, so demanding a private key
        # alongside it would make every API-key user invent a wallet they
        # never use. See apikey.py for the precedence rule.
        api_key = resolve_api_key(private_key)
        key = (
            None
            if api_key
            else (
                private_key
                or os.environ.get("BLOCKRUN_WALLET_KEY")
                or os.environ.get("BASE_CHAIN_WALLET_KEY")
                or load_wallet()  # Loads from ~/.blockrun/.session
            )
        )
        if not api_key and not key:
            raise missing_credential_error()

        # Normalize private key format (add 0x prefix if missing)
        if key and not key.startswith("0x"):
            key = "0x" + key

        # Validate private key format
        if key:
            validate_private_key(key)

        self.api_key = api_key
        # No wallet on the account rail: nothing is signed locally.
        self.account = Account.from_key(key) if key else None

        # Validate and set API URL
        # BLOCKRUN_API_URL names an x402 gateway; an API-key client must not
        # follow it and hand the key to a host set up for another rail.
        api_url_raw = (
            api_key_base_url(api_url)
            if api_key
            else (api_url or os.environ.get("BLOCKRUN_API_URL") or self.DEFAULT_API_URL)
        )
        validate_api_url(api_url_raw)
        self.api_url = api_url_raw.rstrip("/")

        self.timeout = timeout
        self.search_timeout = search_timeout
        # Default httpx pool (max_connections=100) is exhausted by ~50 concurrent
        # paid requests because each request uses two HTTP connections: Phase 1
        # (402 probe) + Phase 2 (authenticated SSE stream).  Raise the limit so
        # high-concurrency deployments don't hit pool exhaustion before hitting
        # any upstream rate limit.
        self._client = httpx.AsyncClient(
            headers=auth_headers(api_key),
            timeout=timeout,
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
        self._last_call_cost: float = 0.0
        # This client tracks no session total (see chat_completion), so the
        # session limit has nothing to accumulate against; the per-call limit
        # still applies. Kept as an attribute so the shared check is uniform.
        self._session_total_usd: float = 0.0
        # Opt-in spend limits. None (the default) means unlimited, which is the
        # behavior every release before 1.9.0 had: every 402 quote was signed
        # automatically with nothing compared against anything.
        self._max_cost_per_call = resolve_spend_limit(
            max_cost_per_call, "BLOCKRUN_MAX_COST_PER_CALL"
        )
        self._max_session_cost = resolve_spend_limit(max_session_cost, "BLOCKRUN_MAX_SESSION_COST")
        # x402 scheme preference (see x402_upto). Resolved eagerly so a typo in
        # the argument or BLOCKRUN_PAYMENT_SCHEME fails at construction.
        self._payment_scheme = resolve_payment_scheme(payment_scheme)
        # (wallet, network) -> monotonic time the gateway last rejected an upto
        # payment: that pair goes straight to exact for UPTO_REJECTION_TTL_SECONDS.
        self._upto_rejected: dict[tuple[str, str], float] = {}

        log_dir = _resolve_log_dir(transaction_log)
        self._tx_logger: TransactionLogger | None = (
            TransactionLogger(log_dir) if log_dir is not None else None
        )
        # Model pricing cache for smart routing
        self._model_pricing_cache: dict[str, dict[str, float]] | None = None
        self._last_settlement: dict[str, Any] | None = None

    def _capture_settlement(self, response: httpx.Response) -> dict[str, Any] | None:
        """Async-client twin of :meth:`LLMClient._capture_settlement`."""
        header = read_settlement_header(response.headers)
        settlement = decode_settlement_header(header)
        self._last_settlement = settlement
        return settlement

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
        """Inspect a routing decision without making or paying for a call."""
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or self.DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=requires_structured_output,
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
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
    ) -> SmartChatResponse:
        """Async smart chat with automatic model routing.

        Same Router Core portfolio strategy as the sync client — see
        :meth:`LLMClient.smart_chat`.
        """
        decision = route_with_catalog(
            prompt,
            system,
            max_tokens or self.DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
        )
        response = await self.chat(
            decision["model"],
            prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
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
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        routing_profile: RoutingProfile = "auto",
        **extra: Any,
    ) -> SmartChatCompletionResponse:
        """Async smart routing for a full message list — see
        :meth:`LLMClient.smart_chat_completion`."""
        view = routing_text(messages)
        decision = route_with_catalog(
            view["prompt"],
            view["system_prompt"],
            max_tokens or self.DEFAULT_MAX_TOKENS,
            await self._get_model_pricing(),
            routing_profile=routing_profile,
            requires_structured_output=response_format is not None,
            tools=tools,
            tool_choice=tool_choice,
            conversation_chars=view["conversation_chars"],
            has_vision=view["has_vision"],
            search=requests_search(search, search_parameters, tools),
            minimum_payment_usd=BASE_MINIMUM_PAYMENT_USD,
        )
        response = await self.chat_completion(
            decision["model"],
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            search=search,
            search_parameters=search_parameters,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models or decision.get("fallbacks") or None,
            **extra,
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
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> str:
        """Async 1-line chat interface with optional xAI Live Search."""
        messages: list[dict[str, str]] = []

        if system:
            messages.append({"role": "system", "content": system})

        messages.append({"role": "user", "content": prompt})

        result = await self.chat_completion(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            search=search,
            search_parameters=search_parameters,
            response_format=response_format,
            stop=stop,
            fallback_models=fallback_models,
            **extra,
        )

        return result.choices[0].message.content

    async def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> ChatResponse:
        """Async full chat completion interface with optional xAI Live Search and tool calling.

        ``blockrun/auto`` | ``blockrun/eco`` | ``blockrun/premium`` are routing
        profiles rather than models: passing one routes the turn and returns the
        routed response, ranked fallback chain included.
        """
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
                    response_format=response_format,
                    stop=stop,
                    fallback_models=fallback_models,
                    routing_profile=virtual_profile,  # type: ignore[arg-type]
                    **extra,
                )
            ).response

        # Validate inputs
        validate_model(model)
        validate_max_tokens(max_tokens)
        validate_temperature(temperature)
        validate_top_p(top_p)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
        }

        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p

        # Handle xAI Live Search parameters
        require_search_model([model, *(fallback_models or [])], search, search_parameters, tools)
        if search_parameters is not None:
            body["search_parameters"] = search_parameters
        elif search is True:
            # Simple shortcut: search=True enables live search with defaults
            body["search_parameters"] = {"mode": "on"}

        # Handle tool calling
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        # OpenAI-compatible response shaping (honored by the gateway across providers)
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Passthrough: forward any other caller-supplied params verbatim.
        for k, v in extra.items():
            if v is not None:
                body.setdefault(k, v)

        # Walk [model, *fallback_models] on retriable errors. See sync
        # chat_completion() above for the rationale.
        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None
        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            try:
                return await self._request_with_payment("/v1/chat/completions", body)
            except Exception as exc:
                if not _should_fallback(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] {attempt_model} -> {next_model} "
                        f"({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------
    # Streaming (SSE) chat completions — async mirror of LLMClient
    # ------------------------------------------------------------------

    async def chat_completion_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        search: bool | None = None,
        search_parameters: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        stop: str | list[str] | None = None,
        fallback_models: list[str] | None = None,
        **extra: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """
        Async streaming chat completion. See :meth:`LLMClient.chat_completion_stream`
        for protocol details and the ``fallback_models`` semantics —
        identical here, only the iteration protocol differs (``async for``).
        """
        validate_model(model)
        validate_max_tokens(max_tokens)
        validate_temperature(temperature)
        validate_top_p(top_p)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        require_search_model([model, *(fallback_models or [])], search, search_parameters, tools)
        if search_parameters is not None:
            body["search_parameters"] = search_parameters
        elif search is True:
            body["search_parameters"] = {"mode": "on"}
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop

        # Passthrough: forward any other caller-supplied params verbatim.
        for k, v in extra.items():
            if v is not None:
                body.setdefault(k, v)

        attempts = [model, *(fallback_models or [])]
        last_exc: Exception | None = None

        for i, attempt_model in enumerate(attempts):
            body["model"] = attempt_model
            inner = self._stream_with_payment("/v1/chat/completions", body)
            chunks_yielded = 0
            try:
                async for chunk in inner:
                    chunks_yielded += 1
                    yield chunk
                return
            except Exception as exc:
                if chunks_yielded > 0:
                    raise
                if not _should_fallback(exc):
                    raise
                last_exc = exc
                if i + 1 < len(attempts):
                    next_model = attempts[i + 1]
                    sys.stderr.write(
                        f"[blockrun_llm] stream {attempt_model} -> {next_model} "
                        f"({type(exc).__name__}: {str(exc)[:80]})\n"
                    )
            finally:
                # `async for` alone does not close `inner` when this generator
                # is closed or an exception leaves the loop, so an abandoned
                # stream would strand the paid `async with stream(...)` and its
                # connection until GC. The sync path gets this from `yield
                # from`; async has to ask.
                await inner.aclose()
        assert last_exc is not None
        raise last_exc

    async def _stream_with_payment(
        self,
        endpoint: str,
        body: dict[str, Any],
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Async version of LLMClient._stream_with_payment.

        Honors :data:`LLMClient._STREAM_5XX_STATUSES` and
        :data:`LLMClient._STREAM_5XX_BACKOFFS` for retries (in-band exponential
        backoff on transient upstream errors before raising).
        """
        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        is_search = "search_parameters" in body or body.get("search") is True
        timeout = self.search_timeout if is_search else self.timeout

        backoffs = LLMClient._STREAM_5XX_BACKOFFS
        statuses_5xx = LLMClient._STREAM_5XX_STATUSES

        # ----- Phase 1: probe (no payment header) -----
        payment: _ChatPayment | None = None

        for attempt in range(len(backoffs) + 1):
            async with self._client.stream(
                "POST", url, json=body, headers=req_headers, timeout=timeout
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
                    payment = await self._asign_chat_payment(body, resp1)
                    break
                # Account rail: this request carried the key and was the billed one,
                # so a 5xx is never replayed (it could bill twice). Only the wallet
                # rail's unsigned probe reaches the retry below.
                raise_for_api_key_5xx(resp1, self.api_key)
                if resp1.status_code in statuses_5xx and attempt < len(backoffs):
                    import asyncio

                    await asyncio.sleep(backoffs[attempt])
                    continue
                self._raise_stream_error(resp1, after_payment=False)
        else:
            raise APIError("stream probe exhausted retries", 0, None)

        # ----- Phase 2: stream with PAYMENT-SIGNATURE -----
        # Settled from here on; see the sync path.
        assert payment is not None
        # `async for` does NOT close the inner async generator when this one is
        # closed or an exception leaves the loop, so the paid `async with
        # self._client.stream(...)` inside it would stay suspended and hold the
        # connection until GC finalization. The sync path gets this for free:
        # `yield from` propagates close() into the subgenerator. Close it here.
        paid = self._astream_paid_phase(
            url, body, payment.headers, payment.cost_usd, timeout, payment=payment
        )
        try:
            async for chunk in paid:
                yield chunk
        except (httpx.HTTPError, APIError) as exc:
            _mark_settled(exc)
            raise
        finally:
            await paid.aclose()

    async def _astream_paid_phase(
        self,
        url: str,
        body: dict[str, Any],
        payment_headers: dict[str, str],
        cost_usd: float,
        timeout: float | None,
        *,
        payment: _ChatPayment | None = None,
        rejected: httpx.Response | None = None,
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Phase 2 of the async stream: the paid, already-settled leg.

        Same one-shot exact retry after an upto refusal as the sync path.
        """
        if payment is None:
            payment = _ChatPayment(payment_headers, cost_usd, "exact", 0)
        upto_refusal: httpx.Response | None = None
        backoffs = LLMClient._STREAM_5XX_BACKOFFS
        statuses_5xx = LLMClient._STREAM_5XX_STATUSES
        for attempt in range(len(backoffs) + 1):
            async with self._client.stream(
                "POST", url, json=body, headers=payment.headers, timeout=timeout
            ) as resp2:
                if resp2.status_code == 200:
                    # AsyncLLMClient only tracks ``_last_call_cost`` (no session
                    # totals in the async path — matches the existing async
                    # chat_completion convention).
                    basis: str | None = None
                    if cost_usd > 0:
                        # Same as the sync stream: an upto ceiling, never the
                        # pre-settle header's amount.
                        settlement = self._capture_settlement(resp2)
                        cost_usd, basis = _booked_cost(
                            payment,
                            None if payment.scheme == "upto" else settlement,
                            skipped=settlement_skipped(resp2.headers),
                        )
                        self._last_call_cost = cost_usd
                    async for chunk in self._aiter_and_archive(
                        resp2,
                        body,
                        cost_usd,
                        streaming=True,
                        payment_scheme=payment.scheme,
                        cost_basis=basis,
                    ):
                        yield chunk
                    return
                await resp2.aread()
                if _is_payment_rejection(resp2):
                    if _may_fall_back_to_exact(payment, resp2, replayed=attempt > 0):
                        upto_refusal = resp2  # nothing streamed yet: retry exact
                        break
                    self._raise_payment_rejection(rejected if rejected is not None else resp2)
                if resp2.status_code in statuses_5xx and attempt < len(backoffs):
                    import asyncio

                    await asyncio.sleep(backoffs[attempt])
                    continue
                self._raise_stream_error(resp2, after_payment=True)

        if upto_refusal is not None:
            exact = _exact_after_upto_rejection(self, payment)
            retry = self._astream_paid_phase(
                url,
                body,
                exact.headers,
                exact.cost_usd,
                timeout,
                payment=exact,
                rejected=upto_refusal,
            )
            try:
                async for chunk in retry:
                    yield chunk
            finally:
                await retry.aclose()

    async def _aiter_and_archive(
        self,
        response: httpx.Response,
        body: dict[str, Any],
        cost_usd: float,
        *,
        streaming: bool = True,
        payment_scheme: str | None = None,
        cost_basis: str | None = None,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Async mirror of :meth:`LLMClient._iter_and_archive`. Writes the
        assembled ``chat.completion`` response to ``~/.blockrun/data/`` and
        the cost row to ``~/.blockrun/cost_log.jsonl`` once the stream
        finishes — only for paid calls (cost_usd > 0)."""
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
                if payment_scheme is not None:
                    # upto: cost_usd is the signed ceiling unless the gateway
                    # reported the settled amount — say which.
                    setattr(chunk, "payment_scheme", payment_scheme)  # noqa: B010 (extra field)
                    setattr(chunk, "cost_is_ceiling", cost_basis == "upto_ceiling")  # noqa: B010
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
                "stream": streaming,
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
                    cost_basis=cost_basis,
                    **self._billing_meta(),
                )
            except Exception:
                pass
            self._log_transaction(
                "/v1/chat/completions", body, response_data, cost_usd, cost_basis=cost_basis
            )

        if failure is not None:
            failure.partial_content = "".join(content_parts)
            failure.cost_usd = cost_usd
            raise failure

    @staticmethod
    async def _aiter_sse_chunks(response: httpx.Response) -> AsyncIterator[ChatCompletionChunk]:
        """Async variant of :meth:`LLMClient._iter_sse_chunks`."""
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

    # Reuse the sync helpers — Python class-attribute lookup binds them
    # correctly to whatever self is passed when the bound method is called.
    # Sync signers kept for compatibility. They read chain state with blocking
    # I/O when upto is offered, so this client's own paths use
    # _asign_chat_payment instead.
    _sign_payment_from_response = LLMClient._sign_payment_from_response
    _sign_chat_payment = LLMClient._sign_chat_payment

    async def _apost_paid(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        timeout: float | None,
    ) -> tuple[httpx.Response, bool]:
        """Async :meth:`LLMClient._post_paid`: ``(response, replayed)``."""
        response = await self._client.post(url, json=body, headers=headers, timeout=timeout)
        if response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            response = await self._client.post(url, json=body, headers=headers, timeout=timeout)
            return response, True
        return response, False

    async def _asign_chat_payment(
        self, body: dict[str, Any], response: httpx.Response
    ) -> _ChatPayment:
        """Async :meth:`LLMClient._sign_chat_payment`: the upto chain reads do not
        block the event loop."""
        payment_required, price_info = _read_payment_required(response)
        details = extract_payment_details(payment_required, allow_upto=True)
        offer = _upto_offer(self, body, payment_required, details)
        if offer is not None:
            option, kwargs = offer
            signed = await atry_upto_payment(self.account, option, payment_required, **kwargs)
            if signed is not None:
                return _upto_chat_payment(
                    self, body, payment_required, price_info, details, option, signed
                )
        return _exact_chat_payment(self, body, payment_required, price_info, details)

    _raise_stream_error = LLMClient._raise_stream_error
    _raise_payment_rejection = LLMClient._raise_payment_rejection

    async def _request_with_payment(self, endpoint: str, body: dict[str, Any]) -> ChatResponse:
        """Make async request with automatic payment handling."""
        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        response = await self._client.post(url, json=body, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            response = await self._client.post(url, json=body, headers=req_headers)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            # See the sync path: past this point the payment is settled.
            try:
                return await self._handle_payment_and_retry(url, body, response)
            except (httpx.HTTPError, APIError) as exc:
                _mark_settled(exc)
                raise

        if response.status_code != 200:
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

        # 200 on first attempt => no payment required (free / cached). Charge $0.
        chat_response = ChatResponse(**response.json())
        chat_response.cost_usd = 0.0
        return chat_response

    async def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> ChatResponse:
        """Handle 402 response asynchronously."""
        # Signing prices the call: spend limits are enforced on the quote (the
        # upto ceiling, for upto) before anything is signed or sent.
        payment = await self._asign_chat_payment(body, response)

        # Retry with payment (x402 library expects PAYMENT-SIGNATURE header)
        # Use longer timeout for Live Search requests
        is_search_request = "search_parameters" in body or body.get("search") is True
        request_timeout = self.search_timeout if is_search_request else self.timeout

        retry_response, replayed = await self._apost_paid(
            url, body, payment.headers, request_timeout
        )
        if _may_fall_back_to_exact(payment, retry_response, replayed=replayed):
            # Upto refused before anything was served: one exact retry; if exact
            # is refused too, the original refusal surfaces (see the sync path).
            rejected = retry_response
            payment = _exact_after_upto_rejection(self, payment)
            retry_response, _ = await self._apost_paid(url, body, payment.headers, request_timeout)
            if _is_payment_rejection(retry_response):
                retry_response = rejected

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # Book the call: the quote for exact; for upto the settled amount when
        # PAYMENT-RESPONSE reports one, else the signed ceiling, labeled.
        settlement = self._capture_settlement(retry_response)
        cost_usd, cost_basis = _booked_cost(
            payment, settlement, skipped=settlement_skipped(retry_response.headers)
        )
        self._last_call_cost = cost_usd

        response_data = retry_response.json()
        # Per-call real charge + settlement (see sync _handle_payment_and_retry).
        chat_response = ChatResponse(**response_data)
        chat_response.cost_usd = cost_usd
        chat_response.payment_scheme = payment.scheme
        chat_response.cost_is_ceiling = cost_basis == "upto_ceiling"
        if settlement:
            chat_response.settlement = dict(settlement)
        from .cache import save_to_cache

        save_to_cache(
            "/v1/chat/completions",
            body,
            response_data,
            cost_usd=cost_usd,
            cost_basis=cost_basis,
            **self._billing_meta(),
        )
        self._log_transaction(
            "/v1/chat/completions", body, response_data, cost_usd, cost_basis=cost_basis
        )

        return chat_response

    async def _request_with_payment_raw(
        self, endpoint: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Make async request with automatic payment handling, returning raw JSON."""
        from .cache import get_cached, save_to_cache

        # Check cache first
        cached = get_cached(endpoint, body)
        if cached is not None:
            return cached

        url = f"{self.api_url}{endpoint}"
        req_headers = {"Content-Type": "application/json", "User-Agent": _get_user_agent()}

        response = await self._client.post(url, json=body, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        # Auto-retry on transient server errors (wallet rail only, per above)
        if response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            response = await self._client.post(url, json=body, headers=req_headers)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            try:
                result = await self._handle_payment_and_retry_raw(url, body, response)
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

        if response.status_code != 200:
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

    async def _handle_payment_and_retry_raw(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> dict[str, Any]:
        """Handle 402 response asynchronously for raw endpoints."""
        payment_header = response.headers.get("payment-required")
        price_info: dict[str, Any] = {}
        if not payment_header:
            try:
                resp_body = response.json()
                if "x402" in resp_body:
                    payment_header = resp_body
                price_info = resp_body.get("price", {})
            except Exception:
                pass

        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        if isinstance(payment_header, str):
            payment_required = parse_payment_required(payment_header)
        else:
            payment_required = payment_header

        details = extract_payment_details(payment_required)

        # Cap on what is SIGNED, before signing — the same check as the sync
        # client. This path had none: max_cost_per_call was never consulted
        # here. (This client keeps no session total; see __init__.)
        cost_usd = _signed_amount_usd(details)
        quoted_usd = _quoted_price_usd(price_info, payment_required)
        _enforce_spend_limits(
            self,
            max(cost_usd, quoted_usd or 0.0),
            body.get("model") if isinstance(body, dict) else None,
        )

        resource = details.get("resource") or {}
        _warn_if_clamped(body, resource.get("description"))
        extensions = payment_required.get("extensions", {})
        payment_payload = create_payment_payload(
            account=self.account,
            recipient=details["recipient"],
            amount=details["amount"],
            scheme=details.get("scheme"),
            network=details.get("network", "eip155:8453"),
            resource_url=validate_resource_url(resource.get("url", url), self.api_url),
            resource_description=resource.get("description", "BlockRun AI API call"),
            max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
            extra=details.get("extra"),
            extensions=extensions,
            asset=details.get("asset"),
        )

        payment_headers = {
            "Content-Type": "application/json",
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": payment_payload,
        }

        # Retry with payment, with one automatic retry on 502/503
        retry_response = await self._client.post(
            url, json=body, headers=payment_headers, timeout=self.timeout
        )
        if retry_response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            retry_response = await self._client.post(
                url, json=body, headers=payment_headers, timeout=self.timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # Served without settling (X-Settlement-Skipped / X-Payment-Waived): $0.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        return retry_response.json()

    async def _get_with_payment_raw(
        self, endpoint: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Async GET with x402 payment handling, returning raw JSON."""
        from .cache import get_cached, save_to_cache

        cache_key_body = params or {}
        cached = get_cached(endpoint, cache_key_body)
        if cached is not None:
            return cached

        url = f"{self.api_url}{endpoint}"
        req_headers = {"User-Agent": _get_user_agent()}

        response = await self._client.get(url, params=params, headers=req_headers)

        # Account rail: this request carried the key and was the billed one,
        # so a 5xx is never replayed (it could bill twice). Only the wallet
        # rail's unsigned probe reaches the retry below.
        raise_for_api_key_5xx(response, self.api_key)
        if response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            response = await self._client.get(url, params=params, headers=req_headers)

        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            result = await self._handle_get_payment_and_retry(url, params, response)
            save_to_cache(
                endpoint,
                cache_key_body,
                result,
                cost_usd=self._last_call_cost,
                **self._billing_meta(),
            )
            self._log_transaction(endpoint, cache_key_body, result, self._last_call_cost)
            return result

        if response.status_code != 200:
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

    async def _handle_get_payment_and_retry(
        self,
        url: str,
        params: dict[str, Any] | None,
        response: httpx.Response,
    ) -> dict[str, Any]:
        """Handle 402 response asynchronously for GET endpoints."""
        payment_header = response.headers.get("payment-required")
        price_info: dict[str, Any] = {}
        if not payment_header:
            try:
                resp_body = response.json()
                if "x402" in resp_body:
                    payment_header = resp_body
                price_info = resp_body.get("price", {})
            except Exception:
                pass

        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        if isinstance(payment_header, str):
            payment_required = parse_payment_required(payment_header)
        else:
            payment_required = payment_header

        details = extract_payment_details(payment_required)

        # Cap on what is SIGNED, before signing — the same check as the sync
        # client. This path had none: max_cost_per_call was never consulted
        # here. (This client keeps no session total; see __init__.)
        cost_usd = _signed_amount_usd(details)
        quoted_usd = _quoted_price_usd(price_info, payment_required)
        _enforce_spend_limits(self, max(cost_usd, quoted_usd or 0.0))

        resource = details.get("resource") or {}
        extensions = payment_required.get("extensions", {})
        payment_payload = create_payment_payload(
            account=self.account,
            recipient=details["recipient"],
            amount=details["amount"],
            scheme=details.get("scheme"),
            network=details.get("network", "eip155:8453"),
            resource_url=validate_resource_url(resource.get("url", url), self.api_url),
            resource_description=resource.get("description", "BlockRun AI API call"),
            max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
            extra=details.get("extra"),
            extensions=extensions,
            asset=details.get("asset"),
        )

        payment_headers = {
            "User-Agent": _get_user_agent(),
            "PAYMENT-SIGNATURE": payment_payload,
        }

        retry_response = await self._client.get(
            url, params=params, headers=payment_headers, timeout=self.timeout
        )
        if retry_response.status_code in (502, 503):
            import asyncio

            await asyncio.sleep(1)
            retry_response = await self._client.get(
                url, params=params, headers=payment_headers, timeout=self.timeout
            )

        if retry_response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry_response, self.api_key)
            raise _payment_rejected_error(retry_response)

        if retry_response.status_code != 200:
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

        # Served without settling (X-Settlement-Skipped / X-Payment-Waived): $0.
        cost_usd = booked_cost_usd(retry_response.headers, cost_usd)
        self._last_call_cost = cost_usd
        self._capture_settlement(retry_response)

        return retry_response.json()

    async def image_edit(
        self,
        prompt: str,
        image: str | list[str],
        *,
        model: str = "openai/gpt-image-2",
        mask: str | None = None,
        size: str = "1024x1024",
        n: int = 1,
    ) -> ImageResponse:
        """Async image editing (img2img). ``image`` may be a single data URI or
        a list of 1-4 data URIs for multi-image fusion (openai/* up to 4,
        google/* up to 3)."""
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "image": image,
            "size": size,
            "n": n,
        }
        if mask is not None:
            body["mask"] = mask

        data = await self._request_with_payment_raw("/v1/images/image2image", body)
        return ImageResponse(**data)

    async def search(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        max_results: int = 10,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> SearchResult:
        """Async standalone search."""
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

        data = await self._request_with_payment_raw("/v1/search", body)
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

    # ── Prediction Markets (Powered by Predexon) ────────────────────────────

    async def pm(self, path: str, **params: Any) -> dict[str, Any]:
        """Async query Predexon prediction market data (GET). Powered by Predexon."""
        return await self._get_with_payment_raw(f"/v1/pm/{path}", params or None)

    async def pm_query(self, path: str, query: dict[str, Any]) -> dict[str, Any]:
        """Async structured query for Predexon data (POST). Powered by Predexon."""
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
        """Polymarket open positions (per-wallet, market-level PnL).
        Tier 1 ($0.001/call)."""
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
        """Wallet-cluster discovery (on-chain transfers + identity proofs).
        Tier 2 ($0.005/call)."""
        return await self.pm(f"polymarket/wallet/{address}/cluster")

    # ── DefiLlama (DeFi protocols / TVL / yields / prices) ──────────────────

    async def defi(self, path: str, **params: Any) -> dict[str, Any]:
        """Async query DefiLlama DeFi data (GET). $0.005/call ($0.001 for prices)."""
        return await self._get_with_payment_raw(f"/v1/defillama/{path}", params or None)

    async def defi_protocols(self) -> dict[str, Any]:
        """Async: all DeFi protocols with TVL ($0.005/call)."""
        return await self.defi("protocols")

    async def defi_protocol(self, slug: str) -> dict[str, Any]:
        """Async: single protocol details + historical TVL ($0.005/call)."""
        return await self.defi(f"protocol/{slug}")

    async def defi_chains(self) -> dict[str, Any]:
        """Async: current TVL of every chain ($0.005/call)."""
        return await self.defi("chains")

    async def defi_yields(self, **params: Any) -> dict[str, Any]:
        """Async: yield pools with APY/TVL ($0.005/call)."""
        return await self.defi("yields", **params)

    async def defi_prices(self, coins: list[str] | str) -> dict[str, Any]:
        """Async: token price lookup ($0.001/call)."""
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
        """Async query the 0x Swap / Gasless APIs (free passthrough)."""
        endpoint = f"/v1/zerox/{path}"
        if method.upper() == "POST":
            return await self._request_with_payment_raw(endpoint, body or {})
        return await self._get_with_payment_raw(endpoint, params or None)

    async def dex_price(self, **params: Any) -> dict[str, Any]:
        """Async: indicative Permit2 swap price (free)."""
        return await self.dex("price", **params)

    async def dex_quote(self, **params: Any) -> dict[str, Any]:
        """Async: firm Permit2 swap quote (free)."""
        return await self.dex("quote", **params)

    async def dex_gasless_price(self, **params: Any) -> dict[str, Any]:
        """Async: gasless indicative price quote (free)."""
        return await self.dex("gasless/price", **params)

    async def dex_gasless_quote(self, **params: Any) -> dict[str, Any]:
        """Async: gasless firm quote — returns trade.eip712 to sign (free)."""
        return await self.dex("gasless/quote", **params)

    async def dex_gasless_submit(self, body: dict[str, Any]) -> dict[str, Any]:
        """Async: submit a signed gasless trade (free)."""
        return await self.dex("gasless/submit", method="POST", body=body)

    async def dex_gasless_status(self, trade_hash: str) -> dict[str, Any]:
        """Async: poll a gasless trade's status (free)."""
        return await self.dex(f"gasless/status/{trade_hash}")

    async def dex_chains(self) -> dict[str, Any]:
        """Async: chains where the Swap API is supported (free)."""
        return await self.dex("swap/chains")

    async def dex_gasless_chains(self) -> dict[str, Any]:
        """Async: chains where the Gasless API is supported (free)."""
        return await self.dex("gasless/chains")

    # ── Modal Sandbox (pay-per-call cloud compute) ───────────────────────────

    async def modal(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Async call the Modal sandbox compute API (POST passthrough)."""
        return await self._request_with_payment_raw(f"/v1/modal/{path}", body or {})

    async def modal_sandbox_create(self, **body: Any) -> dict[str, Any]:
        """Async: create a sandbox. Pricing as in the sync ``modal_sandbox_create``."""
        return await self.modal("sandbox/create", body)

    async def modal_sandbox_exec(
        self, sandbox_id: str, command: list[str], **body: Any
    ) -> dict[str, Any]:
        """Async: execute a command in a sandbox ($0.001)."""
        return await self.modal(
            "sandbox/exec", {"sandbox_id": sandbox_id, "command": command, **body}
        )

    async def modal_sandbox_status(self, sandbox_id: str) -> dict[str, Any]:
        """Async: check a sandbox's status ($0.001)."""
        return await self.modal("sandbox/status", {"sandbox_id": sandbox_id})

    async def modal_sandbox_terminate(self, sandbox_id: str) -> dict[str, Any]:
        """Async: terminate a sandbox ($0.001)."""
        return await self.modal("sandbox/terminate", {"sandbox_id": sandbox_id})

    async def list_models(self) -> list[dict[str, Any]]:
        """List available LLM models asynchronously."""
        response = await self._client.get(f"{self.api_url}/v1/models")

        if response.status_code != 200:
            try:
                error_body = response.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"Failed to list models: {response.status_code}",
                response.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(response),
            )

        return response.json().get("data", [])

    async def list_image_models(self) -> list[dict[str, Any]]:
        """List available image generation models asynchronously.

        ``/v1/images/models`` was deprecated server-side; this filters the
        unified ``/v1/models`` catalog by ``categories: ["image"]`` so existing
        callers keep working.
        """
        models = await self.list_models()
        return [m for m in models if "image" in (m.get("categories") or [])]

    async def list_all_models(self) -> list[dict[str, Any]]:
        """
        List all available models (chat, image, music, etc.) asynchronously.

        Returns:
            List of all model information dicts with ``type`` set per category.
        """
        all_models = await self.list_models()
        for m in all_models:
            cats = m.get("categories") or []
            if "chat" in cats:
                m["type"] = "llm"
            elif "image" in cats:
                m["type"] = "image"
            elif "music" in cats or "audio" in cats:
                m["type"] = "music"
            else:
                m["type"] = cats[0] if cats else "llm"
        return all_models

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
        """Get the wallet address."""
        return self.account.address

    def is_testnet(self) -> bool:
        """Deprecated: always ``False``.

        BlockRun's testnet was retired on 2026-10-02 and a client can no longer
        be constructed against it. Kept so existing callers do not break.
        """
        return False

    def _billing_meta(self) -> dict[str, str | None]:
        """Billing metadata for cost-log entries."""
        return {
            "wallet": self.account.address,
            "network": _detect_network(self.api_url),
            "client_kind": type(self).__name__,
        }

    def _log_transaction(
        self,
        endpoint: str,
        body: dict[str, Any],
        response: Any,
        cost_usd: float,
        *,
        cost_basis: str | None = None,
    ) -> None:
        """Async-client twin of :meth:`LLMClient._log_transaction`."""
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
                wallet=self.account.address,
                network=_detect_network(self.api_url),
                client_kind=type(self).__name__,
                settlement=settlement,
                cost_basis=cost_basis,
            )
        except Exception:
            pass

    async def get_balance(self) -> float:
        # Returning 0 would be the worst available answer: it is
        # indistinguishable from an empty wallet, and an agent gating on it
        # would stop calling a well-funded account.
        if self.api_key:
            raise wallet_only("get_balance")
        """
        Get USDC balance on Base mainnet (Chain ID 8453).

        Returns:
            float: USDC balance (6 decimal places normalized)

        Example:
            balance = await client.get_balance()
            print(f"Balance: ${balance:.2f} USDC")
        """
        # USDC contract + public RPCs from the shared chain table
        # (x402.EVM_NETWORKS), which the upto scheme's allowance reads use too.
        net = EVM_NETWORKS["eip155:8453"]
        usdc_contract = net["usdc"]
        rpcs = list(net["rpcs"])

        # balanceOf(address) function selector
        selector = "0x70a08231"
        # Pad wallet address to 32 bytes
        padded_address = self.account.address[2:].lower().zfill(64)
        data = selector + padded_address

        payload = {
            "jsonrpc": "2.0",
            "method": "eth_call",
            "params": [{"to": usdc_contract, "data": data}, "latest"],
            "id": 1,
        }

        last_error = None
        async with httpx.AsyncClient(timeout=10) as http_client:
            for rpc in rpcs:
                try:
                    response = await http_client.post(rpc, json=payload)
                    result = response.json().get("result", "0x0")
                    # Convert from hex and normalize (USDC has 6 decimals)
                    balance_raw = int(result, 16)
                    return balance_raw / 1_000_000
                except Exception as e:
                    last_error = e
                    continue

        # If all RPCs failed, raise the last error
        raise last_error or Exception("All RPCs failed")

    async def close(self):
        """Close the async HTTP client."""
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


# =============================================================================
# Retired testnet helpers
# =============================================================================


def testnet_client(private_key: str | None = None, **kwargs: Any) -> LLMClient:
    """RETIRED — BlockRun's testnet was shut down on 2026-10-02.

    testnet.blockrun.ai (Base Sepolia) no longer serves requests. Use the
    mainnet client instead::

        from blockrun_llm import LLMClient

        client = LLMClient()  # USDC on Base, https://blockrun.ai/api

    To develop without spending USDC, call a free model, e.g.
    ``client.smart_chat(prompt, routing_profile="free")``: it settles $0, so an
    unfunded wallet works.

    Kept as a raising stub rather than deleted so upgrading does not break
    imports; calling it fails immediately instead of with a DNS error.

    :raises RetiredEndpointError: always.
    """
    raise RetiredEndpointError(testnet_retired_message("testnet_client() is retired."))


def async_testnet_client(private_key: str | None = None, **kwargs: Any) -> AsyncLLMClient:
    """RETIRED — BlockRun's testnet was shut down on 2026-10-02.

    testnet.blockrun.ai (Base Sepolia) no longer serves requests. Use the
    mainnet client instead::

        from blockrun_llm import AsyncLLMClient

        async with AsyncLLMClient() as client:  # USDC on Base
            response = await client.chat("nvidia/nemotron-3.5-lightning", "Hello!")

    Kept as a raising stub rather than deleted so upgrading does not break
    imports. It is a plain function, not a coroutine, so it raises at the call
    whether or not the result would have been awaited.

    :raises RetiredEndpointError: always.
    """
    raise RetiredEndpointError(testnet_retired_message("async_testnet_client() is retired."))
