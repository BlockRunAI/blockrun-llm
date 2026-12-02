"""
BlockRun Portrait Client — enroll Virtual Portraits via x402 micropayments.

A Virtual Portrait is an AI-generated character image registered as a
face/character reference asset. After enrollment ($0.01 USDC, one-time,
no KYC), you get back a `ta_xxxxxxxx` asset id that can be passed as
`real_face_asset_id` to `VideoClient.generate()` on Seedance 2.0 or 2.0-fast
to keep the same character across multiple videos.

For a *real* person's likeness, use `RealFaceClient` instead — it enrolls
a real face for $0.01 via a brief on-phone liveness check (no KYC) and
yields a `ta_` id usable the same way. Virtual Portraits are for
AI-generated personas, mascots, avatars, and virtual spokespeople.

SECURITY NOTE - Private Key Handling:
=====================================
Your private key NEVER leaves your machine. The key is used locally to
sign an EIP-3009 USDC transfer authorization; only the signature is
transmitted in the PAYMENT-SIGNATURE header.

Usage:
    from blockrun_llm import PortraitClient

    client = PortraitClient()  # Uses BLOCKRUN_WALLET_KEY from env

    portrait = client.enroll(
        name="My Spokesperson",
        image_url="https://example.com/character.jpg",
    )
    print(portrait.asset_id)              # ta_abcdef1234567890
    print(portrait.settlement.tx_hash)    # 0x9f3a…

    # List wallet's enrolled portraits (free, no payment)
    listing = client.list_portraits()
    for p in listing.portraits:
        print(p.assetId, p.name)
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from dotenv import load_dotenv
from eth_account import Account

from .apikey import (
    api_key_base_url,
    auth_headers,
    missing_credential_error,
    payment_mode,
    raise_for_api_key_402,
    resolve_api_key,
    wallet_only,
)
from .tx_log import paid_request_error_prefix
from .types import (
    APIError,
    PaymentError,
    PortraitEnrollment,
    PortraitList,
    retry_after_of,
)
from .validation import (
    build_payment_rejected_error,
    raise_api_error,
    resolve_spend_limit,
    sanitize_error_response,
    validate_api_url,
    validate_private_key,
    validate_resource_url,
)
from .x402 import (
    create_payment_payload,
    extract_payment_details,
    parse_payment_required,
)

load_dotenv()


# Hard limits enforced upstream; mirror locally to fail fast.
_MAX_NAME_LEN = 64


class PortraitClient:
    """
    BlockRun Virtual Portrait Client.

    Wraps `POST /v1/portrait/enroll` ($0.01 USDC, one-time) and the free
    `GET /v1/wallet/<address>/portraits` listing endpoint.

    The enrollment endpoint settles AFTER the portrait is successfully
    registered upstream, so failed enrollments (content filter, network
    error) return 502 with no charge.
    """

    DEFAULT_API_URL = "https://blockrun.ai/api"
    ENROLL_ENDPOINT = "/v1/portrait/enroll"

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str | None = None,
        timeout: float = 60.0,
        max_cost_per_call: float | None = None,
    ):
        """
        Args:
            private_key: EVM wallet private key (or set BLOCKRUN_WALLET_KEY).
            api_url: API endpoint URL (default https://blockrun.ai/api).
            timeout: Per-HTTP-call timeout in seconds.
            max_cost_per_call: Refuse to sign a payment over this many USD (also
                BLOCKRUN_MAX_COST_PER_CALL). Default: no limit.
        """
        # Opt-in per-call ceiling, checked before every signature
        # (create_payment_payload). Same env var as LLMClient.
        self._max_cost_per_call = resolve_spend_limit(
            max_cost_per_call, "BLOCKRUN_MAX_COST_PER_CALL"
        )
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
                or load_wallet()
            )
        )
        if not api_key and not key:
            raise missing_credential_error()

        if key:
            validate_private_key(key)
        self.api_key = api_key
        # No wallet on the account rail: nothing is signed locally.
        self.account = Account.from_key(key) if key else None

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
        self._client = httpx.Client(headers=auth_headers(api_key), timeout=timeout)

    # ------------------------------------------------------------------
    # Enrollment ($0.01 USDC)
    # ------------------------------------------------------------------

    def enroll(self, name: str, image_url: str) -> PortraitEnrollment:
        """
        Enroll a Virtual Portrait. Costs $0.01 USDC on Base, one-time.

        Args:
            name: Display name (1-64 chars).
            image_url: Public `https://` URL pointing to a JPG/PNG/WEBP
                image (max 10 MB). Server-side fetched at enrollment time.

        Returns:
            PortraitEnrollment with the `ta_xxxxxxxx` asset id, settlement
            tx hash, and usage hints.

        Raises:
            ValueError: If name or image_url fails local validation.
            PaymentError: If wallet balance is insufficient or the payment
                is rejected.
            APIError: For 4xx/5xx upstream errors (502 = enrollment failed,
                no payment was taken — safe to retry with a different image).
        """
        if not name or not name.strip():
            raise ValueError("name is required (1-64 chars)")
        if len(name) > _MAX_NAME_LEN:
            raise ValueError(f"name must be {_MAX_NAME_LEN} chars or fewer (got {len(name)})")
        if not image_url or not image_url.lower().startswith(("https://", "http://")):
            raise ValueError("image_url must be an http(s) URL")

        body: dict[str, Any] = {
            "name": name,
            "image_url": image_url,
        }
        return self._post_with_payment(self.ENROLL_ENDPOINT, body)

    # ------------------------------------------------------------------
    # Listing (free, rate-limited)
    # ------------------------------------------------------------------

    def list_portraits(self, wallet_address: str | None = None) -> PortraitList:
        """
        List portraits enrolled by a wallet. Free, but rate-limited to
        ~20 requests / hour / IP (shared with the wallet-reconciliation
        bucket).

        Args:
            wallet_address: Wallet to query. Defaults to the client's own
                address.

        Returns:
            PortraitList with the wallet address and each portrait's
            asset id, name, image url, and enrollment tx hash.
        """
        # Keyed by wallet, so the account rail has no default to fall back on:
        # say which argument is missing instead of an AttributeError on None.
        if not wallet_address and self.account is None:
            raise wallet_only("list_portraits")
        addr = wallet_address or self.account.address
        url = f"{self.api_url}/v1/wallet/{addr}/portraits"
        resp = self._client.get(url)
        raise_for_api_key_402(resp, self.api_key)
        if resp.status_code == 429:
            try:
                error_body = resp.json()
            except Exception:
                error_body = {"error": "Rate limit exceeded"}
            raise APIError(
                "Rate limit exceeded on portrait listing",
                resp.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(resp),
            )
        if resp.status_code != 200:
            self._raise_api_error(resp, "Portrait listing failed")
        return PortraitList(**resp.json())

    # ------------------------------------------------------------------
    # Internal: x402 paid POST
    # ------------------------------------------------------------------

    def _post_with_payment(self, endpoint: str, body: dict[str, Any]) -> PortraitEnrollment:
        url = f"{self.api_url}{endpoint}"

        resp = self._client.post(
            url,
            json=body,
            headers={"Content-Type": "application/json"},
        )

        if resp.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(resp, self.api_key)
            return self._handle_payment_and_retry(url, body, resp)

        if resp.status_code != 200:
            self._raise_api_error(resp, "Enrollment failed")

        return PortraitEnrollment(**resp.json())

    def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> PortraitEnrollment:
        payment_header = response.headers.get("payment-required")
        if not payment_header:
            try:
                resp_body = response.json()
                if isinstance(resp_body, dict) and (
                    "x402Version" in resp_body or "accepts" in resp_body
                ):
                    payment_header = resp_body
            except Exception:
                pass
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        payment_required = (
            parse_payment_required(payment_header)
            if isinstance(payment_header, str)
            else payment_header
        )
        details = extract_payment_details(payment_required)
        resource = details.get("resource") or {}
        extensions = payment_required.get("extensions", {})

        payment_payload = create_payment_payload(
            max_cost_usd=self._max_cost_per_call,
            account=self.account,
            recipient=details["recipient"],
            amount=details["amount"],
            scheme=details.get("scheme"),
            network=details.get("network", "eip155:8453"),
            resource_url=validate_resource_url(resource.get("url", url), self.api_url),
            resource_description=resource.get(
                "description", "BlockRun Virtual Portrait Enrollment"
            ),
            max_timeout_seconds=details.get("maxTimeoutSeconds", 300),
            extra=details.get("extra"),
            asset=details.get("asset"),
            extensions=extensions,
        )

        retry = self._client.post(
            url,
            json=body,
            headers={
                "Content-Type": "application/json",
                "PAYMENT-SIGNATURE": payment_payload,
            },
        )

        if retry.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(retry, self.api_key)
            raise build_payment_rejected_error(retry)

        if retry.status_code == 502:
            # Enrollment failed upstream — no payment was taken per the spec.
            self._raise_api_error(
                retry,
                "Portrait enrollment failed upstream (no payment taken — safe to retry)",
            )

        if retry.status_code != 200:
            self._raise_api_error(retry, f"Enrollment: {paid_request_error_prefix(retry.headers)}")

        return PortraitEnrollment(**retry.json())

    def _raise_api_error(self, resp: httpx.Response, prefix: str) -> None:
        raise_api_error(resp, prefix)

    # ------------------------------------------------------------------
    # Utilities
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
        """Return the wallet address used for payments."""
        return self.account.address

    def close(self):
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
