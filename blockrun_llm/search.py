"""
BlockRun Search Client - Standalone Grok Live Search via x402 micropayments.

Backend endpoint: POST /api/v1/search
Pricing: $0.025/source + margin (default 10 sources ≈ $0.26)

Usage:
    from blockrun_llm import SearchClient

    client = SearchClient()
    result = client.search("Latest news on x402 adoption", sources=["web", "news"])
    print(result.summary)
    for citation in (result.citations or []):
        print(citation)

SECURITY NOTE - Private Key Handling:
=====================================
Your private key NEVER leaves your machine. Only EIP-712 signatures are sent
in the PAYMENT-SIGNATURE header.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from eth_account import Account
from typing_extensions import Self

from .apikey import (
    api_key_base_url,
    auth_headers,
    missing_credential_error,
    payment_mode,
    raise_for_api_key_402,
    resolve_api_key,
)
from .tx_log import paid_request_error_prefix
from .types import APIError, PaymentError, SearchResult, retry_after_of
from .validation import (
    build_payment_rejected_error,
    resolve_spend_limit,
    sanitize_error_response,
    validate_api_url,
    validate_private_key,
)
from .x402 import create_payment_payload, extract_payment_details, parse_payment_required

load_dotenv()

SearchSourceLiteral = Literal["x", "web", "news"]


class SearchClient:
    """
    BlockRun Search Client.

    Calls the standalone `/v1/search` endpoint which routes through Grok Live
    Search and returns a synthesized summary plus citations. Each source used
    costs $0.025 (plus margin).
    """

    DEFAULT_API_URL = "https://blockrun.ai/api"
    DEFAULT_TIMEOUT = 60.0
    DEFAULT_MAX_RESULTS = 10

    def __init__(
        self,
        private_key: str | None = None,
        api_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_cost_per_call: float | None = None,
    ):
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

    def search(
        self,
        query: str,
        *,
        sources: list[SearchSourceLiteral] | None = None,
        max_results: int = DEFAULT_MAX_RESULTS,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> SearchResult:
        """
        Run a live search query.

        Args:
            query: Search query (1-1000 chars).
            sources: Subset of ["web", "news"]; the gateway defaults to ["web"]. blockrun.ai
                refuses "x" with a 400 before quoting; sol.blockrun.ai takes it at a
                higher flat price. On Base, search X in chat on an xai/* model.
            max_results: 1-50 (default 10). Does not change the price.
            from_date, to_date: YYYY-MM-DD filters (optional).

        Returns:
            SearchResult with summary, citations, and sources_used.
        """
        if not query or len(query) > 1000:
            raise ValueError("query must be 1-1000 characters")
        if not 1 <= max_results <= 50:
            raise ValueError("max_results must be between 1 and 50")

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

        data = self._request_with_payment("/v1/search", body)
        return SearchResult(**data)

    def _request_with_payment(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_url}{endpoint}"
        response = self._client.post(url, json=body, headers={"Content-Type": "application/json"})
        if response.status_code == 402:
            # Account rail: a 402 is the account being out of credit, not a
            # challenge to sign. Nothing here can sign, so say so plainly.
            raise_for_api_key_402(response, self.api_key)
            return self._handle_payment_and_retry(url, body, response)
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

    def _handle_payment_and_retry(
        self,
        url: str,
        body: dict[str, Any],
        response: httpx.Response,
    ) -> dict[str, Any]:
        payment_header: Any = response.headers.get("payment-required")
        if not payment_header:
            try:
                resp_body = response.json()
                if "x402" in resp_body or "accepts" in resp_body:
                    payment_header = resp_body
            except Exception:
                pass
        if not payment_header:
            raise PaymentError("402 response but no payment requirements found")

        if isinstance(payment_header, str):
            payment_required = parse_payment_required(payment_header)
        else:
            payment_required = payment_header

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
            resource_url=resource.get("url", url),
            resource_description=resource.get("description", "BlockRun Search"),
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
        if retry.status_code != 200:
            try:
                error_body = retry.json()
            except Exception:
                error_body = {"error": "Request failed"}
            raise APIError(
                f"{paid_request_error_prefix(retry.headers)}: {retry.status_code}",
                retry.status_code,
                sanitize_error_response(error_body),
                retry_after=retry_after_of(retry),
            )
        return retry.json()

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
        return self.account.address

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
