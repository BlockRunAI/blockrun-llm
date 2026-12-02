"""What the SDK will sign, whatever a 402 asks.

From an outside threat model (source review):

- every EVM authorization was valid for as long as the 402's
  ``maxTimeoutSeconds`` asked, so one altered response could produce a payment
  that settles months later;
- ``max_cost_per_call`` existed only on LLMClient, AsyncLLMClient and the
  Solana clients. The 13 standalone clients (ImageClient, SearchClient,
  AnthropicClient, ...) signed any amount a 402 named.

Both are now enforced in ``create_payment_payload``, the one function every
EVM payment in the SDK is signed by.
"""

from __future__ import annotations

import ast
import base64
import json
import pathlib

import httpx
import pytest
from eth_account import Account

from blockrun_llm.types import SpendLimitError
from blockrun_llm.x402 import MAX_AUTHORIZATION_SECONDS, create_payment_payload

from ..helpers import TEST_PRIVATE_KEY, build_payment_required_response

ACCOUNT = Account.from_key(TEST_PRIVATE_KEY)
PAY_TO = "0xe9030014F5DAe217d0A152f02A043567b16c1aBf"


def _sign(**kw):
    args = {
        "account": ACCOUNT,
        "recipient": PAY_TO,
        "amount": "1000",
        "network": "eip155:8453",
    }
    args.update(kw)
    return create_payment_payload(**args)


def _valid_window(payload: str) -> int:
    auth = json.loads(base64.b64decode(payload))["payload"]["authorization"]
    return int(auth["validBefore"]) - int(auth["validAfter"])


class TestAuthorizationLifetime:
    @pytest.mark.parametrize("seconds", [300, 600, 3600])
    def test_signs_every_window_the_gateways_ask_for(self, seconds):
        # validAfter is backdated 600s for clock skew
        assert _valid_window(_sign(max_timeout_seconds=seconds)) == seconds + 600

    @pytest.mark.parametrize("seconds", [3601, 30 * 24 * 3600, 0, -1, True, "300", None])
    def test_refuses_a_window_over_an_hour_or_unreadable(self, seconds):
        with pytest.raises(ValueError, match="nothing was signed"):
            _sign(max_timeout_seconds=seconds)

    def test_the_ceiling_is_one_hour(self):
        assert MAX_AUTHORIZATION_SECONDS == 3600

    def test_upto_permit_is_capped_too(self):
        from blockrun_llm.x402_upto import find_upto_option

        required = {
            "x402Version": 2,
            "accepts": [
                {
                    "scheme": "upto",
                    "network": "eip155:8453",
                    "amount": "1000",
                    "asset": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                    "payTo": PAY_TO,
                    "maxTimeoutSeconds": 30 * 24 * 3600,
                    "extra": {
                        "name": "USD Coin",
                        "version": "2",
                        "facilitatorAddress": "0x0000000000000000000000000000000000000001",
                    },
                }
            ],
        }
        ok = json.loads(json.dumps(required))
        ok["accepts"][0]["maxTimeoutSeconds"] = 600
        assert find_upto_option(ok) is not None
        assert find_upto_option(required) is None


class TestPerCallLimitInTheSigner:
    def test_refuses_over_the_limit(self):
        with pytest.raises(SpendLimitError) as exc:
            _sign(amount="1000000", max_cost_usd=0.10)
        assert exc.value.scope == "call"
        assert exc.value.quoted_usd == pytest.approx(1.0)

    def test_allows_at_the_limit(self):
        assert _sign(amount="100000", max_cost_usd=0.10)

    def test_refuses_an_amount_it_cannot_read(self):
        with pytest.raises(ValueError, match="nothing was signed"):
            _sign(amount="1.5e9", max_cost_usd=0.10)

    def test_no_limit_signs_as_before(self):
        assert _sign(amount="1000000")


# --- every standalone client takes and enforces max_cost_per_call ----------

PKG = pathlib.Path(__file__).resolve().parents[2] / "blockrun_llm"
STANDALONE = [
    "image",
    "music",
    "phone",
    "portrait",
    "price",
    "realface",
    "rpc",
    "search",
    "speech",
    "surf",
    "video",
    "voice",
]


@pytest.mark.parametrize("module", STANDALONE + ["anthropic_client"])
def test_every_signing_call_passes_the_limit(module):
    """A guard: a new signing site that forgets the limit fails here."""
    tree = ast.parse((PKG / f"{module}.py").read_text())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "create_payment_payload"
    ]
    assert calls, f"{module} has no create_payment_payload call"
    for call in calls:
        assert "max_cost_usd" in {
            k.arg for k in call.keywords
        }, f"{module}.py:{call.lineno} signs without max_cost_usd"


@pytest.mark.parametrize("module", STANDALONE)
def test_every_standalone_client_takes_the_limit(module, monkeypatch):
    import importlib
    import inspect

    mod = importlib.import_module(f"blockrun_llm.{module}")
    cls = next(
        c
        for name, c in vars(mod).items()
        if inspect.isclass(c) and name.endswith("Client") and c.__module__ == mod.__name__
    )
    assert "max_cost_per_call" in inspect.signature(cls.__init__).parameters
    monkeypatch.setenv("BLOCKRUN_WALLET_KEY", TEST_PRIVATE_KEY)
    monkeypatch.delenv("BLOCKRUN_MAX_COST_PER_CALL", raising=False)
    client = cls(max_cost_per_call=0.25)
    assert client._max_cost_per_call == 0.25
    monkeypatch.setenv("BLOCKRUN_MAX_COST_PER_CALL", "0.5")
    assert cls()._max_cost_per_call == 0.5


def _quote_then_record(signed: list):
    def handler(request: httpx.Request) -> httpx.Response:
        if "PAYMENT-SIGNATURE" in request.headers:
            signed.append(request)
            return httpx.Response(200, json={})
        return httpx.Response(
            402,
            json={"error": "Payment Required"},
            headers={"payment-required": build_payment_required_response()},  # 1 USDC
        )

    return handler


def test_image_client_refuses_an_over_limit_quote_unsent(monkeypatch):
    from blockrun_llm import ImageClient

    signed: list = []
    client = ImageClient(private_key=TEST_PRIVATE_KEY, max_cost_per_call=0.10)
    client._client = httpx.Client(transport=httpx.MockTransport(_quote_then_record(signed)))
    with pytest.raises(SpendLimitError):
        client.generate("a cat")
    assert signed == []


def test_search_client_refuses_an_over_limit_quote_unsent():
    from blockrun_llm import SearchClient

    signed: list = []
    client = SearchClient(private_key=TEST_PRIVATE_KEY, max_cost_per_call=0.10)
    client._client = httpx.Client(transport=httpx.MockTransport(_quote_then_record(signed)))
    with pytest.raises(SpendLimitError):
        client.search("news")
    assert signed == []


def test_anthropic_transport_refuses_an_over_limit_quote_unsent():
    from blockrun_llm.anthropic_client import _BlockRunX402Transport

    signed: list = []
    transport = _BlockRunX402Transport(
        account=ACCOUNT,
        api_url="https://blockrun.ai/api",
        base_transport=httpx.MockTransport(_quote_then_record(signed)),
        max_cost_usd=0.10,
    )
    with pytest.raises(SpendLimitError):
        transport.handle_request(
            httpx.Request("POST", "https://blockrun.ai/api/v1/messages", json={})
        )
    assert signed == []


# --- review follow-ups -------------------------------------------------------


def test_a_nan_limit_is_refused_not_silently_off():
    from blockrun_llm.validation import resolve_spend_limit

    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            resolve_spend_limit(bad, "BLOCKRUN_MAX_COST_PER_CALL")


def test_a_float_window_is_refused_before_signing():
    with pytest.raises(ValueError, match="nothing was signed"):
        _sign(max_timeout_seconds=600.0)


def test_video_re_sign_with_different_terms_is_refused_and_keeps_the_job():
    """A poll-time 402 asking for more, or for another payee, signs nothing,
    and the error still carries what the caller needs to recover the job."""
    from blockrun_llm import VideoClient
    from blockrun_llm.types import APIError

    from .test_payment_replay import Gateway, _install, _job_202

    class Repricing(Gateway):
        unpaid = 0

        def __call__(self, request):
            if request.headers.get("PAYMENT-SIGNATURE") is None:
                self.requests.append(request)
                self.unpaid += 1
                amount = "1000000" if self.unpaid == 1 else "5000000"
                return httpx.Response(
                    402,
                    headers={"payment-required": build_payment_required_response(amount=amount)},
                    json={"error": "Payment Required"},
                )
            return super().__call__(request)

    expired = httpx.Response(402, json={"error": "Payment verification failed"})
    gw = Repricing([_job_202(), expired])
    client = _install(VideoClient(private_key=TEST_PRIVATE_KEY), gw)
    with pytest.raises(APIError) as info:
        client.generate("a wave")
    assert "different terms" in str(info.value)
    assert len(gw.signatures) == 2  # the submit and its poll; no re-sign
    assert info.value.response["id"] == "job_1"
    assert info.value.response["poll_url"]
