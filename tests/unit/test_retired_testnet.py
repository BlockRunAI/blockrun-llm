"""BlockRun's testnet must fail fast and say what to use instead.

testnet.blockrun.ai (Base Sepolia, chain 84532) was retired on 2026-10-02: the
Cloud Run service and its domain mapping were deleted, so the hostname no
longer resolves. The public names stay importable so upgrading does not break
`from blockrun_llm import testnet_client`; calling them, or pointing any client
at the old URL, raises RetiredEndpointError naming the mainnet replacement
instead of surfacing a DNS error on the first request.
"""

import pytest

import blockrun_llm
from blockrun_llm import (
    AsyncLLMClient,
    ImageClient,
    LLMClient,
    RetiredEndpointError,
    async_testnet_client,
    testnet_client,
)
from blockrun_llm.types import BlockrunError
from blockrun_llm.validation import validate_api_url

# Any well-formed key: these tests never reach the network.
TEST_KEY = "0x" + "11" * 32
TESTNET_URL = "https://testnet.blockrun.ai/api"


@pytest.fixture(autouse=True)
def _wallet_rail(monkeypatch):
    # An API key in the environment would put the client on the account rail,
    # which never reads api_url; these tests are about the x402 gateway URL.
    monkeypatch.delenv("BLOCKRUN_API_KEY", raising=False)
    monkeypatch.delenv("BLOCKRUN_API_URL", raising=False)


def test_names_stay_importable():
    # Upgrading must not turn into an ImportError for existing callers.
    assert "testnet_client" in blockrun_llm.__all__
    assert "async_testnet_client" in blockrun_llm.__all__
    assert LLMClient.TESTNET_API_URL == TESTNET_URL
    assert AsyncLLMClient.TESTNET_API_URL == TESTNET_URL


def test_retired_error_is_an_sdk_error():
    assert issubclass(RetiredEndpointError, BlockrunError)


def test_testnet_client_raises():
    with pytest.raises(RetiredEndpointError, match="2026-10-02") as exc:
        testnet_client()
    message = str(exc.value)
    assert "testnet_client()" in message
    assert "LLMClient()" in message


def test_testnet_client_raises_with_arguments():
    # The old signature still binds, so callers get the retirement error, not
    # a TypeError about unexpected arguments.
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        testnet_client(private_key=TEST_KEY, timeout=30)


def test_async_testnet_client_raises_at_call():
    # A plain function, so it raises whether the caller awaits it,
    # `async with`s it or just calls it.
    with pytest.raises(RetiredEndpointError, match="2026-10-02") as exc:
        async_testnet_client(TEST_KEY)
    message = str(exc.value)
    assert "async_testnet_client()" in message
    assert "AsyncLLMClient()" in message


@pytest.mark.asyncio
async def test_async_testnet_client_raises_when_awaited():
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        await async_testnet_client()


def test_message_points_at_mainnet_and_the_free_tier():
    with pytest.raises(RetiredEndpointError) as exc:
        testnet_client()
    message = str(exc.value)
    assert "https://blockrun.ai/api" in message
    assert 'routing_profile="free"' in message


@pytest.mark.parametrize("cls", [LLMClient, AsyncLLMClient])
def test_client_refuses_the_testnet_url(cls):
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        cls(private_key=TEST_KEY, api_url=TESTNET_URL)


@pytest.mark.parametrize("cls", [LLMClient, AsyncLLMClient])
def test_client_refuses_the_deprecated_constant(cls):
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        cls(private_key=TEST_KEY, api_url=cls.TESTNET_API_URL)


def test_client_refuses_the_testnet_url_from_env(monkeypatch):
    monkeypatch.setenv("BLOCKRUN_API_URL", TESTNET_URL)
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        LLMClient(private_key=TEST_KEY)


def test_other_clients_refuse_it_too():
    # The check lives in validate_api_url, so every client that validates its
    # gateway URL refuses the retired host the same way.
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        ImageClient(private_key=TEST_KEY, api_url=TESTNET_URL)


@pytest.mark.parametrize(
    "url",
    [
        TESTNET_URL,
        "https://testnet.blockrun.ai",
        "https://TESTNET.blockrun.ai/api/",
        # Retirement wins over the HTTPS complaint: the fix is the host.
        "http://testnet.blockrun.ai/api",
    ],
)
def test_validate_api_url_refuses_the_testnet_host(url):
    with pytest.raises(RetiredEndpointError, match="2026-10-02"):
        validate_api_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://blockrun.ai/api",
        "https://sol.blockrun.ai/api",
        "https://arc.blockrun.ai/api",
        "http://localhost:3000",
        # Only the retired host is refused, not anything containing "testnet".
        "https://testnet.example.com/api",
    ],
)
def test_validate_api_url_accepts_live_gateways(url):
    validate_api_url(url)


def test_mainnet_client_is_not_testnet():
    client = LLMClient(private_key=TEST_KEY)
    try:
        assert client.api_url == "https://blockrun.ai/api"
        assert client.is_testnet() is False
    finally:
        client.close()
