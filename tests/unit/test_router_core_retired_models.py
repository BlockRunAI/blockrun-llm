"""
Provider retirements the gateways answer with a REDIRECT, and the 2026-11-27
generation refresh.

1:1 port of upstream ``src/retired-models.test.ts`` at ``cc1b561``.

A redirect is silent by design: the gateway rewrites the model id before it
prices or routes, so a retired id left in a chain never errors — the router
reports one model while another answers, and the host prices the decision at a
rate the gateway no longer charges. These tests keep every retired id out of
everything the router can return: the configured chains, the affinity/evidence
pools, and the verified-tool fallbacks (the last two are only observable
through ``route``, so the corpus below is walked across every profile and
request shape).
"""

from __future__ import annotations

import pytest

from blockrun_llm.router_core import (
    DEFAULT_MODEL_CAPABILITIES,
    DEFAULT_ROUTING_CONFIG,
    route,
)

#: Retired id -> the successor the gateways redirect it to.
REDIRECTED = {
    # 2026-11-24 (owner-approved).
    "openai/o1": "openai/gpt-5.4-mini",
    "openai/o1-mini": "openai/gpt-5.4-mini",
    "openai/o3-mini": "openai/gpt-5.4-mini",
    "openai/o4-mini": "openai/gpt-5.4-mini",
    "google/gemini-3.5-flash": "google/gemini-3.6-flash",
    # 2026-12-01: Google retires Gemini 2.5.
    "google/gemini-2.5-flash": "google/gemini-3.5-flash-lite",
    "google/gemini-2.5-pro": "google/gemini-3.8-flash",
    # 2026-12-11: OpenAI shuts down o3 and gpt-5-mini. (gpt-5-nano too, but the
    # gateways keep serving it from Azure until 2027-02-09: not a redirect.)
    "openai/o3": "openai/gpt-5.4-mini",
    "openai/gpt-5-mini": "openai/gpt-5.6-luna",
    # 2026-12-11: no provider serves MiMo V2.5 or V2.5 Pro (blockrun CAT-025b).
    "xiaomi/mimo-v2.5": "deepseek/deepseek-v4.1-flash",
    "xiaomi/mimo-v2.5-pro": "deepseek/deepseek-v4.1-flash",
}

TIER_SETS = ("tiers", "eco_tiers", "premium_tiers", "agentic_tiers")


def _chains() -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    for tier_set in TIER_SETS:
        tiers = DEFAULT_ROUTING_CONFIG.get(tier_set)
        if not tiers:
            continue
        for tier, config in tiers.items():
            out.append((f"{tier_set}.{tier}", [config["primary"], *config["fallback"]]))
    return out


# Retired ids are priced too: a host whose catalog is stale (or that keeps a
# static fallback list) still hands the router a price for them, and the
# router must keep them out on its own rather than rely on the host's map.
PRICING = {
    model: {"input_price": 1, "output_price": 3}
    for model in [*DEFAULT_MODEL_CAPABILITIES, *REDIRECTED]
}

PROMPTS = [
    "What is the capital of France?",
    "Write a Python function that checks if a string is a valid IPv4 address.",
    "Prove that the sum of two odd integers is even, step by step.",
    "Una caja tiene 12 libros. Hay 4 cajas. ¿Cuántos libros hay en total?",
    "Which of the following is NOT a prime? (a) 17 (b) 21 (c) 23. Answer with the letter only.",
    "Cancel order B-42 and book the 9am flight to SFO.",
    "What's the weather in Tokyo, Paris, and New York?",
    "Extract all email addresses from this text as JSON: bob@x.com",
    "帮我提取这段文字中的所有邮箱，输出 JSON：bob@x.com",
    "Investigate why the checkout p95 regressed. Check the CDN config, the gateway logs and the slow query log.",
    "debug: TypeError: Cannot read properties of undefined (reading 'map')",
    "Summarize this contract: " + "lorem ipsum " * 400,
    "Design a multi-tenant billing system: data model, service boundaries, failure modes and a migration plan.",
]

SHAPES: list[dict] = [
    {},
    {
        "has_tools": True,
        "requires_tools": True,
        "tool_count": 4,
        "tool_names": ["cancel_order", "book_flight", "search_flights", "get_user"],
    },
    {"has_vision": True},
    {"requires_structured_output": True},
    {
        "has_tools": True,
        "requires_tools": False,
        "tool_count": 12,
        "tool_names": ["read_file", "write_file", "run_shell", "search_code"],
    },
]

PROFILES = (None, "eco", "auto", "premium")


def _options(profile, **extra) -> dict:
    options = {"config": DEFAULT_ROUTING_CONFIG, "model_pricing": PRICING, **extra}
    if profile is not None:
        options["routing_profile"] = profile
    return options


def _returned(decision) -> list[str]:
    return [decision["model"], *(decision.get("candidates") or [])]


class TestRetiredModels:
    def test_no_configured_chain_names_a_retired_id(self):
        for name, models in _chains():
            for model in models:
                assert (
                    model not in REDIRECTED
                ), f"{name} names {model}, redirected to {REDIRECTED[model]}"

    def test_no_configured_chain_names_gpt_5_nano(self):
        # Hidden, Azure-only until its 2027-02-09 retirement.
        for name, models in _chains():
            assert "openai/gpt-5-nano" not in models, name

    def test_no_chain_lists_a_model_twice(self):
        # A successor written in place must not duplicate a rung.
        for name, models in _chains():
            assert len(set(models)) == len(models), f"{name}: {', '.join(models)}"

    @pytest.mark.parametrize("profile", PROFILES)
    def test_route_never_returns_a_retired_id(self, profile):
        for i, prompt in enumerate(PROMPTS):
            decision = route(prompt, None, 1024, _options(profile, **SHAPES[i % len(SHAPES)]))
            for model in _returned(decision):
                assert model not in REDIRECTED, f"{profile or 'default'} #{i} returned {model}"

    @pytest.mark.parametrize("profile", PROFILES)
    def test_route_never_returns_a_retired_id_on_a_web_research_turn(self, profile):
        # The web-research fallback order is a separate list in portfolio.py
        # that the corpus above never reaches: it needs web tools and a
        # research prompt.
        for prompt in (
            "Research the following clues across multiple public sources and identify the country.",
            "Search the official documentation for the current API timeout setting.",
        ):
            decision = route(
                prompt,
                None,
                2048,
                _options(
                    profile,
                    has_tools=True,
                    requires_tools=True,
                    tool_count=2,
                    tool_names=["web_search", "web_fetch"],
                ),
            )
            assert "deepWebResearch=" in decision["reasoning"]
            for model in _returned(decision):
                assert (
                    model not in REDIRECTED
                ), f"{profile or 'default'} web research returned {model}"

    def test_every_successor_has_capability_evidence(self):
        for successor in set(REDIRECTED.values()):
            assert successor in DEFAULT_MODEL_CAPABILITIES, successor
            assert DEFAULT_MODEL_CAPABILITIES[successor]["supports_tools"] is True, successor


#: The 2026-11-27 generation refresh. These ids are NOT retired — each still
#: answers on both gateways — so they may keep calibrated affinity values and
#: evidence-pool entries in portfolio.py (that is where a measurement lives).
#: What they may not do is reappear as a configured rung: the chains name the
#: newer model of the same family at the same or a lower price.
SUPERSEDED = {
    "anthropic/claude-fable-5": "anthropic/claude-opus-5.5",
    "anthropic/claude-opus-4.8": "anthropic/claude-opus-5.5",
    "anthropic/claude-opus-4.7": "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-4.6": "anthropic/claude-sonnet-5.5",
    "xai/grok-4.5": "xai/grok-4.7",
    "openai/gpt-5.5": "openai/gpt-6.2-sol",
    "openai/gpt-5.4": "openai/gpt-6.2-sol",
    "openai/gpt-5.4-nano": "openai/gpt-6-luna",
    # 2026-12-06: same rule, one family. Haiku 5.5 is $0.10/$0.50 against 4.5's
    # $1/$5 (its >100K step, $0.50/$2.50, is still half 4.5's flat rate).
    "anthropic/claude-haiku-4.5": "anthropic/claude-haiku-5.5",
}


class TestSupersededModels:
    def test_no_configured_chain_names_a_superseded_id(self):
        for name, models in _chains():
            for model in models:
                assert model not in SUPERSEDED, f"{name} names {model}; use {SUPERSEDED[model]}"

    def test_every_successor_is_tool_verified(self):
        for successor in set(SUPERSEDED.values()):
            capabilities = DEFAULT_MODEL_CAPABILITIES.get(successor)
            assert capabilities is not None, successor
            assert capabilities["supports_tools"] is True, successor

    def test_premium_complex_is_led_by_opus_5_5_not_a_base_only_fable(self):
        assert (
            DEFAULT_ROUTING_CONFIG["premium_tiers"]["COMPLEX"]["primary"]
            == "anthropic/claude-opus-5.5"
        )
        for name, models in _chains():
            assert "anthropic/claude-fable-5.2" not in models, name
