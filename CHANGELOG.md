# Changelog

All notable changes to blockrun-llm will be documented in this file.

## 1.26.4 — 2026-12-13

### Changed
- **Router Core re-synced to upstream `75b5563`.** GPT-6.3 Astra's tool
  support now rests on a gateway probe row instead of a hand-written override:
  the funded probe on 2026-12-13 returned three completions with no errors and
  a well-formed tool call. Its capability entry is unchanged (1,050,000
  context, 128,000 output, tools, vision); only the override note is gone. It
  also gets its first live performance profile (12.6 s median latency,
  63.87 output tokens/s, 0 errors over 3 samples), a weak speed and
  reliability prior for the router, not a provider SLA. Every routed primary
  is unchanged, and all 88 cross-language snapshot decisions match the
  TypeScript engine.

## 1.26.3 — 2026-12-12

### Changed
- **Router Core re-synced to upstream `ccd2d00`.** `SmartChat` routing now
  offers `openai/gpt-6.3-astra` as the Astra rung of the tool-turn fallbacks,
  in place of `openai/gpt-6.2-astra`: same $8/$40, same request contract, and
  tool calls verified on `/v1/responses`. GPT-6.2 Astra stays served; it is
  just no longer listed there. GPT-6.3 Astra joins the capability table
  (1,050,000 context, 128,000 output, tools, vision) and the README model
  list. Every routed primary is unchanged, and all 88 cross-language snapshot
  decisions match the TypeScript engine.

## 1.26.2 — 2026-12-11

### Fixed
- **Router Core re-synced to upstream `cc1b561`.** `SmartChat` routing no
  longer offers `xiaomi/mimo-v2.5` as a tool-turn fallback. No provider serves
  MiMo V2.5 or V2.5 Pro since 2026-12-11, and the gateways answer both with
  `deepseek/deepseek-v4.1-flash`, which was already in the list. Claude
  Haiku 5.5 replaces Haiku 4.5 in three fallback rungs ($0.10/$0.50 against
  $1/$5). Claude Sonnet 5.5 carries its own measured values in the tool-agent,
  parallel-call, GPQA and MGSM bands from the 2026-11-27 calibration. Every
  routed primary is unchanged, and all 88 cross-language snapshot decisions
  match the TypeScript engine.

## 1.26.1 — 2026-12-04

### Docs
- Music: `MusicClient.generate` and `SolanaLLMClient.music` (sync and async)
  document `elevenlabs/music-v2.5`, live on Base, Solana and the account
  rail (not Arc). It returns exactly `duration_seconds` (default 30) and is
  priced per second of it ($0.0025/s; Base adds its $0.001 fee); it takes no
  `lyrics` (the gateway answers 400 before any payment). The model id already
  passed through. `examples/sweep_all_media_models.py` sweeps it at 30
  seconds and prices it from the catalog's `per_second`.

## 1.26.0 — 2026-12-04

### Fixed
- **A stream that fails mid-answer raises `StreamError` instead of returning
  the error as text.** After the 200 goes out, the gateway reports a failure
  as one last SSE frame (`model: "error"`, and on Solana an OpenAI `error`
  object) followed by `[DONE]`. Every `chat_completion_stream`
  (`LLMClient`, `AsyncLLMClient`, `SolanaLLMClient`, `AsyncSolanaLLMClient`)
  yielded that frame as an ordinary chunk, so callers received
  `"...\n\n[Error: The upstream provider failed ...]"` as if the model had
  written it. Chunks before the failure are still yielded; then `StreamError`
  (an `APIError`, `status_code` 200) is raised with the gateway's `code`
  (`deadline`, `stall`, `rate_limited`, `upstream_error`, `upstream_rejected`,
  `settlement_failed`), `error_type`, `partial_content` and `cost_usd`. It
  never triggers `fallback_models`, so a failed paid stream is not paid for a
  second time on the next model. A paid stream is still written to
  `cost_log.jsonl`, now with `finish_reason: "error"` and the error, instead of
  the error text saved as the answer.

## 1.25.0 — 2026-12-03

### Added
- Music: `MusicClient.generate` and `SolanaLLMClient.music` (sync and async)
  take an optional `duration_seconds` (int, 5-240), sent as
  `duration_seconds` only when given. `google/lyria-3.5` follows it
  approximately; the clip is always 30s and MiniMax always ~3 min. A value
  outside 5-240, or not an int, raises `ValueError` before any request.

### Docs
- Music: `MusicClient.generate` and `SolanaLLMClient.music` document the two
  Google Lyria models now served on `/v1/audio/generations`:
  `google/lyria-3.5` and `google/lyria-3-clip` (always 30 seconds), next to
  `minimax/music-2.5+`, which stays the default. The model id already passed
  through. The stale `$0.1575/track` in the module
  docstring now points at https://blockrun.ai/pricing.
  `examples/sweep_all_media_models.py` sweeps both Lyria models.

## 1.24.4 — 2026-12-02

### Fixed
- **An authorization is valid for at most an hour.** `create_payment_payload`
  made a payment valid until now + the 402's `maxTimeoutSeconds`, with no
  ceiling, so one altered response could produce a payment that settles months
  later. Anything over 3600 seconds (`x402.MAX_AUTHORIZATION_SECONDS`), or a
  value it cannot read, is now refused before signing; the `upto` permit
  deadline has the same ceiling. BlockRun asks for 300 seconds (600 for media
  jobs).
- **`max_cost_per_call` on every client that pays.** The 13 standalone clients
  (`ImageClient`, `VideoClient`, `MusicClient`, `SpeechClient`, `VoiceClient`,
  `SearchClient`, `SurfClient`, `PriceClient`, `RpcClient`, `PhoneClient`,
  `PortraitClient`, `RealFaceClient`, `AnthropicClient`) signed any amount a
  402 named. Each now takes `max_cost_per_call` (or `BLOCKRUN_MAX_COST_PER_CALL`)
  and refuses an over-limit quote with `SpendLimitError` before signing. The
  check lives in `create_payment_payload`, which every EVM payment in the SDK
  goes through for an exact payment; a guard test fails if a signing call
  omits it. **If you already set `BLOCKRUN_MAX_COST_PER_CALL` for `LLMClient`,
  it now caps these clients too**, so media quotes above it are refused. On
  `AnthropicClient` the refusal arrives as `anthropic.APIConnectionError` with
  the `SpendLimitError` as its `__cause__` (the anthropic SDK wraps transport
  errors).
- **A video poll re-sign must match the submit's amount and payee.** A
  poll-time 402 asking for different terms is refused, and the error keeps the
  job id and `poll_url`, since the submit was already paid.
- **A NaN `max_cost_per_call` is refused** instead of silently disabling the
  limit (NaN compares false to every amount).
- **A Solana media job's polls sign at most 8 payments.** When the gateway
  refused the poll ownership proof, `SolanaLLMClient` / `AsyncSolanaLLMClient`
  switched the job to payment polling for good and signed a fresh SPL transfer
  of the submit's challenge every 25 seconds until the deadline, with no count:
  about 36 for a 900-second video budget, about 12 for a 300-second image or
  music budget. Each one is a complete transfer the gateway could settle; only
  its promise to verify, not settle, a pending poll's payment stood in the way.
  Now (the rule the Go and TS SDKs follow):
  - every payment signed on a job's polls counts against
    `MAX_POLL_SIGNATURES_PER_JOB` (8): the fallback payment, the keep-fresh
    re-signs, the re-signs answering a refused payment poll, and the
    payment(s) that settle a finished clip. A video holds one back for that
    last payment, so a finished clip is never left unpaid because the cap was
    spent; an image or track was paid at submit, has no such payment, and may
    use all 8 to collect its result;
  - paid polls are spread over the time left, at least
    `max(MEDIA_RESIGN_FRESH_SECONDS, budget / 8)` apart, with the last kept for
    the budget's final poll (deadline minus the poll interval), so a job that
    finishes just before the deadline is still collected; the free proof is
    retried between them, and a proof that is answered again ends the paid
    polling;
  - every poll payment is pinned to the submit's amount and payee (the
    fallback and keep-fresh re-signs were not checked before);
  - proofs are dated on the gateway's clock, read from the `Date` header of the
    submit and of every answer (`poll_auth.PollClock`; offsets under 60 seconds
    are ignored, and payment timestamps are never touched), so a local clock
    that is minutes off no longer pushes a job onto paid polling. A refusal
    whose `Date` moves the clock re-sends the proof at once;
  - once the cap is spent the client keeps sending free proofs until the
    deadline, then fails with the job id, `poll_url` and the exact steps to
    fetch the job by hand, also in the error's `response` as `job_id` and
    `resume`: the proof (`poll_auth.poll_resume_steps`), or, when the gateway
    refused the proof for this job, a payment poll for the submit's exact
    terms (`poll_auth.payment_poll_resume_steps`);
  - a paid video poll whose answer is lost in transit may have settled the
    clip: the error is now tagged as possibly charged, so no fallback buys the
    job again.
  A signer that exposes no keypair (polled by payment throughout) gets the same
  cap and schedule, and no longer sends a payment older than
  `MEDIA_RESIGN_FRESH_SECONDS`: it waits for the next re-sign instead.

Reported in an outside threat model (source review).

## 1.24.3 — 2026-12-01

### Fixed
- **`max_cost_per_call` caps what is signed, on every paid path.** A 402 can
  carry its requirements in the body next to a `price` field, and the
  signature reads only the accept's `amount`. The sync raw POST and GET paths
  (`search`, `exa*`, `pm*`, `decisions`, `defillama`, `modal`, …) compared the
  limit to `price` whenever one was present, so a body quoting $0.001 over an
  accept for $10 passed a $1 limit and signed $10. They now cap on the larger
  of the two, and book the signed amount in `get_spending()`.
- **`AsyncLLMClient` raw POST and GET paths enforce `max_cost_per_call`.**
  They checked no limit at all. (The async client keeps no session total, as
  before.)
- **An unreadable 402 amount is refused, not read as $0.** The chat path
  turned an `amount` it could not parse into $0, which passed any limit, and
  then signed the raw value. It now raises `PaymentError` before signing.

Reported in an outside threat model (source review).

## 1.24.2 — 2026-11-28

### Removed
- **The BlockRun testnet is gone.** `testnet.blockrun.ai` (Base Sepolia,
  chain 84532) was retired on 2026-10-02 and no longer resolves, so the SDK
  stops offering it. Nothing is removed from the import surface:
  - `testnet_client()` and `async_testnet_client()` stay importable and in
    `__all__`, but calling them raises `RetiredEndpointError` naming the
    retirement date and the replacement, `LLMClient()` / `AsyncLLMClient()`
    on Base mainnet. `async_testnet_client()` is now a plain function, so it
    raises at the call whether or not the result is awaited.
  - `validate_api_url()` refuses the `testnet.blockrun.ai` host with the same
    error, so `LLMClient(api_url="https://testnet.blockrun.ai/api")`,
    `BLOCKRUN_API_URL` set to it, and every other client fail at construction
    instead of with a DNS error on the first request.
  - `LLMClient.TESTNET_API_URL` / `AsyncLLMClient.TESTNET_API_URL` are kept as
    deprecated attributes; `is_testnet()` is kept and always returns `False`.
    `get_balance()` always reads Base mainnet, and a 402 without a `network`
    defaults to `eip155:8453`.
  - Base Sepolia stays in the x402 chain table (`EVM_NETWORKS`), so the signer
    can still pay a 402 from any other server that names it.
  - For development without spending USDC, use the free models
    (`routing_profile="free"`): they settle $0, so an unfunded wallet works.

### Docs
- README: the "Testnet Usage" section, the testnet model table and the Base
  Testnet row of the chains table are replaced by a short "Testnet (retired)"
  note with the one-line migration. The API-key section no longer mentions a
  `get_balance_testnet()` helper the SDK never had.
- llama-index-llms-blockrun: the `api_url` example is now Circle Arc
  (`https://arc.blockrun.ai/api`) instead of the retired testnet.

## 1.24.1 — 2026-11-27

### Changed
- **`router_core` re-synced to upstream `@blockrun/router-core` `92f77ec`**
  (was `53fe783`), a funded re-probe of the models that had no tool-call
  evidence. No routing decision moves: all 88 cross-language snapshot
  decisions are unchanged and still match the TypeScript engine.
  - Mistral Large 4, Qwen 3.8 Max, Qwen 3.8 Flash, Hunyuan 4 Preview and the
    newly listed GPT-6.1 Terra returned a well-formed tool call, so the
    capability snapshot marks them tool-capable. None of them is in a chain
    or the tool-call rescue list; they serve a tool-required turn only when a
    caller pins them or a host's evidence pool reaches them.
  - `poolside/laguna-s-2.1` answered 500 after payment on both probe runs, so
    it stays out of tool-required routes. Plain chat to it is unchanged.
  - The capability snapshot is synced to the 2026-11-28 catalog (93 text
    models), and model performance profiles are refreshed from upstream
    (five new profiles).
  - `scripts/port_router_core_capabilities.py` regenerates
    `model_capabilities.py` from a router-core checkout (`--router-core
    <path> --ref <sha>`) or a copy of `model-capabilities.ts`; `--check`
    verifies the committed file. Run on `92f77ec` it reproduces the committed
    file byte for byte, and on `53fe783` it reproduces the 1.24.0 port.

### Docs
- README model list matches the 2026-11-28 catalogs: adds GPT-6.2 Astra,
  GPT-6.1 Terra, Gemini 4 Neon and Hydrogen, and a "Listed on Solana only"
  table (Meta Muse Wonder 1.0 and Spark 1.3, Reflection Beam 1.0); marks
  Laguna S 2.1 as not for tool calls.

## 1.24.0 — 2026-11-27

### Changed
- **`router_core` re-synced to upstream `@blockrun/router-core` `53fe783`**
  (was `273c2af`). All 88 cross-language snapshot decisions match the
  TypeScript engine, model and tier included.
  - **Retired model ids are routed to their successors.** The gateways
    silently redirect a retired id to another model, so a stale id in a chain
    meant the router named one model while another answered and was billed.
    Every chain now names the model that actually answers:
    `gemini-3.5-flash` → `gemini-3.6-flash`, `gemini-2.5-flash` →
    `gemini-3.5-flash-lite`, `gemini-2.5-pro` → `gemini-3.8-flash`,
    `o4-mini` and `o3` → `gpt-5.4-mini`, `gpt-5-mini` → `gpt-5.6-luna`. Where
    the successor already sat in the same chain, the duplicate rung is
    dropped, so the order of models served is unchanged. The SIMPLE primary is
    now `gemini-3.5-flash-lite`, which has no vision, so a SIMPLE image turn
    falls through to the next vision-capable rung. `gpt-5-nano` is still
    served (until 2027-02-09) and stays out of every chain.
  - **Generation refresh.** Fallback rungs and uncalibrated primaries move to
    the same family's newer, same-or-cheaper, tool-verified model:
    `claude-sonnet-4.6` → `claude-sonnet-5.5`, `grok-4.5` → `grok-4.7`,
    `gpt-5.4-nano` → `gpt-6-luna`, `gpt-5.5` + `gpt-5.4` → one `gpt-6.2-sol`
    rung, `claude-opus-4.8` / `4.7` → `claude-opus-5.5` (with `claude-opus-5`
    behind it), and the Kimi slot `kimi-k3` → `kimi-k3.1-pro`. Primaries with
    measured evidence (Claude Sonnet 5, GPT-4o Mini, Gemini 3.1 Pro) are
    unchanged.
  - **Premium COMPLEX is now led by Claude Opus 5.5** ($4/$20) instead of
    Claude Fable 5 ($10/$50). Fable 5.2 is served on Base only, so it is in no
    chain.
  - Task-affinity values follow the renamed models. Values measured on the
    retired model are carried to its successor and marked as carried, not
    re-measured. Kimi K3.1 Pro's math band was measured against K3 on 50 MGSM
    rows and sits at 0.88 (K3 was 0.9).
  - The tool-call rescue list adds the Gemini 4 line (Argon, Carbon, Hydrogen,
    Neon), GPT-6.2 Sol and Astra, and GPT-5.6 Luna Pro, and drops
    `gpt-6-sol`, `gpt-6.1-sol` and `gpt-6-astra`.
  - The capability snapshot is synced to the 2026-11-27 catalog: newly
    tool-verified models are marked tool-capable, and `kimi-k3`, `o1`,
    `o3-mini`, `o4-mini` and `cohere/north-mini-code` leave the snapshot.
    Model performance profiles are refreshed from upstream.

### Fixed
- **Routing `cost_estimate` includes the platform fee.** blockrun.ai and
  sol.blockrun.ai charge per-token paid chat its list rates times
  `1 + platform_fee_percent / 100`, published on each `/v1/models` chat row
  (inside `pricing`, and at the row's top level on blockrun.ai). The estimate
  now reads that field (`pricing` first, then the top level) instead of a
  hardcoded server margin, so it is 0 on gateways that do not send it (older
  gateways, enterprise). Free, flat, media and Decisions rows never pay it.
  The real charge is still the gateway's 402 quote, and the spend limits still
  check that quote.

## 1.23.1 — 2026-11-18

### Fixed
- **`decisions()` with `model="gemini-decision-1"`** now raises `ValueError`
  before sending when a choice or a score level has no `description` string.
  Gemini Decision 1 needs one on every item (an empty string is fine); the
  gateway refused the request with a 400 before payment, so nothing was ever
  charged, but the call failed with a less helpful message. `gpt-6-luna` is
  unchanged. The README and docstring examples now give every choice a
  `description`, so they work on both models.
- **Docs: a `score` answer can be fractional.** It is the probability-weighted
  position on the rubric; Gemini Decision 1 spreads probability across levels
  (1.43 on the README example) where luna answered 1. The README comment said
  "index on the rubric".

## 1.23.0 — 2026-11-16

### Added
- **`decisions()`: typed judgments** on `LLMClient`, `AsyncLLMClient`,
  `SolanaLLMClient` and `AsyncSolanaLLMClient` (`POST /v1/decisions`, OpenAI
  Decisions-compatible, `gpt-6-luna`): `predicate` / `choice` / `score`
  questions get one typed answer each (`DecisionsResponse`). Works with an API
  key and with x402 on Base, Arc and Solana; only input tokens are billed
  (live: $0.001045 on Solana for two questions). A malformed request raises
  `ValueError` before anything is sent. Never served from the local cache.

### Fixed
- **Search on a non-xAI model is refused before sending.** `search=True`,
  `search_parameters` (other than `mode: "off"`) or an `x_search` /
  `web_search` tool on a non-`xai/*` model (or fallback) raised a paid-path
  400 `SEARCH_UNSUPPORTED` from the gateway; it now raises `ValueError` with
  nothing sent. The `chat()` / `chat_completion()` docstring examples used
  `openai/gpt-5.2` with `search=True` and now use `xai/grok-4.7`.
- **`smart_chat_completion(..., search=True)` stays on `xai/*`.** The routed
  chain is narrowed to its `xai/*` candidates; when it has none, it falls back
  to the catalog's search-capable xAI models, cheapest first (`premium`: most
  capable first), as the TypeScript SDK does. `routing_profile="free"` with
  search raises `ValueError` (no free model serves search).
- `SurfClient`'s deprecation warning pointed at `LLMClient.price`, which does
  not exist; it now names `PriceClient`, `LLMClient.pm` and
  `LLMClient.defi` / `LLMClient.dex`.

### Docs
- **README model tables re-synced with the live catalog** (`GET /v1/models`,
  2026-11-15). Added `anthropic/claude-fable-5.2`, `google/gemini-4-carbon`,
  `moonshot/kimi-k3.1-pro` (replaces `kimi-k3`, which is hidden but still
  callable), `deepseek/deepseek-v4.1-flash`, `openai/gpt-6.1-sol`,
  `qwen/qwen3.8-max`, `mistral/mistral-large-4`, `tencent/hy4-preview`,
  `poolside/laguna-s-2.1` and the free `nvidia/minimax-m3.1-flash`. Removed the
  retired `openai/gpt-4.1-nano` and `openai/dall-e-3`; added the image models
  the catalog lists (`gpt-image-2.5-flare` / `-sunburst`, `nano-banana-2`,
  `grok-imagine-image-2.0`, `seedream-5-pro`).
- **Free tier:** the README names the free models worth pinning and says not
  to pin `nvidia/llama-3.2-11b-vision`, `nvidia/nemotron-3-super-120b`,
  `cohere/north-mini-code` or `nvidia/muse-glimmer-30b`, which the gateway now
  serves with a different model. The `free` routing-profile row lists the
  models `routing_profile="free"` actually routes across.
- **Market data:** `PriceClient` docs no longer say Pyth or realtime. Crypto,
  FX and commodity price, history and lists are free daily closes (Chainlink /
  Backpack, `realtime: false`). Equity price and history answer 501 on both
  gateways, which `PriceClient` raises as `APIError` with `status_code == 501`;
  stock symbol lists still work.
- **Surf:** the README section now says `/v1/surf/*` is retired (410) and
  `SurfClient` is deprecated, and points to the replacements.
- **Live Search:** the `search=True` example used `openai/gpt-5.2`, which the
  gateway refuses with 400 `SEARCH_UNSUPPORTED`; it now uses `xai/grok-4.7`.
- Dropped per-call prices the live 402 quotes no longer match (Live Search,
  `SearchClient`, Predexon tiers, sound effects, the paid DeepSeek V4 Pro rate,
  the FAQ's paid-model floor) and the unverifiable testnet prices; corrected
  the Modal sandbox pricing to match the gateway. The FAQ no longer says the
  SDK takes no API keys.

## 1.22.3 — 2026-11-14

### Fixed
- **A Solana paid call that answered 5xx is never paid for twice.**
  sol.blockrun.ai settles in parallel with the upstream call, so a request can
  be charged and still answer 502/503. The paid leg re-sends the same signed
  payment once on a 5xx (one signature settles at most once, so that resend is
  safe), and the gateway, still holding that payment's nonce, refuses the
  resend with a bare `402 PAYMENT_REPLAY`. The whole-request retry read that
  as a concurrent nonce collision and signed a new payment, which settled too:
  two charges for one call. Reproduced against a fake gateway on every retry
  loop (chat, streaming chat, raw POST, raw GET; sync and async). Now any 402
  that refuses a resend after a 5xx raises without signing again, carries the
  first attempt's status, gateway request id
  (`x-blockrun-gateway-request-id`) and receipt under
  `exc.response["prior_attempt"]`, and says the first attempt may have been
  charged. A 5xx that itself reports the payment (`payment_status` other than
  `not_charged`, a `tx_hash`, `CHARGED_UPSTREAM_FAILED`, or a receipt header)
  is raised as is instead of resent, so its receipt reaches the caller. Kept:
  the same-signature resend after a 5xx the gateway never charged, and the
  re-sign after a `payment_status: "not_charged"` 5xx or a replay with no 5xx
  before it.
- **Media poll re-signs use a fresh blockhash again.** sol quotes
  `recentBlockhash` on every 402, and since 1.22.1 (`x402>=2.17`) a signer
  signs on a quote, so re-signing a video's submit challenge to keep the
  payment fresh produced the same aging hash every time. Poll re-signs now drop
  the quote first and sign on the latest blockhash; amount and recipient are
  unchanged.
- `AsyncSolanaLLMClient` streaming raised `TypeError` instead of the
  gateway's `APIError` on every stream error (the sync class's static
  `_raise_stream_error` was aliased unwrapped).
- The old-`x402` warning now says `pip install -U 'blockrun-llm[solana]'`.
  The previous `pip install -U 'x402[svm]>=2.17.0'` resolved x402 without this
  package's `solana<0.40` pin and could leave an incompatible x402/solders/solana
  mix.

## 1.22.2 — 2026-11-13

### Fixed
- **Paid calls with side effects or live state are never served from the
  local cache.** An endpoint missing from `cache.DEFAULT_TTL` used to be
  cached for an hour, so a second identical Modal `exec` returned the first
  run's output without calling the gateway, and `create`, `status` and
  `terminate` did the same. 0x quotes, gasless submit and trade status, and the
  single-use onramp link were cached too. Unknown endpoints now default to no
  cache. Exa and DefiLlama, the read-only families that relied on the old
  default, are listed at their previous 1 hour. `/v1/modal/`, `/v1/zerox/` and
  `/v1/onramp/` are listed at 0. Applies to `LLMClient`, `AsyncLLMClient`,
  `SolanaLLMClient` and `AsyncSolanaLLMClient`. Every paid call is still
  archived and cost-logged.
- **Custom Solana RPC headers now reach the RPC.** With `rpc_headers` (or
  `SOLANA_RPC_API_KEY` / `SOLANA_RPC_HEADERS`), the header-carrying RPC client
  was registered only under legacy network names, while x402 2.x looks clients
  up by CAIP-2 id. Every mainnet payment therefore built a header-less client,
  and the mint lookup and blockhash fetch went out without the key. The client
  is now registered under the mainnet, devnet and testnet CAIP-2 ids too.

## 1.22.1 — 2026-11-13

### Fixed
- **Solana payments sign on the 402's quoted blockhash.** The `solana` extra
  now requires `x402[svm]>=2.17.0`, the first release whose SVM exact client
  signs on `extra.recentBlockhash` when a 402 quotes one, and fetches its own
  only when it does not. sol.blockrun.ai's Modal create 402 quotes a hash with
  `lastValidBlockHeight` and a `blockrunCreateProof`; the gateway refuses to
  create a sandbox for a payment on that hash with fewer than 100 blocks of
  validity left, instead of creating one and then failing settlement. A
  payment on a self-fetched hash skipped that check. `accepted.extra` is
  echoed unchanged, proof included; amount and recipient are unchanged.
- A Solana client built on an older installed `x402` (one an upgrade without
  the `[solana]` extra leaves in place) logs a one-time warning naming the
  upgrade.

## 1.22.0 — 2026-11-12

### Docs
- **Seedance synced audio defaults on for every input.** `generate_audio`
  docstrings: the gateway now turns synced audio on by default for every
  Seedance input (text, image, first/last frame, reference image, video or
  audio, RealFace), not only text-to-video. Pass `generate_audio=False` to turn
  it off. The price does not depend on it.

### Fixed
- **`PAYMENT_REPLAY` is its own error, not "check your wallet balance".** When
  the gateway refuses a payment as already used (`code: "PAYMENT_REPLAY"`),
  every paid call (chat, search, image, music, video, speech, voice, phone,
  price, RPC, portrait, RealFace) now raises `PaymentReplayError`, a
  `PaymentError` subclass exported with the `PAYMENT_REPLAY` constant. It
  carries the gateway's `message`/`details` and any `poll_url`, `job_id`,
  `recoverable`, `wallet_auth` and `payer` verbatim, and the SDK signs nothing
  new for it: the earlier request may already have been charged, and a fresh
  authorization for the same request can charge twice. A video poll that gets
  `PAYMENT_REPLAY` no longer treats it as an expired signature and re-signs.
  All of this goes through one helper, `validation.build_payment_rejected_error`.
- **Other refused payments say what the gateway said.** A non-replay 402 (for
  example `PAYMENT_MALFORMED`) now raises with the gateway's own reason
  instead of asserting a balance problem.
- The Solana client still re-signs sol.blockrun.ai's bare `PAYMENT_REPLAY`
  ("Sign a new payment for each request", a concurrent nonce collision), but
  never one that names the earlier request's result.

Not yet: answering a `wallet_auth` challenge automatically (sign it once with
the paying wallet and resend). Until then, use `PaymentReplayError.wallet_auth`.

## 1.21.7 — 2026-11-09

### Docs
- **Sandbox create pricing in docstrings matches the gateway.** `modal()` and
  `modal_sandbox_create` (sync and async, both clients) said a flat
  $0.01 CPU / $0.05 GPU. Only a small sandbox (up to 300 s, 1 CPU, 1024 MB) is
  flat: $0.01 CPU or $0.05-$0.40 GPU. Anything larger or longer is billed
  hourly for the requested lifetime, upfront. The 402 quote is the exact
  price. No behaviour change.
- README brand numbers re-synced from blockrun.ai.

## 1.21.6 — 2026-11-08

### Fixed
- **The free tier's vision rung really sees images again.**
  `nvidia/llama-3.2-11b-vision` (no longer listed) and `cohere/north-mini-code`
  (listed `available: false`) still answered 200, but the gateway served them
  with another model, so a free image turn went to a model nobody chose.
  `routing_profile="free"` now uses `nvidia/nemotron-3.5-bolt` for vision (it
  named a solid-color image correctly 9/9 on both Base and Solana) and
  `nvidia/nemotron-3-ultra-550b` (1M context) for the old north-mini-code
  slots. `poolside/laguna-xs-2.1` moves to the last rung because Solana
  substitutes it. Every rung was checked on both gateways by reading back the
  reply's `model` field.
- **`router_core` re-synced to upstream `@blockrun/router-core` `273c2af`**
  (was `8773a99`), which includes the 2026-11 router audit. All 88
  cross-language snapshot decisions match the TypeScript engine.
  - Chinese debug, refactor, extraction and proof prompts are no longer
    classified as chat. Japanese prompts no longer get the Mandarin
    extraction band.
  - With tools attached, a bare language name ("java coffee prices online")
    is no longer routed to the code-agent pool.
  - Tool-name verbs, airline reservation ids and the multi-step signal no
    longer fire on look-alike text ("add" in "address", "CANCEL", a sentence
    ending in a number). Full-width `？` now counts as a question.
  - An unpriced candidate no longer outranks priced ones on cost. NaN prices
    and malformed `model_performance` entries no longer leak NaN into costs
    or the ranking. `calculate_model_cost` reports no savings for an
    unpriced model.
  - A one-character or non-numeric `prompt_truncation_chars` no longer makes
    the router scan the whole prompt.
- Capability snapshot synced to the 2026-11-08 catalog. `moonshot/kimi-k3`,
  which is still routed and served, is retained. DeepSeek chat, reasoner and
  V4.1 Flash stay text-only until an image probe confirms the catalog's new
  vision tag.

## 1.21.5 — 2026-11-07

### Fixed
- **Seedance reference media and seedance-2.5 first-and-last frame are sent on the
  wallet rails again.** Both gateways have quoted them since 2026-10-25 (blockrun
  #880, blockrun-sol #501/#502), but `validate_video_request` still refused them
  locally, so `VideoClient.generate` and `SolanaLLMClient.video` raised on
  requests the gateway would serve. Reference audio with no image or video
  reference is still refused, as the gateway does.
- `SearchClient.search` docs: the default sources are the gateway's `["web"]`,
  not `["x", "web"]`, and `x` is refused on blockrun.ai.

### Deprecated
- `SurfClient` warns on construction: the gateway has answered `410
  endpoint_retired` since 2026-09-06.

## 1.21.4 — 2026-11-07

- A failed job or request now keeps `payment_status`, `tx_hash` and `payment_note` on
  `APIError.response`, and a failed job's message says whether the payment settled.
  A paid job can still fail, and the error said nothing about the money, so a caller
  could pay for it again.

## 1.21.3 — 2026-10-27

Also the first PyPI release of the 1.21.2 change below (1.21.2 was never
published).

### Fixed
- **A skip marker never hides a real charge.** A response that names a skipped
  settlement (`X-Settlement-Skipped` / `X-Payment-Waived`) but also proves the
  payment settled (a `PAYMENT-RESPONSE` that did not fail and names a
  transaction or a positive `amount` / `extra.chargedAmount`, or an
  `X-Payment-Receipt` hash) is booked as charged, and the conflict is written
  to stderr. The gateways never send both today (blockrun.ai's free-fallback
  receipt has an empty transaction and no amount), so today's skips still book
  $0. Ports @blockrun/llm 3.24.9 (TS #92).
- A marker value that says the opposite (`false`, `0`, `no`, `none`) is no
  longer read as a skip.

## 1.21.2 — 2026-10-27

### Fixed
- **A paid call the gateway served without settling now books $0.** The
  gateways answer some paid requests without moving money and say so on the
  200: `X-Settlement-Skipped` (`empty-result` on an empty sol `/v1/pm` result,
  `unexecuted` on an unexecuted sol `/v1/rpc` call, `free-fallback` on a chat
  free fallback) or `X-Payment-Waived` (sol and Base pm routes). The SDK
  ignored both and booked the full quote, so `get_spending()`, the
  `max_session_cost` budget, `_last_call_cost`, the cost log and the
  transaction log overstated spend. New `blockrun_llm.tx_log.settlement_skipped`
  (case-insensitive) now gates every booking site on `LLMClient`,
  `AsyncLLMClient`, `SolanaLLMClient` and `AsyncSolanaLLMClient`: chat, chat
  streams, raw POST/GET (pm, rpc, search, exa, ...), inline and
  settle-at-submit images, and video completion polls. EVM chat records
  `cost_basis: "settlement_skipped"`. `X-Payment-Settled: false` on its own is
  not a skip marker (settlement had not landed yet, the call is still owed)
  and keeps booking the full quote.

## 1.21.1 — 2026-10-20

### Changed
- **Router Core re-synced to upstream `8773a99`.** A live probe confirmed
  well-formed tool calls from `deepseek/deepseek-v4.1-flash` and
  `openai/gpt-6.1-sol`, so both are now tool-capable and join the verified
  tool fallbacks behind the configured chains. `google/gemini-4-argon` gets a
  capability row (vision, not yet probed for tools, so it fails closed). The
  port reproduces upstream's 88-request decision snapshot exactly, and no
  primary changes.

## 1.21.0 — 2026-10-20

### Changed
- **Router Core re-synced to upstream `2cd5a10`** (was `e38958b`, five
  upstream commits behind; the TypeScript SDK bundles the same `2cd5a10` as of
  3.24.3). Auto routing now reads only
  the user turn for stakes, latency and language cues, and structured output
  is taken only from `requires_structured_output` (`response_format`): a
  system prompt that lists tool schemas or says "be quick" no longer lifts a
  request off the cheapest tier. CJK input is sized at about one token per
  character (`router_core.estimate_tokens`, also the default for
  `router.classify_by_rules`), so a long Chinese document reaches the
  long-context models instead of overflowing a smaller window. Keyword scoring
  matches whole words ("classic" is no longer code, "history" is no longer
  creative, "prefix" is no longer agentic) while keeping ordinary inflections,
  ASCII German/Romance endings, Cyrillic stems and CJK substrings. A stack
  trace or CamelCase error class (`TypeError`, `NullPointerException`) now
  floors a debug or code-edit turn at MEDIUM. A stale speed probe fades toward
  neutral instead of toward zero, and a model with no catalog price no longer
  reports 100% savings.

- **Tool routing admits eleven newly probe-verified models as availability
  fallbacks:** Claude Fable 5.1 / Opus 5.5 / Sonnet 5.5, Gemini 3.8 Flash,
  GPT-5.1, GPT-6 Astra / Luna / Sol, Grok 4.6 / 4.7 and MiMo V2.5 now carry
  `supports_tools=True` (all eleven were fail-closed here before). They join a
  tool-required turn's chain after the configured and benchmark-backed models,
  only when the live catalog prices them, cheapest first outside `premium`.
  Primary selection is unchanged.

- **Capability snapshot regenerated from the 2026-10-20 catalog: 89 text
  models** (was 82). New: DeepSeek V4.1 Flash, GPT-6.1 Sol, Mistral Large 4,
  Muse Glimmer 30B, Laguna S 2.1, Qwen 3.8 Max and Hunyuan 4 Preview, all
  without probe evidence yet, so they serve plain chat but never a
  tool-required turn. DeepSeek V4 Flash Vision Experimental and Qwen 3.8 Flash
  failed the function-call probe and stay fail-closed. The cross-language
  decision snapshot (`tests/unit/router_core_decisions.snapshot.json`) is
  re-copied from upstream, and the port reproduces all 88 decisions exactly.

## 1.20.0 — 2026-10-11

### Added
- **x402 `upto` (Permit2) on Base: pay the actual cost, not the quote.** Under
  `exact` the wallet signs a fixed pre-call quote, so a discount the gateway
  only learns after the call — a DeepSeek prompt-cache hit is $0.028/M input
  instead of $0.14/M — could never reach an x402 caller. When a 402 also offers
  `upto` (listed after `exact`), `LLMClient` / `AsyncLLMClient` chat calls
  (non-stream and stream) now sign a Permit2 `PermitWitnessTransferFrom` for the
  ceiling and the gateway settles the actual amount.

  Upto settles the actual cost, which is not always below the exact quote:
  exact prices output at a tenth of `max_tokens`, so a long answer settles for
  more under upto (never more than the ceiling, the full `max_tokens`), and a
  short or cache-hit one for less. `payment_scheme="exact"` keeps the fixed
  quote. Upto is taken when the offer carries
  `extra.facilitatorAddress` for USDC on a network in `EVM_NETWORKS`; the wallet
  holds the ceiling; and Permit2 may already pull it, or the 402 declares
  `eip2612GasSponsoring` — then a gasless EIP-2612 permit approving Permit2 for
  exactly the ceiling rides along and the facilitator submits it, so a wallet
  with no ETH works. (Exactly the ceiling: the upto proxy reverts with
  `Permit2612AmountMismatch` on any other value, and CDP rejects MaxUint256.)
  Balance / allowance / nonce come from public Base RPCs with a 3 s timeout
  each. Anything else — no RPC, a signing error, a ceiling over a spend limit —
  signs `exact` as before (debug log only). A payment the gateway rejects
  before serving anything is retried once with `exact`, and that client stays
  on exact for that network for 10 minutes. A rejection that follows a 502/503
  replay of the same upto payment is never retried with exact (the first send
  may have settled; paying exact too would charge twice). A 402 offering only
  upto, when upto cannot be used, raises rather than signing the ceiling as an
  exact transfer. Exact spend limits cap on the signed amount (the header's,
  which includes the transaction fee), not the body's base price. Streams book
  the ceiling whatever their pre-settlement `PAYMENT-RESPONSE` says.

  Per wallet and network only one gas-sponsored upto payment is in flight: a
  second permit over the same USDC nonce reverted on-chain in a live test of
  the TS SDK. The SDK records the nonce each permit signs over and, while the
  on-chain nonce has not moved and the permit's deadline has not passed, pays
  exact for any call that would need another. Concurrent calls in one client
  (threads or asyncio) claim a per-wallet preflight marker before their chain
  read, so only one of them can sign a permit; the others pay upto only if
  Permit2's allowance already covers their ceiling, else exact. Solana, the Anthropic client and
  every non-chat endpoint are unchanged.

  Signing matches the official `@x402/evm` 2.28.0 client byte for byte: the
  tests pin a vector it generated (`scripts/gen-upto-vector.mjs`).

  A no-permit upto payment and a sponsored permit are never in flight together
  for one wallet: a landing permit SETS Permit2's allowance to its own ceiling
  and its call spends it, which could leave the other payment nothing to pull
  (its settlement would revert after the gateway served it). Whichever comes
  second pays exact, until the permit is seen landed (USDC nonce moved) or the
  no-permit payment is seen settled (a transaction hash in `PAYMENT-RESPONSE`),
  or its deadline passes.

  **Opt-in.** The default stays `payment_scheme="exact"`: upto can settle above
  the exact quote and streams count their full ceiling against spend limits, so
  no upgrade switches a caller to it silently. Opt in with
  `payment_scheme="auto"` or `BLOCKRUN_PAYMENT_SCHEME=auto`.
- **A ceiling is not a charge.** `ChatResponse.payment_scheme` /
  `cost_is_ceiling` (also on stream chunks), `get_spending()["ceiling_usd"]`,
  a `cost_basis` field on cost-log rows (`upto_settled` / `upto_ceiling`) and a
  `(upto ceiling)` marker in `transactions.log`. An upto call books the settled
  amount when `PAYMENT-RESPONSE` reports one (a settled 0 included), else the
  ceiling, labeled. Spend
  limits count the ceiling in full.

### Changed
- Exact chat payments book and cap on the signed requirement's amount when the
  402 also offers upto (the body's `price` is then the upto ceiling), and the
  async client books a paid chat call the same way the sync one does.
- `extract_payment_details` picks the first non-`upto` requirement instead of
  blindly taking `accepts[0]`.
- The upto→exact retry happens only on a definite verification failure
  (`Payment verification failed`, `PAYMENT_INVALID` / `PAYMENT_UNFUNDED`, or a
  fresh `payment-required` challenge), never on `PAYMENT_REPLAY` or a body
  pointing at an earlier paid use (`recoverable` / `poll_url` / `job_id`): that
  authorization was already served and paid for, and exact would charge twice.
  A `PAYMENT_REPLAY` raises a `PaymentError` carrying the gateway's message and
  `poll_url`, not "check your wallet balance". `extract_payment_details` now
  raises `ValueError` for an upto-only 402 (chat opts in with
  `allow_upto=True`), and `create_payment_payload` refuses a non-`exact`
  `scheme`, so no non-chat endpoint signs an upto ceiling as an EIP-3009
  transfer.
- `get_balance()` reads its USDC contract and RPC list from `EVM_NETWORKS`.

## 1.19.0 — 2026-10-11

### Changed
- **Solana media polls prove job ownership instead of signing a payment.**
  `SolanaLLMClient` / `AsyncSolanaLLMClient` poll `video()`, slow `image()` /
  `image_edit()` and slow `music()` jobs with an ed25519 signature by the
  submitting wallet (`x-poll-wallet` / `x-poll-timestamp` / `x-poll-signature`
  over `blockrun-poll:v1:<kind>:<job id>:<unix seconds>`), signed fresh per
  poll. A video signs exactly one payment, from the 402 its finished-but-unpaid
  poll returns; images and music never pay on a poll. A refused proof falls back
  once, per job, to the per-poll payment signature, with a warning on the
  `blockrun_llm.solana_client` logger. Wallet rail on sol.blockrun.ai only; the
  account rail and Base are unchanged.

### Fixed
- **Slow `music()` tracks on the Solana wallet rail are polled to completion.**
  The paid POST's `202 + poll_url` stub was returned as the result and failed
  `MusicResponse` validation after the track had been paid for.
- **Solana `image()`, `image_edit()`, `video()` and `video_from_content()`
  enforce `max_cost_per_call` and `max_session_cost`.** They are checked before
  the submit payment is signed, and again before a video's completion payment
  is signed. Before this, these calls ignored both limits.
- **A video's completion payment that may have settled is never treated as
  free.** If the paid poll is lost in transit, polling resumes and reads the
  job's settlement record instead of abandoning the clip. A Retry-After on a
  paid poll the gateway could not settle yet is honoured. An error or timeout
  after the payment went out says it may still settle and is tagged as paid,
  so no fallback chain buys a second job.
- **A completion challenge is not a delivered clip.** Under ownership polling,
  only a 200 delivers. A 5xx on the paid poll is no longer returned as the
  video and booked to the session. A clip that an earlier poll or call already
  paid for is logged at zero cost.
- **A raw paid POST's challenge is kept per thread and per asyncio task.**
  Concurrent music calls on one shared client can no longer poll, or fall back
  to paying, against another call's challenge, and a cached answer no longer
  inherits a previous call's challenge.

## 1.18.1 — 2026-10-02

### Fixed
- **A 502/503 on the account rail is no longer replayed, so it can no longer
  bill twice.** With an API key there is no unsigned probe: the first request
  carries the key and is the billed one. The raw paid helpers still retried it
  once on a 502/503 (and the stream probe up to three times on any 5xx), so a
  call the gateway had already accepted could be charged again.
  - Affected: `search`, `exa` / `exa_search` / `exa_contents` /
    `exa_find_similar` / `exa_answer`, `pm` / `pm_query`, `defi`, `dex`,
    `modal`, `rpc` / `rpc_batch`, `price` / `price_history` / `list_symbols`,
    `portrait_enroll`, `realface_enroll`, `chat` / `chat_completion` and
    `chat_completion_stream` on `SolanaLLMClient`, plus the same surfaces
    (`search`, Exa, `pm`, `defi`, `dex`, `modal`, `image_edit`, chat and
    streaming) on the Base `LLMClient`. Sync and async.
  - Any 5xx on the account rail now raises `APIError` at once, keeping its
    status code and `Retry-After`, with a message saying the request may
    already have been accepted and billed and that retrying may bill it
    again. The Solana `image()` / `video()` / audio submit, which already
    skipped the replay, now says the same.
  - The wallet rail is unchanged: its first request is an unsigned probe that
    costs nothing, so a 502/503 there is still retried once.

## 1.18.0 — 2026-10-02

### Added
- **Seedance reference media and output controls** on `VideoClient.generate`,
  `SolanaLLMClient.video` and `AsyncSolanaLLMClient.video`:
  - `reference_videos` and `reference_audios` (up to 3 each) on seedance-2.0 /
    2.0-fast / 2.0-mini / 2.5.
  - Up to 30 `reference_image_urls` on seedance-2.5.
  - `bitrate_mode`, `output_format`, `camera_fixed` and `safety_identifier`.
  - `VideoClip.last_frame_url` / `last_frame_backed_up`.

  Reference media is served only on the account rail (`BLOCKRUN_API_KEY`).
  Reference clips are billed at the model's reference ceiling each (15.2s on
  the 2.0 family, 30.2s on 2.5), so they can multiply a render's price. See `docs/seedance-capabilities.md`. Contributed
  by @KillerQueen-Z (#70).

### Changed
- **Seedance requests are checked per model before anything is sent.** The
  check is shared by the Base and Solana clients and mirrors the MCP's table.
  Reference fields on a wallet rail, reference images or clips on models that
  do not take them, audio without an image or video, `output_format` off
  2.5, `bitrate_mode` off 2.x, `camera_fixed` off 1.5-pro, and seedance-2.5
  first-and-last-frame on the Solana wallet gateway all raise `ValueError`
  locally.

  These previously failed as a gateway 400. On the account rail, which has no
  quote step, they could reach a billed submit. Reference fields on the
  wallet rails also used to be forwarded and then refused by the gateway;
  they now fail fast with a pointer to the account rail.

### Fixed
- **`SolanaLLMClient.video()` / `image()` with an API key no longer bill and
  then crash.**
  - On the account rail the first POST is the billed submit. Its 202 job stub
    was returned as the result, so `VideoResponse` raised a validation error
    after the charge, with no job id. The job is now polled to completion,
    unsigned.
  - A 502/503 on that POST is no longer replayed, because a replay could bill
    the job twice.
  - A timeout now says credit was reserved at accept (charged only on
    completion), and the error carries the `poll_url` so the job can still be
    fetched.
  - Both the sync and async clients are fixed.
- **Solana `music()`, `speech()` and `sound_effect()` with an API key** get
  the same treatment, sync and async: no 5xx replay of the billed submit, and
  a 202 job is polled unsigned to completion instead of failing
  `MusicResponse` validation after the charge.
- **An API key is never sent to a foreign `poll_url` origin.** `VideoClient`
  and the shared image/music poller returned an absolute `poll_url` before
  the origin pin ran, so a response naming another host received
  `Authorization: Bearer brk_...`. Every poll URL is now pinned; a refusal
  raises `PollOriginRefusedError` (an `APIError`, and a `ValueError` as the
  Solana account rail raised before) carrying the job id and `poll_url`.

## 1.17.1 — 2026-09-30

### Fixed
- **Solana images settle at POST, and the SDK now accounts for it.** A slow
  model (gpt-image-2, dall-e-3, 4K nano-banana-pro) answers 202 + `poll_url`.
  On Solana the gateway settles that payment at submit — a signed transaction
  dies with its ~60-90s blockhash, so it cannot wait for the render — and the
  poll only delivers. `SolanaLLMClient.image()` / `image_edit()` (sync and
  async) assumed Base semantics:
  - **Spend was booked on completion**, so a job that failed or timed out after
    the 202 was charged on-chain but missing from session spend. It is now
    booked at submit, once.
  - **Errors said "no payment was taken"** on a timeout. They now say the
    payment was settled at submit, and a failed job says so too.
  - **Polls replayed the POST signature.** The gateway verifies each poll's
    signature to bind the payer, so once the blockhash aged out a slow render
    402'd after it had been paid for. Image polls now re-sign on the same
    cadence as video (never charged again — the poll does not settle).

  Solana **video** is unchanged: it settles on the completed poll, and a failed
  video job is not charged.
- Free tier: the delisted `nemotron-3-nano-30b` is replaced and the live free
  lineup documented (#73).

## 1.17.0 — 2026-09-16

### Added
- **Arc.** `LLMClient(api_url="https://arc.blockrun.ai/api")` pays on Circle's
  Arc. The chain table knew Base and Base Sepolia and fell back to Base for
  anything else, while `asset` and `extra` were taken from the 402 as given —
  so against arc.blockrun.ai (`eip155:5042`, USDC at `0x3600…`, domain name
  `USDC`) every payment was a signature over chainId 8453 with Arc's contract:
  invalid, a 401 from the facilitator, after the SDK had reported a payment.

  `EVM_NETWORKS` in `blockrun_llm.x402` maps a 402's `network` to the SDK's
  own chain id, USDC address and EIP-712 domain (Base, Arc, Base Sepolia; the
  `base-sepolia` alias still resolves). The 402 selects the network and
  supplies nothing else: its `extra` no longer reaches the domain, an unknown
  network raises `ValueError` naming what is supported, and a 402 whose
  `asset` is not that network's USDC raises before anything is signed. Every
  EVM client passes the 402's `asset` through. `accepted.asset` and
  `accepted.extra` in the payload now describe the network actually signed.
  Mirrors `@blockrun/llm` 3.16.0.

  Verified against arc.blockrun.ai with an unfunded throwaway key: Circle's
  `/verify` answers `insufficient_funds` and recovers the throwaway's own
  address as `payer` — the signature verifies on Arc's domain; only the
  balance is missing.

## 1.16.0 — 2026-09-08

### Fixed
- **Music generation works, on both rails.** MiniMax takes one to three
  minutes per track and the gateway answers `202 + poll_url` — since
  2026-09-08, immediately. `MusicClient` treated every non-200 as an error, so
  a music request could not succeed at all: the gateway's ledger shows every
  music create in the last 30 days answered 202, and this SDK raised
  `API error: 202` for each. The client now polls the job the way the image
  client already did — replaying the create's `PAYMENT-SIGNATURE` on the
  wallet rail, carrying the key on the account rail — and returns the track on
  the completed poll. Settlement happens on that poll, so a poll budget that
  runs out (`MUSIC_POLL_BUDGET_SECONDS`, 300s) has cost nothing. The loop
  itself moved to `blockrun_llm/jobs.py`; images and music share it. (#63)
- **`str(exc)` now carries the gateway's explanation.** Raise sites built the
  message from the status code alone and stashed the body on `.response`, so
  a free-tier stream 429 printed as `API error: 429` while the body said
  "Free tier rate limit reached (30 requests/minute per IP)". The one line
  worth reading reaches the string a caller logs.
- **`APIError.retry_after`.** api.blockrun.ai answers a rate limit with
  `Retry-After` and it never survived the SDK boundary, so every account-rail
  consumer had to guess or spin. The raw header is kept as sent (seconds or an
  HTTP-date); `retry_after_seconds` resolves it to a number when it can. (#61)
- **Solana clients honour an explicit `api_url` on the account rail.** The
  Solana constructors passed a hard-coded `None` to avoid sending an API key
  to sol.blockrun.ai, which also discarded a URL the caller typed. The rule —
  API key to api.blockrun.ai, Solana key to sol.blockrun.ai, Base key to
  blockrun.ai — is now pinned by a table over all 17 exported clients.
- **A blank `BLOCKRUN_API_KEY=` reads as unset**, not as a key; explicit
  payment selection survives client construction; the account clients that
  were missing pieces of the wallet clients' surface are complete; Solana
  signer initialisation is skipped for API accounts. (#60)

### Added
- **`ChatUsage.reasoning_tokens`.** Reasoning models report their thinking
  tokens under `completion_tokens_details.reasoning_tokens` (OpenAI shape) or
  as a flat `reasoning_tokens`; both are read, the nested shape authoritative.
  (#42)

## 1.15.0 — 2026-09-05

### Added
- **A BlockRun API key works everywhere a wallet key does.** Every paid path in
  this SDK assumed x402: a 402 challenge, a locally signed payment, a retry.
  That made a wallet the price of admission, which is a non-starter for a team
  whose finance function cannot hold USDC and for any CI runner that should not
  carry a signing key. A key from [user.blockrun.ai](https://user.blockrun.ai)
  now works in the same place. It is not a new client type and not a new
  constructor: the `private_key` parameter every client already takes now
  accepts a `brk_` key, and `BLOCKRUN_API_KEY` is read when it is empty — so
  fourteen client classes and every skill that calls them gained the rail
  without a signature change. Requests go to `api.blockrun.ai` as
  `Authorization: Bearer …`, draw prepaid credit, and never sign anything.
  `client.payment_mode` reports which rail a client ended up on.

  Four things had to change beyond attaching a header, and each was a silent
  failure rather than an import error:

  - `api.blockrun.ai` serves `/v1/...` at the root and answers `/api/v1/...`
    with `wrong_host`, so the account rail needs its own base URL.
  - `poll_url` is minted by the x402 gateway relative to *its* host, so it
    arrives as `/api/v1/...`. Resolved unchanged it would have sent every async
    job — video, slow images — polling a 404 until its budget ran out.
  - On the account rail the async submit answers **202 on the first POST**.
    `ImageClient` raised `API error: 202` and `VideoClient` raised
    "Expected 402 on first POST", so both were broken for API keys before they
    started.
  - `setup_agent_wallet()` minted a keyfile unconditionally. With a key
    configured there is nothing to sign with, so it now returns an API-key
    client and writes nothing to disk — which is what lets an agent or a skill
    call it on either rail.

  `SolanaLLMClient` and `AsyncSolanaLLMClient` take the key too, and no longer
  require the optional x402 SDK when one is present: on the account rail there
  is no transfer to sign, so the chain stops being a question.

- **`blockrun_llm.apikey`** holds the rail in one module — precedence,
  `auth_headers`, poll-URL resolution, and the two refusals — so it is one
  decision made once rather than fourteen copies that can drift.

### Changed
- **Wallet-only helpers refuse instead of answering wrongly.** `get_balance()`,
  `get_balance_testnet()` and `onramp()` raise a `ValueError` naming the helper
  and pointing at the dashboard. Returning `0` would have been the worst
  available answer — indistinguishable from an empty wallet, and an agent
  gating on it would stop calling a well-funded account.
  `get_wallet_address()` returns `""`. A 402 on this rail is a credit refusal,
  not a challenge, so it raises a `PaymentError` quoting the gateway's own
  reason and the top-up page.
- **One "nothing configured" message.** Every client raised its own wording
  listing only wallet routes, which stopped being the whole truth the moment a
  key became a credential. `missing_credential_error()` lists both.
- **README covers both rails and puts Solana ahead of Base.** It opened with
  "No API keys required", which is no longer true. Adds an API-key path to
  Quick Start and a full *Option A* section (signup, key minting, top-up —
  minimum $5, with the 5.5% + $0.30 fee charged once at purchase rather than
  per call — precedence, and what changes). The environment table listed two
  variables and omitted `SOLANA_WALLET_KEY` entirely; it now lists nine.

Wallet users are unaffected: precedence is an explicit argument, then
`BLOCKRUN_API_KEY`, then the wallet variables, so nothing changes until that
variable is set. `BLOCKRUN_API_KEY_URL` is deliberately separate from
`BLOCKRUN_API_URL` — the latter names an x402 gateway, and following it would
send the key to a host configured for another rail.

## 1.14.0 — 2026-08-31

### Changed
- **Router Core re-synced to upstream `5ee7c23`** (was `d7bc10c`, two commits
  behind — the same pin the TypeScript SDK bundles). Upstream V3.5 rebuilds
  every tier chain around ids the public catalog actually lists: the withheld
  `kimi-k2.5/k2.6/k2.7`, both grok-4-fast pairs, `grok-4-0709`,
  `claude-opus-4.6` and `gemini-3-pro-preview` are gone from every rung,
  including fallbacks, so a routed model is always one a user can find on
  blockrun.ai/models. Before this sync every profile carried 3–4 off-catalog
  rungs per decision; now it carries none.

  Primaries moved only where `portfolio.py` already holds calibration evidence
  for the successor — Gemini 3.5 Flash where Kimi K2.7 was, GPT-5 Mini for
  agentic MEDIUM, Sonnet 5 over Sonnet 4.6, DeepSeek Reasoner for the cheap
  reasoning head. The newer generation the catalog already sells enters as
  fallback rungs: GPT-5.6 Luna/Terra, Gemini 3.6 Flash and 3.5 Flash-Lite,
  GLM-5.3 and 5.3-Flash, Grok 4.3 and 4.5, Kimi K3, Qwen 3.7 Plus, MiniMax M3.
  Promotion waits for a calibration run, because version recency is not a
  quality signal. The expired GLM-5.1 promotion is dropped; the promotions
  mechanism stays wired with an empty list.

- **Routing priors regenerated: 66 model profiles** (was 30) and a **71-model
  capability snapshot** (`model_capabilities.py`), both from upstream's probe
  and catalog-sync scripts. Two stale capability values had been reaching the
  hard filter: Haiku 4.5 at 8K max output (actually 64K) and Sonnet 4.6 at 200K
  context (actually 1M). Kimi K3 replaces K2.7 in the Mandarin extraction band,
  widened to 0.12 so the auto affinity floor gap (0.10) cannot let price
  re-select a non-native model, and K3 joins the extraction evidence pool since
  it is no longer on the MEDIUM chain.

### Fixed
- **`routing_profile="free"` had collapsed to a single model with no
  fallbacks.** Four of the five ids in the SDK-only `FREE_TIERS` table —
  `nvidia/step-3.7-flash`, `nemotron-nano-9b-v2`, `mistral-nemotron`,
  `nemotron-nano-12b-v2-vl` — were retired by NVIDIA, and they were every
  primary plus all but one fallback. Nothing looked broken because the gateway
  server-redirects a retired free id: a dead rung returns 200 and answers
  normally, while quietly serving a different model. That is the shape that
  defeats a host's `unavailable_models`, and it is why the table rotted
  unnoticed.

  The table is rebuilt from ids verified by a two-pass probe that reads back
  the response's own `model` field, since a 200 proves nothing. Two models the
  catalog still prices at $0 did not survive that check and are excluded:
  `nemotron-3-ultra-550b` and `nemotron-3-nano-omni-30b-a3b-reasoning` both
  answer as `nemotron-3-nano-30b`. Every tier is back to four candidates, and
  the free tier is no longer NVIDIA-only — `cohere/north-mini-code` and
  `poolside/laguna-xs-2.1` serve at $0 and carry the free coding load.

  A new test asserts fallback *depth* per tier, not just membership: the table
  stayed internally consistent all through the rot, so membership alone could
  never have caught it.

## 1.13.0 — 2026-08-26

### Fixed
- **Solana paid-leg re-sign is gated on payment PHASE, not on the failure
  cause.** A settlement failure may already have broadcast the transfer, so a
  lost acknowledgement could previously authorize a *second* payment for one
  request. Settlement failures are now terminal on every paid path — sync and
  async, streaming, non-streaming, raw POST and raw GET.

  Everything the gateway rejects **before** broadcast stays retryable, because
  re-signing there costs the payer nothing and is what each rejection's own
  message asks for: `PAYMENT_UNDERPAID` ("re-fetch the 402 quote and sign the
  amount it specifies"), `PAYMENT_REPLAY` ("sign a new payment for each
  request"), and every verification-phase rejection including
  `expired_signature`, `verification_unavailable` and the `verification_failed`
  catch-all that carries facilitator timeouts. These are exactly the concurrent
  single-wallet failures the whole-request retry exists to fix, so the ~100%
  success rate under concurrent load is preserved; gating on stale-blockhash
  alone would have silently reverted it, since `_should_fallback_solana` refuses
  every `PaymentError` and they would reach the caller with no second model
  tried.

  `insufficient_funds` and the unrecoverable `invalidMessage` causes (no USDC
  token account, bad signing key, denylisted payer) remain terminal — no fresh
  signature makes them pass.

- **`build_payment_rejected_error` preserves the gateway's `code` and `reason`.**
  These are gateway-owned enums, length-bounded like `details` and
  `invalidMessage`; `debug` stays filtered. Without them the client could only
  classify a 402 by prose, and the gateway's two 402 body families disagree on
  which fields exist: `/v1/chat/completions` sends `code` + `message` +
  `reason`, while the other paid routes send `error` + `reason` only.

### Added
- **Dead-model kill-switch: `unavailable_models`.** A host that observes a model
  answering 400/404/410 at the gateway can pass its id in
  `options["unavailable_models"]` and it is hard-removed from every routing
  chain before selection — the first surviving rung is promoted to primary, and
  an eligibility fail-open can never resurrect it. This is the operational
  answer to a dead chain rung: effective on the next request instead of waiting
  for a Router Core release plus SDK repins. `apply_unavailable_models` is
  exported for hosts that manage tier maps directly. Port of upstream
  `d7bc10c`, with the case suite ported 1:1.

- **Cross-language decision-snapshot parity.**
  `tests/unit/test_router_core_snapshot.py` recomputes the upstream frozen
  corpus — 88 complete decisions (22 prompts × 4 profiles with rotating
  tool/vision/structured-output shapes) — and compares every pinned field
  against the TypeScript engine's committed fixture, floats and reasoning
  strings included. Parity is now proven decision-by-decision rather than
  test-case-by-test-case.

### Changed
- **Router Core re-synced to upstream `d7bc10c`** (was `18bf4ab`, four commits
  behind — the same pin the TypeScript SDK bundles). The visible routing
  change: the free rungs retarget from the retired `free/gpt-oss-120b/20b`
  pair (400 Unknown model at the gateway, probed 2026-08-21) to the current
  NVIDIA free tier — `nvidia/step-3.7-flash` heads eco SIMPLE and the three
  ultimate-backstop slots, `nvidia/nemotron-nano-9b-v2` takes the fast rung.
  Both verified live by direct gateway calls. eco once again reaches a $0
  model on its first candidate; capability entries updated to match.

## 1.12.0 — 2026-08-19

### Added
- **Smart routing on the Solana clients.** `SolanaLLMClient` and
  `AsyncSolanaLLMClient` had no routing at all — `smart_chat`, `route` and the
  routing profiles were Base-only, so a Solana user got no model selection while
  the TypeScript SDK offered it on both chains. All four Python clients (Base and
  Solana, sync and async) now expose the same surface: `route()`, `smart_chat()`
  and `smart_chat_completion()`. Both chains run the same Router Core engine
  against the same catalog, so an identical request picks an identical model;
  only the x402 payment floor in the cost metadata differs ($0.002 Base,
  $0.001 Solana). Pinned by `tests/unit/test_routing_parity.py`.

- **`smart_chat_completion(messages, ...)`** on every client — routing for a full
  message list rather than a single prompt. `tools`, `tool_choice` and
  `response_format` are inputs to the *decision*, not just the request: a turn
  that must call a tool routes to a tool-capable model, a JSON schema forces the
  structured-output tier, and image parts route to a vision model. Capacity is
  checked against the whole transcript, because an agent conversation can be
  100x its final turn and a context overflow is a non-transient error the
  fallback chain cannot rescue.

- **`blockrun/auto`, `blockrun/eco` and `blockrun/premium` virtual model ids.**
  Passing one to `chat()` or `chat_completion()` routes the turn instead of
  calling a model of that name, ranked fallback chain included — TypeScript SDK
  parity, and it lets OpenAI-compatible code opt into routing by changing one
  string.

- **`fallback_models` on the Solana `chat()` / `chat_completion()`.** The
  parameter existed only on the Solana streaming path, so a routed Solana call
  had a recovery chain it could not walk. The chain now steps to the next ranked
  model on a timeout, network error or 5xx, using the same
  `_should_fallback_solana` classifier as the stream path — a settled payment is
  never retried, so a second model cannot sign a second transfer for one call.

### Fixed
- **One scoring dimension was silently weighted zero.** The config transpile that
  produced `router_core/config.py` snake_cased key names, and `imperativeVerbs`
  is both a keyword-list field *and* a dimension name — so its 0.03 weight
  landed under `imperative_verbs` while the classifier emitted `imperativeVerbs`,
  and `weights.get(name, 0)` scored it zero. Build/deploy-shaped requests were
  under-classified: 3 of 8 sampled imperative prompts ("Create and deploy the
  service", "Set up the config and deploy it", "Develop a CLI that generates
  reports") landed in SIMPLE where they should have been ambiguous and defaulted
  up to MEDIUM. Now guarded by a test asserting the weight keys and the emitted
  dimension names are the same set, plus the verbatim upstream weight table.
  Cross-SDK parity re-verified at 24/24 after the fix.

- **A 429 now walks the fallback chain instead of failing the call.** Both
  clients treated only 5xx as retriable, so a saturated upstream ended the
  request even with capable models left in the chain. Found live: a rate-limited
  free model answered 429 and the three remaining free models were never tried.
  The TypeScript adapter has always counted 429 as transient — the next model in
  the chain is a different upstream. Settled payments and permanent payment
  failures are still refused before the status check, so no call can pay twice.

### Changed
- The `/v1/models` → pricing-map conversion moved to
  `router_adapter.build_model_pricing()`, shared by all four clients instead of
  being written out per client. Rows the catalog marks `available: false` are
  skipped everywhere now (previously only the Base sync client did this, as of
  1.11.0).

## 1.11.0 — 2026-08-15

### Added
- **Router Core lands in the Python SDK.** `blockrun_llm/router_core/` is a
  faithful port of [`@blockrun/router-core`](https://github.com/BlockRunAI/router-core)
  (upstream commit `18bf4ab`) — the product-neutral routing engine the
  TypeScript SDK bundles and the gateway runs. The same request now routes
  identically across all three. `blockrun_llm/router_adapter.py` is the host
  glue (catalog id resolution, x402 payment floors, capacity filtering), ported
  from the TypeScript SDK's `src/router-adapter.ts`.

  What the Python SDK did not have before:
  - **Portfolio (V3) ranking**, not just tier lookup: candidates are scored on
    task affinity, cost, speed and reliability, so the cheapest *capable* model
    wins instead of a hardcoded tier primary.
  - **Hard capability filtering.** A model that cannot hold the conversation,
    emit the requested `max_tokens`, call tools, or read images is dropped
    before scoring — previously `smart_chat` could route to a model the request
    would fail on with a non-transient 400.
  - **Task classification** (`chat`, `code_edit`, `code_agent`, `tool_agent`,
    `tool_agent_parallel`, `reasoning_math`, `reasoning_mcq`, `long_context`,
    `extraction`, `vision`, `debug`) with per-task calibrated model evidence.
  - **Explainable decisions**: `routing.candidates`, `routing.candidate_scores`
    (quality / cost / speed / reliability per model), `routing.task_type`,
    `routing.profile` and `routing.router_version` are now on the response.
  - **Live tier configuration**, shared with the other products, replacing this
    SDK's separately hand-maintained tables.

- **`client.route(prompt, ...)`** returns the routing decision without making or
  paying for a model call (TypeScript SDK parity). The first call may fetch the
  public catalog for prices; routing itself is local and free.

### Fixed
- **The `free` profile pointed at models NVIDIA has retired.** Its tier table
  led with `nvidia/deepseek-v4-flash` (EOL 2026-08-12, HTTP 410) and fell back
  to `nvidia/llama-4-maverick` and `nvidia/qwen3-coder-480b` (also EOL), so free
  routing depended entirely on the gateway's redirect safety net. It now routes
  over the live free lineup (Step 3.7 Flash, Mistral Nemotron, Nemotron Nano
  Omni / 9B / 12B VL), and the adapter drops any candidate the catalog does not
  price at $0 — a paid model can no longer leak into a free-profile call.
- **Models the catalog marks unavailable no longer win routing.** `/v1/models`
  rows with `available: false` are skipped when building the pricing map; every
  smart call to one would have failed with a non-transient error.

### Changed
- `routing.method` is now `"portfolio"` for the default strategy (`"rules"` for
  the free profile and the config-only V2 rollback). Code that asserted
  `method == "rules"` needs updating.
- `blockrun_llm/router.py` is now a thin compatibility shim over the core:
  `route()` and `classify_by_rules()` keep working, and `RoutingDecision` keeps
  its previous keys plus the new metadata. Its hand-maintained `AUTO_TIERS` /
  `ECO_TIERS` / `PREMIUM_TIERS` tables are gone — tier configuration lives in
  `router_core.DEFAULT_ROUTING_CONFIG`, and `FREE_TIERS` moved to
  `router_adapter`.
- Routing cost estimates now include the server margin and the x402 minimum
  payment, so `routing.cost_estimate` matches what the gateway actually
  charges. Free models are never floored up to the paid minimum.

### Tests
- `tests/unit/test_router_core.py` ports all four upstream vitest suites
  (88 cases) as the parity guard — the Python port must keep choosing the same
  models as the TypeScript SDK. `tests/unit/test_router_adapter.py` covers the
  host layer: `free/*` → `nvidia/*` id resolution, the payment floor, capacity
  filtering, and the free-profile guarantees.

## 1.10.0 — 2026-07-28

### Added
- **`solana_key_to_bytes` accepts the key formats users actually have on disk.**
  Alongside the existing bs58 encodings (64-byte keypair and 32-byte seed), it
  now decodes the Solana CLI JSON byte-array format (`~/.config/solana/id.json`)
  and 64-byte hex keys with or without `0x`. Previously these failed with
  `Invalid Solana private key: Non-base58 character` and no further guidance.
  TypeScript SDK parity (@blockrun/llm 3.9.0).

### Changed
- **An invalid Solana key now says where it was loaded from and what it appears
  to be.** `get_or_create_solana_wallet` failures name the source (the
  `SOLANA_WALLET_KEY` environment variable or the `~/.blockrun/.solana-session`
  path). A 32-byte hex key is identified as the EVM (Base) wallet format rather
  than rejected as a character-set error, and unrecognized input lists the
  accepted formats.

## 1.9.0 — 2026-07-21

### Added
- **Client-side spend limits.** `max_cost_per_call` and `max_session_cost` on
  every client (Base and Solana, sync and async) refuse a quote that costs more
  than you allowed:

  ```python
  client = LLMClient(max_cost_per_call=0.25, max_session_cost=10.00)
  ```

  Also settable per-deployment without code changes, via
  `BLOCKRUN_MAX_COST_PER_CALL` and `BLOCKRUN_MAX_SESSION_COST`. An explicit
  argument wins over the env var; a malformed env value is ignored rather than
  raising, so a bad deploy variable cannot brick every client.

  The refusal happens **before the paid request is sent**, so nothing settles
  and nothing is charged — signing alone moves no money, the gateway submitting
  the signed authorization does. The new `SpendLimitError` carries `quoted_usd`,
  `limit_usd` and `scope` (`"call"` or `"session"`), and subclasses
  `PaymentError` so existing handlers keep working and the model fallback chain
  refuses it rather than shopping for a cheaper model.

  Both limits are **opt-in and unset by default**, so nothing changes for
  existing callers. Until now the SDK had no ceiling anywhere: it computed
  `cost_usd` and signed the quote in the next statement, with nothing compared
  against anything — while `chat_completion` documented a
  `PaymentError: If budget is set and would be exceeded` for a `budget`
  parameter that did not exist. That docstring is now true.

## 1.8.2 — 2026-07-21

Supersedes 1.8.1, which was published from a tree where `VERSION` and
`__init__.py` still read 1.8.0. That wheel reports `__version__ == "1.8.0"` and
cannot be corrected in place, since PyPI does not allow overwriting a published
file. Install 1.8.2 to get a package whose self-reported version is truthful.

### Security
- **A failed paid request no longer triggers a second payment, on either
  chain.** Any error raised after the `PAYMENT-SIGNATURE` went out is now
  refused for model fallback, for both Base (`_should_fallback`) and Solana
  (`_should_fallback_solana`). Previously a post-settlement failure was
  indistinguishable from a transient one, so the chain advanced to the next
  model and signed again — `smart_chat` on the premium complex tier could
  settle six payments and return no tokens, the "CHARGED BUT REQUEST FAILED"
  outcome this file already documents under 1.7.1. This covers every error
  escaping the paid leg, not
  only timeouts: the dominant post-settlement failure is a paid 5xx, which
  arrives as `APIError(503)` — exactly a status the fallback logic treats as
  retriable. Callers catching `httpx.TimeoutException` are unaffected; the
  marker is an attribute, not a new exception type.
- **The clamp warning cannot break the request it warns about.** Its parse ran
  on `resource.description`, a server-controlled string, immediately before
  signing. A non-string value raised `TypeError` and aborted the call, and the
  pattern backtracked super-linearly on a long digit run (measured on CPython
  3.13: 0.49s at 8k digits, 1.95s at 16k, and it keeps squaring). The number is
  now matched by a bounded pattern against a
  length-capped slice, an ambiguous description (a per-unit rate alongside the
  ceiling) stays silent instead of naming the wrong number, and the whole helper
  swallows its own failures.
- **Removed a documented payment guard that does not exist.**
  `chat_completion()` advertised `PaymentError: If budget is set and would be
  exceeded`. There is no `budget` parameter anywhere in the SDK and no
  client-side spend cap — every 402 quote is signed automatically. The
  docstring now says that plainly and points at `get_spending()`.

### Changed
- **`max_tokens` above a model's ceiling is no longer silently absorbed.** The
  gateway does not reject an over-ceiling value; it clamps to the model's own
  ceiling and quotes payment for the clamped value. Verified against the live
  402 leg on 2026-07-21: `claude-opus-4.8` sent 262144 and 1000000 both quote
  the 128000 price, and `gpt-5.2` sent 1e12 returns a quote rather than a 400.
  The 402 disclosed the clamp in `resource.description` and the SDK discarded
  it while signing. Callers now get a warning naming what they asked for and
  what they are being charged for, before the signature goes out.
- The comment and `ValueError` around `MAX_TOKENS_SANITY_LIMIT` claimed the
  gateway "enforces the real per-model ceiling and reports it". It does not.
  Both now describe clamping.

### Fixed
- **`max_tokens` is validated on Solana too.** `validate_max_tokens` was called
  from the Base client and nowhere else; the Solana client put the caller's
  value straight into paid request bodies at all four chat entry points, so
  `max_tokens=2_000_000` raised on Base and was signed and sent on Solana. With
  the gateway clamping rather than rejecting, nothing on either side caught it.
- **`bool` no longer passes as a number.** `bool` is an `int` subclass, so
  `isinstance(True, int)` is `True` and `max_tokens=True`, `temperature=True`
  and `top_p=False` all sailed through and reached the wire as JSON `true` /
  `false`. All three numeric validators now reject it, naming `bool` rather
  than saying "must be a number" — which reads as wrong to anyone who knows
  `bool` is one.
- Line endings are normalized repo-wide via `.gitattributes` (`* text=auto`).
  17 tracked files were CRLF against an otherwise-LF tree, which turned a
  51-line change into a 1045-line diff in #27.

## 1.8.1 — 2026-07-21

### Fixed
- **`max_tokens` no longer capped below what models actually serve.** The SDK
  rejected anything over 100000 client-side. That was not a model limit and not
  the gateway's — it was an undocumented sanity check that quietly became the
  binding constraint on every caller. Asking `zai/glm-5.2` for the 262144 it
  advertises raised a `ValueError` that never reached the network and named a
  limit no provider had set. The bound is now `MAX_TOKENS_SANITY_LIMIT`
  (1000000), a typo guard for obviously-wrong values (a byte count, a
  timestamp, a stray `1e9`) rather than a ceiling any real request can hit.
- **The rejection message no longer reads like a provider response.**
  `"max_tokens too large (maximum: 100000)"` was taken for an upstream model
  ceiling during an investigation and recorded as one, on the strength of 19
  identical "rejections" that never left the process. The message now says the
  number is the SDK's own.

## 1.8.0 — 2026-07-18

### Added
- **Adopt a wallet you already own, deliberately.** `list_discovered_wallets()`
  shows wallets belonging to other applications on your system, and
  `import_wallet(address)` makes one of them the active BlockRun wallet. Automatic
  selection still never adopts a discovered wallet — this is the opt-in path for
  users whose funds live in a wallet another tool created. Solana counterparts:
  `list_discovered_solana_wallets()` / `import_solana_wallet(address)`.
- **Adopting backs up the wallet it replaces.** The outgoing key is written to
  `~/.blockrun/.session.backup-<timestamp>` (mode 0600) before being overwritten,
  so switching wallets can never strand funds in the old one.
- **Matching is on the derived address, never the file's claim.**
  `list_discovered_wallets()` returns no private keys, and `import_wallet()`
  resolves each candidate's address from its key. A wallet file naming an address
  it cannot sign for can neither be displayed as that address nor adopted by it.

## 1.7.2 — 2026-07-18

### Security
- **Keep the canonical BlockRun wallet authoritative.** Automatic wallet
  resolution no longer adopts a newer `wallet.json` or `solana-wallet.json`
  found in another application's dot-directory. The SDK now uses the user's
  own `~/.blockrun/.session` or `~/.blockrun/.solana-session`; provider-wallet
  discovery remains available only for an explicit, user-confirmed migration.
- **Migration notice on first run after the lockdown.** When a new wallet is
  created and other providers' wallets exist on the system, the SDK now names
  those addresses and explains how to import one deliberately, instead of
  silently leaving the user on an empty wallet. Addresses are derived from the
  discovered key, so a wallet file claiming an address it cannot sign for
  cannot trick you into funding it.

### Fixed
- **`get_or_create_wallet()` again honours the legacy `~/.blockrun/wallet.key`.**
  It resolved only `.session`, so a user holding the legacy file was issued a
  brand new wallet and lost sight of their funds. It now delegates to
  `load_wallet()`, matching the TypeScript SDK.

## 1.7.1 — 2026-07-16

### Fixed

- **The settlement header was read under a name no gateway sends.** Both
  gateways emit `PAYMENT-RESPONSE` (the x402 v2 spec name) — `blockrun` at 36
  call sites, `blockrun-sol` at 25 — and neither emits `X-PAYMENT-RESPONSE`
  even once. The SDK read only the legacy name, in four hand-rolled places, so
  `_last_settlement` decoded nothing against production: no tx hash, no
  settlement on any paid call. The sidecar hit this exact bug and fixed it in
  blockrun-litellm 0.6.0, live-verified against a real paid call; the SDK half
  was never done. Both names now go through one helper
  (`tx_log.read_settlement_header`) so they can't drift apart again. The legacy
  name stays accepted for other facilitators.

- **The paid-request error no longer claims your money is gone.**
  `"API error after payment"` reads as *funds are lost*, which is usually false
  — a real image-edit 500 was reported as lost USDC by two readers before
  anyone checked the gateway. It now reports only what the settlement header
  proves: a tx hash means SETTLED and is named; absence means unknown.

  Absence is **not** reported as "payment likely not taken", which the first cut
  of this change did. That trades a false alarm for a false all-clear, and the
  all-clear lands on precisely the wrong requests: Solana's paid chat path
  settles *in parallel* with the upstream call and re-raises immediately
  (`logChargedButFailed(...); throw primaryError`), so a request the gateway
  logs as `CHARGED BUT REQUEST FAILED — refund manually` answers *before*
  settlement lands, and therefore carries no header at all. Absence and "you
  were charged" co-occur systematically on the one path where it costs money.
  Base settles after the upstream call and does match the optimistic reading,
  but a set of headers doesn't tell the SDK which gateway produced it. So the
  wording names the usual case without asserting it, and points at wallet
  history.

  Gated on `tx_hash`, never the header's `success` field: the gateways hard-code
  `success: true` even when settle didn't land, so older clients don't surface a
  spurious error. A tx hash is the only field that means money moved — the same
  field the gateways gate their own revenue accounting on.

## 1.7.0 — 2026-07-15

### Added
- **`input_type` on video generation** (`VideoClient.generate`, `SolanaLLMClient.video`,
  `AsyncSolanaLLMClient.video`). Declares the intended seed mode — `text` /
  `image` / `first_last_frame` / `reference`. The gateway infers the mode from
  the seed fields and rejects with 400 **before charging** when the declared
  value disagrees, turning an expensive silent failure into a loud one: a
  dropped `image_url` otherwise yields a text-to-video clip you still pay for.
  Accepted on both chains.
- **`quality` on Solana image generation + editing** (`SolanaLLMClient.image` /
  `image_edit`, sync and async). `low` / `medium` / `high` / `auto` for
  `openai/gpt-image-*`; `low` meaningfully cuts generation time.

  **Solana only, by design.** The Base gateway defines no `quality` field and
  strips unknown keys, so a value sent there would be silently dropped —
  `ImageClient.generate`/`edit` therefore keep rejecting it, now with a hint
  pointing at the Solana client.

### Notes
- Reference-to-video (`reference_videos` / `reference_audios`) is **not** exposed.
  Both gateways gate it behind `R2V_ENABLED`, which is currently off, so every
  call would return 503. It slots in once that flips.
- Validation covers spelling only. Whether a declared mode matches the seed
  fields, and which models accept `quality`, stay the gateway's call — it
  answers both before billing, so a second copy here would only drift.

## 1.6.1 — 2026-07-15

### Fixed
- Fail fast when the payer has no USDC token account (#23). Below this an
  unfunded wallet burned all 5 payment retries, each costing the gateway 4
  verify retries — 20 facilitator calls per doomed request.

## 1.6.0 — 2026-07-08

### Added
- Attach the BlockRun builder-code service code to Base-chain x402 payments (#21).

## 1.5.1 — 2026-07-08

### Fixed
- Keep Solana video settlement blockhash fresh via proactive re-sign (#22).
  Seedance 2.0 jobs could run long enough to exhaust the older two-retry
  settlement loop and surface `transaction_simulation_failed`.

## 1.5.0 — 2026-07-06

### Added
- Solana media surface: video / music / speech / portrait / realface / price /
  rpc (#16), plus the `rpc_batch` cache fix (#17), a `solana<0.40` pin (#18),
  and media hardening (#19).

## 1.4.7 — 2026-06-26

### Added
- **`ChatCompletionChunk.cost_usd` on streamed calls.** The streaming paths now
  attach the real per-call x402 charge to every chunk (`_iter_and_archive` /
  `_aiter_and_archive`, Base + Solana), the streaming analogue of
  `ChatResponse.cost_usd`. It rides on the per-call chunk object, so it's
  **race-free** under shared-client concurrency (unlike `client._last_call_cost`,
  which goes stale). Downstream consumers (e.g. `blockrun-litellm`) can report
  the actual wallet deduction on streamed calls instead of a token×list-price
  estimate. Free / 200-first streams skip the signer and carry no `cost_usd`.

## 1.4.6 — 2026-06-24

### Added
- **`ChatResponse.cost_usd` and `ChatResponse.settlement`** (#11, #12). Every
  chat completion now carries the **real per-call x402 charge** (and the decoded
  on-chain settlement receipt when present), so downstream consumers (e.g.
  `blockrun-litellm`) can report the actual wallet deduction instead of a
  token×list-price estimate. The cost is attached **race-free** (set on the
  response object itself, not read back off the shared client); the free /
  200-first path reports exactly `0.0` (never a stale prior charge).

## 1.4.4 — 2026-06-18

### Added
- **`zai/glm-5.2` — Z.AI's newest flagship.** 1M-token context, top
  open-source on long-horizon coding, billed per-token at $1.40/$4.40 (same
  as glm-5.1). Added to the README ZAI table (as the new flagship) and to the
  chat-model sweep (including the reasoning set). Available now via direct
  call; SmartChat sees it live in `/v1/models`.

### Changed
- **SmartChat/Eco SIMPLE tier now routes to `moonshot/kimi-k2.7`.** Moonshot's
  current flagship (256K context, image+video input, `reasoning_content`) and
  the only k2 still visible in `/v1/models` — k2.6 and k2.5 are now
  `hidden:true`, so pinning the primary to either would silently degrade the
  tier. k2.6 retained as the documented previous-gen fallback.

## 1.4.3 — 2026-06-16

### Fixed
- **Clear error when a Solana key is passed to the Base (EVM) client.** Feeding
  a base58 Solana secret key into `LLMClient` / `setup_agent_wallet()` (or any
  EVM-chain client) used to fail with the cryptic `Private key must be 66
  characters (0x + 64 hexadecimal characters)`. The SDK now detects the base58
  Solana key shape and raises an actionable error pointing to `SolanaLLMClient`
  / `setup_agent_solana_wallet()` and the `[solana]` extra. Valid 64-hex EVM
  keys (including malformed ones) are unaffected and still get the hex error.

## 1.4.2 — 2026-06-14

### Fixed
- **Solana clients auto-load the on-disk wallet (parity with Base).**
  `SolanaLLMClient` / `AsyncSolanaLLMClient` now resolve the key as
  `private_key` → `SOLANA_WALLET_KEY` → on-disk wallet (newest
  `~/.<provider>/solana-wallet.json`, else `~/.blockrun/.solana-session`),
  so `SOLANA_WALLET_KEY` is no longer required when a wallet session exists —
  matching the Base `LLMClient.load_wallet()` fallback. A malformed key from any
  source now raises a clean `ValueError` (instead of a raw base58/solders
  exception), and an unreadable session file is treated as "no wallet" rather
  than crashing.

## 1.4.1 — 2026-06-14

### Fixed
- **Streamed tool calls no longer crash the SDK** (`'dict' object has no
  attribute 'delta'`). OpenAI streams tool calls incrementally — the first frame
  carries `id` + `function.name`, later frames only `function.arguments`
  fragments — which the strict non-stream `ToolCall` schema rejected, forcing a
  `model_construct` fallback that left `choices` as raw dicts and crashed the
  stream-archiving loop. Added lenient `ChatChunkToolCall` /
  `ChatChunkFunctionCall` types (all fields optional) for the streaming
  `delta.tool_calls`, and hardened the four sync/async archive loops
  (`client.py`, `solana_client.py`) with dict-tolerant accessors so any future
  `model_construct` fallback can't crash the stream. Affects `LLMClient` and
  `SolanaLLMClient`, sync and async.

## 1.4.0 — 2026-06-11

### Added
- **`LLMClient.onramp(address)` — Coinbase Onramp (FREE).** Mints a one-time
  `pay.coinbase.com` link to fund a wallet with fiat (card/bank, 60+ currencies
  → Base USDC). POSTs `{address, network: "base", asset: "USDC"}` to
  `/v1/onramp/token`. The x402 signature only authenticates the wallet, so the
  funding address must equal the signing wallet — pass
  `client.get_wallet_address()`. The returned URL is single-use and expires in
  ~5 min, so mint it at click time and never cache it. Base / USDC only;
  the address is validated against `^0x[0-9a-fA-F]{40}$` and a non-Coinbase URL
  raises `APIError("gateway returned no onramp url")`. Not added to the Solana
  client (Base-only). Adds `validation.validate_eth_address`.

### Docs
- **README payment section rewritten** into an explicit two-phase money flow:
  Phase 1 fund your wallet once (buy via `onramp()`, transfer Base USDC, or skip
  with free NVIDIA models — `get_balance()` to check); Phase 2 every request pays
  itself via automatic x402. Plus per-call pay-as-you-go costs, spend tracking
  (`get_spending()` / `blockrun_llm.billing`), BaseScan settlement verification,
  and the non-custodial key-never-leaves-your-machine guarantee.

## 1.3.0 — 2026-06-11

### Changed
- **Video poll budget default raised 5min → 15min**
  (`DEFAULT_GENERATE_BUDGET_SECONDS = 900`). Generation itself is 1-3min, but
  the upstream pipeline can lag the status read-path several minutes behind
  actual completion (observed 2026-06-11: video done in 100s, status flipped
  ~7.5min later). Jobs stay claimable ~48h, so a patient default beats a
  premature give-up. Override per call with `budget_seconds`.

### Added
- **Automatic mid-poll re-signing.** The x402 authorization window is 600s; on
  budgets longer than that a poll eventually 402s. The client now fetches a
  fresh challenge from the same poll_url and re-signs with the same wallet
  (the gateway enforces wallet binding, not signature equality), capped at 2
  re-signs — a fresh signature that 402s again raises `PaymentError`.
- **Recoverable timeouts.** The budget-exhausted `APIError` now carries
  `poll_url` in its details and explains that the job stays claimable for
  ~48h — re-GET the poll_url with a fresh same-wallet signature to fetch
  (and settle) the finished video. A client timeout is no longer a dead end.

## 1.2.3 — 2026-06-08

### Added
- **`AsyncSolanaLLMClient` now has `image`, `image_edit`, and `get_balance`.**
  This completes async-Solana public-method parity with the sync
  `SolanaLLMClient` and the async EVM client. `image`/`image_edit` are backed by
  a new async `_request_image_with_payment` that handles the gateway's async
  `202 + poll` slow path (gpt-image-2, dall-e-3, nano-banana-pro 4K) — signing
  once and polling until completion, settling only on the completed poll.
  `get_balance` runs the synchronous Solana RPC read in a worker thread
  (`asyncio.to_thread`) so it doesn't block the event loop.

## 1.2.2 — 2026-06-08

### Fixed
- **Video poll: terminal success is keyed on `status == "completed"`, not a
  literal HTTP 200** (parity with the Go 0.16.2 / TS 3.2.3 fixes). A
  completed-but-non-200 poll no longer spins to the budget deadline and raises
  "did not complete / no payment taken" for a job the caller was already
  charged for.

## 1.2.1 — 2026-06-08

### Added
- **`AsyncSolanaLLMClient.search(...)`** — async standalone search (Grok Live
  Search) parity with the sync `SolanaLLMClient` and the async EVM client. Thin
  wrapper over the async raw payment helper; same signature
  (`query`, `sources`, `max_results`, `from_date`, `to_date`, `timeout`).

## 1.2.0 — 2026-06-08

### Added
- **`AsyncSolanaLLMClient` passthrough parity.** The async Solana client now
  mirrors the sync `SolanaLLMClient` (and `AsyncLLMClient`) for the data
  passthroughs it previously lacked: prediction markets (`pm` + all `pm_*`),
  Exa web search (`exa`, `exa_search`, `exa_find_similar`, `exa_contents`,
  `exa_answer`), DefiLlama (`defi` + `defi_*`), 0x DEX (`dex` + `dex_*`), and
  Modal sandboxes (`modal` + `modal_sandbox_*`). Added the async raw request
  helpers (`_request_with_payment_raw` / `_get_with_payment_raw`) these build
  on, with Solana x402 signing, caching, and settlement capture.
- **`VideoClient.generate_from_content(content, …)`** — submits a standard
  Seedance `content[]` body to the gateway's `POST /v1/videos` endpoint
  (validates unsupported inputs before charging, then delegates to the same
  x402 submit+poll pipeline as `generate`). For migrating existing
  `content[]`-shaped payloads unchanged; most callers should still prefer
  `generate(...)` with structured kwargs.

## 1.1.0 — 2026-06-07

### Added
- **DefiLlama passthrough (`/v1/defillama/*`, live since 2026-05-02 — coverage
  backfill).** `defi(path, **params)` plus typed conveniences
  `defi_protocols` / `defi_protocol(slug)` / `defi_chains` / `defi_yields` /
  `defi_prices(coins)` on `LLMClient`, `AsyncLLMClient` and `SolanaLLMClient`.
  $0.005/call ($0.001 for prices).
- **0x DEX passthrough (`/v1/zerox/*`, live since 2026-05-02 — coverage
  backfill).** Free (no x402; BlockRun monetizes via on-chain affiliate fee):
  `dex(path, ...)` + `dex_price` / `dex_quote` / `dex_gasless_price` /
  `dex_gasless_quote` / `dex_gasless_submit` / `dex_gasless_status` /
  `dex_chains` / `dex_gasless_chains` on all three clients.
- **Modal sandbox compute (`/v1/modal/*`, live since 2026-04-09 — coverage
  backfill).** `modal(path, body)` + `modal_sandbox_create` ($0.01 CPU /
  $0.05 GPU) / `modal_sandbox_exec` / `modal_sandbox_status` /
  `modal_sandbox_terminate` ($0.001 each) on all three clients.

## 1.0.0 — 2026-06-07

### Removed (BREAKING)
- **`XClient` and the entire X/Twitter (AttentionVC) surface.** The backend
  removed the AttentionVC integration on 2026-04-30; every `/v1/x/*` endpoint
  has returned HTTP 404 since. Deleted: `x_client.py` (`XClient`), the 15
  `x_*` methods on `LLMClient` / `AsyncLLMClient` / `SolanaLLMClient`, and the
  18 `X*` response types (`XUser`, `XTweet`, `XSearchResponse`, ...).
  `XSearchSource` (Grok Live Search `sources:["x"]`) is unrelated and stays.
  If you need X/Twitter data, use Grok Live Search (`SearchClient` /
  `client.search(...)` with the `x` source) instead.

## 0.39.0 — 2026-06-07

### Added
- **`RpcClient` — Multi-chain JSON-RPC (40+ chains).** Mirrors the new
  backend `POST /v1/rpc/{network}` (Tatum gateway passthrough, launched
  2026-06-07). Flat $0.002 per call; a JSON-RPC batch charges per element.
  - `call(network, method, params)` — single JSON-RPC 2.0 call. EVM chains
    speak `eth_*`; non-EVM (Solana / Bitcoin-family / NEAR / Sui / XRP
    Ledger / Polkadot) speak their native JSON-RPC.
  - `batch(network, requests)` — JSON-RPC batch, priced per element.
  - `SUPPORTED_NETWORKS` (40 curated chains) + `NETWORK_ALIASES` (eth, arb,
    op, matic, bnb, avax, sol, btc, xrp, dot, ...). Unknown well-formed slugs
    fall through server-side to `{slug}-mainnet`, so new Tatum chains work
    without an SDK update.
  - New types: `RpcResponse` (JSON-RPC envelope + `network` / `cache_hit` /
    `tx_hash` gateway metadata), `RpcError`.
- **`VideoClient.generate()` new Seedance parameters** (backend 2026-06-02):
  - `last_frame_url` — first-and-last-frame interpolation: the model tweens
    from `image_url` (first frame) to `last_frame_url` (final frame).
    Requires `image_url` + a Seedance model. Priced as image-to-video.
  - `reference_image_urls` — omni / multi-reference: up to 9 reference images
    for character/style consistency (Seedance 2.0 only); cite them as
    "image 1", "image 2" in the prompt. Mutually exclusive with `image_url` /
    `last_frame_url` / `real_face_asset_id`.
  - token360 passthroughs that were already live upstream: `aspect_ratio`,
    `seed`, `watermark`, `return_last_frame`.
  - Client-side validation mirrors the backend mutual-exclusion rules.

### Changed
- **Free-tier router table rebuilt from a 2026-06-07 live sweep** (every
  visible free model probed):
  - `nvidia/qwen3-next-80b-a3b-thinking` hit NVIDIA end-of-life 2026-05-21
    (HTTP 410) — dropped as COMPLEX/REASONING primary. COMPLEX →
    `nvidia/qwen3-coder-480b` (871ms probe); REASONING →
    `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (681ms, explicit
    reasoning + vision).
  - `nvidia/mistral-small-4-119b` is timing out upstream (3/3 probes >60s) —
    dropped as SIMPLE primary and from all fallback chains.
  - `nvidia/deepseek-v4-flash` RECOVERED from the 05-09 NIM regression
    (896ms probe) — reinstated as SIMPLE primary.
- README free-model tables updated to match (qwen3-next retired,
  mistral-small flagged as timing out); sweep example pruned.

## 0.38.1 — 2026-06-06

### Changed
- **GLM flat-rate pricing fully retired.** Z.AI's remaining launch promos ended
  2026-06-06: `zai/glm-5` now bills per-token at $0.60/$1.92 and
  `zai/glm-5-turbo` at $1.20/$4.00 (no more flat $0.001/call anywhere in the
  family; glm-5.1 stays $1.40/$4.40). README ZAI section rewritten.
- **`zai/glm-5` removed from the ECO COMPLEX router fallback chain** — its slot
  existed only for the flat-rate pricing; at $0.60/$1.92 the existing per-token
  chain (deepseek-v4-pro $0.435/$0.87 first) is both cheaper and stronger.

## 0.38.0 — 2026-06-05

### Added
- **`SpeechClient` — BlockRun Voice (ElevenLabs TTS + sound effects).**
  - `generate()` (alias `speak()`) → `POST /v1/audio/speech` — OpenAI-compatible
    text-to-speech. Models: `elevenlabs/flash-v2.5` (default, $0.05/1k chars),
    `elevenlabs/turbo-v2.5` ($0.05/1k), `elevenlabs/multilingual-v2` ($0.10/1k),
    `elevenlabs/v3` ($0.10/1k). Voice aliases (sarah, george, laura, charlie,
    river, roger, callum, harry) or raw ElevenLabs voice_ids; `response_format`
    mp3/opus/pcm/wav; optional `speed` 0.7–1.2. Price scales with character
    count, minimum $0.001/request.
  - `sound_effect()` → `POST /v1/audio/sound-effects` — cinematic sound effects
    up to 22s, flat $0.05/generation (`elevenlabs/sound-effects`).
  - `list_voices()` → `GET /v1/audio/voices` — free voice discovery
    (rate-limited 60 req/min/IP).
  - New types: `SpeechResponse`, `SpeechAudio`.
- **xAI catalog additions (resold via OpenRouter credit pool, 2026-06-04):**
  `xai/grok-4.3` ($1.50/$4.00, 1M context, reasoning + vision) and
  `xai/grok-build-0.1` ($1.50/$3.00, 256K, fast agentic coding). Added to the
  chat sweep script and README. Older Grok chat SKUs (grok-3/4/4.1-fast
  families) are now hidden from `/v1/models`; direct calls still work.

### Changed
- **`zai/glm-5.1` launch promo ended (2026-06-05)** — now bills per-token at
  $1.40/$4.40 instead of flat $0.001/call. Removed from the ECO COMPLEX router
  fallback chain (it became the most expensive option there); `zai/glm-5`
  (still flat $0.001/call) takes the cheap long-context fallback slot.
- **`deepseek/deepseek-v4-pro` pricing corrected to $0.435/$0.87** — DeepSeek
  made the 75% launch promo the permanent list price after 2026-05-31 (README
  and router comments previously said the promo would expire back to list).

## 0.37.0 — 2026-06-01

### Fixed
- **Concurrent Solana payments now reach ~100% success.** Sharing one
  `SolanaLLMClient` / `AsyncSolanaLLMClient` across concurrent paid requests from
  a single wallet previously hit `invalid_exact_svm_payload_amount_mismatch` and
  `authorization already used` (replay) rejections under load (~3-10% failures),
  because the underlying x402 client is not concurrency-safe and a rejected
  payment couldn't recover. Two fixes:
  - A per-client signing lock (`threading.Lock` for sync, lazy `asyncio.Lock` for
    async) serialises the fast nonce/signature critical section.
  - A **whole-request payment retry**: a non-permanent payment rejection re-runs
    the entire request with a fresh 402 probe + fresh signature (new nonce,
    correct amount, current blockhash), for sync/async and streaming/non-stream
    (streaming only before the first chunk, so output is never replayed). New
    `_is_unrecoverable_payment_error` narrows the no-retry set to genuinely
    terminal cases (no funds / bad key / denylisted).
  - Verified at concurrency 10 on a shared client: opus-4.7, gemini-3.1-pro and
    gpt-5.5 all went from ~69-99% to **100/100**.

## 0.35.0 — 2026-05-31

### Added

- **`response_format` (JSON mode) and `stop` sequences on chat.** The gateway
  now honors both OpenAI params on `/v1/chat/completions` — natively for
  OpenAI/Azure, and emulated for Anthropic/Bedrock (a raw-JSON system
  instruction with code-fence stripping for `{"type": "json_object"}`; `stop`
  mapped to `stop_sequences`). Threaded through `chat`, `chat_completion`, and
  `chat_completion_stream` on both `LLMClient` and `SolanaLLMClient` (sync and
  async). Example: `client.chat("openai/gpt-4o", "...", response_format={"type": "json_object"})`.
- **Genuine `openai/gpt-4o` and `openai/gpt-4o-mini`** documented in the README
  pricing table (gpt-4o $2.50/$10.00 · 128K; gpt-4o-mini $0.15/$0.60 · 128K).
  The gateway no longer substitutes gpt-5.x for these IDs.

## 0.34.0 — 2026-05-29

### Fixed

- **`SolanaLLMClient` no longer truncates long chats and slow images at 60s.**
  The historical flat `DEFAULT_TIMEOUT = 60.0` applied to every method
  on the mega-class — chat, image, music, search, X, exa, pyth — while
  the Base SDK splits the same surface across per-use-case clients
  (`LLMClient=120s`, `ImageClient=200s`, `MusicClient=210s`,
  `VideoClient=360s`). Long chats with high `max_tokens`, slow image
  generations, and deep search queries were silently dying inside the
  SDK at 60s. Raises the flat `DEFAULT_TIMEOUT` to `120.0` (matches
  Base chat) and introduces per-use-case constants
  (`DEFAULT_CHAT_TIMEOUT`, `DEFAULT_IMAGE_TIMEOUT`,
  `DEFAULT_SEARCH_TIMEOUT`, `DEFAULT_FAST_TIMEOUT`). Each request now
  carries the timeout for its *workload* rather than the single client
  default: `image()` / `image_edit()` use `DEFAULT_IMAGE_TIMEOUT` (200s),
  `search()` and the `exa_*` methods use `DEFAULT_SEARCH_TIMEOUT` (300s),
  and chat uses the 120s baseline — sync **and** async. Closes #7.
- **`solana_key_to_bytes()` now wraps every failure in the documented
  `ValueError("Invalid Solana private key: …")`.** A bare
  `except ValueError: raise` used to let modern `base58`'s raw
  "Invalid character" error escape past the wrapper, so callers (and the
  `test_invalid_key_raises` test) matching on the documented message
  broke. All decode failures are now wrapped consistently.
- **`transaction_simulation_failed` no longer wastes 5+ minutes on
  pointless retries.** Adds a `_PERMANENT_PAYMENT_PATTERNS` table
  mirroring the gateway-side `blockrun-sol/src/lib/x402-solana.ts`
  `PERMANENT_ERRORS` classification. `_should_fallback_solana` now
  short-circuits when the exception's reason matches a permanent
  pattern — even when the exception type itself is "transient"
  (`httpx.Timeout`, `httpx.NetworkError`). Worst-case wall-clock for
  a deterministic Solana settlement failure drops from ~5min
  (3 generation attempts) to one attempt's worth. Closes #6.

### Added

- New module-level helpers:
  - `_is_permanent_payment_error(reason: str) -> bool` — case-insensitive
    substring match against the permanent classification, used by both
    the streaming fallback decision and any future retry classifier so
    one policy applies everywhere.
  - `DEFAULT_CHAT_TIMEOUT`, `DEFAULT_IMAGE_TIMEOUT`,
    `DEFAULT_SEARCH_TIMEOUT`, `DEFAULT_FAST_TIMEOUT` constants
    (importable from `blockrun_llm.solana_client`) so callers can use
    the same numbers as the SDK does.

### Added

- **Per-call `timeout=` override on every long-running public method**
  (level 2 of #7) — `chat`, `chat_completion`, `chat_completion_stream`,
  `image`, `image_edit`, `search`, sync and async. The kwarg wins over
  the per-use-case default and the constructor value, so a single
  oversized request can raise (or tighten) its own budget without
  reconfiguring the client:

  ```python
  client.chat_completion(model, messages, max_tokens=8192, timeout=240)
  client.image("...", model="openai/gpt-image-2", timeout=300)
  ```
- **`image_timeout` / `search_timeout` constructor parameters** on both
  `SolanaLLMClient` and `AsyncSolanaLLMClient` (defaulting to
  `DEFAULT_IMAGE_TIMEOUT` / `DEFAULT_SEARCH_TIMEOUT`) — mirrors the
  per-client tuning the Base SDK gets from separate `ImageClient` /
  search-aware `LLMClient` classes.

### Changed

- **`SolanaLLMClient(..., timeout=<float>)` still works**, but the
  default value of the constructor parameter is now
  `DEFAULT_CHAT_TIMEOUT` (120s) instead of the old 60s, and it governs
  the **chat** baseline specifically; image and search read from their
  own constructor parameters / constants. Callers passing an explicit
  value are unaffected.

### Notes

- 18 Base SDK clients still emit the generic
  `PaymentError("Payment was rejected. Check your wallet balance.")` —
  see the v0.32.0 follow-up note. Tracked separately.

## 0.33.0 — 2026-05-29

### Added
- **`anthropic/claude-opus-4.8`** ($5/$25 per M, 1M context, 128K output,
  agentic coding + adaptive thinking) — Anthropic's most capable Claude.
  Promoted to `PREMIUM_TIERS["COMPLEX"]` primary; opus-4.7 and opus-4.5
  retained as fallbacks. Also replaces opus-4.7 in the
  `PREMIUM_TIERS["REASONING"]` fallback chain. Added to the README pricing
  table and `examples/sweep_all_chat_models.py`.

## 0.32.0 — 2026-05-28

### Fixed
- **Image generation 202 + poll slow path** now handled transparently in both
  `ImageClient.generate()` / `.edit()` (Base) and `SolanaLLMClient.image()` /
  `.image_edit()` (Solana). Slow models (`openai/gpt-image-2`,
  `openai/dall-e-3`, `google/nano-banana-pro` at 4K, etc.) routinely exceed the
  gateway's 30s inline window and come back as `202` + `poll_url` instead of
  the finished image. The Solana path used to pass the job stub straight to
  `ImageResponse(**data)` and crash with a Pydantic ValidationError ("missing
  field `data`"); the Base path raised a confusing `APIError 202`. Both now
  poll the same `poll_url` with the same PAYMENT-SIGNATURE on `IMAGE_POLL_INTERVAL_SECONDS`
  (5s default) until `status: completed`, then return the parsed `ImageResponse`.
  Settlement only happens on the completed poll, so timing out the budget
  (`IMAGE_POLL_BUDGET_SECONDS`, 300s default) raises `APIError 504` and **no
  payment is taken**.
- **PaymentError now preserves the gateway's real failure reason.** On a 402
  retry response, the SDK used to raise a generic
  `"Payment rejected. Check your Solana USDC balance."` — losing the
  facilitator's actual reason (`transaction_simulation_failed`,
  `insufficient_funds`, `payment_expired`, etc.). The new
  `PaymentError(message, *, status_code=..., response=...)` keyword args
  carry the gateway body so callers and upstream proxies can surface the
  real reason. All four `SolanaLLMClient` retry paths (sync raw, sync get,
  sync stream, async post, async stream) and the Base `ImageClient` retry
  use the shared `validation.build_payment_rejected_error` helper.

### Changed
- **`PaymentError` constructor is now keyword-extended.** Existing
  `PaymentError("...")` calls are unchanged. The two new optional kwargs are
  `status_code: Optional[int]` and `response: Optional[dict]`.

### Notes for sidecar / proxy authors
- `blockrun-litellm >= 0.3.9` surfaces `PaymentError.response.details` on
  the 402 HTTP body. If you wrap `PaymentError` yourself, pull
  `exc.response.get("details")` for the structured facilitator reason.
- Follow-up: 18 other Base SDK clients (`client.py`, `phone.py`,
  `realface.py`, `surf.py`, `voice.py`, etc.) still inline the legacy
  `raise PaymentError("Payment was rejected. Check your wallet balance.")`
  pattern. They should migrate to `build_payment_rejected_error` in a
  follow-up PR — not blocking, but customers debugging settlement
  failures on those endpoints still lose context until then.

## 0.31.0 — 2026-05-27

### Added
- **`google/gemini-3.5-flash`** — Google's newest-generation Flash with built-in
  thinking mode: frontier-class quality at Flash speed and pricing ($0.50/M in,
  $3.00/M out, 1M context). Now live in production. Added to the README model
  pricing table and wired into the smart router's COMPLEX tier as the leading
  fallback (ahead of `google/gemini-3-flash-preview`, which remains available).

## 0.30.1 — 2026-05-26

### Changed
- **Default image-edit model is now `openai/gpt-image-2`** (was `openai/gpt-image-1`)
  across `ImageClient.edit()`, `LLMClient.image_edit()` (sync + async), and
  `SolanaLLMClient.image_edit()`. Matches the production `/v1/images/image2image`
  schema default and aligns Python, TypeScript, and Go SDKs. Pass `model=` explicitly
  to keep using the cheaper `gpt-image-1`.

## 0.30.0 — 2026-05-26

### Added
- **Multi-image fusion across all edit entry points.** The `image` parameter
  now accepts `Union[str, List[str]]` on `ImageClient.edit()`,
  `LLMClient.image_edit()` (sync + async), and `SolanaLLMClient.image_edit()`
  — pass a single base64 `data:image/...` data URI to edit one image, or a list
  of 2–4 URIs to fuse them (e.g. a subject photo + a brand logo). Matches the
  now-live `/v1/images/image2image` contract, which previously rejected arrays
  with `400 "expected string, received array"`. Single-string calls are
  unchanged and fully backward compatible. Fusion caps mirror the server:
  `openai/*` up to 4 source images, `google/*` (Nano Banana) up to 3; a `mask`
  cannot be combined with multiple source images.

### Fixed
- Documented the full set of edit-capable models (`openai/gpt-image-1`,
  `openai/gpt-image-2`, `google/nano-banana`, `google/nano-banana-pro`) and
  corrected the `edit()`/`image_edit()` docs, which incorrectly claimed a plain
  URL was accepted — the route requires a base64 `data:image/...` data URI.

## 0.29.0 — 2026-05-25

### Added
- **`RealFaceClient` — real-person face enrollment via x402.** RealFace
  registers a *real person's* likeness (vs. `PortraitClient`, which is for
  AI-generated characters). The asset works exactly like a Virtual Portrait
  on Seedance 2.0 / 2.0-fast — both return a `ta_xxxxxxxx` id you pass as
  `real_face_asset_id` on `VideoClient.generate()` — but enrollment proves
  the rights-holder is the person in the photo via a brief on-phone liveness
  check. **No KYC.** Three-step flow:
  - `init(name)` — *free*, rate-limited. Returns a `group_id` + an `h5_link`
    the real person scans on their phone.
  - `status(group_id)` / `wait_for_active(group_id)` — *free*. Poll until the
    person finishes the liveness check.
  - `enroll(name, image_url, group_id)` — **$0.01 USDC**, one-time. Settles
    only after the face matches the live capture, so `425` (group not active),
    `422` (face mismatch), and `502` (upstream failure) return errors with no
    charge.

  Plus `list_realfaces()` over the free `GET /v1/wallet/<address>/realfaces`
  endpoint.

  ```python
  from blockrun_llm import RealFaceClient
  faces = RealFaceClient()
  init = faces.init(name="Jane — spokesperson")  # show init.h5_link as a QR
  faces.wait_for_active(init.group_id)           # they do the phone check
  rf = faces.enroll(name="Jane — spokesperson",
                    image_url="https://example.com/jane.jpg",
                    group_id=init.group_id)
  print(rf.asset_id)  # ta_… → pass as real_face_asset_id on Seedance 2.0
  ```

- **`RealFaceInit`, `RealFaceStatus`, `RealFaceEnrollment`, `RealFaceList`,
  `RealFaceListItem`** exported from the package root.

### Changed
- **Reversed the v0.28.1 "real-person video is unsupported" stance.**
  Real-person likeness is now supported through the no-KYC RealFace liveness
  flow above (KYC is no longer required). The `VideoClient` class/parameter
  docstrings, the `real_face_asset_id` validator message, and the README now
  describe `real_face_asset_id` as accepting **either** a Virtual Portrait
  (`PortraitClient`, $0.01) **or** a RealFace (`RealFaceClient`, $0.01). No
  wire-format change — both still pass the same `ta_` id. `seedance-1.5-pro`
  does not support either asset type.

## 0.28.1 — 2026-05-23

### Added
- **`PortraitClient` — Virtual Portrait enrollment via x402.** Wraps
  `POST /v1/portrait/enroll` ($0.01 USDC, one-time, no KYC) and the
  free `GET /v1/wallet/<address>/portraits` listing endpoint. Enroll an
  AI character image, get back a `ta_xxxxxxxx` asset id, then reuse it
  as `real_face_asset_id` on `VideoClient.generate()` for Seedance 2.0 /
  2.0-fast to keep the same character across multiple videos. Settlement
  is held until upstream registration succeeds, so failed enrollments
  (content filter, image too large) return 502 with no charge.

  ```python
  from blockrun_llm import PortraitClient
  p = PortraitClient().enroll(
      name="My Spokesperson",
      image_url="https://example.com/character.jpg",
  )
  print(p.asset_id)              # ta_abcdef1234567890
  print(p.settlement.tx_hash)    # 0x9f3a…
  ```

- **`PortraitEnrollment`, `PortraitUsage`, `PortraitSettlement`,
  `PortraitList`, `PortraitListItem`** exported from the package root.

### Changed
- **`VideoClient` Seedance docs realigned with the (then-)dropped
  RealFace path.** _(Reversed in 0.29.0 — real-person video is now
  supported via the no-KYC RealFace liveness flow.)_ At the time, the
  `VideoClient` class docstring, the `real_face_asset_id` parameter
  docstring, the validator error message, and the README example were
  changed to describe `real_face_asset_id` exclusively as a Virtual
  Portrait (`POST /v1/portrait/enroll`, $0.01, no KYC). No behavior
  change — the wire format (the `ta_` id) is unchanged.

## 0.28.0 — 2026-05-22

### Added
- **`VideoClient.generate()` — face-reference, resolution, and audio
  controls** to align with the documented `/v1/videos/generations` schema:
  - `real_face_asset_id="ta_xxxxxx"` — condition Seedance 2.0 fast/pro on
    a Virtual Portrait or Token360 RealFace asset. Validates the `ta_`
    prefix and is mutually exclusive with `image_url`.
  - `resolution="360p" | "480p" | "720p" | "1080p" | "4K"` — drop to 480p
    for ~half the per-clip Seedance cost; bump to 1080p / 4K for higher
    fidelity. Grok ignores this field.
  - `generate_audio=True/False` — override Seedance's default (audio on
    for text-to-video, off for image- or face-conditioned). Grok ignores.

### Changed
- Refreshed Seedance pricing in the `VideoClient` docstring and README
  to match the live per-M-token billing (token360 charges by tokens at
  ~20,256 tok/sec at 720p), replacing the old per-second figures:
  - `bytedance/seedance-1.5-pro` — $4.32/M (flat) ≈ $0.46 / 5s 720p
  - `bytedance/seedance-2.0-fast` — $11.20/M text · $6.60/M image
  - `bytedance/seedance-2.0`       — $14.00/M text · $8.60/M image
  - `xai/grok-imagine-video` unchanged at $0.050/sec.

## 0.27.0 — 2026-05-22

### Added
- **Opt-in per-transaction log to a project-local folder.** Pass
  `transaction_log=True` to `LLMClient`, `AsyncLLMClient`, `SolanaLLMClient`,
  or `AsyncSolanaLLMClient` (or set `BLOCKRUN_TX_LOG=1`) and every paid call
  appends one plain-text row to `./log/transactions.log`:

  ```
  2026-05-21 15:44:46  chat  anthropic/claude-sonnet-4.6    in=    3  out=4  $0.034137  0x6513d128…
  ```

  Columns: timestamp, endpoint tag, model (left-padded 30), prompt/completion
  tokens, USD cost (6 decimals), and the first 10 chars of the on-chain
  settlement hash (Base tx hash or Solana signature). The hash is decoded
  from the `X-PAYMENT-RESPONSE` header the facilitator returns after
  settlement, so each row is verifiable against BaseScan / Solscan with one
  click — the row matches what hit the ledger.

  Pass a string/Path instead of `True` to choose a different directory.
  Disabled by default; no impact on the existing `~/.blockrun/cache`,
  `~/.blockrun/data/`, or `~/.blockrun/cost_log.jsonl` layers — this lives
  in its own folder next to your code.

- **`TransactionLogger`, `decode_settlement_header`, `format_row`** are
  exported from the package root for callers who want to build their own
  reconciliation tooling on top of the same primitives.

## 0.26.0 — 2026-05-18

### Added
- **`PhoneClient` — Twilio-backed phone lookup + number provisioning via x402.**
  New module `blockrun_llm/phone.py` wraps the backend's `/v1/phone/*` partner
  endpoints. Methods:
  - `lookup(phone_number)` — carrier + line-type ($0.01)
  - `lookup_fraud(phone_number)` — adds SIM-swap / call-forwarding signals ($0.05)
  - `buy_number(country="US", area_code=None)` — provision a US/CA number with a
    30-day lease bound to your wallet ($5.00). Settlement is held until Twilio
    confirms the purchase, so failed buys never charge your wallet.
  - `renew_number(phone_number)` — extend by 30 days ($5.00)
  - `list_numbers()` — list your active numbers ($0.001)
  - `release_number(phone_number)` — return a number to the pool (free, still
    flows through x402 for wallet-identity verification)
  Use the provisioned number as the `from_` caller ID in `VoiceClient.call()`.

- **`SurfClient` — asksurf.ai crypto-data gateway via x402.** New module
  `blockrun_llm/surf.py` wraps `/v1/surf/*` and exposes ~83 endpoints covering
  exchange data, on-chain SQL, prediction markets (Polymarket + Kalshi),
  wallet/social analytics, and project intelligence. Tiered pricing matches
  the backend: tier 1 / 2 / 3 → $0.001 / $0.005 / $0.020. API:
  - `SurfClient.endpoints()` — full discovery catalog
  - `SurfClient.endpoint_info(path)` / `SurfClient.price(path)` — single-endpoint metadata
  - `client.get(path, params)` / `client.post(path, body)` — direct callers
  - `client.call(path, params=…, body=…)` — auto-routes GET vs POST from the catalog
  Required-param validation runs client-side before the network round trip.

### Changed
- **`VoiceClient.call()` docs reflect new `from` resolution** on the backend:
  if `from_` is omitted and your wallet owns exactly one active number, the
  backend auto-picks it; 0 owned → 403 `no_active_number`; 2+ owned → 400
  `ambiguous_from` with the candidate list in the error body. No code change
  was needed — the SDK already forwarded `from_` correctly — but the docstring
  was stale.

## 0.25.0 — 2026-05-16

### Added
- **`VoiceClient` — AI-powered outbound phone calls via x402.** New module
  `blockrun_llm/voice.py` wraps the backend's `POST /v1/voice/call` (paid,
  $0.54/call) and `GET /v1/voice/call/{call_id}` (free polling). The AI agent
  dials a US/Canada E.164 number and conducts a real-time conversation
  following your `task` instructions; STT + LLM + TTS are handled upstream by
  Bland.ai. Full pass-through for `from`, `voice` (7 presets + custom Bland
  IDs), `max_duration` (1–30 min), `language`, `first_sentence`,
  `wait_for_greeting`, `interruption_threshold`, and `model` tier (base /
  enhanced / turbo). Status polling returns the full Bland call record
  (status, transcript, recording URL, ended_reason). Exported as `VoiceClient`
  from `blockrun_llm`. See README "Voice Calls" section for usage.

## 0.24.0 — 2026-05-14

### Changed
- **Default Solana RPC is now BlockRun's proxy** —
  `SolanaLLMClient` / `AsyncSolanaLLMClient` resolve their RPC
  endpoint to ``https://sol.blockrun.ai/api/v1/solana/rpc`` when no
  ``SOLANA_RPC_URL`` env var or explicit ``rpc_url`` arg is set.
  This is BlockRun's own multi-region, Tatum-backed Solana JSON-RPC
  proxy. It is free for anyone using the SDK — the cost is bundled
  into LLM inference fees you already pay. Method-aware caching on
  the server (``getLatestBlockhash`` at 30s TTL) collapses bursty
  signing traffic to a handful of upstream RPC calls, so partners
  no longer need to register Helius / Tatum / QuickNode for typical
  loads.

  The previous default ``https://api.mainnet-beta.solana.com`` is
  still reachable via ``SOLANA_RPC_URL=...`` but is no longer the
  default — its public rate limit (~10-40 RPS) is too aggressive
  for any real concurrency.

  No code change required to opt in: upgrade and you're using it.
  To stay on a private Helius / Tatum / QuickNode RPC, set
  ``SOLANA_RPC_URL`` (the 0.23.0 env-var mechanism is unchanged).

### Deprecated
- **`XClient` (BlockRun `/v1/x/*` AttentionVC integration)** — the
  backend ``/v1/x/*`` endpoints were removed on 2026-04-30. All
  ``XClient`` method calls now return HTTP 404 until a replacement
  X/Twitter data upstream is reintroduced. The class is kept in the
  SDK so existing imports do not break; instantiation now emits a
  ``DeprecationWarning`` so callers can migrate cleanly when a
  replacement ships.

## 0.23.0 — 2026-05-14

### New
- **Custom Solana RPC support via env vars** — Solana clients
  (`SolanaLLMClient` + `AsyncSolanaLLMClient`) now resolve their RPC
  endpoint from explicit args, then these env vars, then the public
  default:
  - ``SOLANA_RPC_URL`` — the JSON-RPC endpoint URL. Use this when
    your provider embeds auth in the URL (Helius style:
    ``https://mainnet.helius-rpc.com/?api-key=...``).
  - ``SOLANA_RPC_API_KEY`` — convenience shortcut for the common
    ``x-api-key: <value>`` header style (Tatum, some Triton tiers).
    Internally becomes ``SOLANA_RPC_HEADERS='{"x-api-key":"..."}'``.
  - ``SOLANA_RPC_HEADERS`` — JSON dict for arbitrary header auth
    (``'{"x-api-key":"...","x-rate-tier":"pro"}'``).

  This unblocks production traffic — the public
  ``api.mainnet-beta.solana.com`` rate-limits aggressively
  (~10-40 RPS) and a partner deploying behind a free-tier Helius
  key was seeing failures at 30-100 concurrent requests.

  Previously the only way to switch RPCs was to edit
  ``_adapter.py`` source; that change is lost on every upgrade.
  Env vars make this idempotent across releases.

- **Header-auth Solana gateways (Tatum, header-only Triton) now
  work** — the upstream x402 SDK's
  ``register_exact_svm_client`` only takes ``rpc_url``, not custom
  headers, so the underlying ``solana.rpc.api.Client`` was always
  built without ``extra_headers``. We now pre-populate the SVM
  scheme's client cache with a properly-configured ``SolanaClient``
  before any payment payload is constructed.

### Configuration example

For Tatum (header-auth):
```bash
export SOLANA_RPC_URL=https://solana-mainnet.gateway.tatum.io
export SOLANA_RPC_API_KEY=t-...
```

For Helius (URL-embedded auth):
```bash
export SOLANA_RPC_URL='https://mainnet.helius-rpc.com/?api-key=...'
```

For arbitrary header schemes:
```bash
export SOLANA_RPC_URL=https://your.gateway/...
export SOLANA_RPC_HEADERS='{"x-api-key":"...","x-rate-tier":"pro"}'
```

### Verified e2e
- Live test against ``solana-mainnet.gateway.tatum.io`` with
  ``x-api-key`` header — the signing pipeline (blockhash fetch +
  TransferChecked tx construction + signature) completed
  end-to-end through Tatum and submitted the payment to BlockRun's
  gateway. (Final on-chain settlement failed for an unrelated
  reason: the test wallet was empty.)

### Notes for partners hitting RPC rate limits
- Helius free tier is 10 RPS — adequate for low QPS, not for
  bursty 50-100 concurrent. Move to Helius Developer ($99/mo,
  25 RPS) or Tatum (200 RPS).
- A separate ``0.24.0`` will add client-side blockhash caching so
  ~10 RPS of paid traffic resolves to <1 RPS of upstream RPC calls
  — at that point Helius free becomes viable for most production
  loads. Tracked separately because the change touches the x402
  scheme cache more invasively.

## 0.22.1 — 2026-05-12

### Fixed
- **Tool calling on Solana.** `SolanaLLMClient.chat_completion`,
  `SolanaLLMClient.chat_completion_stream`,
  `AsyncSolanaLLMClient.chat_completion`, and
  `AsyncSolanaLLMClient.chat_completion_stream` now accept ``tools`` /
  ``tool_choice`` kwargs and forward them to the upstream model.
  Previously the parameters were missing from the Solana SDK methods so
  partners couldn't use function calling on the Solana chain — but the
  BlockRun backend always supported the field uniformly; the SDK was
  the bottleneck.

  Live-verified: ``client.chat_completion("nvidia/deepseek-v4-flash",
  [...], tools=[get_weather], tool_choice="auto")`` returned
  ``tool_call: get_weather('{"city": "Tokyo"}')`` against
  ``sol.blockrun.ai``.

## 0.22.0 — 2026-05-12

### New
- **``AsyncSolanaLLMClient``** — async counterpart of
  ``SolanaLLMClient``. Mirrors the sync API for chat completions (both
  non-streaming and streaming) so ``asyncio`` callers don't need to
  thread-pool around blocking I/O. Built on the async ``x402Client``
  (instead of ``x402ClientSync``) + ``httpx.AsyncClient``. Public
  surface for the first release: ``chat()``, ``chat_completion()``,
  ``chat_completion_stream()``, ``list_models()``, ``close()`` plus
  ``__aenter__`` / ``__aexit__``. Image / Exa / Predexon / Music
  endpoints are still sync-only on Solana (they'll follow if there's
  demand). Same retry policy and ``fallback_models`` semantics as
  every other streaming client.
- **Paid streaming now writes to ``~/.blockrun/cost_log.jsonl`` and
  ``~/.blockrun/data/``** — closing the audit-trail gap that 0.20.x
  introduced. ``LLMClient`` (sync + async) and ``SolanaLLMClient``
  (sync + new async) all accumulate streamed content during the SSE
  iteration, then call ``save_to_cache`` once ``data: [DONE]`` arrives,
  building a synthetic ``chat.completion`` response so the local
  archive matches the non-stream paid path one-for-one. Free models
  skip the archive (``cost_usd == 0``). Failures during the stream do
  not produce a partial archive row.

### Verified e2e
- Async Solana streaming via ``AsyncSolanaLLMClient.chat_completion_stream``
  against ``sol.blockrun.ai`` with the free
  ``nvidia/deepseek-v4-flash`` model: 2 content chunks,
  ``"Hello! How can I"``, on the second attempt (first hit a
  transient NVIDIA NIM upstream timeout that resolved itself).
- 12/12 Base streaming unit tests + 6/6 Solana streaming unit tests
  still pass — the archive-on-completion change is additive and
  doesn't touch the existing assertions.

## 0.21.0 — 2026-05-12

### New
- **Streaming on Solana.** `SolanaLLMClient.chat_completion_stream(...)`
  is now a thing, mirroring the Base `LLMClient` API one-for-one:
  yields `ChatCompletionChunk` per SSE `data:` line, does the 402 →
  sign-locally-with-SVM-x402 → retry-with-PAYMENT-SIGNATURE dance
  before the first chunk, supports the same retry policy (5xx ×3 with
  1s/2s/4s backoff) and `fallback_models` chain walking.
- Constraint: like Base, fallback can only fire **before** the first
  chunk is yielded — once any chunk has reached the caller, switching
  models would concatenate two distinct responses.
- Async is not yet implemented for the Solana client (consistent with
  the rest of `SolanaLLMClient` which is sync-only today).

### Tests
- 6 new mock-based unit tests in `tests/unit/test_streaming_solana.py`:
  free-model direct streaming, paid-model sign-and-retry, recovery
  after 2× 503, raising after exhausted retries, fallback-chain
  walking, and payment-rejected → `PaymentError`.

### Verified e2e
- Live call against `sol.blockrun.ai` with the free
  `nvidia/deepseek-v4-flash` model: 2 content chunks, content
  "Silence.", 0.8s.

## 0.20.1 — 2026-05-12

### Improved
- **Streaming 5xx retry policy.** `_stream_with_payment` now retries
  transient upstream errors (500 / 502 / 503 / 504) up to three times per
  phase with exponential backoff (1s / 2s / 4s), instead of the single
  retry shipped in 0.20.0. Both the unauthenticated probe and the
  paid retry honor the same policy. Tuned for NVIDIA NIM upstream
  flakiness on free models — most transient hiccups now self-heal
  before bubbling up to the caller. Exposed as
  `LLMClient._STREAM_5XX_STATUSES` / `_STREAM_5XX_BACKOFFS` so callers
  can monkey-patch the policy in tests or override at runtime.
- **`fallback_models` parameter on `chat_completion_stream`** (sync +
  async). Walks the chain when the primary upstream produces a retriable
  error (timeouts, network errors, 5xx after exhausting in-band retries).
  **Constraint:** fallback only triggers *before the first chunk is
  yielded* — once any byte has reached the caller, switching upstreams
  would concatenate two distinct responses. After-first-chunk failures
  propagate to the caller as before.

### Tests
- Six new unit tests in `tests/unit/test_streaming.py` covering:
  recovery after two 503s, raising after exhausting retries, retry on
  the paid (post-402) retry leg, fallback to a healthy model after a
  primary 503-storm, no fallback after a chunk has been yielded, and
  no fallback on a non-retriable 4xx.

## 0.20.0 — 2026-05-11

### New

- **Server-Sent Events streaming for chat completions.** New methods
  `LLMClient.chat_completion_stream(...)` and
  `AsyncLLMClient.chat_completion_stream(...)` return an iterator of
  :class:`ChatCompletionChunk` objects, yielding one chunk per SSE event
  until the upstream emits `data: [DONE]`. The 402 → sign-locally →
  retry flow is identical to the non-streaming path; free models
  (e.g. `nvidia/deepseek-v4-flash`) stream directly without a payment
  dance. New types exported: `ChatCompletionChunk`, `ChatChunkChoice`,
  `ChatChunkDelta`. Validated end-to-end against the production
  `blockrun.ai` gateway (sync + async, free model). Caveats:
  `search_parameters` and the Responses-API models (`codex`,
  `gpt-5.4-pro`) reject streaming server-side with 400 — same constraint
  as the gateway. Six new unit tests cover the free path, paid 402-sign-
  retry path, payment rejection, and tolerance for malformed chunks.
- **Local billing / cost-tracking surface.** Every paid call now writes a
  `{ts, endpoint, cost_usd, model, wallet, network, client_kind}` row to
  `~/.blockrun/cost_log.jsonl`. New helpers on top:
  - `get_cost_log_summary(*, from_date, to_date, wallet, network, group_by)`
    — aggregate by `endpoint` / `model` / `wallet` / `network` /
    `client_kind` / `day` / `month`.
  - `export_cost_log_csv(...)` and `export_cost_log_json(...)` — render
    filtered per-call records, optionally to a file.
  - `python -m blockrun_llm.billing summary | export {csv|json}` CLI with
    `--from / --to / --wallet / --network / --group-by / --output` flags.
  Older 3-field cost-log rows remain readable; `by_endpoint` is still
  emitted as a backwards-compat alias when grouping by endpoint.
- **Predexon v2 typed helpers — full coverage across sync, async, Solana.**
  All three clients now expose the same 17 `pm_*` methods:
  - Canonical cross-venue (Tier 1): `pm_markets`, `pm_listings`, `pm_outcome`
  - Polymarket (Tier 1): `pm_polymarket_markets`, `pm_polymarket_events`,
    `pm_polymarket_markets_keyset`, `pm_polymarket_events_keyset`,
    `pm_polymarket_positions`, `pm_polymarket_trades`,
    `pm_polymarket_leaderboard`
  - Kalshi / Limitless (Tier 1): `pm_kalshi_markets`, `pm_limitless_markets`
  - Sports (Tier 1): `pm_sports_categories`, `pm_sports_markets`
  - Wallet identity (Tier 2): `pm_wallet_identity`, `pm_wallet_identities`,
    `pm_wallet_cluster`
- **`exa_*` methods on `LLMClient` (Base USDC).** `exa()`, `exa_search()`,
  `exa_find_similar()`, `exa_contents()`, `exa_answer()` — same surface and
  pricing as the existing `SolanaLLMClient` versions ($0.01/request for
  search / find-similar / answer, $0.002/URL for contents).
- **`fallback_models=[...]` on `chat()` and `chat_completion()`** (sync +
  async). On timeout, network error, or 5xx, the SDK transparently walks
  the list before raising. 4xx and `PaymentError` propagate immediately.
  Each fallback hop logs one line to stderr so the caller can see which
  model actually served the response.
- **`smart_chat()` uses the tier's fallback chain automatically.**
  `RoutingDecision` gained a `fallbacks: List[str]` field populated from
  the chosen tier; `smart_chat()` plumbs it through to `chat()`.
- **`examples/sweep_all_chat_models.py`** — runnable end-to-end sweep over
  every chat model the SDK exposes, with a forward-compat diff against
  `/v1/models`, async smoke, budget guard, and optional JSON output.
- **`examples/sweep_all_media_models.py`** — sister script for image and
  music models. Video is excluded by design (long polling, expensive).
- **New chat models in router / pricing tables:**
  - `anthropic/claude-opus-4.7` ($5/$25 per M, 1M context, 128K output,
    agentic coding + adaptive thinking) — promoted to
    `PREMIUM_TIERS["COMPLEX"]` primary; opus-4.5 retained as fallback.
  - `zai/glm-5.1` (flat $0.001/call, 200K context) — added to
    `ECO_TIERS["COMPLEX"]` fallback chain for long-context work.

### Changed

- **`/v1/images/models` is deprecated; image models live in `/v1/models`
  with `categories: ["image"]`.** `list_image_models()` (module-level,
  sync, async) and `list_all_models()` now read the unified catalog with
  the same return shape, so existing callers keep working without an
  extra request.
- **Pricing reads aligned with the current `/v1/models` schema.**
  `_get_model_pricing()` now reads nested `pricing.input` / `pricing.output`
  for paid models and `pricing.flat` for flat-billed models, falling back
  to the legacy top-level keys. Router cost estimates and savings %
  reflect the right numbers again, and flat-billed models compete in
  routing decisions on the right basis.
- **`FREE_TIERS["MEDIUM"]` primary** moved from `nvidia/deepseek-v4-flash`
  to `nvidia/llama-4-maverick`; v4-flash references in `AUTO_TIERS` /
  `ECO_TIERS` / `FREE_TIERS` fallback chains likewise redirected so the
  safety net hits a working model when the primary is unavailable.
- **ZAI GLM-5 family pricing** corrected from per-token to flat
  $0.001/call across the README pricing tables to match the catalog.
- **OpenAI dated-version responses** (e.g. `gpt-5.5-2026-04-20` for a
  request to `openai/gpt-5.5`) are no longer flagged as redirects — only
  base-id mismatches count.

### Removed

- `black-forest/flux-1.1-pro` — dropped from the README image table and
  from the media-sweep target list. Not in the live catalog.

## 0.19.0

- **Predexon v2 endpoints exposed via typed helpers.** All v2 endpoints went live in production on 2026-05-07 (`blockrun-web-00451-cnw`). The generic `pm()` / `pm_query()` passthrough already handled them, but agents can now discover the new shape from method names + docstrings. Ten new convenience methods on `LLMClient` — each is a thin wrapper, no breaking changes to the existing `pm()` API:
  - **Canonical cross-venue (Tier 1):** `pm_markets(**filters)`, `pm_listings(**filters)`, `pm_outcome(predexon_id)`. Predexon's unified data layer with cross-venue IDs across Polymarket, Kalshi, Limitless, Opinion, Predict.Fun.
  - **Polymarket keyset pagination (Tier 1):** `pm_polymarket_markets_keyset(**filters)`, `pm_polymarket_events_keyset(**filters)` — cursor-based for stable traversal of large result sets.
  - **Sports markets (Tier 1):** `pm_sports_categories()`, `pm_sports_markets(**filters)`.
  - **Wallet identity & clustering (Tier 2):** `pm_wallet_identity(wallet)` (GET), `pm_wallet_identities(addresses)` (POST, up to 200), `pm_wallet_cluster(address)` (GET on-chain relationship graph).
- `pm()` / `pm_query()` docstrings updated to advertise v2 examples and surface the Tier 1 / Tier 2 split inline.

## 0.18.0

- **DeepSeek V4 family in paid catalog.** Backend added `deepseek/deepseek-v4-pro` (1.6T MoE / 49B active, 1M context — strongest open-weight reasoner; MMLU-Pro 87.5, GPQA 90.1, SWE-bench 80.6, LiveCodeBench 93.5; **$0.50 in / $1.00 out per 1M under the 75% promo through 2026-05-31**, list $2.00/$4.00). The legacy `deepseek/deepseek-chat` and `deepseek/deepseek-reasoner` IDs are now V4 Flash non-thinking / thinking modes — repriced to **$0.20 in / $0.40 out per 1M, 1M context** (was $0.28/$0.42, 128K). Same upstream as `nvidia/deepseek-v4-flash` but on the paid endpoint with higher reliability and 5MB request bodies.
- **Smart router: free tier primaries repointed to visible models.** `FREE_TIERS["SIMPLE"]` was pinned to `nvidia/gpt-oss-120b` (now `hidden: true` in catalog — privacy-delisted from `/v1/models` though `available: true` for direct callers) and `FREE_TIERS["MEDIUM"]` to `nvidia/deepseek-v3.2` (hidden — NVIDIA NIM hung, backend redirects to v4-flash). Both are absent from `/v1/models`, so Python's pricing dict (built from that endpoint) could not resolve them and SmartChat silently fell through. Repointed primaries to visible IDs: `SIMPLE` → `nvidia/mistral-small-4-119b`, `MEDIUM` → `nvidia/deepseek-v4-flash`. Direct calls by full ID (`client.chat("nvidia/gpt-oss-120b", ...)`) still work — only auto-routing changed.
- **Smart router: V4 Pro promoted into reasoning fallbacks.** `AUTO_TIERS["REASONING"]` and `ECO_TIERS["REASONING"]` now list `deepseek/deepseek-v4-pro` as the first fallback after `deepseek-reasoner` (V4 Flash thinking stays primary because it's cheaper). `ECO_TIERS["COMPLEX"]` adds V4 Pro to fallbacks for harder reasoning tasks.
- README refresh: DeepSeek pricing table shows V4 Pro / V4 Flash chat / V4 Flash reasoner with correct prices and 1M context. NVIDIA free table notes that `gpt-oss-120b/20b` are hidden from `/v1/models` but still callable by direct ID (re-enabled 2026-04-30 after a brief privacy delisting).
- **`XClient` deprecated.** BlockRun's `/v1/x/*` (AttentionVC-partnered) integration was removed from the backend on 2026-04-30 (commit 80dcf52). The class is kept in the SDK so existing imports do not break, but instantiation now emits a `DeprecationWarning` — all calls return HTTP 404 until a replacement upstream is wired up.
- **DeepSeek V4 thinking + tool-call multi-turn now works.** Backend commit `f8a2d44` (2026-05-03) preserves `reasoning_content` on assistant messages with `tool_calls` for DeepSeek V4 thinking-mode (`deepseek-reasoner` / `deepseek-v4-pro`) — previously the streaming `/v1/messages` path stripped it, causing upstream 400 "reasoning_content in the thinking mode must be passed back" on tool-using multi-turn sessions, which the route then mis-classified as transient 503 → 5 retries with backoff on a deterministic failure. SDK `ChatMessage` already carried `reasoning_content` and `thinking` fields, so the fix is purely server-side; this entry exists so users seeing past failures know they're resolved.

## 0.17.1

- **Smart router: AUTO/ECO `SIMPLE` primaries promoted from `moonshot/kimi-k2.5` → `moonshot/kimi-k2.6`** (Moonshot's flagship — 256K context, vision + `reasoning_content`, $0.95 in / $4.00 out per 1M). The catalog now hides `kimi-k2.5` as superseded, so it no longer appears in `/v1/models` and the SDK could not resolve its pricing — routing was silently falling through to the next fallback. `kimi-k2.5` retained as the first fallback for clients explicitly pinned to its pricing.
- Doc refresh: README Smart Routing example output and SIMPLE tier table now reference `moonshot/kimi-k2.6`.

## 0.17.0

- **New flagship model: `openai/gpt-5.5`** (released 2026-04-23, first fully retrained base since GPT-4.5). 1M context, 128K output, native agent + computer use. Pricing $5.00 / $30.00 per 1M tokens.
- **Smart router: `PREMIUM_TIERS["MEDIUM"]` now points at `openai/gpt-5.5`**; `gpt-5.4` demoted to first fallback. The cost-savings baseline in `estimate_cost` was rebased from GPT-5.4 ($2.50/$15) to GPT-5.5 ($5.00/$30) so reported savings stay meaningful against the current flagship.
- Doc-example refresh: `AnthropicClient` cross-provider example and `examples/arbitrage_analyzer.py` `frontier` tier now reference `openai/gpt-5.5`.
- Reconciles `__version__` and `VERSION` (previously drifted at 0.16.1 vs 0.15.0); both now 0.17.0.

## 0.16.1

- **`ImageClient` default timeout 120s → 200s.** The gateway's per-call OpenAI
  timeout for `gpt-image-2` was bumped to 180s server-side (it routinely takes
  ~120-180s at 1536x1024 and larger), so the SDK's old 120s default was cutting
  the request before the server had a chance to return. New default leaves
  ~20s of buffer above the server cap. Existing users passing an explicit
  `timeout=` are unaffected.

## 0.16.0

- **VideoClient switches to async submit+poll**. Upstream `/v1/videos/generations`
  moved from sync to async on 2026-04-23 (submit returns a job id; client polls
  until completion). Public signature of `VideoClient.generate(...)` is unchanged
  — still blocks until the video is ready and returns `VideoResponse` with the
  MP4 URL and tx hash. Internally the client now signs once, submits, and
  replays the same signature on GET polls every 5s until upstream completes.
  Settlement only fires on the first completed poll, so upstream failure or
  budget exhaustion = zero charge.
- Added `budget_seconds` parameter to `generate()` (default 300s) to cap the
  polling window.
- Bumped advertised `max_timeout_seconds` on video requests from 300s to 600s
  so the signed auth stays valid across the full polling window.

## 0.15.0

- **New image model: `openai/gpt-image-2`** (ChatGPT Images 2.0). Reasoning-driven generation with multilingual text rendering + character consistency. Pricing: $0.06 for 1024² / $0.12 for 1536×1024 or 1024×1536. Supports both `client.generate()` and `client.edit()` via the `/v1/images/image2image` endpoint.
- **New video models: 3 ByteDance Seedance variants** on `VideoClient`:
  - `bytedance/seedance-1.5-pro` — $0.03/sec, 720p, 5s default (up to 10s).
  - `bytedance/seedance-2.0-fast` — $0.15/sec, ~60-80s generation, sweet-spot price/quality.
  - `bytedance/seedance-2.0` — $0.30/sec, 720p Pro quality.
  All support text-to-video and image-to-video. Pass the model ID to `VideoClient.generate(..., model=...)`.
- README Image/Video sections list new models; image editing section notes `gpt-image-1` and `gpt-image-2` as supported.
- Also: `pyproject.toml` version was stuck at 0.13.0 despite `__version__` saying 0.14.1 (prevented PyPI publishes from shipping the NVIDIA refresh). Both now aligned at 0.15.0.

## 0.14.1

- **NVIDIA free-tier refresh (backend 2026-04-21).** Router updated to point at the current survivors + the two new models: `nvidia/qwen3-next-80b-a3b-thinking` (reasoning flagship, 116 tok/s) and `nvidia/mistral-small-4-119b` (fastest free chat, 114 tok/s).
- Retired IDs no longer referenced by `router.py`: `nvidia/nemotron-super-49b`, `nvidia/nemotron-ultra-253b`, `nvidia/mistral-large-3-675b`. The backend still redirects them, but offline routing now points at the canonical successors (`nvidia/qwen3-next-80b-a3b-thinking`, `nvidia/mistral-small-4-119b`, `nvidia/llama-4-maverick`, `nvidia/glm-4.7`).
- AUTO / ECO `SIMPLE` primaries switched from `nvidia/kimi-k2.5` (retired) to `moonshot/kimi-k2.5` — backend redirect still works, but the router now references the canonical target.
- README NVIDIA table refreshed (8 visible models + `moonshot/kimi-k2.5`).

## 0.14.0

- **New `SearchClient`** — wraps `POST /v1/search` (standalone Grok Live Search). $0.025 per source + margin, 1–50 sources per call.
- **New `XClient`** — 13 methods mapping the `/v1/x/*` endpoints (user lookup/info/followers/following/verified-followers/tweets/mentions, tweet lookup/replies/thread, search, trending, articles/rising). Replaces orphaned `X*` types that had no caller.
- **New `PriceClient`** — Pyth-backed market data with `.price()`, `.history()`, `.list_symbols()`. Crypto, FX and commodity are fully free (price + history + list); stocks across 12 markets (us/hk/jp/kr/gb/de/fr/nl/ie/lu/cn/ca) and the `usstock` legacy alias charge for price + history, list stays free. The client handles both paths transparently.
- `ChatMessage` gains optional `reasoning_content` and `thinking` fields for reasoning-capable models (DeepSeek Reasoner, Grok 4 / 4.20 reasoning).
- `ChatUsage` gains optional `cache_read_input_tokens` / `cache_creation_input_tokens` for Anthropic prompt caching telemetry.
- `Model` gains optional `billing_mode` (`paid`/`flat`/`free`), `flat_price`, `categories`, `hidden` so `list_models()` can surface full backend metadata.
- New market-data types: `PricePoint`, `PriceBar`, `PriceHistoryResponse`, `SymbolListResponse`.
- `VERSION` file synced to match `__init__.py`.

## 0.13.0

- **New `VideoClient`** — generate AI videos via `xai/grok-imagine-video` ($0.05/sec, 8s default).
- `VideoResponse`, `VideoClip`, `VideoModel` types added.
- Text-to-video and image-to-video supported; client blocks until polling completes (~30-120s).
- `ImageData` now exposes `source_url` and `backed_up` for gateway-mirrored assets.
- Grok Imagine image models (`xai/grok-imagine-image`, `-pro`) routable via `ImageClient`.
- Grok 4.20 chat models (`xai/grok-4.20-reasoning`, `-non-reasoning`, `-multi-agent`) routable via the chat API.

## 0.11.0

- 43+ models supported
- Base and Solana chain payments
- x402 v2 protocol
- Image generation support
- Anthropic-compatible client
- Smart model routing
- Response caching
