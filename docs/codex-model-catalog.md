# Key-scoped Codex model catalog

GET /v1/codex/models and GET /v1/models?client_version=... return Codex-compatible model cards for the
authenticated API key's configured conversational routes. The query parameter's
presence selects this format; its value is ignored. An empty value, old version,
current version, or arbitrary future version returns exactly the same body and
ETag for the same key and configuration.

The model set follows the existing route graph, including provider/model rules,
global model rules, nested keys, and key-scoped temporary channels. Explicit
channel disablement and /v1/responses endpoint exclusions are respected. A model
stays listed when another permitted route remains. Temporary cooldowns, rate
windows and scheduling do not affect discovery. Listing does not make upstream
requests, reserve capacity, or mutate configuration.

Embedding, reranking, moderation, image generation (including gpt-image-2 and
gpt-image-2.5), speech/audio and video model families are omitted. The filter
checks both public aliases and their configured upstream model names. Providers
dedicated to the TypeSafe /v1/systemone protocol are also omitted.

For existing GPT/Codex entries, full embedded metadata is retained, including
hidden helper cards. gpt-6-astra.context_window remains 600000, with its existing
max_context_window of 872000.

Unrecognized GPT/Codex aliases use the gpt-5.6-sol compatibility metadata.
GPT-6.2 Astra and GPT-6.2 Sol use the upstream GPT-6.2 instructions. GPT-6.3
Astra uses its own default and Persistent mode instructions. Non-GPT/Codex
conversational model families use the same instructions as Sol, while keeping
their own compatibility settings and route-derived capabilities. No model card
or prompt is shortened or removed to fit a catalog byte budget.

The vendored [GPT-6.2 template](../assets/codex/gpt-6.2-instructions.md) is
copied verbatim from the
[OpenAI Codex catalog at 6c0cee5](https://github.com/openai/codex/blob/6c0cee502d215e5df2dd9a303cf2e252229c9e12/codex-rs/models-manager/models.json):
both GPT-6.2 entries publish identical `model_messages.instructions_template`
text at that revision. The asset is distributed under the
[upstream Apache 2.0 license](../assets/codex/OPENAI-CODEX-LICENSE).

The [GPT-6.3 Astra messages](../assets/codex/gpt-6.3-astra-messages.json) contain
three unmodified fields from `model_messages` in the same project's
[rust-v0.177.4 catalog](https://github.com/openai/codex/blob/50c90d2e9294930c2a5ee77eb106498f1e2a096e/codex-rs/models-manager/models.json),
under the same license. The catalog serves `instructions_template` once as
`base_instructions`. It keeps `persistent_instructions` and `persistent_turn_budget`
under `model_messages` for clients that enable Persistent mode. The client manages
the mode and its budget; the gateway does not start background work, change
request timeouts, or append Persistent instructions to ordinary requests.

Gemini 4 Neon and Hydrogen offer low, medium, high and xhigh (default high).
Gemini 4 Carbon and Argon offer low, medium and high (default medium).
These fields are derived from the caller's effective upstream models and
protocols. Multiple routes for an alias advertise only levels supported by
all of them. The Responses and Chat adapters use the same capability
definitions to serialize requested levels instead of translating them to
legacy Gemini thinking budgets.

Ordinary GET /v1/models retains its existing OpenAI/TypeSafe response and
continues to include modality-specific models where authorized.

The rich response uses X-Uni-API-Models-Source: key-scoped-catalog, an ETag
computed over the final authorized body, Cache-Control: private, no-cache,
Vary: Authorization, X-Api-Key, and an explicit Content-Length. Conditional
requests are evaluated only after authentication and model filtering. The old
upstream snapshot ETag and fixed client-version headers are removed.

## Validation

Run cargo fmt --check, cargo clippy --all-targets -- -D warnings, cargo test
--locked and cargo build --locked with manifest Cargo.toml.
Then run python3 tests/http/verify_codex_models.py with the built uni-api-front
binary as its argument.

The HTTP fixture verifies per-key/nested grants, upstream aliases, all version
values, exact existing metadata, 600k Astra, full prompts above 1 MiB, forbidden modalities,
scoped channel controls, ETag/auth isolation, unchanged ordinary catalogs and
absence of upstream calls. It is also part of the required Rust CI workflow.
