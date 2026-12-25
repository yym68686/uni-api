# uni-api

<p align="center">
  <a href="https://t.me/uni_api">
    <img src="https://img.shields.io/badge/Join Telegram Group-blue?&logo=telegram">
  </a>
   <a href="https://hub.docker.com/repository/docker/yym68686/uni-api">
    <img src="https://img.shields.io/docker/pulls/yym68686/uni-api?color=blue" alt="docker pull">
  </a>
</p>

[English](./README.md) | [Chinese](./README_CN.md)

## Introduction

uni-api is a standalone Rust gateway for OpenAI-compatible and native model APIs.
It connects to OpenAI, Anthropic, Gemini, Vertex AI, Azure, AWS, xAI, OpenRouter,
Cloudflare, [0-0.pro](https://0-0.pro/r/uniapi), and other upstreams.

## ✨ Features

- Chat Completions, Responses (including compaction), Anthropic Messages, Gemini GenerateContent and stateless Interactions, plus images, embeddings, audio, moderation, search, video tasks and assets on eligible channels.
- Public model aliases, per-key model access, channel priorities and weights, and upstream credential rotation.
- Failover before output is committed, per-model and per-endpoint timeouts, and separate channel and upstream key cooldowns.
- Global, caller-key and upstream-key rate limits such as `2/min`, `5/hour` and `10/day`. The default caller-key and global limits are both `999999/min`.

## Quick start

Run with local YAML, `CONFIG_URL`, or [console-managed configuration](docs/managed-configuration.md).
Standalone mode prefers the local file when it exists.

### Method 1: Mount the `api.yaml` configuration file to start uni-api

[![Deploy to Fugue](https://api.fugue.pro/button.svg?v=a37d3d9)](https://fugue.pro/new/repository?repository-url=https%3A%2F%2Fgithub.com%2Fyym68686%2Funi-api)

Save this as `api.yaml` and replace the upstream URL, model ID and keys. Clients use the alias on the right of the model mapping.

```yaml
providers:
  - provider: example
    base_url: https://provider.example/v1/chat/completions
    api: replace-with-upstream-key
    model:
      - upstream-model-id: demo-model

api_keys:
  - api: replace-with-your-uni-api-key
    model:
      - example/demo-model
```

```bash
docker run -d --name uni-api -p 127.0.0.1:8001:8000 \
  -v "$PWD/api.yaml:/home/api.yaml:ro" \
  yym68686/uni-api:latest

curl -fsS http://127.0.0.1:8001/healthz
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Authorization: Bearer replace-with-your-uni-api-key' \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo-model","messages":[{"role":"user","content":"Hello"}]}'
```

### Advanced configuration

Use models and endpoints supported by your upstream. Providers with model discovery can omit `model`.

```yaml
providers:
  - provider: provider_name # Service provider name, such as openai, anthropic, gemini, openrouter, can be any name, required
    base_url: https://api.your.com/v1/chat/completions # Backend service API address, required
    api: replace-with-upstream-key # Provider's API Key, required
    model: # Optional, if model is not configured, all available models will be automatically obtained through base_url and api via the /v1/models endpoint.
      - gpt-5.2 # Usable model name, required
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5 # Rename model, claude-sonnet-4-5-20250929 is the provider's model name, claude-sonnet-4-5 is the renamed name, you can use a simple name to replace the original complex name, optional
      - dall-e-3
    exclude_endpoints: # Optional. Exact request paths this provider should skip.
      - /v1/responses/compact
    exclude_request_types: # Optional. Semantic request types this provider should skip.
      - compaction # /v1/responses/compact, or /v1/responses with input type compaction_trigger.
    # only_request_types: # Optional. Restrict this provider to the listed semantic request types.
    #   - compaction
    exclude_request_rules: # Optional. Skip this provider when every field in a rule matches the incoming request.
      - match:
          endpoint: /v1/responses
          request_model: gpt-5.6-luna # Public model requested by the client.
          upstream_model: codex-auto-review # Provider model after alias mapping.
          reasoning_effort:
            - max
        reason: unsupported_reasoning_effort # Optional operator-facing description.
    preferences:
      max_request_body_bytes: 20000000 # Optional. Skip this provider when the incoming JSON request body is larger than this many bytes. Numeric values and strings like "20MB" or "20MiB" are supported.

  - provider: anthropic
    base_url: https://api.anthropic.com/v1/messages
    api: # Supports multiple API Keys, multiple keys automatically enable polling load balancing, at least one key, required
      - replace-with-anthropic-key-1
      - replace-with-anthropic-key-2
    model:
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5 # Rename model, claude-sonnet-4-5-20250929 is the provider's model name, claude-sonnet-4-5 is the renamed name, you can use a simple name to replace the original complex name, optional
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5-think # Rename model, claude-sonnet-4-5-20250929 is the provider's model name, claude-sonnet-4-5-think is the renamed name, if "think" is in the renamed name, it will be automatically converted to claude think model, default think token limit is 4096. Optional
    tools: true # Whether to support tools, such as generating code, generating documents, etc., default is true, optional
    preferences:
      post_body_parameter_overrides: # Support customizing request body parameters
        # Apply order: global parameters and global __remove__ first, then model-specific parameters and model-specific __remove__; model-specific settings take precedence.
        __remove__: # Optional. Remove top-level request body fields; accepts a string or a list. If omitted, nothing is removed.
          - response_format
        claude-sonnet-4-5-think: # Add custom request body parameters to the model claude-sonnet-4-5-think
          __remove__:
            - temperature
          tools:
            - type: code_execution_20250522 # Add code_execution tool to the model claude-sonnet-4-5-think
              name: code_execution
            - type: web_search_20250305 # Add web_search tool to the model claude-sonnet-4-5-think, max_uses means to use up to 5 times
              name: web_search
              max_uses: 5

  - provider: gemini
    base_url: https://generativelanguage.googleapis.com/v1beta # base_url supports v1beta/v1, only for Gemini model use, required
    api: # Supports multiple API Keys, multiple keys automatically enable polling load balancing, at least one key, required
      - replace-with-gemini-key-1
      - replace-with-gemini-key-2
      - replace-with-gemini-key-3
    model:
      - gemini-3-pro-preview: gemini-3-pro
      - gemini-2.5-flash: gemini-2.5-flash # After renaming, the original model name gemini-2.5-flash cannot be used, if you want to use the original name, you can add the original name in the model, just add the line below to use the original name
      - gemini-2.5-flash
      - gemini-pro-latest: gemini-2.5-pro-search # To enable search for a model, rename it with the -search suffix and set custom request body parameters for this model in `post_body_parameter_overrides`.
      - gemini-2.5-flash: gemini-2.5-flash-think-24576-search # To enable search for a model, rename it with the -search suffix and set custom request body parameters for this model in post_body_parameter_overrides. Additionally, you can customize the inference budget using -think-number. These options can be used together or separately.
      - gemini-2.5-flash: gemini-2.5-flash-think-0 # Support to rename models with -think-number suffix to enable search, if the number is 0, it means to close the reasoning.
      - gemini-embedding-001
      - text-embedding-004
    tools: true
    preferences:
      api_key_rate_limit: 15/min # Each API Key can request up to 15 times per minute, optional. The default is 999999/min. Supports multiple frequency constraints: 15/min,10/day
      # api_key_rate_limit: # You can set different frequency limits for each model
      #   gemini-2.5-flash: 10/min,500/day
      #   gemini-2.5-pro: 5/min,25/day,1048576/tpr # 1048576/tpr means the token limit per request is 1,048,576 tokens.
      #   default: 4/min # If the model does not set the frequency limit, use the frequency limit of default
      api_key_cooldown_period: 60 # Rejected credential on a multi-key provider, in seconds. Defaults to 0. Rate limits and quota use separate settings.
      api_key_schedule_algorithm: round_robin # Upstream key order: round_robin, random/lottery, or fixed_priority.
      model_timeout: # Model timeout, in seconds, default 100 seconds, optional
        gemini-2.5-pro: 500 # Model gemini-2.5-pro timeout is 500 seconds
        gemini-2.5-flash: 500 # Model gemini-2.5-flash timeout is 500 seconds
        default: 10 # Fallback when no model matches in this scope.
      keepalive_interval: # Heartbeat interval, in seconds, default 99999 seconds, optional. Suitable for when uni-api is hosted on cloudflare and uses inference models. Priority is higher than the global configuration keepalive_interval.
        gemini-2.5-pro: 50 # Model gemini-2.5-pro heartbeat interval is 50 seconds, this value must be less than the model_timeout set timeout, otherwise it will be ignored.
      proxy: socks5://[username]:[password]@[ip]:[port] # Proxy address, optional. Supports socks5 and http proxies, default is not used.
      headers:  # Add custom http request headers, optional
        Custom-Header-1: Value-1
        Custom-Header-2: Value-2
      post_body_parameter_overrides: # Support customizing request body parameters
        gemini-2.5-flash-search: # Add custom request body parameters to the model gemini-2.5-flash-search
          tools:
            - google_search: {} # Add google_search tool to the model gemini-2.5-flash-search
            - url_context: {} # Add url_context tool to the model gemini-2.5-flash-search

  - provider: vertex
    project_id: gen-lang-client-xxxxxxxxxxxxxx # Description: Your Google Cloud project ID. Format: String, usually composed of lowercase letters, numbers, and hyphens. How to obtain: You can find your project ID in the project selector of the Google Cloud Console.
    region: global # Vertex AI region, optional and defaults to global. Set one explicit region such as us-central1 when needed.
    private_key: "-----BEGIN PRIVATE KEY-----\nxxxxx\n-----END PRIVATE" # Description: Private key for Google Cloud Vertex AI service account. Format: A JSON formatted string containing the private key information of the service account. How to obtain: Create a service account in Google Cloud Console, generate a JSON formatted key file, and then set its content as the value of this environment variable.
    client_email: xxxxxxxxxx@xxxxxxx.gserviceaccount.com # Description: Email address of the Google Cloud Vertex AI service account. Format: Usually a string like "service-account-name@project-id.iam.gserviceaccount.com". How to obtain: Generated when creating a service account, or you can view the service account details in the "IAM and Admin" section of the Google Cloud Console.
    model:
      - gemini-2.5-flash
      - gemini-3-pro-preview: gemini-3-pro
      - gemini-pro-latest: gemini-2.5-pro-search # To enable search for a model, rename it with the -search suffix and set custom request body parameters for this model in `post_body_parameter_overrides`. Not setting post_body_parameter_overrides will not enable search.
      - claude-sonnet-4-5@20250929: claude-sonnet-4-5
      - claude-opus-4-5@20251101: claude-opus-4-5
      - claude-haiku-4-5@20251001: claude-haiku-4-5
      - gemini-embedding-001
      - text-embedding-004
    tools: true
    notes: https://xxxxx.com/ # You can put the provider's website, notes, official documentation, optional
    preferences:
      post_body_parameter_overrides: # Support customizing request body parameters
        gemini-2.5-pro-search: # Add custom request body parameters to the model gemini-2.5-pro-search
          tools:
            - google_search: {} # Add google_search tool to the model gemini-2.5-pro-search
        gemini-2.5-flash:
          generationConfig:
            thinkingConfig:
              includeThoughts: True
              thinkingBudget: 24576
            maxOutputTokens: 65535
        gemini-2.5-flash-search:
          tools:
            - google_search: {}
            - url_context: {}

  - provider: cloudflare
    api: f42b3xxxxxxxxxxq4aoGAh # Cloudflare API Key, required
    cf_account_id: 8ec0xxxxxxxxxxxxe721 # Cloudflare Account ID, required
    model:
      - '@cf/meta/llama-3.1-8b-instruct': llama-3.1-8b # Rename model, @cf/meta/llama-3.1-8b-instruct is the provider's original model name, must be enclosed in quotes, otherwise yaml syntax error, llama-3.1-8b is the renamed name, you can use a simple name to replace the original complex name, optional
      - '@cf/meta/llama-3.1-8b-instruct' # Must be enclosed in quotes, otherwise yaml syntax error

  - provider: azure
    base_url: https://your-endpoint.openai.azure.com
    api: your-api-key
    model:
      - gpt-5.2
    preferences:
      post_body_parameter_overrides: # Support customizing request body parameters
        key1: value1 # Force the request to add "key1": "value1" parameter
        key2: value2 # Force the request to add "key2": "value2" parameter
        stream_options:
          include_usage: true # Force the request to add "stream_options": {"include_usage": true} parameter
      cooldown_period: 0 # Override global cooldown. Zero disables provider/model, endpoint and model circuit blocks. Multi-key timers remain independent.

  - provider: databricks
    base_url: https://xxx.azuredatabricks.net
    api:
      - xxx
    model:
      - databricks-claude-sonnet-4: claude-sonnet-4
      - databricks-claude-opus-4: claude-opus-4
      - databricks-claude-sonnet-4-5: claude-sonnet-4-5

  - provider: aws
    base_url: https://bedrock-runtime.us-east-1.amazonaws.com
    aws_access_key: xxxxxxxx
    aws_secret_key: xxxxxxxx
    model:
      - anthropic.claude-sonnet-4-5-20250929-v1:0: claude-sonnet-4-5

  - provider: vertex-express
    base_url: https://aiplatform.googleapis.com/
    project_id:
      - xxx # project_id of key1
      - xxx # project_id of key2
    api:
      - xx.xxx # api of key1
      - xx.xxx # api of key2
    model:
      - gemini-3-pro-preview

  - provider: other-provider
    base_url: https://api.xxx.com/v1/messages
    api: replace-with-upstream-key
    model:
      - causallm-35b-beta2ep-q6k: causallm-35b
      - anthropic/claude-sonnet-4-5
    tools: false
    engine: openrouter # Force the use of a specific message format, currently supports gpt, claude, gemini, openrouter native format, optional

  # Doubao (Volcengine Ark) Translation via /api/v3/responses
  - provider: doubao-translate
    base_url: https://ark.cn-beijing.volces.com/api/v3/responses
    api: xxxxxxxxxxxxxxxxxxxxxxxx
    model:
      - doubao-seed-translation
    preferences:
      post_body_parameter_overrides:
        doubao-seed-translation:
          translation_options:
            target_language: zh # Default target language (optional)
            # source_language: en # Optional

api_keys:
  - api: replace-with-admin-caller-key # API Key, required for users to use this service
    model: # Routes allowed for this key. The default fixed_priority strategy uses the listed order.
      - gpt-5.2 # Usable model name, can use all gpt-5.2 models provided by providers
      - claude-sonnet-4-5 # Usable model name, can use all claude-sonnet-4-5 models provided by providers
      - gemini/* # Usable model name, can only use all models provided by providers named gemini, where gemini is the provider name, * represents all models
    role: admin # Grant administration rights to this caller key.

  - api: replace-with-caller-key
    model:
      - anthropic/claude-sonnet-4-5 # Usable model name, can only use the claude-sonnet-4-5 model provided by the provider named anthropic. Models with the same name from other providers cannot be used. This syntax will not match the model named anthropic/claude-sonnet-4-5 provided by other-provider.
      - <anthropic/claude-sonnet-4-5> # By adding angle brackets on both sides of the model name, it will not search for the claude-sonnet-4-5 model under the channel named anthropic, but will take the entire anthropic/claude-sonnet-4-5 as the model name. This syntax can match the model named anthropic/claude-sonnet-4-5 provided by other-provider. But it will not match the claude-sonnet-4-5 model under anthropic.
      - openai-test/omni-moderation-latest # When message moderation is enabled, the omni-moderation-latest model under the channel named openai-test can be used for moderation.
      - replace-with-weighted-caller-key/* # Support using other API keys as channels
    preferences:
      SCHEDULING_ALGORITHM: fixed_priority # When SCHEDULING_ALGORITHM is fixed_priority, use fixed priority scheduling, always execute the channel of the first model with a request. Default is enabled, SCHEDULING_ALGORITHM default value is fixed_priority. SCHEDULING_ALGORITHM optional values are: fixed_priority, round_robin, weighted_round_robin, lottery, random.
      # When SCHEDULING_ALGORITHM is random, use random polling load balancing, randomly request the channel of the model with a request.
      # When SCHEDULING_ALGORITHM is round_robin, use polling load balancing, request the channel of the model used by the user in order.
      AUTO_RETRY: true # Caller-key retry policy: true (default) selects an automatic budget; false or 0 disables retries. Integer N allows at most N retries after the first attempt, with an overall ceiling of 100 attempts. Hedged requests and input-repair resends share this budget. Numeric/boolean strings are supported; invalid values disable retries. Only api_keys[].preferences controls this policy.
      rate_limit: 15/min # Supports rate limiting, each API Key can request up to 15 times per minute, optional. The default is 999999/min. Supports multiple frequency constraints: 15/min,10/day
      # rate_limit: # You can set different frequency limits for each model
      #   gemini-2.5-flash: 10/min,500/day
      #   gemini-2.5-pro: 5/min,25/day
      #   default: 4/min # If the model does not set the frequency limit, use the frequency limit of default
      ENABLE_MODERATION: true # Whether to enable message moderation, true for enable, false for disable, default is false, when enabled, it will moderate the user's message, if inappropriate messages are found, an error message will be returned.

  # Channel-level weighted load balancing configuration example
  - api: replace-with-weighted-caller-key
    model:
      - gcp1/*: 5 # The number after the colon is the weight, weight only supports positive integers.
      - gcp2/*: 3 # The size of the number represents the weight, the larger the number, the greater the probability of the request.
      - gcp3/*: 2 # In this example, there are a total of 10 weights for all channels, and 10 requests will have 5 requests for the gcp1/* model, 2 requests for the gcp2/* model, and 3 requests for the gcp3/* model.

    preferences:
      SCHEDULING_ALGORITHM: weighted_round_robin # Only when SCHEDULING_ALGORITHM is weighted_round_robin and the above channel has weights, it will request according to the weighted order. Use weighted polling load balancing, request the channel of the model with a request according to the weight order. When SCHEDULING_ALGORITHM is lottery, use lottery polling load balancing, request the channel of the model with a request according to the weight randomly. Channels without weights automatically fall back to round_robin polling load balancing.
      AUTO_RETRY: true
      credits: 10 # Supports setting balance, the number set here represents that the API Key can use 10 dollars, optional. The default is unlimited balance, when set to 0, the key cannot be used. When the user has used up the balance, subsequent requests will be blocked.
      created_at: 2024-01-01T00:00:00+08:00 # When the balance is set, created_at must be set, indicating that the usage cost starts from the time set in created_at. Optional. The default is 30 days before the current time.

preferences: # Global configuration
  model_timeout: # Model timeout, in seconds, default 100 seconds, optional
    gpt-5.2: 10 # Model gpt-5.2 timeout is 10 seconds, gpt-5.2 is the model name, when requesting models like gpt-5.2-2025-12-11, the timeout is also 10 seconds
    claude-sonnet-4-5: 10 # Model claude-sonnet-4-5 timeout is 10 seconds, when requesting models like claude-sonnet-4-5-20250929, the timeout is also 10 seconds
    default: 10 # Fallback when no model matches in this scope.
    gemini-3-pro: 30 # Model gemini-3-pro timeout is 30 seconds, when requesting models starting with gemini-3-pro, the timeout is 30 seconds
    gemini-3-pro-image: 100 # Model gemini-3-pro-image timeout is 100 seconds, when requesting models starting with gemini-3-pro-image, the timeout is 100 seconds
  cooldown_period: 300 # Cool the provider/model pair for 300 seconds after eligible failures. Defaults to 0.
  rate_limit: 999999/min # uni-api global rate limit, in times/minute, supports multiple frequency constraints, such as: 15/min,10/day. Default 999999/min, optional.
  keepalive_interval: # Heartbeat interval, in seconds, default 99999 seconds, optional. Suitable for when uni-api is hosted on cloudflare and uses inference models.
    gemini-2.5-pro: 50 # Model gemini-2.5-pro heartbeat interval is 50 seconds, this value must be less than the model_timeout set timeout, otherwise it will be ignored.
  error_triggers: # Error triggers, when the message returned by the model contains any of the strings in the error_triggers, the channel will return an error. Optional
    - The bot's usage is covered by the developer
    - process this request due to overload or policy
  proxy: socks5://[username]:[password]@[ip]:[port] # Proxy address, optional.
  model_price: # Model price, in dollars/M tokens, optional. Default price is 1,2, which means input 1 dollar/1M tokens, output 2 dollars/1M tokens.
    gpt-5.2: 1,2
    claude-sonnet-4-5: 0.12,0.48
    default: 1,2
```

### Method 2: Load configuration from `CONFIG_URL`

Use a private HTTPS configuration URL when a local mount is unavailable.

```bash
docker run -d --name uni-api -p 127.0.0.1:8001:8000 \
  -e CONFIG_URL=https://config.example.com/api.yaml \
  yym68686/uni-api:latest
```

## Protocols and routing

### Gemini GenerateContent

Gemini clients can call `POST /v1beta/models/{model}:generateContent` or `:streamGenerateContent` with a uni-api key. `:countTokens` requires a Gemini or Vertex Gemini upstream. See [Gemini native API](docs/gemini-native-api.md).

### Gemini Interactions (`POST /v1/interactions`)

This route accepts stateless text requests, for example
`{"model":"your-gemini-alias","input":"Hello","stream":false}`.
`input` can also be an array of text parts or native `user_input` and
`model_output` steps whose `content` contains only text parts, for example
`[{"type":"user_input","content":[{"type":"text","text":"Hello"}]}]`.
Use a uni-api key with `x-goog-api-key` or `Authorization: Bearer …`.
`"stream":true` returns Interactions SSE; normal responses return Interactions
JSON. A text model can use its existing Chat Completions, Responses, Gemini
GenerateContent, or Messages channel without enabling native Interactions.
The model's configured alias, upstream protocol, and channel ordering still
apply. The channel directory for this endpoint reports `interactions_mode` as
`native` or `translated`.

At most one generation request is sent upstream. uni-api does not store
Interactions. Translated channels map supported options and omit unknown or
unsupported optional settings rather than refusing to dispatch. A successful
response with omissions includes `x-uni-api-interactions-omitted` with
comma-separated categories, not values or request contents.

`generation_config.thinking_summaries: "auto"` requests a public thought
summary on supported Gemini GenerateContent and OpenAI Responses channels.
Compatible gateways can declare their capability with channel preference
`interactions_thinking_summaries: true` (or opt out with `false`). Channels
without a confirmed mapping still return the generated answer. Summaries are
separate from the answer and are not returned for `"none"` or when the option
is omitted on translated channels. Thinking levels are mapped independently
when the selected upstream model supports them.

Optional tool declarations and custom service-tier hints are omitted. Stored
Interactions, continuation, background execution, agents, required tools, and
non-text inputs/outputs remain unavailable. Structured output is not silently
reduced to plain text on translated channels. A stream-only upstream can serve
a non-streaming client by collecting its translated stream within the response
size limit.

For Google's HTTPS Developer API origin, `engine: gemini` uses upstream
`/v1/interactions` without changing existing `/v1beta/models` routes. An
operator who has verified a different Gemini provider supports this contract
can explicitly set its upstream version:

```yaml
engine: gemini
base_url: https://gemini.example.com/prefix/v1beta
preferences:
  gemini_interactions_version: v1
```

This enables native Interactions at `/prefix/v1/interactions` on that channel;
it is not required for translated text requests. Native Interactions and
Responses requests sent by this route explicitly use `store:false`.
To test locally, build with `cargo build --locked` and run
`python3 scripts/verify-http.py`.

### Model protocols and failover

- When `engine` is omitted, uni-api infers it from `base_url`. Recognized provider-specific URL rules take precedence. Standard `/v1/responses` URLs select `codex` and unmatched URLs select `gpt`. `/v1/model-channels` reports the `engine_mode` as `auto` or `explicit`.
- Standard HTTP API-key channels can map actual upstream IDs to `responses`, `chat`, `messages` or `gemini` with `model_upstream_protocols`. Aliases share their upstream model's protocol. The origin and deployment prefix stay the same. Unlisted models inherit the channel setting. The catalog reports configured overrides as `upstream_protocol`.
- See [cooldown scopes and circuit breakers](docs/cooldown.md) for retry isolation, key selection and tracing a skip back to its cause.
- Before output is committed, upstream HTTP 413 responses can use the remaining `api_keys[].preferences.AUTO_RETRY` budget. The gateway waits for any in-flight attempts, then tries unvisited channels one at a time. It prefers channels whose `max_request_body_bytes` fits the request, then those with no known limit. It skips smaller limits. A 413 does not cool down the channel. Local size rejections and model context or field-length errors do not trigger this fallback.
- See [request execution](docs/request-contract.md), [upstream streaming mode](docs/upstream-stream-mode.md) and [HTTP 400 retries and service tiers](docs/unknown-upstream-400-retry.md).

### Codex (`/v1/responses` + `engine: codex`)

Standard Responses relays use their upstream API keys. For a Codex account connection, configure the following.

1. Point the client `base_url` to uni-api and use a uni-api `api_keys[].api`.
2. Add a provider with `engine: codex`, and configure multiple account credentials via `api` (list supported; use `account_id,refresh_token` comma format; uni-api will automatically mint/refresh an `access_token`).
3. When an account runs out of quota, uni-api will cool down that token and automatically switch to the next one (default cooldown is 6 hours; override with `api_key_quota_cooldown_period`).

`engine: codex` automatically forces `store: false` and removes the top-level `response_format`, `temperature`, and `top_p` fields from upstream request bodies, so providers do not need repeated `post_body_parameter_overrides` entries. These rules run after provider-wide and model-specific overrides for both native Responses requests and converted Chat requests. Nested tool schemas and arguments are preserved. `/v1/responses/compact` still omits `store`, and `/v1/alpha/search` retains its separate payload handling. Other engines are unaffected.

Example:

```yaml
providers:
  - provider: codex
    engine: codex
    # Supports https://chatgpt.com/backend-api/codex or https://chatgpt.com/backend-api/codex/responses
    base_url: https://chatgpt.com/backend-api/codex
    api:
      # Each entry is "account_id,refresh_token" (sets Chatgpt-Account-Id and mints an access_token for Bearer)
      - <chatgpt_account_id_1>,<refresh_token_1>
      - <chatgpt_account_id_2>,<refresh_token_2>
    model:
      - gpt-5.2-codex
      - gpt-5.2-codex-mini
    preferences:
      api_key_schedule_algorithm: round_robin
      api_key_quota_cooldown_period: 21600 # seconds (optional)

api_keys:
  - api: sk-xxx
    model:
      - codex/*
```

Chat Completions clients can use the same aliases through `/v1/chat/completions`. Choose model IDs available to your upstream account. See the [Codex model catalog](docs/codex-model-catalog.md).

### Search providers (`/v1/search`)

To enable the `/v1/search` endpoint, configure providers that include the `search` model, then explicitly allow `provider/search` in `api_keys[].model`.

Example (Jina + Tavily):

```yaml
providers:
  - provider: jina
    base_url: https://api.jina.ai/v1/chat/completions
    api:
      - jina_xxx1
      - jina_xxx2
    model:
      - jina-embeddings-v3
      - search
    preferences:
      api_key_rate_limit:
        search: 100/min

  - provider: tavily
    base_url: https://api.tavily.com/search
    api:
      - tvly-dev-xxx
    model:
      - search
    preferences:
      api_key_rate_limit:
        search: 100/min

api_keys:
  - api: sk-xxx
    model:
      - jina/search
      - tavily/search
```

Example request:

```bash
curl -X GET 'https://xxx.xxx/v1/search?q=Jina%2BAI' \
  --header 'Authorization: Bearer sk-xxx'
```

## Environment variables

| Variable | Purpose |
| --- | --- |
| `PORT` | Listening port, default `8000`. |
| `UNI_API_CONFIG_PATH` | Local YAML path, default `api.yaml` relative to the working directory. |
| `CONFIG_URL` | Fallback when the local YAML is absent. Accepts a local path, a `file://` URL, or an HTTP(S) URL. |
| `DISABLE_DATABASE` | Set to `true` to disable the gateway's statistics database. HTTP fact export is configured independently. |
| `DB_TYPE`, `DB_PATH` | The default database is SQLite at `./data/stats.db`. Use `DB_PATH` to change the SQLite path. |
| `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` | Gateway PostgreSQL connection settings when `DB_TYPE=postgres`. |
| `FUGUE_OBSERVABILITY_ENDPOINT` | Optional HTTP collector for structured telemetry, which also appears on stderr. |

Configure upstream deadlines with `preferences.model_timeout` and `preferences.timeout_policy` in YAML.
The default first-byte fallback is 100 seconds.

### Request limits and resource admission

- `REQUEST_MAX_BODY_BYTES` defaults to 128 MiB. It limits ordinary bodies and both the compressed and decoded sizes of zstd bodies, including uploads without `Content-Length`. The zstd-specific settings `ZSTD_REQUEST_MAX_BODY_BYTES`, `ZSTD_REQUEST_MAX_COMPRESSED_BODY_BYTES` and `ZSTD_REQUEST_MAX_DECOMPRESSED_BODY_BYTES` can lower those limits. Endpoint, provider and available resource limits still apply.
- `REQUEST_BODY_IDLE_TIMEOUT_SECONDS` defaults to 15 seconds for request uploads. `RUST_DOWNSTREAM_WRITE_TIMEOUT_SECONDS` defaults to 30 seconds when the downstream stream queue is full.
- Responses keeps each attempt's private prefix in a bounded memory pool and spills larger prefixes to anonymous files. The default threshold is 1 MiB. Set `RUST_RESPONSE_SPOOL_BYTES=0` for memory-only operation. See [response buffering and retry limits](docs/response-buffering.md) for resource settings and diagnostics.
- `RUST_RESPONSES_MAX_EVENT_BYTES` limits an individual native Responses SSE event. `RUST_GENERIC_UPSTREAM_RESPONSE_MAX_BYTES` caps buffered generic upstream responses. Both default to 64 MiB.
- `MESSAGES_REQUEST_SPOOL_THRESHOLD_BYTES`, `MESSAGES_REQUEST_SPOOL_MAX_VARIANTS`, `MESSAGES_REQUEST_TRANSPORT_CHUNK_BYTES` and `MESSAGES_REQUEST_SPOOL_DIRECTORY` control disk-backed Messages retries. By default, bodies at or above 1 MiB are serialized to a request-scoped file, with up to four upstream variants and 256 KiB transport chunks.

The Rust resource governor budgets JSON allocations and checks available memory,
file descriptors, ephemeral ports and spool capacity. `GET /v1/observability/runtime`
reports the effective `request_body_limits` and `resource_governor` state.
On hosts without cgroup memory sampling, `MEMORY_FALLBACK_BUDGET_BYTES` sets the
fallback for live memory claims. See [architecture](docs/architecture.md).

## Koyeb remote deployment

Deploy `docker.io/yym68686/uni-api:latest` as a pre-built image and expose container
port `8000`. Mount the configuration at `/home/api.yaml` or set `CONFIG_URL` to
a private HTTPS URL. See [Koyeb's image deployment guide](https://www.koyeb.com/docs/build-and-deploy/prebuilt-docker-images).

## Local development and builds

The service is a single Rust crate at the repository root. The executable is
still named `uni-api-front`. See [architecture](docs/architecture.md) for module
ownership and configuration boundaries.

```bash
cargo build --locked
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 scripts/verify-http.py
```

Supply external configuration through `UNI_API_CONFIG_PATH` or `CONFIG_URL`,
and set the listening port with `PORT`. Production configuration and credentials
are not image build inputs.

```bash
UNI_API_CONFIG_PATH=/path/to/api.yaml DISABLE_DATABASE=true PORT=8000 ./target/debug/uni-api-front
```

The old Python/Serv00 installation steps no longer apply. These instructions do
not establish FreeBSD deployment support; use the Docker build below for Linux.

## Docker local deployment

Save the following as `compose.yaml` and place your YAML at `./config/api.yaml`.
The data mount preserves gateway statistics and the optional fact retry spool.

```yaml
services:
  uni-api:
    image: yym68686/uni-api:latest
    restart: unless-stopped
    ports:
      - "127.0.0.1:8001:8000"
    volumes:
      - ./config:/home/config:ro
      - ./uniapi_db:/home/data
    environment:
      UNI_API_CONFIG_PATH: /home/config/api.yaml
```

```bash
docker compose up -d
curl -fsS http://127.0.0.1:8001/healthz
```

### Configuration reload and upgrades

Standalone uni-api polls local YAML every two seconds or remote `CONFIG_URL`
every 30 seconds. A valid update affects new requests. Read or validation failures
leave the last valid configuration serving. Mount the configuration directory
to let the container see updates from editors that replace the file atomically.
The example mount is read-only. Run edits on the host or use console-managed
configuration if you need to publish changes from the console.

For a local image upgrade, `docker compose pull` followed by `docker compose up -d`
briefly interrupts service. On a live gateway, start a separate candidate with
its own writable spool, check `/readyz` and an authenticated business request,
then switch the reverse proxy and allow the previous instance to drain.

## Hugging Face Spaces deployment

For a [Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker),
set `sdk: docker` and `app_port: 8000` in the Space README metadata. Set
`API_YAML_CONTENT` as a runtime secret and install the following startup script
in the Space repository. The script writes a private config file and starts
the Rust binary. This setup disables the local statistics database.

`Dockerfile`

```dockerfile
FROM yym68686/uni-api:latest
COPY --chmod=755 entrypoint.sh /usr/local/bin/space-entrypoint
USER 1000:1000
ENV DISABLE_DATABASE=true PORT=8000
ENTRYPOINT ["/usr/local/bin/space-entrypoint"]
```

`entrypoint.sh`

```sh
#!/bin/sh
set -eu
umask 077
: "${API_YAML_CONTENT:?Set API_YAML_CONTENT as a Space secret}"
UNI_API_CONFIG_PATH="$(mktemp)"
export UNI_API_CONFIG_PATH
printf '%s\n' "$API_YAML_CONTENT" > "$UNI_API_CONFIG_PATH"
unset API_YAML_CONTENT
exec /usr/local/bin/uni-api-front
```

## Console and operations

[uni-api-web](https://github.com/yym68686/uni-api-web) is the separate console for
channel and key management, usage analytics and control retention. Deploy the
console and its analytics backend using that project's instructions. Configure
the gateway base URL and an authorized key as a source. The gateway handles model
requests, routing, retries and cooldowns.

### Routing groups and live controls

- Administrators can use `GET /v1/route-groups` to list caller keys, their public models and reusable channel groups. Existing YAML routes appear as per-key defaults. They retain their scheduling and limits unless explicitly replaced. Explicit groups use their listed fallback order and still respect shared health and protocol restrictions.
- A channel import and permission for a calling key are separate. Newly imported models can remain unexposed until explicitly enabled for that key. Keys and individual models can be paused independently. The directory returns key prefixes and opaque IDs. Use the console's authorized key reveal flow for a full key.
- The first configured key and administrator keys can read and update `/v1/channel-controls`. GET returns the control revision, instance ID and current rules. POST requires the current revision and supports `set`, `reset` and `reset_all`. Rules can be scoped to a caller key, a model, both, or all routes. The most specific order wins, and applicable disable lists are combined.
- Live controls change process memory and leave the base YAML intact. They have no expiry and are lost on restart unless the console retains and restores them. Existing attempts keep running. If all eligible channels are disabled, new requests return HTTP 503.

### Startup restore and managed configuration

- `UNI_API_CONTROL_RESTORE_URL` and `UNI_API_CONTROL_RESTORE_TOKEN` enable recovery of retained controls from the console before a standalone instance accepts traffic.
- Set `UNI_API_MANAGED_CONFIG_URL` and `UNI_API_MANAGED_CONFIG_ADMIN_KEY` to let a compatible console own both the base configuration and live controls. The gateway opens its port after the first validated bundle and keeps serving the last good revision on later errors. See [managed configuration](docs/managed-configuration.md) for migration and the supported management operations.

### Diagnostics and request facts

- `GET /healthz` reports liveness and build version. `GET /readyz` checks configuration readiness. `GET /v1/observability/runtime` reports the build, effective resource limits and diagnostic capabilities. `GET /v1/model-channels` lists model routes subject to the key's permissions. See [channel catalog](docs/channel-catalog.md).
- For a single-channel Responses diagnostic, send `X-Uni-API-Provider: <provider>` with the first configured or an administrator key. The gateway attempts only that channel once. Check `capabilities.targeted_responses` first. For native Chat or Gemini fingerprint checks, consult `capabilities.targeted_fingerprint_protocols` and send `X-Uni-API-Fingerprint-Protocol: chat` on `POST /v1/chat/completions` or `gemini` on `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`, together with the target header.
- Set `FACTS_INGEST_URL` and `FACTS_INGEST_TOKEN` to export request facts over HTTP. If omitted, the exporter can derive `/v1/runtime-facts/{source_id}` and use the matching restore token. The receiver must support `facts-ack-v1`. The console stores accepted facts in PostgreSQL. The gateway uses a bounded 4096-event queue and a 64 MiB local retry spool at `./data/facts-spool` by default, configurable with `FACTS_SPOOL_DIR`.
- Dispatch timing starts before upstream send, including the wait for response headers. The independent `billing` fact captures upstream receipt IDs and fingerprints when available, without exporting API credentials or request or response bodies. Exclude billing facts from request, attempt and token totals. See [dispatch timing](docs/request-dispatch-timing.md) and [Responses completion metrics](docs/responses-completion-metrics.md).

## Sponsors

We thank the following sponsors for their support:
<!-- ¥2050 -->
- @PowerHunter: ¥2000
- @IM4O4: ¥100
- @ioi：¥50

## How to sponsor us

If you would like to support our project, you can sponsor us in the following ways:

1. [PayPal](https://www.paypal.me/yym68686)

2. [USDT-TRC20](https://pb.yym68686.top/~USDT-TRC20), USDT-TRC20 wallet address: `TLFbqSv5pDu5he43mVmK1dNx7yBMFeN7d8`

3. [WeChat](https://pb.yym68686.top/~wechat)

4. [Alipay](https://pb.yym68686.top/~alipay)

Thank you for your support!

## FAQ

### Why does the error `Error processing request or performing moral check: 404: No matching model found` always appear?

Setting ENABLE_MODERATION to false will fix this issue. When ENABLE_MODERATION is true, the API must be able to use the omni-moderation-latest model, and if you have not provided omni-moderation-latest in the provider model settings, an error will occur indicating that the model cannot be found.

### How to prioritize requests for a specific channel, how to set the priority of a channel?

Directly set the channel order in the api_keys. No other settings are required. Sample configuration file:

```yaml
providers:
  - provider: ai1
    base_url: https://xxx/v1/chat/completions
    api: sk-xxx

  - provider: ai2
    base_url: https://xxx/v1/chat/completions
    api: sk-xxx

api_keys:
  - api: sk-1234
    model:
      - ai2/*
      - ai1/*
```

In this way, request ai2 first, and if it fails, request ai1.

### Channel scheduling and upstream key rotation

Set `api_keys[].preferences.SCHEDULING_ALGORITHM` to `fixed_priority` (default)
to try channels in order, `round_robin` to rotate the first choice,
`weighted_round_robin` for weighted rotation, `lottery` for weighted random
selection, or `random` to shuffle. The legacy `smart_round_robin` value uses
weighted rotation. Multiple upstream credentials in a channel use the separate
`providers[].preferences.api_key_schedule_algorithm` setting.

### Upstream addresses

Set `base_url` to an endpoint your upstream supports, such as
`https://provider.example/v1/chat/completions` for Chat Completions.
Use `model_upstream_protocols` for models on a channel with mixed protocols.
For Azure, use the endpoint and API version supported by your deployment.

### First-byte timeout and keepalives

Both `model_timeout` and `keepalive_interval` prefer channel settings, then global
settings. Within each scope, look up the request alias, then the upstream model
ID, then `default`. Model-name lookups use exact matches before substring
matches. The first-byte fallback is 100 seconds.

### Timeouts by endpoint, stream mode and model

Streaming `/v1/chat/completions` sends one early SSE comment (`: keepalive`) when the gateway starts buffering nonblank reasoning from a Responses upstream or while waiting for a required tool call. This works even with the periodic timer disabled. For Responses, the same check used for `first_output_ms` recognizes nonblank reasoning deltas, whole summaries, and nonempty encrypted reasoning. Whitespace and metadata alone do not trigger a comment. If the stream has already started, no extra initial comment is sent. The comment carries no model content. Only the winning attempt's buffered output is released, in order. A client measuring the first body byte can see this comment well before the first visible token.

`keepalive_interval` controls periodic SSE comments while waiting for upstream output, during failover, and between complete events. Provider settings take precedence over global settings, with the same model matching as `model_timeout`. Nonpositive intervals and intervals greater than `model_timeout` disable the timer. Heartbeats do not reset upstream deadlines or mark an attempt successful. Eligible failures can still trigger cooldown and retries until model content is sent. After a heartbeat commits HTTP 200, exhausted attempts return a stream error with `error.status_code`. Once content is sent, the gateway will not replay it. Use `timeout_policy.idle` and `timeout_policy.total` for pauses and total stream duration.

Before the first heartbeat, exhausted attempts return an HTTP error. After a heartbeat starts an HTTP 200 stream, exhausted attempts emit `data: {"error": {..., "status_code": 504}}` (with the actual failure status) and close without a success `[DONE]`. Clients must handle SSE errors as well as HTTP status codes. Heartbeats are never inserted into a partially received SSE event.

Use `timeout_policy` when timeout depends on endpoint, stream mode, semantic request type, provider, engine, model, method, or role. `model_timeout` is still supported as the backward-compatible fallback; `timeout_policy` is the more precise rule system.

For guarded Codex `/v1/responses` streams, the first `response.created` immediately sends `event: keepalive` with `data: {"type":"keepalive","sequence_number":0}`. Business events remain buffered until substantive output or a non-error terminal event. The heartbeat does not count as semantic output, reset the first-output deadline, disable precommit buffer limits, or prevent channel retries. A canonical upstream keepalive uses the same early path; precommit retries do not send a second heartbeat or leak failed attempts' buffered events. Transparent, unguarded Responses streams are unchanged. Once the heartbeat starts HTTP 200, exhausted retries report an in-band SSE error rather than changing the HTTP status. Response headers then describe the initial attempt and cannot change during retries; final signed settlement receipts remain authoritative for attribution.

```yaml
preferences:
  model_timeout:
    default: 30
    gpt-5.5: 20
  timeout_policy:
    default:
      first_byte: 30
    rules:
      - match:
          endpoint: /v1/responses/compact
          stream: false
          model: gpt-5.5
        timeout:
          first_byte: 120
          total: 300
      - match:
          endpoint: /v1/responses
          stream: true
          request_type: compaction
          engine: codex
          model:
            - gpt-5.6*
            - gpt-5.5
            - gpt-5.4*
        timeout:
          first_byte: 300
          total: 3000
      - match:
          endpoint: /v1/responses
          stream: true
          model: gpt-5.5
        timeout:
          first_byte: 60
          idle: 120

providers:
  - provider: openai
    preferences:
      timeout_policy:
        rules:
          - match:
              endpoint: /v1/responses/compact
              stream: false
              model: gpt-5.5
            timeout:
              first_byte: 180
```

Supported `match` keys are `endpoint`, `stream`, `request_type`, `method`, `engine`, `provider`, `model`, `request_model`, `upstream_model`, and `role`. `request_type: compaction` matches `/v1/responses/compact` or a `/v1/responses` request whose `input` contains `{ "type": "compaction_trigger" }`, in both native and generic routing. `model` matches either the request model or upstream model. `*` matches any value, and a value ending in `*` is treated as a prefix match.

Supported timeout keys are `connect`, `write`, `pool`, `first_byte`, `idle`, and `total`, in seconds. The Rust runtime and channel-settings preview use one resolved policy. `model_timeout` supplies the first-byte fallback (provider, then global, then 100 seconds); it never supplies a hidden total deadline. Native `/v1/messages` applies this first-byte budget to response headers. Chat and Responses also preserve their protocol-specific precommit output checks. `idle` limits the wait between upstream body chunks; `total` limits the complete attempt from dispatch through the final body byte. These rules apply to native and translated streams. No implicit 200-second total or default idle limit is installed.

An explicit `0` disables that particular limit and overrides an inherited positive value. In particular, absent `total` or `total: 0` means no total deadline, and `idle: 0` means no idle deadline. The channel-settings API accepts and preserves zero values. Receiving headers, heartbeat chunks, or entering a protocol adapter never restarts an enabled total deadline. Once output is committed, a timeout ends the stream as a failure without replaying the request.

For non-streaming requests, a policy that sets only `total` also supplies the response-header wait budget, preserving compatibility with total-only endpoint rules. For example, `stream: false` with `total: 100` waits up to 100 seconds even when `model_timeout` is 20 seconds. An explicitly configured `first_byte` still applies independently, including a value of zero to disable that limit. Native non-streaming Responses enforce `total` from dispatch through the complete body and `idle` between body chunks; receiving headers or another chunk does not restart the total budget. Rules for streaming requests keep their separate first-byte fallback.

Resolution order is: global `timeout_policy.default` → most specific global `timeout_policy.rules` match → provider `timeout_policy.default` → most specific provider `timeout_policy.rules` match. Later layers override fields they explicitly set, including zero; omitted fields retain earlier values. Only the first-byte fallback uses provider/global `model_timeout`.

### Request hedging

Set `preferences.hedging.enabled: true` with `max_inflight_attempts` between 2
and 4 to allow overlapping attempts for native streaming Responses and
non-streaming Chat Completions. The next attempt starts when the current
attempt reaches its first-byte budget. Both attempts can continue until the
first valid success. The gateway cancels the remaining attempts. Hedging
shares the caller's retry budget and per-attempt deadlines still apply.

### Upstream-key rate limits by model

`api_key_rate_limit` accepts a single limit or a map of upstream model IDs.
Exact matches take precedence, then a single substring match, then `default`.
Avoid overlapping substring rules for the same model.

```yaml
api_key_rate_limit:
  upstream-family: 1000/min
  exact-upstream-model-id: 500/min
  default: 100/min
```

### Nested routes

uni-api supports api key as a channel, and can use this feature to manage channels by grouping them.

API-key channels are compiled as virtual routing nodes and dispatched in-process; uni-api does not issue an internal HTTP request to `127.0.0.1`. After the parent key selects a child key, the child key's model permissions, channel order, retry policy, and endpoint adapter continue in the same routing graph. This applies to `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, image, audio, embedding, moderation, search, and video endpoints, subject to the actual provider support configured under the child key.

```yaml
api_keys:
  - api: sk-xxx1
    model:
      - sk-xxx2/* # channel 1 2 use random round-robin, request channel 3 after failure
      - aws/* # channel 3
    preferences:
      SCHEDULING_ALGORITHM: fixed_priority # always request api key: sk-xxx2 first, then request channel 3 after failure

  - api: sk-xxx2
    model:
      - anthropic/claude-sonnet-4-5 # channel 1
      - openrouter/claude-sonnet-4-5 # channel 2
    preferences:
      SCHEDULING_ALGORITHM: random # channel 1 2 use random round-robin
```

### Cloudflare AI Gateway

For gemini channels, the base_url for Cloudflare AI Gateway should be filled in as https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-ai-studio/v1beta/openai/chat/completions , where {account_id} and {gateway_name} need to be replaced with your Cloudflare account ID and Gateway name.

For Vertex channels, the base_url for Cloudflare AI Gateway should be filled in as https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-vertex-ai , where {account_id} and {gateway_name} need to be replaced with your Cloudflare account ID and Gateway name.

### Administrator access and model discovery

Set `role: admin` on the intended administrator keys when you configure
multiple caller keys. On a standalone gateway with a single caller key, that
key can administer the gateway. The first configured key can also use the
catalog, targeted diagnostics and live controls described above.

If the upstream cannot list models, configure `providers[].model` explicitly.
Discovery populates the runtime configuration, so the source YAML can be mounted read-only.

### Forwarding client IPs with Nginx

```nginx
proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
proxy_set_header X-Real-IP $remote_addr;
```

## Offline HTTP regressions

`tests/http/` contains Python black-box regressions using isolated local upstreams
and temporary data directories. They cover configuration restoration, channel
controls, protocol conversion, retries and usage facts.

```bash
cargo build --locked
python3 scripts/verify-http.py
# Or run an individual regression:
python3 tests/http/verify_control_restore.py target/debug/uni-api-front
```

The manual mock server is `tests/support/mock_server.go`. The old Locust script
is not present in this repository; historical load-test figures are not validation
of this directory refactor.

## Security

We take security seriously. If you discover any security issues, please contact us at [yym68686@outlook.com](mailto:yym68686@outlook.com).

**Acknowledgments:**

We would like to thank **[@ryougishiki214](https://github.com/hang333)** for reporting a security issue, which has been resolved in [v1.5.1](https://github.com/yym68686/uni-api/releases/tag/v1.5.1).

## License

Licensed under the Apache License, Version 2.0. See `LICENSE`.

## ⭐ Star History

<a href="https://github.com/yym68686/uni-api/stargazers">
        <img width="500" alt="Star History Chart" src="https://star-history.dera.page/svg?repos=yym68686/uni-api&type=Date">
</a>
