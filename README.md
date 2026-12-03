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

For personal use, one/new-api is too complex with many commercial features that individuals don't need. If you don't want a complicated frontend interface and prefer support for more models, you can try uni-api. This is a project that unifies the management of large language model APIs, allowing you to call multiple backend services through a single unified API interface, converting them all to OpenAI format, and supporting load balancing. Currently supported backend services include: OpenAI, Anthropic, Gemini, Vertex, Azure, AWS, xai, Cohere, Groq, Cloudflare, OpenRouter, [0-0.pro](https://0-0.pro/r/uniapi) and more.

## ✨ Features

- No front-end, pure configuration file to configure API channels. You can run your own API station just by writing a file, and the documentation has a detailed configuration guide, beginner-friendly.
- Unified management of multiple backend services, supporting providers such as OpenAI, Deepseek, OpenRouter, and other APIs in OpenAI format. Supports OpenAI Dalle-3 image generation.
- Simultaneously supports Anthropic, Gemini, Vertex AI, Azure, AWS, xai, Cohere, Groq, Cloudflare, [0-0.pro](https://0-0.pro/r/uniapi). Vertex simultaneously supports Claude and Gemini API.
- Support OpenAI, Anthropic, Gemini, Vertex, Azure, AWS, xai native tool use function calls.
- Support OpenAI, Anthropic, Gemini, Vertex, Azure, AWS, xai native image recognition API.
- Support three types of load balancing.
  1. Supports channel-level weighted load balancing, allowing requests to be distributed according to different channel weights. It is not enabled by default and requires configuring channel weights.
  2. All APIs support channel-level sequential load balancing, enhancing the immersive translation experience. It is not enabled by default and requires configuring `SCHEDULING_ALGORITHM` as `round_robin`.
  3. Support automatic API key-level round-robin load balancing for multiple API Keys in a single channel.
- Support automatic retry, when an API channel response fails, automatically retry the next API channel.
  - Before downstream output, an upstream HTTP 413 can use one remaining retry on a different, untried channel. The fallback prefers channels whose `max_request_body_bytes` fits the incoming request, then channels without a known limit. It does not cool down the rejecting channel or retry local size rejections or model context/field-length errors.
- Support channel cooling: When an API channel response fails, the channel will automatically be excluded and cooled for a period of time, and requests to the channel will be stopped. After the cooling period ends, the model will automatically be restored until it fails again, at which point it will be cooled again.
- Support fine-grained model timeout settings, allowing different timeout durations for each model.
- Support fine-grained permission control. Support using wildcards to set specific models available for API key channels.
- Support rate limiting, you can set the maximum number of requests per minute as an integer, such as 2/min, 2 times per minute, 5/hour, 5 times per hour, 10/day, 10 times per day, 10/month, 10 times per month, 10/year, 10 times per year. Default is 60/min.
- Supports multiple standard OpenAI format interfaces: `/v1/chat/completions`, `/v1/responses`, `/v1/images/generations`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/moderations`, `/v1/models`.
- Support OpenAI moderation moral review, which can conduct moral reviews of user messages. If inappropriate messages are found, an error message will be returned. This reduces the risk of the backend API being banned by providers.

## Usage method

To start uni-api, a configuration file must be used. There are two ways to start with a configuration file:

1. The first method is to use the `CONFIG_URL` environment variable to fill in the configuration file URL, which will be automatically downloaded when uni-api starts.
2. The second method is to mount a configuration file named `api.yaml` into the container.

### Method 1: Mount the `api.yaml` configuration file to start uni-api

One-click deployment:

[![Deploy to Fugue](https://api.fugue.pro/button.svg?v=a37d3d9)](https://fugue.pro/new/repository?repository-url=https%3A%2F%2Fgithub.com%2Fyym68686%2Funi-api)

You must fill in the configuration file in advance to start `uni-api`, and you must use a configuration file named `api.yaml` to start `uni-api`, you can configure multiple models, each model can configure multiple backend services, and support load balancing. Below is an example of the minimum `api.yaml` configuration file that can be run:

```yaml
providers:
  - provider: provider_name # Service provider name, such as openai, anthropic, gemini, openrouter, can be any name, required
    base_url: https://api.your.com/v1/chat/completions # Backend service API address, required
    api: sk-YgS6GTi0b4bEabc4C # Provider's API Key, required, automatically uses base_url and api to get all available models through the /v1/models endpoint.
  # Multiple providers can be configured here, each provider can configure multiple API Keys, and each provider can configure multiple models.
api_keys:
  - api: sk-Pkj60Yf8JFWxfgRmXQFWyGtWUddGZnmi3KlvowmRWpWpQxx # API Key, user request uni-api requires API key, required
  # This API Key can use all models, that is, it can use all models in all channels set under providers, without needing to add available channels one by one.
```

Detailed advanced configuration of `api.yaml`:

```yaml
providers:
  - provider: provider_name # Service provider name, such as openai, anthropic, gemini, openrouter, can be any name, required
    base_url: https://api.your.com/v1/chat/completions # Backend service API address, required
    api: sk-YgS6GTi0b4bEabc4C # Provider's API Key, required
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
      - sk-ant-api03-bNnAOJyA-xQw_twAA
      - sk-ant-api02-bNnxxxx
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
      - AIzaSyAN2k6IRdgw123
      - AIzaSyAN2k6IRdgw456
      - AIzaSyAN2k6IRdgw789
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
      api_key_cooldown_period: 60 # Each API Key will be cooled down for 60 seconds after encountering a 429 error. Optional, the default is 0 seconds. When set to 0, the cooling mechanism is not enabled. When there are multiple API keys, the cooling mechanism will take effect.
      api_key_schedule_algorithm: round_robin # Set the request order of multiple API Keys, optional. The default is round_robin, and the optional values are: round_robin, random, fixed_priority, smart_round_robin. It will take effect when there are multiple API keys. round_robin is polling load balancing, and random is random load balancing. fixed_priority is fixed priority scheduling, always use the first available API key. `smart_round_robin` is an intelligent scheduling algorithm based on historical success rates, see FAQ for details.
      model_timeout: # Model timeout, in seconds, default 100 seconds, optional
        gemini-2.5-pro: 500 # Model gemini-2.5-pro timeout is 500 seconds
        gemini-2.5-flash: 500 # Model gemini-2.5-flash timeout is 500 seconds
        default: 10 # Model does not have a timeout set, use the default timeout of 10 seconds, when requesting a model not in model_timeout, the timeout is also 10 seconds, if default is not set, uni-api will use the default timeout set by the environment variable TIMEOUT, the default timeout is 100 seconds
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
      cooldown_period: 0 # When cooldown_period is set to 0, the cooling mechanism is not enabled, the priority is higher than the global configuration cooldown_period.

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
    api: sk-bNnAOJyA-xQw_twAA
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
  - api: sk-KjjI60Yf0JFWxfgRmXqFWyGtWUd9GZnmi3KlvowmRWpWpQRo # API Key, required for users to use this service
    model: # Models that can be used by this API Key, optional. Default channel-level polling load balancing is enabled, and each request model is requested in sequence according to the model configuration. It is not related to the original channel order in providers. Therefore, you can set different request sequences for each API key.
      - gpt-5.2 # Usable model name, can use all gpt-5.2 models provided by providers
      - claude-sonnet-4-5 # Usable model name, can use all claude-sonnet-4-5 models provided by providers
      - gemini/* # Usable model name, can only use all models provided by providers named gemini, where gemini is the provider name, * represents all models
    role: admin # Set the alias of the API key, optional. The request log will display the alias of the API key. If role is admin, only this API key can request the v1/stats,/v1/generate-api-key endpoints. If all API keys do not have role set to admin, the first API key is set as admin and has permission to request the v1/stats,/v1/generate-api-key endpoints.

  - api: sk-pkhf60Yf0JGyJxgRmXqFQyTgWUd9GZnmi3KlvowmRWpWqrhy
    model:
      - anthropic/claude-sonnet-4-5 # Usable model name, can only use the claude-sonnet-4-5 model provided by the provider named anthropic. Models with the same name from other providers cannot be used. This syntax will not match the model named anthropic/claude-sonnet-4-5 provided by other-provider.
      - <anthropic/claude-sonnet-4-5> # By adding angle brackets on both sides of the model name, it will not search for the claude-sonnet-4-5 model under the channel named anthropic, but will take the entire anthropic/claude-sonnet-4-5 as the model name. This syntax can match the model named anthropic/claude-sonnet-4-5 provided by other-provider. But it will not match the claude-sonnet-4-5 model under anthropic.
      - openai-test/omni-moderation-latest # When message moderation is enabled, the omni-moderation-latest model under the channel named openai-test can be used for moderation.
      - sk-KjjI60Yd0JFWtxxxxxxxxxxxxxxwmRWpWpQRo/* # Support using other API keys as channels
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
  - api: sk-KjjI60Yd0JFWtxxxxxxxxxxxxxxwmRWpWpQRo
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
    default: 10 # Model does not have a timeout set, use the default timeout of 10 seconds, when requesting a model not in model_timeout, the default timeout is 10 seconds, if default is not set, uni-api will use the default timeout set by the environment variable TIMEOUT, the default timeout is 100 seconds
    gemini-3-pro: 30 # Model gemini-3-pro timeout is 30 seconds, when requesting models starting with gemini-3-pro, the timeout is 30 seconds
    gemini-3-pro-image: 100 # Model gemini-3-pro-image timeout is 100 seconds, when requesting models starting with gemini-3-pro-image, the timeout is 100 seconds
  cooldown_period: 300 # Channel cooldown time, in seconds, default 300 seconds, optional. When a model request fails, the channel will be automatically excluded and cooled down for a period of time, and will not request the channel again. After the cooldown time ends, the model will be automatically restored until the request fails again, and it will be cooled down again. When cooldown_period is set to 0, the cooling mechanism is not enabled.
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

Mount the configuration file and start the uni-api docker container:

```bash
docker run --user root -p 8001:8000 --name uni-api -dit \
-v ./api.yaml:/home/api.yaml \
yym68686/uni-api:latest
```

### Method two: Start uni-api using the `CONFIG_URL` environment variable

After writing the configuration file according to method one, upload it to the cloud disk, get the file's direct link, and then use the `CONFIG_URL` environment variable to start the uni-api docker container:

```bash
docker run --user root -p 8001:8000 --name uni-api -dit \
-e CONFIG_URL=http://file_url/api.yaml \
yym68686/uni-api:latest
```

### Gemini Interactions (`POST /v1/interactions`)

This route accepts stateless text requests, for example
`{"model":"your-gemini-alias","input":"Hello","stream":false}`.
`input` can also be an array of text parts or native `user_input` and
`model_output` steps whose `content` contains only text parts, e.g.
`[{"type":"user_input","content":[{"type":"text","text":"Hello"}]}]`.
Use a uni-api key with `x-goog-api-key` or `Authorization: Bearer …`.
`"stream":true` returns Interactions SSE; normal responses return Interactions
JSON. A text model can use its existing Chat Completions, Responses, Gemini
GenerateContent, or Messages channel without enabling native Interactions.
The model's configured alias, upstream protocol, and channel ordering still
apply. The channel directory for this endpoint reports `interactions_mode` as
`native` or `translated`.

Only one generation request is sent upstream. uni-api does not store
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

### Codex (`/v1/responses` + `engine: codex`)

When `engine` is omitted, uni-api infers it only from `base_url`, never from model names. A URL path ending in `/v1/responses` (including a deployment prefix, trailing slash, or query string) selects `codex`. Existing special URL rules such as Messages, Gemini, Vertex, AWS, Azure, and Cloudflare keep their priority; unmatched URLs select `gpt`. An explicitly configured `engine` always overrides inference. Console clients can omit `engine` to reuse the same inference during validation, creation, and restoration.

The model-channel catalog exposes the effective `engine` separately from `engine_mode` (`auto` or `explicit`). Consoles should label automatic configuration as automatic, rather than presenting the inferred result as an explicit selection. An absent or empty mode from an older snapshot means its configuration mode is unknown.

For standard HTTP API-key providers, `model_upstream_protocols` optionally maps real upstream model IDs to `responses`, `chat`, `messages` or `gemini`. Model aliases share the upstream model's choice. Only the standard endpoint suffix changes; the origin, deployment prefix and provider identity stay the same. Unlisted models inherit the provider configuration. The model catalog reports configured overrides as `upstream_protocol`.

If you want to use Codex CLI / OpenAI Responses API clients directly against uni-api:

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

Tip: if your client only supports `/v1/chat/completions`, you can still call `/v1/chat/completions` with the same Codex model names; uni-api will translate upstream Responses streams when needed.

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

## Environment variable

- CONFIG_URL: The download address of the configuration file, which can be a local file or a remote file, optional
- DEBUG: Whether to enable debug mode, default is false, optional. When enabled, more logs will be printed, which can be used when submitting issues.
- TIMEOUT: Request timeout, default is 100 seconds. The timeout can control the time needed to switch to the next channel when one channel does not respond. Optional
- DISABLE_DATABASE: Whether to disable the database, default is false, optional
- DB_TYPE: Database type, default is sqlite, optional. Supports sqlite and postgres.
- FUGUE_OBSERVABILITY_ENDPOINT or OTEL_EXPORTER_OTLP_ENDPOINT: Optional Fugue telemetry agent HTTP endpoint. When unset, Fugue observability export is disabled and request handling is unchanged.
- FUGUE_OBSERVABILITY_SERVICE_NAME: Optional observability service name, default is `uni-api-ember`.
- FUGUE_OBSERVABILITY_SAMPLE_RATE: Optional successful request observability sample rate, default is `1.0`. Errors are always eligible for export.
- FUGUE_OBSERVABILITY_REQUEST_SUMMARY_ENABLED, FUGUE_OBSERVABILITY_STAGE_SPANS_ENABLED, FUGUE_OBSERVABILITY_METRICS_ENABLED: Optional switches for Fugue request summaries, spans, and metrics. Export failure only drops observability data and does not fail business requests.
- STDOUT_REQUEST_SUMMARY_LOG_ENABLED: Optional switch for human-readable stdout request summary logs, default is `true`.
- STDOUT_REQUEST_SUMMARY_LOG_SAMPLE_RATE: Optional sample rate for human-readable stdout request summary logs, default is `1.0`. Use a lower value or disable the logs during high-concurrency tests.
- REQUEST_MAX_BODY_BYTES: Rust request-body maximum in bytes, default `134217728` (128 MiB). Ordinary bodies are checked by declared length and actual streamed bytes, including uploads without `Content-Length`. Exactly the limit is accepted; larger bodies return HTTP 413. This also caps both compressed and decoded zstd bodies. `ZSTD_REQUEST_MAX_BODY_BYTES` optionally supplies a smaller shared zstd limit; `ZSTD_REQUEST_MAX_COMPRESSED_BODY_BYTES` and `ZSTD_REQUEST_MAX_DECOMPRESSED_BODY_BYTES` override the two zstd limits independently, capped by `REQUEST_MAX_BODY_BYTES`. These environment settings can be changed independently of the image and take effect on process restart. Effective Rust limits are exposed as `request_body_limits` at `/v1/observability/runtime`. Resource headroom, endpoint-specific limits (such as admin configuration updates), and provider limits still apply.
- MESSAGES_REQUEST_SPOOL_THRESHOLD_BYTES, MESSAGES_REQUEST_SPOOL_MAX_VARIANTS, MESSAGES_REQUEST_TRANSPORT_CHUNK_BYTES, MESSAGES_REQUEST_SPOOL_DIRECTORY: Control `/v1/messages` upstream request replay. Bodies at or above the default 1 MiB threshold are serialized by Rust directly to a request-scoped file, cached for at most four provider-specific variants, and reopened in 256 KiB chunks for every retry without changing provider order or retry count.
- REQUEST_BODY_IDLE_TIMEOUT_SECONDS: Upload idle deadline, default `15` seconds, applied to both identity and zstd bodies. Zstd buffering and decoder allocations pass through resource admission; decoded output grows under a memory claim rather than preallocating the maximum request size.
- RUST_RESPONSES_MAX_EVENT_BYTES: Maximum individual native Responses SSE frame, default `67108864` (64 MiB, matching the default buffered upstream response limit). This includes incomplete events and is checked before copying a large transport chunk. Zero or invalid values select the finite default. Large transport chunks containing many smaller events remain valid.
- RUST_DOWNSTREAM_WRITE_TIMEOUT_SECONDS: Maximum wait for a full downstream stream queue, default `30` seconds. Applies to native Responses and protocol conversion, including final/error events. An enabled total request timeout also bounds conversion and downstream queue waits; explicit zero still disables the total deadline.

Rust JSON parsing uses a bounded-memory structural scan to budget array elements,
object entries, strings and parser scratch before constructing the JSON DOM.
Both native and generic routes retain the claim with the parsed input. Only
pending allocations are added to cgroup memory usage; completed allocations stay
in kernel accounting. Without cgroup sampling, live claims remain charged to the
fallback memory budget. Runtime observations expose `pending_memory_bytes` as
well as the total live `reserved_memory_bytes`.
An explicitly configured `RUST_RESPONSES_JSON_MEMORY_MULTIPLIER` remains an
additional minimum estimate; it cannot lower the structural budget.

Request spool inode headroom is derived from **free** inodes using
`RUST_REQUEST_SPOOL_INODE_RESERVE_BPS` (default `500`), rather than reserving a
percentage of the filesystem's total inode count. TCP connection table counts
are telemetry, not a substitute for this process's open file descriptor count.

### Weighted resource admission

Production defaults to `RESOURCE_ADMISSION_MODE=weighted`. There is no active,
waiter, total-request, upstream-request, or accepted-connection count capacity.
Each ASGI request instead reserves a small control-memory weight from the live
cgroup memory governor. Request bodies, buffered responses, SSE parsers, and
stream queues grow that ownership by their actual weighted bytes and release it
when the corresponding object graph dies.

The Uvicorn protocol keeps the absolute request-header timeout but rejects a
newly accepted socket only when live `RLIMIT_NOFILE` headroom reaches its safety
reserve. HTTPX uses `max_connections=None`. Before a connection attempt,
uni-api provisionally reserves live FD and ephemeral-port headroom; after
response headers establish or reuse a transport, the reservation returns to
kernel accounting after the next short cached sample. Completed attempts stay
pessimistically charged inside that window, avoiding a procfs scan per request.
HTTP/2 multiplexing therefore does not consume one local request slot per stream.

The public Rust frontend applies the same count-free policy: it samples live
cgroup memory, `RLIMIT_NOFILE`, and ephemeral-port occupancy and rejects only
when the configured resource reserve is exhausted. It does not introduce a
fixed request-slot count.

CPU entitlement sizes one shared phase-token gate held only by request decode,
JSON, Base64/media conversion, and upstream response decode callbacks. Waiting
on an upstream and sending streaming bytes never hold a CPU token.
`GET /v1/observability/runtime` exposes control-memory reservations, live FD and
port headroom, CPU phase activity, and byte-governor state. Request and upstream
active counts remain informational and never make admission decisions.

JSON request sizing uses the same cgroup memory envelope instead of a fixed
256 MiB materialization estimate. A `/v1/responses` request carrying a valid
Rust control token and matching completed-local-spool metadata has no separate
memory estimate grows only against the shared parent governor and waits for
configured product limits. Weighted mode has no separate large-body request
count. The legacy threshold/slot diagnostics remain available only in
`RESOURCE_ADMISSION_MODE=legacy`.

In legacy mode, large-body slot changes emit body-free
`large_body_admission_decision` events
for claim, reject, and release. Each event carries `request_self_*` wire,
decoded, JSON-estimator, weighted-reservation, request/trace/lease facts and
`runtime_global_*` threshold, active/limit, budget, and cgroup facts. The event
records its decision timestamp together with the governor's latest cgroup
sample, sample sequence, age-at-decision, and sampling error. It deliberately
does not perform filesystem I/O while holding the admission lock, so a slow
cgroup read can never delay slot release; the age field is the explicit
boundary rather than a claim of an atomic kernel measurement. Holder identities
stay out of public runtime gauges and metric labels. Admission rejection
decisions and completed or failed ASGI 503 response writes are separate
counters; a joinable
`admission_503_response_write_outcome` event records the per-request write
result. ASGI write completion does not claim that the remote peer consumed the
response.

Primary weighted-mode overrides are `REQUEST_CONTROL_MEMORY_RESERVATION_BYTES`,
`REQUEST_ADMISSION_CPU_MILLICORES` (useful when a standalone host's default CPU
weight is not meaningful), `CPU_PHASE_TOKENS`, `MEMORY_SOFT_LIMIT_BYTES`,
`MEMORY_GUARD_BYTES`, `MEMORY_GUARD_RATIO`, `UVICORN_BACKLOG`,
`UVICORN_HEADER_TIMEOUT_SECONDS`,
`PRODUCT_REQUEST_MAX_BODY_BYTES`, `REQUEST_MAX_BODY_BYTES`,
`REQUEST_JSON_COMPLEXITY_MAX_BYTES`, `REQUEST_BODY_RESERVATION_MAX_BYTES`,
and the byte-budget wait deadlines. `RESOURCE_ADMISSION_MODE=legacy` is an
emergency rollback and is the only mode that honors the old
`REQUEST_ADMISSION_*_LIMIT`, `UPSTREAM_POOL_SIZE`, and large-body count
settings. Weighted mode deliberately ignores those request-count controls.
The CLI `--limit-concurrency` override is likewise rejected outside legacy
mode, so an old deployment flag cannot silently restore a request slot.

When DB_TYPE is postgres, the following environment variables need to be set:

- DB_USER: Database user name, default is postgres, optional
- DB_PASSWORD: Database password, default is mysecretpassword, optional
- DB_HOST: Database host, default is localhost, optional
- DB_PORT: Database port, default is 5432, optional
- DB_NAME: Database name, default is postgres, optional

## Koyeb remote deployment

Click the button below to automatically use the built uni-api docker image to deploy:

[![Deploy to Koyeb](https://www.koyeb.com/static/images/deploy/button.svg)](https://app.koyeb.com/deploy?name=uni-api&type=docker&image=docker.io%2Fyym68686%2Funi-api%3Alatest&instance_type=free&regions=was&instances_min=0&env%5BCONFIG_URL%5D=)

There are two ways to let Koyeb read the configuration file, choose one of them:

1. Fill in the environment variable `CONFIG_URL` with the direct link of the configuration file

2. Paste the api.yaml file content, if you paste the api.yaml file content directly into the Koyeb environment variable setting file, after pasting the text in the text box, enter the api.yaml path as `/home/api.yaml` in the path field.

Then click the Deploy button.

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

The default image runs the complete API as the Rust `uni-api-front` binary.
Build it from the repository root with `docker build -t uni-api:local .`.

Start the container

```bash
docker run --user root -p 8001:8000 --name uni-api -dit \
-e CONFIG_URL=http://file_url/api.yaml \ # If the local configuration file has already been mounted, there is no need to set CONFIG_URL
-v ./api.yaml:/home/api.yaml \ # If CONFIG_URL is already set, there is no need to mount the configuration file
-v ./uniapi_db:/home/data \ # If you do not want to save statistical data, there is no need to mount this folder
yym68686/uni-api:latest
```

Or if you want to use Docker Compose, here is a docker-compose.yml example:

```yaml
services:
  uni-api:
    container_name: uni-api
    image: yym68686/uni-api:latest
    environment:
      - CONFIG_URL=http://file_url/api.yaml # If a local configuration file is already mounted, there is no need to set CONFIG_URL
    ports:
      - 8001:8000
    volumes:
      - ./api.yaml:/home/api.yaml # If CONFIG_URL is already set, there is no need to mount the configuration file
      - ./uniapi_db:/home/data # If you do not want to save statistical data, there is no need to mount this folder
```

CONFIG_URL is the URL of the remote configuration file that can be automatically downloaded. For example, if you are not comfortable modifying the configuration file on a certain platform, you can upload the configuration file to a hosting service and provide a direct link to uni-api to download, which is the CONFIG_URL. If you are using a local mounted configuration file, there is no need to set CONFIG_URL. CONFIG_URL is used when it is not convenient to mount the configuration file.

### api.yaml hot reload (minimal change) + frontend sync

`uni-api` reads `api.yaml` on startup. If you want “edit `api.yaml` in a frontend and have uni-api take effect immediately”, the minimal-change approach is:

- Mount the same `api.yaml` into both backend `uni-api` and a frontend (`uni-api-status`)
- Add a `config-watcher` service to watch `api.yaml` and `docker restart uni-api` on change

Here is a ready-to-use `docker-compose.yml` example (place `./api.yaml` in the same directory):

```yaml
services:
  uni-api:
    image: yym68686/uni-api:latest
    container_name: uni-api
    restart: unless-stopped
    ports:
      - "8001:8000"
    environment:
      - WATCHFILES_FORCE_POLLING=true
    volumes:
      - ./api.yaml:/home/api.yaml
      - ./uniapi_db:/home/data

  uniapi-frontend:
    image: ghcr.io/melosbot/uni-api-status:latest
    container_name: uni-api-frontend
    restart: unless-stopped
    ports:
      - "3700:3000"
    environment:
      - NODE_ENV=production
      - PORT=3000
      - API_YAML_PATH=/app/config/api.yaml
      - STATS_DB_PATH=/app/data/stats.db
    volumes:
      - ./api.yaml:/app/config/api.yaml
      - ./uniapi_db:/app/data:ro
    depends_on:
      - uni-api

  config-watcher:
    image: alpine:latest
    container_name: uni-api-config-watcher
    restart: unless-stopped
    volumes:
      - ./api.yaml:/watch/api.yaml:ro
      - /var/run/docker.sock:/var/run/docker.sock
    command: >
      sh -c "
      apk add --no-cache inotify-tools docker-cli &&
      while true; do
        inotifywait -e modify,close_write /watch/api.yaml &&
        echo 'api.yaml changed, restarting uni-api...' &&
        docker restart uni-api
      done
      "
```

Note: `config-watcher` mounts `/var/run/docker.sock` to restart containers; use it only on a trusted host/environment.

If you want to use a single domain for both frontend and API, here is a Caddy reverse proxy example (`Caddyfile`):

```caddyfile
yourdomain.com {
  encode gzip
  tls a@bc.com

  route /v1* {
    reverse_proxy localhost:8001 {
      header_up Host {host}
      header_up X-Real-IP {remote}
    }
  }

  route * {
    reverse_proxy localhost:3700 {
      header_up Host {host}
      header_up X-Real-IP {remote}
    }
  }
}
```

Now you can edit `api.yaml` via `yourdomain.com` (frontend). After saving, `uni-api` will be restarted and read the latest `api.yaml`.

Run Docker Compose container in the background

```bash
docker-compose pull
docker-compose up -d
```

Docker build

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t yym68686/uni-api:latest --push .
docker pull yym68686/uni-api:latest

# test image
docker buildx build --platform linux/amd64,linux/arm64 -t yym68686/uni-api:test -f Dockerfile.debug --push .
docker pull yym68686/uni-api:test
```

One-Click Restart Docker Image

```bash
set -eu
docker pull yym68686/uni-api:latest
docker rm -f uni-api
docker run --user root -p 8001:8000 -dit --name uni-api \
-e CONFIG_URL=http://file_url/api.yaml \
-v ./api.yaml:/home/api.yaml \
-v ./uniapi_db:/home/data \
yym68686/uni-api:latest
docker logs -f uni-api
```

RESTful curl test

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API}" \
-d '{"model": "gpt-5.2","messages": [{"role": "user", "content": "Hello"}],"stream": true}'
```

Audio input examples (/v1/chat/completions):

```bash
curl -X POST 'https://xxx.xxx/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --header "Authorization: Bearer ${API}" \
  --data '{
  "model": "gemini-2.5-flash",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "Generate a transcript of the speech."
        },
        {
          "type": "input_audio",
          "input_audio": {
            "data": "<base64 bytes here>",
            "format": "wav"
          }
        }
      ]
    }
  ]
}'
```

Use a URL for audio input:

```bash
curl -X POST 'https://xxx.xxx/v1/chat/completions' \
  --header 'Content-Type: application/json' \
  --header "Authorization: Bearer ${API}" \
  --data '{
  "model": "gemini-2.5-flash",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "Generate a transcript of the speech."
        },
        {
          "type": "input_audio",
          "input_audio": {
            "data": "https://www.youtube.com/watch?v=ku-N-eS1lgM",
            "format": "mp4"
          }
        }
      ]
    }
  ]
}'
```

Rust release binaries are built by the Docker/Rust CI workflow.

## HuggingFace Space Remote Deployment

WARNING: Please be aware of the risk of key leakage in remote deployments. Do not abuse the service to avoid account suspension.

The Space repository requires three files: `Dockerfile`, `README.md`, and `entrypoint.sh`.
To run the program, you also need api.yaml (I'll use the example of storing it entirely in secrets, but you can also implement it via HTTP download). Access matching, model and channel configurations are all in the configuration file.

Operation Steps:

1. Visit https://huggingface.co/new-space to create a new space. It should be a public repository; the open source license/name/description can be filled as desired.

2. Visit your space's files page at https://huggingface.co/spaces/your-name/your-space-name/tree/main and upload the three files (`Dockerfile`, `README.md`, `entrypoint.sh`).

3. Visit your space's settings page at https://huggingface.co/spaces/your-name/your-space-name/settings, find the Secrets section and create a new secret called `API_YAML_CONTENT` (note the uppercase). Write your api.yaml locally, then copy it directly into the secret field using UTF-8 encoding.

4. Still in settings, find Factory rebuild and let it rebuild. If you modify secrets or files, or manually restart the Space, it may get stuck with no logs. Use this method to resolve such issues.

5. In the upper right corner of the settings page, find the three-dot button and select "Embed this Space" to get the public link for your Space. The format is https://(your-name)-(your-space-name).hf.space (remove the parentheses).

Related File Codes:

```Dockerfile
# Dockerfile,del this line
# Use the uni-api official image
FROM yym68686/uni-api:latest
# Create data directory and set permissions
RUN mkdir -p /data && chown -R 1000:1000 /data
# Set up user and working directory
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    DISABLE_DATABASE=true
# Copy entrypoint script
COPY --chown=user entrypoint.sh /home/user/entrypoint.sh
RUN chmod +x /home/user/entrypoint.sh
# Ensure /home directory is writable (this is important!)
USER root
RUN chmod 777 /home
USER user
# Set working directory
WORKDIR /home/user
# Entry point
ENTRYPOINT ["/home/user/entrypoint.sh"]
```

```markdown
---
title: Uni API
emoji: 🌍
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 8000
pinned: false
license: gpl-3.0
---
```

```shell
# entrypoint.sh,del this line
#!/bin/sh
set -e
CONFIG_FILE_PATH="/home/api.yaml"  # Note this is changed to /home/api.yaml
echo "DEBUG: Entrypoint script started."
# Check if Secret exists
if [ -z "$API_YAML_CONTENT" ]; then
  echo "ERROR: Secret 'API_YAML_CONTENT' does not exist or is empty. Exiting."
  exit 1
else
  echo "DEBUG: API_YAML_CONTENT secret found. Preparing to write..."
  printf '%s\n' "$API_YAML_CONTENT" > "$CONFIG_FILE_PATH"
  echo "DEBUG: Attempted to write to $CONFIG_FILE_PATH."

  if [ -f "$CONFIG_FILE_PATH" ]; then
    echo "DEBUG: File $CONFIG_FILE_PATH created successfully. Size: $(wc -c < "$CONFIG_FILE_PATH") bytes."
    # Display the first few lines for debugging (be careful not to display sensitive information)
    echo "DEBUG: First few lines (without sensitive info):"
    head -n 3 "$CONFIG_FILE_PATH" | grep -v "api:" | grep -v "password"
  else
    echo "ERROR: File $CONFIG_FILE_PATH was NOT created."
    exit 1
  fi
fi
# No need to use the --config parameter as the program has a default path
cd /home
```

## uni-api frontend deployment

The frontend of uni-api can be deployed by yourself, address: https://github.com/yym68686/uni-api-web

You can also use the frontend I deployed, address: https://uni-api-web.pages.dev/

Note: `uni-api-web` is a standalone project with both frontend and backend, while `uni-api` currently provides backend-only capabilities. `uni-api-web` does not handle automatic retries/failover; those capabilities remain in `uni-api`. You only need to configure the base URL of `uni-api` in `uni-api-web` (and `uni-api-web` can also connect to other compatible APIs). `uni-api-web` mainly provides user management, billing, logs, and permission control; `uni-api` will continue to keep the “backend-only” design.

For explanations of the frontend environment variables, see the `uni-api-web` README: https://github.com/yym68686/uni-api-web

Here is a `docker-compose.yml` example (removed `mybot/publicbot/servicebot/addetect`; environment variables use `${VAR:-}` placeholders):

```yaml
services:
  web:
    image: yym68686/uni-api-frontend:main
    container_name: uni-api-frontend
    restart: unless-stopped
    depends_on:
      - api
    environment:
      # Inside Docker, use service-to-service networking (NOT localhost).
      API_BASE_URL: ${API_BASE_URL:-http://api:8000/v1}
      NEXT_TELEMETRY_DISABLED: ${NEXT_TELEMETRY_DISABLED:-1}
      NODE_ENV: ${NODE_ENV:-production}
      APP_NAME: ${APP_NAME:-UniAPI}
      GOOGLE_CLIENT_ID: ${GOOGLE_CLIENT_ID:-}
      GOOGLE_REDIRECT_URI: ${GOOGLE_REDIRECT_URI:-}
    ports:
      - "8003:3000"

  db:
    image: postgres:17.6-alpine
    container_name: uni-api-db
    restart: unless-stopped
    environment:
      POSTGRES_USER: ${DB_POSTGRES_USER:-uniapi}
      POSTGRES_PASSWORD: ${DB_POSTGRES_PASSWORD:-}
      POSTGRES_DB: ${DB_POSTGRES_DB:-uniapi}
    ports:
      - "5433:5432"
    volumes:
      - uniapi_pg_data:/var/lib/postgresql/data

  api:
    image: yym68686/uni-api-backend:main
    container_name: uni-api-backend
    restart: unless-stopped
    depends_on:
      - db
    environment:
      DATABASE_URL: ${DATABASE_URL:-}
      APP_ENV: ${APP_ENV:-dev}
      APP_NAME: ${BACKEND_APP_NAME:-Uni API Backend}
      API_PREFIX: ${API_PREFIX:-/v1}
      SESSION_TTL_DAYS: ${SESSION_TTL_DAYS:-7}
      GOOGLE_CLIENT_ID: ${GOOGLE_CLIENT_ID:-}
      GOOGLE_CLIENT_SECRET: ${GOOGLE_CLIENT_SECRET:-}
      GOOGLE_REDIRECT_URI: ${GOOGLE_REDIRECT_URI:-}
      ADMIN_BOOTSTRAP_TOKEN: ${ADMIN_BOOTSTRAP_TOKEN:-}
      RESEND_API_KEY: ${RESEND_API_KEY:-}
      RESEND_FROM_EMAIL: ${RESEND_FROM_EMAIL:-}
      EMAIL_VERIFICATION_REQUIRED: ${EMAIL_VERIFICATION_REQUIRED:-true}
    ports:
      - "8002:8000"

  postgres:
    container_name: postgres
    image: postgres:17.6
    restart: always
    environment:
      POSTGRES_USER: ${UNIAPI_POSTGRES_USER:-root}
      POSTGRES_PASSWORD: ${UNIAPI_POSTGRES_PASSWORD:-}
      POSTGRES_DB: ${UNIAPI_POSTGRES_DB:-uniapi}
    ports:
      - "5432:5432"
    volumes:
      - ./postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${UNIAPI_POSTGRES_USER:-root} -d ${UNIAPI_POSTGRES_DB:-uniapi}"]
      interval: 5s
      timeout: 5s
      retries: 5

  uni-api:
    container_name: uni-api
    image: yym68686/uni-api:latest
    environment:
      # CONFIG_URL: ${CONFIG_URL:-}
      TIMEOUT: ${TIMEOUT:-200}
      DB_TYPE: ${DB_TYPE:-postgres}
      DB_HOST: ${DB_HOST:-postgres}
      DB_PORT: ${DB_PORT:-5432}
      DB_USER: ${DB_USER:-root}
      DB_PASSWORD: ${DB_PASSWORD:-}
      DB_NAME: ${DB_NAME:-uniapi}
    depends_on:
      postgres:
        condition: service_healthy
    ports:
      - "8001:8000"
    volumes:
      - ./api-copy.yaml:/home/api.yaml
      - ./uniapi_db:/home/data
      - /etc/localtime:/etc/localtime:ro
    restart: unless-stopped

volumes:
  uniapi_pg_data:
```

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

- Why does the error `Error processing request or performing moral check: 404: No matching model found` always appear?

Setting ENABLE_MODERATION to false will fix this issue. When ENABLE_MODERATION is true, the API must be able to use the omni-moderation-latest model, and if you have not provided omni-moderation-latest in the provider model settings, an error will occur indicating that the model cannot be found.

- How to prioritize requests for a specific channel, how to set the priority of a channel?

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

- What is the behavior behind various scheduling algorithms? For example, fixed_priority, weighted_round_robin, lottery, random, round_robin, smart_round_robin?

All scheduling algorithms need to be enabled by setting api_keys.(api).preferences.SCHEDULING_ALGORITHM in the configuration file to any of the values: fixed_priority, weighted_round_robin, lottery, random, round_robin, smart_round_robin.

1. fixed_priority: Fixed priority scheduling. All requests are always executed by the channel of the model that first has a user request. In case of an error, it will switch to the next channel. This is the default scheduling algorithm.

2. weighted_round_robin: Weighted round-robin load balancing, requests channels with the user's requested model according to the weight order set in the configuration file api_keys.(api).model.

3. lottery: Draw round-robin load balancing, randomly request the channel of the model with user requests according to the weight set in the configuration file api_keys.(api).model.

4. round_robin: Round-robin load balancing, requests the channel that owns the model requested by the user according to the configuration order in the configuration file api_keys.(api).model. You can check the previous question on how to set the priority of channels.

5. smart_round_robin: Intelligent success rate scheduling. This is an advanced scheduling algorithm designed for channels with a large number of API Keys (hundreds, thousands, or even tens of thousands). Its core mechanism is:
    - **Sorting based on historical success rate**: The algorithm dynamically sorts API Keys based on their actual request success rate over the past 72 hours.
    - **Intelligent grouping and load balancing**: To prevent traffic from always concentrating on a few "optimal" keys, the algorithm intelligently divides all keys (including unused ones) into several groups. It distributes the keys with the highest success rates to the beginning of each group, the next highest to the second position, and so on. This ensures that the load is evenly distributed among different tiers of keys and also guarantees that new or historically underperforming keys have a chance to be tried (exploration).
    - **Periodic automatic updates**: After all keys in a channel have been polled once, the system automatically triggers a re-sorting, pulling the latest success rate data from the database to generate a new, more optimal key sequence. The update frequency is adaptive: the larger the key pool and the lower the request volume, the longer the update cycle; and vice versa.
    - **Applicable scenarios**: It is highly recommended for users with a large number of API Keys to enable this algorithm to maximize the utilization of the key pool and the success rate of requests.

- How should the base_url be filled in correctly?

Except for some special channels shown in the advanced configuration, all OpenAI format providers need to fill in the base_url completely, which means the base_url must end with /v1/chat/completions or /v1/responses. If you are using GitHub models, the base_url should be filled in as https://models.inference.ai.azure.com/chat/completions, not Azure's URL.

For Azure channels, the base_url is compatible with the following formats: https://your-endpoint.services.ai.azure.com/models/chat/completions?api-version=2024-05-01-preview and https://your-endpoint.services.ai.azure.com/models/chat/completions, https://your-endpoint.openai.azure.com, it is recommended to use the first format. If api-version is not explicitly specified, the default is 2024-10-21.

- How does the model timeout time work? What is the priority of the channel-level timeout setting and the global model timeout setting?

The channel-level timeout setting has higher priority than the global model timeout setting. The priority order is: channel-level model timeout setting > channel-level default timeout setting > global model timeout setting > global default timeout setting > environment variable TIMEOUT.

More specifically, `model_timeout` and `keepalive_interval` share the same matching and fallback rules (they are applied in the same way for global `preferences.model_timeout` / `preferences.keepalive_interval` and for each provider's `preferences.model_timeout` / `preferences.keepalive_interval`):

1. Define two names:
   - **Request model name**: the value you send in the request body `model` field, for example `gpt-5.2`, `claude-sonnet-4-5`.
   - **Upstream model name**: the original model ID on the provider side, i.e. the *left* side of your mapping in `providers.(provider).model`. For example:
     ```yaml
     providers:
       - provider: openai
         model:
           - gpt-5.2-2025-12-11: gpt-5.2   # left = upstream model name, right = request model alias
     ```
     In this case, the request model name is `gpt-5.2`, and the upstream model name is `gpt-5.2-2025-12-11`.

2. When resolving timeout / keepalive for a *specific provider* (its own `preferences.model_timeout` or `preferences.keepalive_interval`), uni-api tries the following 6 steps in order (it stops at the first match):

   1) Use the **request model name** to look for an exact key match in that provider's `model_timeout` / `keepalive_interval`.

   2) If there is no exact hit, try a **fuzzy match** with the request model name: check whether any key in `model_timeout` / `keepalive_interval` is contained as a substring of the request model name.
      For example, if you only configure:
      ```yaml
      model_timeout:
        gpt-5.2: 20
      ```
      then models like `gpt-5.2-2025-12-11` or `gpt-5-mini` will also match 20 seconds.

   3) If the request model name did not match anything for this provider, switch to the **upstream model name** and look for an exact key match in the same `model_timeout` / `keepalive_interval`.

   4) If the upstream model name still does not match exactly, try a **fuzzy match** with the upstream model name: check whether any key in `model_timeout` / `keepalive_interval` is a substring of the upstream model name.

   5) If none of the above matched, but the provider-level `model_timeout` / `keepalive_interval` defines a `default`, use this provider-level `default`.

   6) If this provider has no match at all (including no provider-level `default`), uni-api falls back to the **global** `preferences.model_timeout` / `preferences.keepalive_interval`:
      - It re-tries with the **request model name** against the global config using the same sequence: exact match → fuzzy match → global `default`.
      - If not found, it re-tries with the **upstream model name** against the global config using the same sequence: exact match → fuzzy match → global `default`.
      - If even the global config has no match, the final fallback is the environment variable `TIMEOUT` (default 100 seconds).

In practice, this means that the keys under `model_timeout` / `keepalive_interval` can be:

- The request alias you actually use (e.g. `gpt-5.2`, `claude-sonnet-4-5`);
- The upstream model ID (e.g. `gpt-5.2-2025-12-11`);
- Or a stable prefix / substring that is shared by a family of models (e.g. just `gpt-5.2` to cover `gpt-5.2-2025-12-11`, `gpt-5-mini`, etc.).

By tuning `model_timeout` and `keepalive_interval` based on this matching behavior, you can avoid unnecessary timeouts and better control how long uni-api waits on each provider. If you encounter the error `{'error': '500', 'details': 'fetch_response_stream Read Response Timeout'}`, try increasing the timeout for the corresponding model (or its prefix) instead of only changing the global TIMEOUT.

- How should I configure different timeouts for different endpoints or streaming modes?

For Rust `/v1/chat/completions` streaming requests, `keepalive_interval` sends SSE comments (`: keepalive`) while waiting for upstream output, during failover, and between complete SSE events. The setting follows the same provider/global and model-name matching rules as `model_timeout`; nonpositive values disable heartbeats, and values greater than `model_timeout` are ignored. Heartbeats do not reset upstream timeouts or mark an attempt successful. Before real content, reasoning, tool output, or a finish reason, timeout and stream failures still retry and apply configured channel cooldown. Once real output is sent, failures end that stream and cool the channel without replaying the request. Streaming `model_timeout` is a first-output deadline; configure `timeout_policy.idle` and `timeout_policy.total` separately to limit pauses and the full stream lifetime.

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

- How does api_key_rate_limit work? How do I set the same rate limit for multiple models?

If you want to set the same frequency limit for the four models gemini-1.5-pro-latest, gemini-1.5-pro, gemini-1.5-pro-001, gemini-1.5-pro-002 simultaneously, you can set it like this:

```yaml
api_key_rate_limit:
  gemini-1.5-pro: 1000/min
```

This will match all models containing the gemini-1.5-pro string. The frequency limit for these four models, gemini-1.5-pro-latest, gemini-1.5-pro, gemini-1.5-pro-001, gemini-1.5-pro-002, will all be set to 1000/min. The logic for configuring the api_key_rate_limit field is as follows, here is a sample configuration file:

```yaml
api_key_rate_limit:
  gemini-1.5-pro: 1000/min
  gemini-1.5-pro-002: 500/min
```

At this time, if there is a request using the model gemini-1.5-pro-002.

First, the uni-api will attempt to precisely match the model in the api_key_rate_limit. If the rate limit for gemini-1.5-pro-002 is set, then the rate limit for gemini-1.5-pro-002 is 500/min. If the requested model at this time is not gemini-1.5-pro-002, but gemini-1.5-pro-latest, since the api_key_rate_limit does not have a rate limit set for gemini-1.5-pro-latest, it will look for any model with the same prefix as gemini-1.5-pro-latest that has been set, thus the rate limit for gemini-1.5-pro-latest will be set to 1000/min.

- I want to set channel 1 and channel 2 to random round-robin, and uni-api will request channel 3 after channel 1 and channel 2 failure. How do I set it?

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

- I want to use Cloudflare AI Gateway, how should I fill in the base_url?

For gemini channels, the base_url for Cloudflare AI Gateway should be filled in as https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-ai-studio/v1beta/openai/chat/completions , where {account_id} and {gateway_name} need to be replaced with your Cloudflare account ID and Gateway name.

For Vertex channels, the base_url for Cloudflare AI Gateway should be filled in as https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-vertex-ai , where {account_id} and {gateway_name} need to be replaced with your Cloudflare account ID and Gateway name.

- When does the api key have management permissions?

1. When there is only one key, it means self-use, the only key has management permissions, and can see all channel sensitive information through the frontend.
2. When there are two or more keys, you must specify one or more keys to have the role of admin, only the keys with the role of admin have permission to access sensitive information. The reason for this design is to prevent another key user from also accessing sensitive information. Therefore, the design of forcing the key to set the role to admin has been added.

- When using koyeb to deploy uni-api, if the configuration file channel does not write the model field, the startup will report an error. How to solve it?

When deploying uni-api on koyeb, if the configuration file channel does not include the model field, it will report an error on startup. This is because the default permission of api.yaml on koyeb is 0644, and uni-api does not have write permission. When uni-api tries to obtain the model field, it will attempt to modify the configuration file, which will result in an error. You can resolve this by entering `chmod 0777 api.yaml` in the console to grant uni-api write permission.


- Why can't I get the user's real IP after using nginx as a proxy?

Add to
```xml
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
        <img width="500" alt="Star History Chart" src="https://api.star-history.com/svg?repos=yym68686/uni-api&type=Date">
</a>

### Administrator channel diagnostics

`POST /v1/responses` accepts `X-Uni-API-Provider: <configured provider name>`
only with the first configured key or an administrator key. This sends at most
one upstream attempt to that provider, retaining model mappings and provider
policy while disabling fallback, retries, and hedging for that request. Ordinary
requests without this header keep their configured routing behavior. Unsupported
models and unavailable providers return an error instead of choosing another
provider. Check `GET /v1/observability/runtime` for
`capabilities.targeted_responses: true` before using the header with an older
release; older gateways may ignore unknown headers.

For a native fingerprint, check that `capabilities.targeted_fingerprint_protocols`
contains the required protocol, then send the same target header plus
`X-Uni-API-Fingerprint-Protocol: gemini` on
`POST /v1beta/models/{model}:streamGenerateContent?alt=sse`, or `chat` on
`POST /v1/chat/completions`. Standard relays use the corresponding same-origin
endpoint under the same deployment prefix, even if their serving URL ends in
`/v1/responses`. This changes only the diagnostic request; no provider or model
mapping is saved. Incompatible targets and conflicting body overrides fail
without switching protocols. Ordinary targeted Responses requests are unchanged.

### Temporary channel controls (no database)

The administrator-only `/v1/route-groups` endpoint separates caller API keys,
public model names and reusable per-model channel groups. Existing routes appear
as `<model>default` with their configured channel order. When different keys have
different legacy routes for the same model, the default views have distinct IDs;
they are not merged. Unmodified routes continue to use their legacy scheduling
and limits. An explicit group uses its listed fallback order rather than legacy
key-specific weights or nested-key limits. The gateway's shared health and
protocol restrictions still apply. Use uni-api-web for encrypted persistence;
the gateway's mutation endpoint itself changes live controls, not `api.yaml`.

The first configured key and administrator keys can read or update
`/v1/channel-controls`. All rules are process-local memory with **no expiry**.
Restarting uni-api discards them and uses the configured routing policy again;
configuration reloads do not persist or clear them. They are not shared between
replicas. The console must not automatically replay rules after a restart.

GET returns `revision`, `instance_id`, `config_revision`, and `rules`. POST takes
`revision` plus `action` (`set`, `reset`, `reset_all`), `api_key_id` (opaque ID or
empty for all keys), `model` (empty for all models), `order` (provider names in
priority order), and `disabled` (provider names). `set` replaces exactly one
scope; empty arrays remove that scope. Invalid scopes and stale revisions are
rejected. This endpoint does not modify api.yaml or disclose keys.

Custom ordering overrides the configured scheduling algorithm, preserving key
permissions and provider admission rules. More specific order wins (key+model,
key, model, global); all applicable disable lists are combined. Requests already
in progress retain their selected candidates. New requests with every matching
channel disabled return 503. Changes emit `channel_controls_changed` audit logs.

### Upstream receipt correlation facts

When the authenticated HTTP fact exporter is enabled, each actually dispatched model
attempt also emits an independent `billing` fact. It records the direct upstream
response's `X-Client-Request-ID` as `billing_request_ids: ["client:<id>"]`, a
normalized upstream site, SHA-256 of the credential actually sent, caller key
fingerprint, channel/model/endpoint, and request/attempt IDs. Header capture occurs
before status/body processing, including failed retries and cancelled hedges. No
API key, prompt or response body is exported. Missing headers remain unknown;
an outgoing or echoed `X-Request-ID` is not accepted as a sub2api receipt.

This is asynchronous observation only: routing, responses and charging are
unchanged. Consumers must support the additive `billing` fact kind before this
release is deployed, and exclude it from request/attempt/token rollups. The
console matches site/key ownership and exact receipt IDs to split shared upstream
keys by caller. Old facts without identifiers cannot be retroactively attributed.
`billing` facts also retain `upstream_error_sha256` for buffered HTTP error
responses. This is evidence for downstream reconciliation, not a billing decision;
raw error bodies are never exported. Successful, cancelled and unread responses
have no error digest.

`/v1/observability/runtime` exposes `billing_error_evidence`, `billing_receipt_correlation`, the native build
version and source commit for deployment verification.


Streaming timing observations start immediately before the upstream HTTP send,
including response-header wait. Responses-to-Chat precommit filtering preserves
observed `response.created`, first text and first semantic-output timestamps
without forwarding filtered priming events. Entering or replaying the protocol
converter does not restart these clocks. Historical missing/underestimated
timings cannot be reconstructed; only newly observed requests use this fix.

### PostgreSQL console fact export

Set `FACTS_INGEST_URL` and `FACTS_INGEST_TOKEN`, or retain the existing
`UNI_API_CONTROL_RESTORE_URL` and `UNI_API_CONTROL_RESTORE_TOKEN`: the exporter
derives `/v1/runtime-facts/{source_id}` from the restore URL. The receiver must
support `facts-ack-v1` before upgrading the gateway. S3 credentials are no longer
used for request facts. The console owns PostgreSQL and size-based FIFO retention.

Fact export is asynchronous, with a 4096-event queue and a 64 MiB local retry spool.
Only a matching SHA-256 commit acknowledgement removes a batch. Backpressure or
unavailable telemetry cannot block model request serving; loss/backlog metadata
is reported to the console. Configuration recovery remains a separate protocol.
