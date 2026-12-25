# uni-api

<p align="center">
  <a href="https://t.me/uni_api">
    <img src="https://img.shields.io/badge/Join Telegram Group-blue?&logo=telegram">
  </a>
   <a href="https://hub.docker.com/repository/docker/yym68686/uni-api">
    <img src="https://img.shields.io/docker/pulls/yym68686/uni-api?color=blue" alt="docker pull">
  </a>
</p>

[英文](./README.md) | [中文](./README_CN.md)

## 介绍

uni-api 是独立的 Rust 模型网关，提供 OpenAI 兼容接口及部分原生协议接口。
可连接 OpenAI、Anthropic、Gemini、Vertex AI、Azure、AWS、xAI、OpenRouter、
Cloudflare、[0-0.pro](https://0-0.pro/r/uniapi) 等上游。

## ✨ 特性

- 支持 Chat Completions、Responses（含 compact）、Anthropic Messages、Gemini GenerateContent 和无状态 Interactions，以及可用渠道上的图片、向量、音频、审核、搜索、视频任务和资产接口。
- 支持公开模型别名、按调用方密钥授权、渠道优先级、权重及上游密钥轮换。
- 支持在提交有效输出前切换渠道，按模型、按端点设置超时，以及分别配置渠道和上游密钥冷却。
- 支持全局、调用方和上游密钥限流。格式如 `2/min`、`5/hour`、`10/day`。调用方和全局默认均为 `999999/min`。

## 快速开始

可以挂载 YAML、使用 `CONFIG_URL` 或启用[控制台托管配置](docs/managed-configuration.md)。
独立运行时，优先使用本地配置文件。

### 方法一：挂载 `api.yaml` 配置文件启动 uni-api

[![Deploy to Fugue](https://api.fugue.pro/button.svg?v=a37d3d9)](https://fugue.pro/new/repository?repository-url=https%3A%2F%2Fgithub.com%2Fyym68686%2Funi-api)

将下方内容保存为 `api.yaml`。填写实际的上游 URL、模型和密钥。调用方使用模型映射右侧的别名。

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

### 高级配置

示例中的模型和端点请按上游实际支持的范围填写。上游如果支持模型发现，可以省略 `model`。

```yaml
providers:
  - provider: provider_name # 服务提供商名称, 如 openai、anthropic、gemini、openrouter，随便取名字，必填
    base_url: https://api.your.com/v1/chat/completions # 后端服务的API地址，必填
    api: replace-with-upstream-key # 提供商的API Key，必填
    model: # 选填，如果不配置 model，会自动通过 base_url 和 api 通过 /v1/models 端点获取可用的所有模型。
      - gpt-5.2 # 可以使用的模型名称，必填
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5 # 重命名模型，claude-sonnet-4-5-20250929 是服务商的模型名称，claude-3-5-sonnet 是重命名后的名字，可以使用简洁的名字代替原来复杂的名称，选填
      - dall-e-3
    exclude_endpoints: # 选填，该渠道要跳过的请求端点，按请求路径精确匹配。
      - /v1/responses/compact
    exclude_request_types: # 选填，该渠道要跳过的语义请求类型。
      - compaction # /v1/responses/compact，或 input 中包含 type: compaction_trigger 的 /v1/responses 请求。
    # only_request_types: # 选填，该渠道只处理列出的语义请求类型。
    #   - compaction
    exclude_request_rules: # 选填，一条规则中的所有字段都匹配请求时跳过该渠道。
      - match:
          endpoint: /v1/responses
          request_model: gpt-5.6-luna # 客户端请求的公开模型。
          upstream_model: codex-auto-review # 别名映射后的渠道模型。
          reasoning_effort:
            - max
        reason: unsupported_reasoning_effort # 选填，供运维识别规则用途。
    preferences:
      max_request_body_bytes: 20000000 # 选填，当入站 JSON 请求体大于该字节数时跳过这个渠道。支持数字，也支持 "20MB" 或 "20MiB" 这类字符串。

  - provider: anthropic
    base_url: https://api.anthropic.com/v1/messages
    api: # 支持多个 API Key，多个 key 自动开启轮训负载均衡，至少一个 key，必填
      - replace-with-anthropic-key-1
      - replace-with-anthropic-key-2
    model:
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5 # 重命名模型，claude-sonnet-4-5-20250929 是服务商的模型名称，claude-sonnet-4-5 是重命名后的名字，可以使用简洁的名字代替原来复杂的名称，选填
      - claude-sonnet-4-5-20250929: claude-sonnet-4-5-think # 重命名模型，claude-sonnet-4-5-20250929 是服务商的模型名称，claude-sonnet-4-5-think 是重命名后的名字，可以使用简洁的名字代替原来复杂的名称，如果重命名后的名字里面有think，则自动转换为 claude 思考模型，默认思考 token 限制为 4096。选填
    tools: true # 是否支持工具，如生成代码、生成文档等，默认是 true，选填
    preferences:
      post_body_parameter_overrides: # 支持自定义请求体参数
        # 应用顺序：先应用全局参数和全局 __remove__，再应用模型专属参数和模型专属 __remove__，模型专属配置优先级更高
        __remove__: # 可选，删除顶层请求体参数；支持字符串或字符串列表。不配置则不删除
          - response_format
        claude-sonnet-4-5-think: # 给模型 claude-sonnet-4-5-think 添加自定义请求体参数
          __remove__:
            - temperature
          tools:
            - type: code_execution_20250522 # 给模型 claude-sonnet-4-5-think 添加 code_execution 工具
              name: code_execution
            - type: web_search_20250305 # 给模型 claude-sonnet-4-5-think 添加 web_search 工具，max_uses 表示最多使用 5 次
              name: web_search
              max_uses: 5

  - provider: gemini
    base_url: https://generativelanguage.googleapis.com/v1beta # base_url 支持 v1beta/v1, 仅供 Gemini 模型使用，必填
    api: # 支持多个 API Key，多个 key 自动开启轮训负载均衡，至少一个 key，必填
      - replace-with-gemini-key-1
      - replace-with-gemini-key-2
      - replace-with-gemini-key-3
    model:
      - gemini-3-pro-preview: gemini-3-pro
      - gemini-2.5-flash: gemini-2.5-flash # 重命名后，原来的模型名字 gemini-2.5-flash 无法使用，如果要使用原来的名字，可以在 model 中添加原来的名字，只要加上下面一行就可以使用原来的名字了
      - gemini-2.5-flash
      - gemini-pro-latest: gemini-2.5-pro-search # 可以以 -search 后缀重命名模型，同时在 post_body_parameter_overrides 设置针对此模型的自定义请求体参数即可启用搜索。
      - gemini-2.5-flash: gemini-2.5-flash-think-24576-search # 可以以 -search 后缀重命名模型，同时在 post_body_parameter_overrides 设置针对此模型的自定义请求体参数即可启用搜索，同时支持使用 `-think-数字` 自定义推理预算，可以同时开启也可以单独开启。
      - gemini-2.5-flash: gemini-2.5-flash-think-0 # 支持以 -think-数字 自定义推理预算，当数字为 0 时，表示关闭推理。
      - gemini-embedding-001
      - text-embedding-004
    tools: true
    preferences:
      api_key_rate_limit: 15/min # 每个 API Key 每分钟最多请求次数，选填。默认为 999999/min。支持多个频率约束条件：15/min,10/day
      # api_key_rate_limit: # 可以为每个模型设置不同的频率限制
      #   gemini-2.5-flash: 10/min,500/day
      #   gemini-2.5-pro: 5/min,25/day,1048576/tpr # 1048576/tpr 表示每次请求的 tokens 数量限制为 1048576 个 tokens
      #   default: 4/min # 如果模型没有设置频率限制，使用 default 的频率限制
      api_key_cooldown_period: 60 # 多 Key 渠道的凭据拒绝冷却秒数，默认 0。限流和额度耗尽单独配置。
      api_key_schedule_algorithm: round_robin # 支持轮询、随机（random 或 lottery）和固定优先级（fixed_priority）。
      model_timeout: # 模型超时时间，单位为秒，默认 100 秒，选填
        gemini-2.5-pro: 500 # 模型 gemini-2.5-pro 的超时时间为 500 秒
        gemini-2.5-flash: 500 # 模型 gemini-2.5-flash 的超时时间为 500 秒
        default: 10 # 模型没有设置超时时间，使用默认的超时时间 10 秒，当请求的不在 model_timeout 里面的模型时，超时时间默认是 10 秒，不设置 default，uni-api 会使用全局配置的模型超时时间。
      keepalive_interval: # 心跳间隔，单位为秒，默认 99999 秒，选填。适合当 uni-api 域名托管在 cloudflare 并使用推理模型时使用。优先级高于全局配置的 keepalive_interval。
        gemini-2.5-pro: 50 # 模型 gemini-2.5-pro 的心跳间隔为 50 秒，此数值必须小于 model_timeout 设置的超时时间，否则忽略此设置。
      proxy: socks5://[用户名]:[密码]@[IP地址]:[端口] # 代理地址，选填。支持 socks5 和 http 代理，默认不使用代理。
      headers:  # 额外附加自定义HTTP请求头，选填。
        Custom-Header-1: Value-1
        Custom-Header-2: Value-2
      post_body_parameter_overrides: # 支持自定义请求体参数
        gemini-2.5-pro-search: # 给模型 gemini-2.5-pro-search 添加自定义请求体参数
          tools:
            - google_search: {} # 给模型 gemini-2.5-pro-search 添加 google_search 工具
            - url_context: {} # 给模型 gemini-2.5-pro-search 添加 url_context 工具

  - provider: vertex
    project_id: gen-lang-client-xxxxxxxxxxxxxx #    描述： 您的Google Cloud项目ID。格式： 字符串，通常由小写字母、数字和连字符组成。获取方式： 在Google Cloud Console的项目选择器中可以找到您的项目ID。
    region: global # Vertex AI 区域，选填，默认为 global。如需指定区域，可设置为 us-central1 等单个区域。
    private_key: "-----BEGIN PRIVATE KEY-----\nxxxxx\n-----END PRIVATE" # 描述： Google Cloud Vertex AI服务账号的私钥。格式： 一个 JSON 格式的字符串，包含服务账号的私钥信息。获取方式： 在 Google Cloud Console 中创建服务账号，生成JSON格式的密钥文件，然后将其内容设置为此环境变量的值。
    client_email: xxxxxxxxxx@xxxxxxx.gserviceaccount.com # 描述： Google Cloud Vertex AI 服务账号的电子邮件地址。格式： 通常是形如 "service-account-name@project-id.iam.gserviceaccount.com" 的字符串。获取方式： 在创建服务账号时生成，也可以在 Google Cloud Console 的"IAM与管理"部分查看服务账号详情获得。
    model:
      - gemini-2.5-flash
      - gemini-3-pro-preview: gemini-3-pro
      - gemini-pro-latest: gemini-2.5-pro-search # 可以以 -search 后缀重命名模型，同时在 post_body_parameter_overrides 设置针对此模型的自定义请求体参数即可启用搜索。不设置 post_body_parameter_overrides 参数，则无法启用搜索。
      - claude-sonnet-4-5@20250929: claude-sonnet-4-5
      - claude-opus-4-5@20251101: claude-opus-4-5
      - claude-haiku-4-5@20251001: claude-haiku-4-5
      - gemini-embedding-001
      - text-embedding-004
    tools: true
    notes: https://xxxxx.com/ # 可以放服务商的网址，备注信息，官方文档，选填
    preferences:
      post_body_parameter_overrides: # 支持自定义请求体参数
        gemini-2.5-pro-search: # 给模型 gemini-2.5-pro-search 添加自定义请求体参数
          tools:
            - google_search: {} # 给模型 gemini-2.5-pro-search 添加 google_search 工具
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
    api: f42b3xxxxxxxxxxq4aoGAh # Cloudflare API Key，必填
    cf_account_id: 8ec0xxxxxxxxxxxxe721 # Cloudflare Account ID，必填
    model:
      - '@cf/meta/llama-3.1-8b-instruct': llama-3.1-8b # 重命名模型，@cf/meta/llama-3.1-8b-instruct 是服务商的原始的模型名称，必须使用引号包裹模型名，否则yaml语法错误，llama-3.1-8b 是重命名后的名字，可以使用简洁的名字代替原来复杂的名称，选填
      - '@cf/meta/llama-3.1-8b-instruct' # 必须使用引号包裹模型名，否则yaml语法错误

  - provider: azure
    base_url: https://your-endpoint.openai.azure.com
    api: your-api-key
    model:
      - gpt-5.2
    preferences:
      post_body_parameter_overrides: # 支持自定义请求体参数
        key1: value1 # 强制在请求中添加 "key1": "value1" 参数
        key2: value2 # 强制在请求中添加 "key2": "value2" 参数
        stream_options:
          include_usage: true # 强制在请求中添加 "stream_options": {"include_usage": true} 参数
      cooldown_period: 0 # 覆盖全局值，关闭渠道模型、接口冷却和模型熔断。多 Key 冷却独立生效。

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
      - xxx # key1 的 project_id
      - xxx # key2 的 project_id
    api:
      - xx.xxx # key1 的 api
      - xx.xxx # key2 的 api
    model:
      - gemini-3-pro-preview

  - provider: other-provider
    base_url: https://api.xxx.com/v1/messages
    api: replace-with-upstream-key
    model:
      - causallm-35b-beta2ep-q6k: causallm-35b
      - anthropic/claude-sonnet-4-5
    tools: false
    engine: openrouter # 强制使用某个消息格式，目前支持 gpt，claude，gemini，openrouter 原生格式，选填

  # 豆包火山引擎翻译（Ark /api/v3/responses）
  - provider: doubao-translate
    base_url: https://ark.cn-beijing.volces.com/api/v3/responses
    api: xxxxxxxxxxxxxxxxxxxxxxxx
    model:
      - doubao-seed-translation
    preferences:
      post_body_parameter_overrides:
        doubao-seed-translation:
          translation_options:
            target_language: zh # 默认目标语言，可选
            # source_language: en # 可选

api_keys:
  - api: replace-with-admin-caller-key # API Key，用户使用本服务需要 API key，必填
    model: # 此密钥可用的模型路由。默认 fixed_priority 按顺序尝试。
      - gpt-5.2 # 可以使用的模型名称，可以使用所有提供商提供的 gpt-5.2 模型
      - claude-sonnet-4-5 # 可以使用的模型名称，可以使用所有提供商提供的 claude-sonnet-4-5 模型
      - gemini/* # 可以使用的模型名称，仅可以使用名为 gemini 提供商提供的所有模型，其中 gemini 是 provider 名称，* 代表所有模型
    role: admin # 授予此调用方密钥管理权限。

  - api: replace-with-caller-key
    model:
      - anthropic/claude-sonnet-4-5 # 可以使用的模型名称，仅可以使用名为 anthropic 提供商提供的 claude-sonnet-4-5 模型。其他提供商的 claude-sonnet-4-5 模型不可以使用。这种写法不会匹配到other-provider提供的名为anthropic/claude-3-5-sonnet的模型。
      - <anthropic/claude-sonnet-4-5> # 通过在模型名两侧加上尖括号，这样就不会去名为anthropic的渠道下去寻找claude-3-5-sonnet模型，而是将整个 anthropic/claude-sonnet-4-5 作为模型名称。这种写法可以匹配到other-provider提供的名为 anthropic/claude-sonnet-4-5 的模型。但不会匹配到anthropic下面的claude-3-5-sonnet模型。
      - openai-test/omni-moderation-latest # 当开启消息道德审查后，可以使用名为 openai-test 渠道下的 omni-moderation-latest 模型进行道德审查。
      - replace-with-weighted-caller-key/* # 支持将其他 api key 当作渠道
    preferences:
      SCHEDULING_ALGORITHM: fixed_priority # 当 SCHEDULING_ALGORITHM 为 fixed_priority 时，使用固定优先级调度，永远执行第一个拥有请求的模型的渠道。默认开启，SCHEDULING_ALGORITHM 缺省值为 fixed_priority。SCHEDULING_ALGORITHM 可选值有：fixed_priority，round_robin，weighted_round_robin, lottery, random。
      # 当 SCHEDULING_ALGORITHM 为 random 时，使用随机轮训负载均衡，随机请求拥有请求的模型的渠道。
      # 当 SCHEDULING_ALGORITHM 为 round_robin 时，使用轮训负载均衡，按照顺序请求用户使用的模型的渠道。
      AUTO_RETRY: true # 调用方密钥重试策略：true（默认）使用自动预算；false 或 0 禁用重试。整数 N 表示首次请求后最多重试 N 次，总尝试次数仍不超过 100。并发备用请求和输入修复重发共用此预算。支持数字/布尔字符串，无效值禁用重试。仅 api_keys[].preferences 下的配置生效。
      rate_limit: 15/min # 支持限流，每分钟最多请求次数，可以设置为整数，如 2/min，2 次每分钟、5/hour，5 次每小时、10/day，10 次每天，10/month，10 次每月，10/year，10 次每年。默认999999/min，选填。支持多个频率约束条件：15/min,10/day
      # rate_limit: # 可以为每个模型设置不同的频率限制
      #   gemini-2.5-flash: 10/min,500/day
      #   gemini-2.5-pro: 5/min,25/day
      #   default: 4/min # 如果模型没有设置频率限制，使用 default 的频率限制
      ENABLE_MODERATION: true # 是否开启消息道德审查，true 为开启，false 为不开启，默认为 false，当开启后，会对用户的消息进行道德审查，如果发现不当的消息，会返回错误信息。

  # 渠道级加权负载均衡配置示例
  - api: replace-with-weighted-caller-key
    model:
      - gcp1/*: 5 # 冒号后面就是权重，权重仅支持正整数。
      - gcp2/*: 3 # 数字的大小代表权重，数字越大，请求的概率越大。
      - gcp3/*: 2 # 在该示例中，所有渠道加起来一共有 10 个权重，及 10 个请求里面有 5 个请求会请求 gcp1/* 模型，2 个请求会请求 gcp2/* 模型，3 个请求会请求 gcp3/* 模型。

    preferences:
      SCHEDULING_ALGORITHM: weighted_round_robin # 仅当 SCHEDULING_ALGORITHM 为 weighted_round_robin 并且上面的渠道如果有权重，会按照加权后的顺序请求。使用加权轮训负载均衡，按照权重顺序请求拥有请求的模型的渠道。当 SCHEDULING_ALGORITHM 为 lottery 时，使用抽奖轮训负载均衡，按照权重随机请求拥有请求的模型的渠道。没设置权重的渠道自动回退到 round_robin 轮训负载均衡。
      AUTO_RETRY: true
      credits: 10 # 支持设置余额，此时设置的数字表示该 API Key 的可以用 10 美元，选填。默认为无限余额，当设置为 0 时，该 key 不可使用。当用户使用完余额后，后续请求将会被阻止。
      created_at: 2024-01-01T00:00:00+08:00 # 当设置好余额后，必须设置 created_at 参数，表示使用费用从 created_at 设定的时间开始计算。选填。默认从当前时间的第 30 天前开始计算。

preferences: # 全局配置
  model_timeout: # 模型超时时间，单位为秒，默认 100 秒，选填
    gpt-5.2: 10 # 模型 gpt-5.2 的超时时间为 10 秒,gpt-5.2 是模型名称，当请求 gpt-5.2-2025-12-11 等模型时，超时时间也是 10 秒
    claude-sonnet-4-5: 10 # 模型 claude-sonnet-4-5 的超时时间为 10 秒，当请求 claude-sonnet-4-5-20250929 等模型时，超时时间也是 10 秒
    default: 10 # 此作用域未命中模型规则时使用 10 秒。
    gemini-3-pro: 30 # 模型 gemini-3-pro 的超时时间为 30 秒，当请求名字是 gemini-3-pro 开头的模型时，超时时间是 30 秒
    gemini-3-pro-image: 100 # 模型 gemini-3-pro-image 的超时时间为 100 秒，当请求名字是 gemini-3-pro-image 开头的模型时，超时时间是 100 秒
  cooldown_period: 300 # 符合条件的失败会将该渠道的上游模型冷却 300 秒。默认 0。
  rate_limit: 999999/min # uni-api 全局速率限制，单位为次数/分钟，支持多个频率约束条件，例如：15/min,10/day。默认 999999/min，选填。
  keepalive_interval: # 心跳间隔，单位为秒，默认 99999 秒，选填。适合当 uni-api 域名托管在 cloudflare 并使用推理模型时使用。
    gemini-2.5-pro: 50 # 模型 gemini-2.5-pro 的心跳间隔为 50 秒，此数值必须小于 model_timeout 设置的超时时间，否则忽略此设置。
  error_triggers: # 错误触发器，当模型返回的消息包含错误触发器中的任意一个字符串时，该渠道会自动返回报错。选填
    - The bot's usage is covered by the developer
    - process this request due to overload or policy
  proxy: socks5://[username]:[password]@[ip]:[port] # 全局代理地址，选填。
  model_price: # 模型价格，单位为美元/M tokens，选填。默认价格为 1,2，表示输入 1 美元/100 万 tokens，输出 2 美元/100 万 tokens。
    gpt-5.2: 1,2
    claude-sonnet-4-5: 0.12,0.48
    default: 1,2
```

### 方法二：使用 `CONFIG_URL` 启动 uni-api

不方便挂载文件时，可通过 HTTPS 私有地址加载配置。请将包含密钥的 YAML 保存在受控位置。

```bash
docker run -d --name uni-api -p 127.0.0.1:8001:8000 \
  -e CONFIG_URL=https://config.example.com/api.yaml \
  yym68686/uni-api:latest
```

## 协议与路由

### Gemini GenerateContent

Gemini 客户端可携带 uni-api 密钥调用 `POST /v1beta/models/{model}:generateContent` 或 `:streamGenerateContent`。`:countTokens` 需要 Gemini 或 Vertex Gemini 上游。参见 [Gemini 原生 API](docs/gemini-native-api.md)。

### Gemini Interactions（`POST /v1/interactions`）

支持无状态文本请求，例如 `{"model":"demo-model","input":"Hello","stream":false}`。
`input` 也可使用文本片段数组，或仅含文本的原生 `user_input` / `model_output` 步骤。
通过 `x-goog-api-key` 或 `Authorization: Bearer …` 携带 uni-api 密钥。
`stream: true` 返回 Interactions SSE，非流式返回 Interactions JSON。

现有 Chat Completions、Responses、Gemini GenerateContent 和 Messages 文本渠道
均可参与选路。渠道目录的 `interactions_mode` 标记为 `native` 或 `translated`。
协议转换会省略无法映射的可选参数，成功响应的 `x-uni-api-interactions-omitted`
响应头会给出省略的类别。

`generation_config.thinking_summaries: "auto"` 可在支持的 GenerateContent
和 Responses 渠道请求公开思考摘要。兼容渠道可以通过
`preferences.interactions_thinking_summaries` 标记能力。摘要与答案分开返回。

每次请求最多向上游发出一次生成请求。当前范围仅限无状态文本，不支持历史存储、
续接、后台任务、Agent、必选工具和非文本输入输出。无法映射的结构化输出会返回错误。

Google 官方 Gemini Developer API 可直接使用原生 `/v1/interactions`。
其他已验证兼容的 Gemini 渠道可显式指定版本。以下配置会请求
`https://gemini.example.com/prefix/v1/interactions`，已有 GenerateContent 路径保持原样。

```yaml
engine: gemini
base_url: https://gemini.example.com/prefix/v1beta
preferences:
  gemini_interactions_version: v1
```

### 模型协议与失败回退

- 省略 `engine` 时，网关根据 `base_url` 推断。已识别的特殊渠道规则优先，标准 `/v1/responses` 地址使用 `codex`，其他未匹配地址使用 `gpt`。`/v1/model-channels` 的 `engine_mode` 会标记为 `auto` 或 `explicit`。
- 标准 HTTP API Key 渠道可通过 `model_upstream_protocols` 将真实上游模型 ID 映射到 `responses`、`chat`、`messages` 或 `gemini`。同一上游模型的别名共享协议选择，保留原地址和部署前缀。未列出的模型继承渠道设置。目录通过 `upstream_protocol` 返回显式覆盖值。
- [冷却范围和熔断规则](docs/cooldown.md)说明哪些失败只影响本次请求、何时切换同渠道的 Key，以及如何关联冷却写入和跳过记录。
- 输出提交前遇到上游 HTTP 413，网关会等待已发出的请求结束，再按 `api_keys[].preferences.AUTO_RETRY` 的剩余预算逐个尝试其他渠道，直到成功、预算用完或没有可用渠道。优先选择 `max_request_body_bytes` 足够的渠道，其次选择未知上限的渠道，跳过上限不足和已尝试的渠道。413 不触发渠道冷却。网关本地大小限制、模型上下文或字段长度限制不会触发此回退。
- 参见[请求执行契约](docs/request-contract.md)、[上游流模式](docs/upstream-stream-mode.md)、[HTTP 400 重试与服务等级](docs/unknown-upstream-400-retry.md)。

### Codex（`/v1/responses` + `engine: codex`）

标准 Responses 中转渠道使用上游 API 密钥。使用 Codex 账号渠道时按以下步骤配置。

1. 客户端将 `base_url` 指向 uni-api，并携带 uni-api 的 `api_keys[].api`。
2. 在 uni-api 的 `providers` 中新增一个 `engine: codex` 的渠道，配置多个账号凭据（`api` 支持列表；使用 `account_id,refresh_token` 逗号格式，uni-api 会自动换取/刷新 `access_token`）。
3. 当某个账号额度耗尽时，uni-api 会对该 token 进行冷却并自动切换到下一个账号（默认冷却 6 小时，可用 `api_key_quota_cooldown_period` 覆盖）。

`engine: codex` 会自动将上游请求体的 `store` 强制设为 `false`，并删除顶层 `response_format`、`temperature` 和 `top_p`，无需为每个渠道重复填写 `post_body_parameter_overrides`。这些规则在渠道及模型专属覆盖之后执行，适用于原生 Responses 请求和转换后的 Chat 请求。`/v1/responses/compact` 仍按协议省略 `store`；`/v1/alpha/search` 保持独立的请求体处理。其他引擎不受影响。

示例配置：

```yaml
providers:
  - provider: codex
    engine: codex
    # 支持填写为 https://chatgpt.com/backend-api/codex 或 https://chatgpt.com/backend-api/codex/responses
    base_url: https://chatgpt.com/backend-api/codex
    api:
      # 每个条目为 "account_id,refresh_token"（用于自动设置 Chatgpt-Account-Id，并自动换取 access_token 作为 Bearer）
      - <chatgpt_account_id_1>,<refresh_token_1>
      - <chatgpt_account_id_2>,<refresh_token_2>
    model:
      - gpt-5.2-codex
      - gpt-5.2-codex-mini
    preferences:
      api_key_schedule_algorithm: round_robin
      api_key_quota_cooldown_period: 21600 # 额度耗尽冷却时间(秒)，可选

api_keys:
  - api: sk-xxx
    model:
      - codex/*
```

Chat Completions 客户端可用相同的别名请求 `/v1/chat/completions`。模型 ID 以实际可访问的上游模型为准。参见 [Codex 模型目录](docs/codex-model-catalog.md)。

### 搜索渠道（`/v1/search`）

要启用 `/v1/search`，需要在 `providers` 中配置包含 `search` 模型的渠道，并在 `api_keys[].model` 中显式授权 `provider/search`。

示例（Jina + Tavily）：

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

请求示例：

```bash
curl -X GET 'https://xxx.xxx/v1/search?q=Jina%2BAI' \
  --header 'Authorization: Bearer sk-xxx'
```

## 环境变量

| 变量 | 用途 |
| --- | --- |
| `PORT` | 监听端口，默认 `8000`。 |
| `UNI_API_CONFIG_PATH` | 本地 YAML 路径，默认为工作目录下的 `api.yaml`。 |
| `CONFIG_URL` | 本地 YAML 不存在时使用，支持本地路径、`file://` URL 或 HTTP(S) URL。 |
| `DISABLE_DATABASE` | 设为 `true` 关闭网关统计数据库。HTTP 请求事实导出单独配置。 |
| `DB_TYPE`、`DB_PATH` | 默认使用 SQLite，文件在 `./data/stats.db`，可通过 `DB_PATH` 修改。 |
| `DB_HOST`、`DB_PORT`、`DB_USER`、`DB_PASSWORD`、`DB_NAME` | `DB_TYPE=postgres` 时的网关 PostgreSQL 连接配置。 |
| `FUGUE_OBSERVABILITY_ENDPOINT` | 可选的结构化观测 HTTP 接收端。结构化事件也会写入 stderr。 |

通过 YAML 中的 `preferences.model_timeout` 和 `preferences.timeout_policy`
配置上游超时。首字超时回退值默认为 100 秒。

### 请求上限与资源保护

- `REQUEST_MAX_BODY_BYTES` 默认为 128 MiB，限制普通请求体以及 zstd 请求体压缩前后的字节数，也适用于没有 `Content-Length` 的上传。`ZSTD_REQUEST_MAX_BODY_BYTES`、`ZSTD_REQUEST_MAX_COMPRESSED_BODY_BYTES` 和 `ZSTD_REQUEST_MAX_DECOMPRESSED_BODY_BYTES` 可降低 zstd 上限。端点、渠道和可用资源的限制仍然生效。
- `REQUEST_BODY_IDLE_TIMEOUT_SECONDS` 限制请求上传空闲时间，默认 15 秒。`RUST_DOWNSTREAM_WRITE_TIMEOUT_SECONDS` 限制下游流队列写满时的等待时间，默认 30 秒。
- Responses 在选定上游前按尝试隔离暂存内容。小段数据留在受限内存池，超过阈值后按需转到匿名临时文件。默认阈值 1 MiB，`RUST_RESPONSE_SPOOL_BYTES=0` 可关闭落盘。资源紧张时会限制重试和并行备选。详见[响应缓冲与容量控制](docs/response-buffering.md)。
- `RUST_RESPONSES_MAX_EVENT_BYTES` 限制单个原生 Responses SSE 事件的大小。`RUST_GENERIC_UPSTREAM_RESPONSE_MAX_BYTES` 限制通用路径缓冲的上游响应体大小。两者默认都是 64 MiB。
- `MESSAGES_REQUEST_SPOOL_THRESHOLD_BYTES`、`MESSAGES_REQUEST_SPOOL_MAX_VARIANTS`、`MESSAGES_REQUEST_TRANSPORT_CHUNK_BYTES` 和 `MESSAGES_REQUEST_SPOOL_DIRECTORY` 控制 Messages 重试的磁盘缓冲。默认从 1 MiB 起写入请求专用文件，最多缓存 4 个上游变体，每次发送以 256 KiB 分块读取。

Rust 运行时会为 JSON 分配预留内存，并检查可用内存、文件描述符、
临时端口及缓冲目录容量。`GET /v1/observability/runtime` 返回当前的
`request_body_limits` 和 `resource_governor`。无法采集 cgroup 内存数据时，
可用 `MEMORY_FALLBACK_BUDGET_BYTES` 设置内存预留的回退预算。
参见[架构说明](docs/architecture.md)。

## Koyeb 远程部署

在 Koyeb 上选择预构建镜像 `docker.io/yym68686/uni-api:latest` 并暴露容器端口 `8000`。
将配置作为文件挂载至 `/home/api.yaml`，或者设置 `CONFIG_URL` 指向私有 HTTPS 地址。
参见 [Koyeb 镜像部署文档](https://www.koyeb.com/docs/build-and-deploy/prebuilt-docker-images)。

## 本地开发与构建

当前服务是仓库根目录的 Rust 单 crate，运行二进制仍叫 `uni-api-front`。
目录职责及配置边界见 [架构说明](docs/architecture.md)。

```bash
cargo build --locked
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 scripts/verify-http.py
```

运行时通过 `UNI_API_CONFIG_PATH` 指定外部配置文件，或使用 `CONFIG_URL`；
`PORT` 设置监听端口。生产配置和凭据不属于镜像构建输入。

```bash
UNI_API_CONFIG_PATH=/path/to/api.yaml DISABLE_DATABASE=true PORT=8000 ./target/debug/uni-api-front
```

原 Python/Serv00 安装步骤已不适用于当前 Rust 服务。此处构建命令不代表
已经验证 FreeBSD 部署；Linux 容器以以下 Docker 构建为准。

## Docker 本地部署

将下方内容保存为 `compose.yaml`，配置文件放在 `./config/api.yaml`。
数据目录用于保留网关统计和可选的请求事实重试缓冲。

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

### 配置热加载与升级

独立运行时，uni-api 每两秒检查本地 YAML，每 30 秒检查远程 `CONFIG_URL`。
校验通过的更新对新请求生效。读取或校验失败时继续使用上一份有效配置。
示例以只读方式挂载整个配置目录，编辑器原子替换文件后容器仍能读到新版本。
可以在宿主机编辑文件，也可以启用控制台托管配置，在控制台发布变更。

本地可用 `docker compose pull` 和 `docker compose up -d` 更新镜像，
重建容器期间服务会短暂中断。在线升级时，先启动使用独立可写缓冲目录的候选实例，
验证 `/readyz` 和鉴权后的业务请求，再切换反向代理并等待旧实例处理完存量请求。

## Hugging Face Spaces 部署

创建 [Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker)，
在 Space 的 README 元数据中设置 `sdk: docker` 和 `app_port: 8000`。
将 YAML 配置填入运行时 Secret `API_YAML_CONTENT`，并在 Space 仓库放入以下两个文件。
脚本以仅当前用户可读写的权限保存配置，然后启动 Rust 二进制。此示例关闭本地统计数据库。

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

## 控制台与运维

[uni-api-web](https://github.com/yym68686/uni-api-web) 是独立控制台，负责渠道和密钥管理、
用量分析与临时配置保留。按该项目的文档部署控制台及分析后端，并将网关地址和授权密钥
配置为来源。模型请求、选路、重试和冷却由网关执行。

### 路由组与临时控制

- 管理员可用 `GET /v1/route-groups` 展示调用方密钥、公开模型和可复用的渠道组。已有 YAML 路由按密钥显示为默认组，保留原有调度和限额，直到显式替换。显式渠道组按组内顺序回退，同时遵守共享的健康状态和协议限制。
- 导入渠道与给调用方密钥授权是两个操作。新导入模型可以先保留在目录里，显式为密钥启用后再对外开放。密钥和单个模型可以独立暂停。目录返回密钥前缀和不透明 ID，完整密钥通过控制台的授权查看流程获取。
- 首个配置的密钥和管理员密钥可以读写 `/v1/channel-controls`。GET 返回规则版本、实例 ID 和当前规则。POST 需带当前版本，支持 `set`、`reset` 和 `reset_all`。规则可针对密钥、模型、两者组合或全局设置。顺序采用最具体的规则，禁用列表取所有适用规则的并集。
- 临时控制保存在进程内存里，基础 YAML 保持原样。规则没有过期时间，重启时可由控制台保留并恢复。已经发出的上游请求会继续执行。所有可用渠道都禁用时，新请求返回 HTTP 503。

### 启动恢复与托管配置

- 独立网关设置 `UNI_API_CONTROL_RESTORE_URL` 和 `UNI_API_CONTROL_RESTORE_TOKEN` 后，会在接收流量前从控制台恢复已保留的控制设置。
- 设置 `UNI_API_MANAGED_CONFIG_URL` 和 `UNI_API_MANAGED_CONFIG_ADMIN_KEY` 后，可由兼容控制台同时管理基础配置和临时控制。网关在首份配置校验通过后才开放端口，后续更新失败时继续使用上一份有效版本。迁移步骤和管理接口见[托管配置](docs/managed-configuration.md)。

### 诊断与请求事实

- `GET /healthz` 返回存活状态与版本，`GET /readyz` 检查配置是否就绪。`GET /v1/observability/runtime` 返回构建信息、当前资源上限和诊断能力。`GET /v1/model-channels` 按密钥权限展示模型渠道。参见[渠道目录](docs/channel-catalog.md)。
- 测试指定 Responses 渠道时，使用首个配置的密钥或管理员密钥发送 `X-Uni-API-Provider: <provider>`，网关只尝试该渠道一次。可先检查 `capabilities.targeted_responses`。做原生 Chat 或 Gemini 指纹诊断时，先检查 `capabilities.targeted_fingerprint_protocols`，再同时发送指定渠道的请求头与 `X-Uni-API-Fingerprint-Protocol`。`POST /v1/chat/completions` 使用 `chat`，`POST /v1beta/models/{model}:streamGenerateContent?alt=sse` 使用 `gemini`。
- 设置 `FACTS_INGEST_URL` 和 `FACTS_INGEST_TOKEN` 可通过 HTTP 导出请求事实。未设置时，导出器可以从恢复 URL 推导 `/v1/runtime-facts/{source_id}` 并使用恢复令牌。接收端需支持 `facts-ack-v1`，控制台将接收的数据写入 PostgreSQL。网关使用有界的 4096 条事件队列和 64 MiB 本地重试缓冲。默认路径为 `./data/facts-spool`，可通过 `FACTS_SPOOL_DIR` 修改。
- 分发计时从发送上游请求前开始，包含等待响应头的时间。独立的 `billing` 事实在可用时记录上游回执 ID 和指纹，导出数据不含 API 密钥或请求、响应正文。统计请求数、尝试数和 token 用量时需排除 `billing` 事实。参见[分发计时](docs/request-dispatch-timing.md)和 [Responses 完成指标](docs/responses-completion-metrics.md)。

## 赞助商

我们感谢以下赞助商的支持：
<!-- ¥2050 -->
- @PowerHunter：¥2000
- @IM4O4: ¥100
- @ioi：¥50

## 如何赞助我们

如果您想支持我们的项目，您可以通过以下方式赞助我们：

1. [PayPal](https://www.paypal.me/yym68686)

2. [USDT-TRC20](https://pb.yym68686.top/~USDT-TRC20)，USDT-TRC20 钱包地址：`TLFbqSv5pDu5he43mVmK1dNx7yBMFeN7d8`

3. [微信](https://pb.yym68686.top/~wechat)

4. [支付宝](https://pb.yym68686.top/~alipay)

感谢您的支持！

## 常见问题

### 为什么总是出现 `Error processing request or performing moral check: 404: No matching model found` 错误？

将 ENABLE_MODERATION 设置为 false 将修复这个问题。当 ENABLE_MODERATION 为 true 时，API 必须能够使用 omni-moderation-latest 模型，如果你没有在提供商模型设置里面提供 omni-moderation-latest，将会报错找不到模型。

- 怎么优先请求某个渠道，怎么设置渠道的优先级？

直接在api_keys里面通过设置渠道顺序即可。不需要做其他设置，示例配置文件：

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

这样设置则先请求 ai2，失败后请求 ai1。

### 渠道调度和上游密钥轮换

在 `api_keys[].preferences.SCHEDULING_ALGORITHM` 中设置渠道调度方式。
`fixed_priority`（默认）按顺序尝试，`round_robin` 轮换首选渠道，
`weighted_round_robin` 按权重轮询，`lottery` 按权重抽选，`random` 随机排序。
旧值 `smart_round_robin` 按加权轮询执行。渠道内的多个上游密钥使用单独的
`providers[].preferences.api_key_schedule_algorithm` 设置。

### 上游地址

为 `base_url` 填写上游支持的端点，例如 Chat Completions 的
`https://provider.example/v1/chat/completions`。使用混合协议的渠道可设置
`model_upstream_protocols`。Azure 渠道请使用实际部署对应的端点和 API 版本。

### 首字超时与心跳匹配

`model_timeout` 和 `keepalive_interval` 都先查渠道设置，再查全局设置。
在每个层级内依次匹配请求别名、真实上游模型名、该层级的 `default`。
匹配模型名时优先精确匹配，其次匹配子串。没有匹配时，首字超时回退到 100 秒。

### 按端点、流模式和模型设置超时

`/v1/chat/completions` 流式请求在转换上游 Responses 或等待必选工具调用时，可能需要暂存推理内容。网关收到首个有效推理事件时会立即发送一次 SSE 注释 `: keepalive`，即使定时心跳已关闭也生效。有效推理的判断与 `first_output_ms` 一致，包括非空文本分片、整段摘要和非空加密推理内容。空白和仅含 ID 或状态的事件不会触发心跳。已开始响应的请求不会再补发首次心跳。注释不含模型内容，网关只按顺序释放最终选中渠道的暂存内容。按首个响应体字节统计的耗时可能早于用户看到首个文字的时间。

`keepalive_interval` 控制等待上游输出、切换渠道期间以及完整 SSE 事件之间的定时心跳。匹配规则与 `model_timeout` 相同，渠道配置优先于全局配置。间隔非正数或超过 `model_timeout` 时关闭定时心跳。心跳不会重置上游超时，也不会将尝试标记为成功。发出模型内容前，符合原有条件的失败仍可触发重试和渠道冷却。心跳发出后 HTTP 状态已固定为 200，尝试耗尽时通过流内错误的 `error.status_code` 返回失败状态。发出模型内容后不再重试。可用 `timeout_policy.idle` 和 `timeout_policy.total` 分别限制后续停顿和整条流的时长。

第一个心跳发送前，全部尝试失败会返回 HTTP 错误；心跳已经启动 HTTP 200 流之后，全部尝试失败会发送 `data: {"error": {..., "status_code": 504}}`（状态码取实际失败原因），并结束连接，不发送成功的 `[DONE]`。客户端需要同时处理 HTTP 状态和 SSE 错误。心跳不会插入尚未接收完整的 SSE 事件中。

如果超时策略需要依赖端点、是否流式、语义请求类型、provider、engine、模型、HTTP method 或 role，请使用 `timeout_policy`。`model_timeout` 仍然保留，作为向后兼容的 fallback；`timeout_policy` 是更精确的规则系统。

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

支持的 `match` 字段包括：`endpoint`、`stream`、`request_type`、`method`、`engine`、`provider`、`model`、`request_model`、`upstream_model`、`role`。其中 `request_type: compaction` 会匹配 `/v1/responses/compact` 或 `input` 中包含 `{ "type": "compaction_trigger" }` 的 Responses 请求；`model` 会同时匹配请求模型名和真实上游模型名；`*` 匹配任意值；以 `*` 结尾的字符串表示前缀匹配。

支持的 timeout 字段包括：`connect`、`write`、`pool`、`first_byte`、`idle`、`total`，单位为秒。Rust 执行路径与渠道设置预览使用同一份解析策略。`model_timeout` 仅提供首字回退值，依次使用渠道、全局、100 秒默认值，不会额外产生整请求截止时间。原生 `/v1/messages` 的首字预算用于等待响应头；Chat 和 Responses 保留各自提交输出前的协议检查。`idle` 限制相邻上游正文 chunk 的等待，`total` 从该次 attempt 发送开始覆盖完整响应正文。原生流和协议转换流都遵守这些规则，不再存在隐含的 200 秒总上限，也没有默认 idle 上限。

显式 `0` 禁用对应时限，并覆盖继承的正数值：未配置 `total` 或 `total: 0` 都表示没有总时限，`idle: 0` 表示没有空闲时限。渠道设置接口允许并保留零值。响应头、心跳数据、协议转换均不会重置已启用的 total 截止时间。已经输出内容后的超时会明确结束失败流，不会重放请求。

非流式请求仅设置 `total` 时，仍将该值用于响应头等待预算，以兼容已有配置；显式 `first_byte`（包括 0）优先。非流式正文同样执行 total 与 idle，首字预算不会变成正文总时限。

解析顺序是：全局 `timeout_policy.default` → 命中维度最多的全局 `timeout_policy.rules` → provider `timeout_policy.default` → 命中维度最多的 provider `timeout_policy.rules`。后层仅覆盖显式填写的字段（包括 0），缺省字段保留前层值。仅首字回退使用 provider / global `model_timeout`。

### 请求延迟对冲

uni-api-web 的“设置 → 来源 → 全局设置”可热更新 `model_timeout`、`timeout_policy`、`keepalive_interval`、四类冷却以及 `hedging`。渠道设置接口通过 `resolved_fields` 返回继承值、来源和运行时默认说明；删除渠道字段表示继承来源的全局设置，和恢复 YAML 基础值是不同操作。密钥冷却也按渠道 → 全局 → 运行时默认值解析；限流冷却和额度冷却保持原有的 0 回退语义，分别使用 1800 和 21600 秒。`AUTO_RETRY` 由调用方 API key 控制，渠道同名字段不生效。

全局修改使用现有渠道设置预览、原子应用和加密保留机制，保存在 `channel_settings.__uni_console_global_preferences__` 保留作用域中；它不会成为可路由渠道，也不会重写基础配置文件。启用控制台“保留临时配置”后，来源重启前会先恢复全局和渠道设置，验证失败时新实例不接流量。不要将带有该保留作用域的快照回滚到不支持全局设置的旧版网关。

`hedging` 是全局 `preferences` 下的请求编排策略，适用于 Rust Responses 原生流式数据面和 `/v1/chat/completions` 非流式 generic 数据面。它不会改变 `timeout_policy` 的配置来源：Responses 流式 attempt 在有效 `first_byte` 到期且仍未产生有效输出时触发下一个渠道；非流式 Chat Completions attempt 在等待上游响应头达到有效 `first_byte` 时触发下一个渠道。触发后原 attempt 继续运行，任一 attempt 先产生有效成功结果就作为赢家，其他未完成 attempt 会被取消。`write`、`pool` 仍是请求发送阶段的硬截止，`total` 仍限制整个 attempt；`total` 从该 attempt 发起时开始计算，不会改成整个客户端请求的共享总时限。

```yaml
preferences:
  hedging:
    enabled: true
    max_inflight_attempts: 2
    winner_policy: first_valid_success
```

`enabled` 默认关闭；`max_inflight_attempts` 至少为 1，当前实现最多允许 4；`winner_policy` 当前支持 `first_valid_success`。所有支持 hedging 的 endpoint 共用统一的调度器实现，以及相同的单请求并发槽位、赢家选择和 loser 取消语义。如果请求没有匹配到 `timeout_policy.total`，触发 hedge 后的原 attempt 会继续等待有效结果；可以配置 `total` 来限制单个 attempt 的最长生命周期。

### 按模型设置上游密钥限流

`api_key_rate_limit` 可使用统一的限流值，也可按真实上游模型名配置。
精确匹配优先，然后匹配唯一的子串规则，再用 `default`。避免让同一模型命中多条子串规则。

```yaml
api_key_rate_limit:
  upstream-family: 1000/min
  exact-upstream-model-id: 500/min
  default: 100/min
```

### 嵌套路由

uni-api 支持将 api key 本身作为渠道，可以通过这一特性对渠道进行分组管理。

API key 渠道在运行时作为虚拟路由节点处理，不会向 `127.0.0.1` 发起内部 HTTP 请求。父 key 选择子 key 后，子 key 的模型权限、渠道顺序、重试和端点适配会在同一请求路由图中继续执行。因此该写法同样适用于 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、图片、音频、embedding、moderation、search 和视频端点；最终是否可用仍取决于子 key 下实际 provider 对该端点的支持。

```yaml
api_keys:
  - api: sk-xxx1
    model:
      - sk-xxx2/* # 渠道 1 2 采用随机轮训，失败后请求渠道3
      - aws/* # 渠道3
    preferences:
      SCHEDULING_ALGORITHM: fixed_priority # 表示始终优先请求 api key：sk-xxx2 里面的渠道 1 2，失败后自动请求渠道 3

  - api: sk-xxx2
    model:
      - anthropic/claude-sonnet-4-5 # 渠道1
      - openrouter/claude-sonnet-4-5 # 渠道2
    preferences:
      SCHEDULING_ALGORITHM: random # 渠道 1 2 采用随机轮训
```

### Cloudflare AI Gateway

对于 gemini 渠道，Cloudflare AI Gateway 的 base_url 需要填写为 https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-ai-studio/v1beta/openai/chat/completions ，{account_id} 和 {gateway_name} 需要替换为你的 Cloudflare 账户 ID 和 Gateway 名称。

对于 Vertex 渠道，Cloudflare AI Gateway 的 base_url 需要填写为 https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_name}/google-vertex-ai ，{account_id} 和 {gateway_name} 需要替换为你的 Cloudflare 账户 ID 和 Gateway 名称。

### 管理权限和模型发现

多个调用方密钥共存时，将管理密钥的 `role` 设为 `admin`。对于只有一个调用方密钥
的独立网关，该密钥默认可调用管理员端点。首个配置的密钥还可以调用上文列出的
目录、指定渠道诊断及临时控制接口。

如果上游无法提供模型发现，请在 `providers[].model` 显式填写模型。
模型发现的结果只用于运行配置，源 YAML 可以只读挂载。

### Nginx 转发客户端 IP

```nginx
proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
proxy_set_header X-Real-IP $remote_addr;
```

## 离线 HTTP 回归

`tests/http/` 保留 Python 黑盒回归，使用隔离的本地上游及临时数据目录，
覆盖配置恢复、渠道控制、协议转换、重试和用量事实。

```bash
cargo build --locked
python3 scripts/verify-http.py
# 也可单独运行：
python3 tests/http/verify_control_restore.py target/debug/uni-api-front
```

手工 mock server 位于 `tests/support/mock_server.go`。旧 Locust 脚本不在
当前仓库中；历史压测数字不作为此次目录重构的性能验收。

## 安全

我们非常重视项目的安全性。如果您发现任何安全漏洞，请通过 [yym68686@outlook.com](mailto:yym68686@outlook.com) 与我们联系。

**致谢 (Acknowledgments):**

*   我们特别感谢 **[@ryougishiki214](https://github.com/hang333)** 报告了一个安全问题，该问题已在 [v1.5.1](https://github.com/yym68686/uni-api/releases/tag/v1.5.1) 版本中得到解决。

## 许可证

本项目基于 Apache License 2.0 开源，详见 `LICENSE`。

## ⭐ Star 历史

<a href="https://github.com/yym68686/uni-api/stargazers">
        <img width="500" alt="Star History Chart" src="https://star-history.dera.page/svg?repos=yym68686/uni-api&type=Date">
</a>
