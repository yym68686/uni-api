# Responses 缓冲与容量控制

## 哪些内容会落盘

网关收到请求后，可能需要重试。请求体暂存保存的是客户端输入，供上游重试时再次读取。这条路径保留原有配置。

对启用语义检查的流式 Responses，网关需要等到出现可交付的输出或有效终态，才能确定选用哪个上游。此前已经收到的创建、进度和推理事件称为响应前缀。每次尝试持有独立前缀，失败后丢弃，选中后按顺序发送一次。允许提前发送的保活帧沿用原策略。提交后的正常流量直接转发，幂等响应留存和非流式响应收集各自沿用原有上限。

原生和混合 Responses、其他协议转 Responses、Responses 转 Chat 都使用同一个进程内资源池。原生和混合透传保留线上字节顺序。协议转换、ID 规范化和已确认的占位符清理仍执行原来的处理。

## 内存和磁盘

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `RUST_RESPONSES_MAX_EVENT_BYTES` | 64 MiB | Responses 单条 SSE 事件的原始字节上限，分隔符不计入。Responses 转 Chat 在提交前后使用同一个上限，0 采用默认值 |
| `RUST_RESPONSE_POOL_BYTES` | cgroup 内存软上限的 1/6，无法读取时取内存后备预算的 1/3 | 自动值限制在 64 KiB 至 300 MiB，可向下调整。分配还须通过共享内存准入 |
| `RUST_RESPONSE_SPILL_BYTES` | 1 MiB | 单次尝试的正常落盘阈值。最大 16 MiB，0 表示首段即尝试落盘 |
| `RUST_RESPONSE_SPOOL_DIRECTORY` | 系统临时目录 | 使用可写的本地磁盘。Linux 检测到 tmpfs 时禁用落盘 |
| `RUST_RESPONSE_SPOOL_BYTES` | 512 MiB | 进程内所有响应临时文件的逻辑字节上限，0 关闭落盘 |
| `RUST_RESPONSE_SPOOL_MAX_FILES` | 128 | 同时占用的文件名额上限，0 关闭落盘 |
| `RUST_RESPONSE_SPOOL_IO` | 8 | 并行文件操作数，范围 1 至 128。排队和执行合计超时 3 秒 |
| `RUST_DOWNSTREAM_WRITE_TIMEOUT_SECONDS` | 30 | 沿用下游队列写入超时。拉取式响应在磁盘回放期间也用此值限制无人读取的等待时间 |
| `RUST_RETRY_BUDGET_PER_SECOND` | 128 | 原生 Responses 和通用路由共用的每秒补充令牌数。突发上限为两秒额度，0 仅允许首次派发 |

环境变量在启动时设置。首次小块按 4 KiB 计费，其余按 64 KiB 块计入容量。下游仍持有分片时保留相应额度。大于 64 KiB 的未完成事件在提交前按 64 KiB 取整计入池内存。单个事件仍需在内存中解析。进程总内存还包括解码、网络队列、文件页缓存等。待写输入另限 16 至 32 MiB，回读页每页最多 64 KiB，同时最多 256 页。

内存池占用达到 50%、75%、90% 时，落盘阈值分别压低到最多 256 KiB、64 KiB、0。按渠道、上游模型和处理模式保留最多 512 组前缀大小的指数移动平均值，最新样本权重 1/8。平均值达到 512 KiB 后，该组阈值降到最多 256 KiB。内存分配失败时也可以提前落盘。

文件使用匿名描述符或先创建 0600 文件并在写入前解除目录链接。关闭、取消或进程退出后由系统释放文件。已交给系统的阻塞操作会保留额度直至返回。每次写入检查磁盘空间、inode 和至少 64 MiB 额外余量。多个副本共用磁盘时，应为各副本分配合理配额，给请求体暂存和运行日志留空间。对不允许响应接触磁盘的部署，设置 `RUST_RESPONSE_SPOOL_BYTES=0`。

## Responses 转 Chat 的图片

图片可能出现在单条文本增量、完成的输出项或最终响应中。网关按完整事件检查大小，网络分片方式不影响上限。大事件在提交前后都占用共享响应内存池。触发提交的图片和提交后的完成事件单独解析，不计入待重试的推理前缀。

Chat 使用与 Gemini 转换一致的 Markdown 内嵌图片格式。流式客户端按顺序拼接 `choices[].delta.content` 即可还原内容，每段内容最多 64 KiB。网关忽略预览，按输出项去重，保留不同的最终图片和用量。原生 Responses 继续返回原协议。

| Responses 转 Chat 的失败原因 | 处理 |
| --- | --- |
| `responses_precommit_event_byte_limit` | 单个事件在提交前超限，按现有预算最多额外尝试一次 |
| `responses_precommit_byte_limit` | 私有前缀累计超过 16 MiB，沿用前缀重试策略 |
| `responses_stream_event_byte_limit`、`responses_stream_resource_limit` | 已提交后单事件过大或内存不足。结束当前流，发送错误，不再重试 |

上述本地限制不触发渠道或密钥冷却。可用 `python3 -B tests/http/verify_responses_chat_images.py target/debug/uni-api-front` 在本地回归。

## 重试与过载

普通流式前缀最多 16 MiB、4096 组事件和 65536 个保留事件。连续推理进度合并计组，字节和事件数照常累计。触发提交的事件另受单事件限制。原生压缩请求保留独立的校验上限。

首个上游尝试无需重试令牌。取内存池与磁盘配额占用率的较高值，达到 50% 后普通重试消耗两个令牌，达到 75% 后消耗四个且停止启动并行备选，达到 90% 或全局资源准入拒绝时停止新增重试。此前的单请求重试总数、模型策略和超时继续生效。已发送的请求不会因达到阈值被强行取消。

本地前缀超限、文件配额不足或磁盘写入失败只影响当前请求，最多由该类错误触发一次额外尝试。已提交之后读盘失败会结束当前流，不再改发其他上游。诊断时区分 `responses_precommit_item_limit`、`responses_precommit_byte_limit`、`responses_precommit_resource_limit` 和真实的上游错误。

## 验证

读取授权的 `/v1/observability/runtime` 中的 `response_buffers`。各计数器随进程重启清零，不包含用户正文。

- `memory_bytes`、`spool_bytes`、`open_files`、`write_queue_bytes` 反映当前使用量，同时查看各自上限和内存、磁盘峰值。
- `prefixes`、`events`、`bytes`、`total_ms` 与各项最大值记录已完成或丢弃的前缀。`size_buckets` 的非累积区间上界依次为 4 KiB、64 KiB、256 KiB、1 MiB、8 MiB 和更大。
- `spills`、`written_bytes`、`read_bytes`、`io_ms` 和 `io_errors` 反映临时文件开销。被放弃的尝试可以只写不读。
- `item_limit`、`byte_limit`、`resource_denied` 记录前缀检查与分配失败。`event_byte_limit` 统计 Responses 转 Chat 的单事件超限次数。`retry_allowed` 统计获准的额外尝试，`retry_denied`、`hedge_denied` 和 `slow_clients` 帮助定位过载或下游阻塞。

本地执行 `cargo build --locked` 和 `python3 -B tests/http/verify_response_pool.py target/debug/uni-api-front`。测试使用回环模拟上游，检查原始字节、失败切换、慢读、并发、额度和清理。上线后先看健康检查、重启次数、请求最终状态、流完成情况与内存趋势，再决定是否调整阈值。
