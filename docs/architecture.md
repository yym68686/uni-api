# uni-api Rust 架构与目录

uni-api 是独立的模型路由网关。仓库根目录是单个 Rust crate，包名保留
`uni-api-native`，可执行文件保留 `uni-api-front`。Python 仅用于离线 HTTP
回归；历史 Python 服务设计位于 `docs/archive/`。

## 可靠性约束与代码审查

外部依赖、授权、配置和上游能力都没有变化时，单纯经过一段时间不得减少可用路由。
新增自动隔离时要写明证据、影响范围、恢复条件和回归测试。新增过期判断时要说明
它对应的业务事实，以及长期无人维护时会发生什么。

- 配置、能力和健康分别管理。Persistent、Fast、Ultrafast 的成功验证在绑定不变时
  长期有效。检测超时、限流和服务故障不撤销原有证明。仍须检查时间戳合法性、
  模型与上游绑定、显式撤销和人工禁用。
- 音频明确不支持时，仅隔离当前配置下对应渠道、公开模型和协议的音频请求。
  300 秒后可重新调度，验证成功可提前解除。控制台不据此改写人工开关。
- [半开恢复](cooldown.md)仍受限流、权限和重试预算约束。未发往上游的路由拒绝记录
  为 `route_rejected` 和最终请求失败，不能虚构上游尝试、用量或费用。
- [托管配置恢复](managed-configuration.md)需要独立授权依据。每分钟回收过期限流
  窗口和闲置调度状态。保留未提交的预留和期限内的计数，轮转位置闲置一天后回收。

### 视频任务

Lingjing 和 Callxyq 的任务路由默认存入 `./data/video-routes.sqlite3`，可用
`UNI_API_VIDEO_TASK_DB` 指定本地 SQLite 文件。需要跨容器替换恢复时挂载持久卷，
多副本部署须保证请求能访问原任务库。任务 ID、调用者和上游凭据用摘要关联，
不保存任务正文、结果 URL 和凭据原文。查询时重新核对调用者、配置和原凭据。
任务完成后闲置一天、未完成时闲置 30 天的记录在后续写入时清理。
磁盘写入失败会记录 `video_route_write_failed`，最多在本进程保留 4096 条应急记录。
这种情况下重启可能丢失关联，不要自动重放创建请求。

## 源码地图

| 路径 | 职责 |
| --- | --- |
| `src/main.rs` | 启动 Tokio 并调用库入口。 |
| `src/app.rs` | 配置、依赖和 HTTP 服务的组装，启动恢复及优雅退出。 |
| `src/api/` | 公共 API、管理 API、认证入口、HTTP 分发和 CORS。 |
| `src/config/` | 外部配置读取、模型发现、配置编译与快照数据类型。 |
| `src/control/` | 渠道意图、设置、变更校验、版本冲突检查、恢复和原子应用。 |
| `src/routing/` | 身份与模型权限、目录投影、渠道筛选排序、超时与失败策略。 |
| `src/runtime/` | 应用上下文、当前快照、调度游标、限流冷却、幂等和资源状态。 |
| `src/upstream/` | HTTP 客户端池、请求准备与执行、重试及 hedging。 |
| `src/providers/` | 上游请求构造、地址与鉴权规则、Provider 特例和模型目录。 |
| `src/protocols/` | 协议内容转换、SSE framing、流事件解析和 Responses 修复规则。 |
| `src/transport/` | HTTP 头过滤、请求/响应体读取、解压、multipart 与 spool。 |
| `src/observability/` | 请求上下文、dispatch/stream 时间、用量、指标及事实生成。 |
| `src/storage/` | 可选数据库、受限重试队列及请求事实 HTTP 上报。 |
| `assets/` | 编译期内置模型目录和静态图标，不放生产渠道配置。 |
| `tests/http/` | 真实进程与隔离本地上游的 Python 回归。 |
| `tests/fixtures/` | 配置、协议和流的固定样例；`manual/` 是历史手工样例。 |
| `tests/support/` | 手工 mock server。 |
| `scripts/` | 开发与验证入口。 |

单元测试仍使用 Rust 原生 `#[cfg(test)]` 模块。较大的测试集移入所属模块
旁边的 `tests.rs`，可以访问内部实现而不扩大对外库 API。

## 配置与状态

配置意图来自外部 YAML/`CONFIG_URL`，以及控制台保存并下发的渠道覆盖。
`config/source.rs` 处理读取、发布和现有配置更新接口；
`config/compiler.rs` 处理配置编译；`config/snapshot.rs` 定义快照和渠道类型。
`control/` 负责完整候选校验、revision 检查、启动恢复和覆盖的原子应用。

`runtime/state.rs` 的 `GatewayRuntime` 持有当前快照及渠道覆盖。
短期调度事实集中在 `runtime/scheduling.rs` 的 `SchedulingState`，包括 key
和渠道冷却、失败历史、限流窗口及调度游标。它们不写回配置意图。
为保持行为，Provider 仍引用原有共享 key 游标，各状态的 Arc、锁和作用域不变。

启动顺序仍为：加载并编译基础配置、初始化可选持久化、读取快照、恢复保留
渠道设置、最后监听 HTTP。保留原有恢复凭据、启动 receipt 和 unchanged 检查；
校验失败不把未完成的候选覆盖到服务状态。

目录调整没有引入新的 artifact 签名、配置协议或跨实例状态存储。
代码镜像不携带生产配置；配置恢复与旧有效配置的保护依靠既有协议及部署机制，
不能仅凭源码分目录认定这些保证已经成立。数据库仍可通过 `DISABLE_DATABASE`
关闭，不因重构而成为生产必需依赖。

## 请求执行与协议

HTTP 入口在 `api/`。共享身份、权限及路由能力位于 `routing/`，不归属于
Responses 端点。普通请求执行在 `upstream/generic.rs`；Responses 的执行和
逐次尝试状态在 `upstream/responses.rs` 及其 `route.rs`、`prepare.rs`。
两种执行路径的重试、提交和取消语义保持原样，没有在此次整理中强行合并。

`providers/request.rs` 提供统一的 wire request 构造入口。管理预览和真实
执行都使用它；预览不发送模型请求。Provider 特有鉴权、URL 和模型行为按
上游归属组织；通用协议转换与 SSE 处理位于 `protocols/`。
Provider 和协议模块不依赖 HTTP handler 或请求重试执行器。

`upstream/client.rs` 保留现有连接池的 key、连接参数及复用策略。
`runtime/context.rs` 组装应用状态；`app.rs` 只负责进程启动生命周期。

### Responses 请求内存与重放

原生 `/v1/responses` 复用入口已写入的临时文件。默认对至少 256 KiB 的请求
尝试按需解析。路由、工具定义、媒体类型和 ID 保留在内存中。可直接透传的
`input` 字符串达到 2 KiB 后按文件范围引用。转发前仍校验完整 JSON，重新
计算 Content-Length，每次尝试独立读取，每块最多 64 KiB。内存准入仍按
完整解析的预算执行。提交首个有效输出后释放重试数据，心跳不会触发释放。
启用输入 token 核验时，核验任务可继续读取同一个文件。最后一个引用释放
时清理文件。

需要协议转换、输入字段覆盖或压缩处理时保留完整解析。元数据达到 4 MiB、
引用超过 8192 个或不能安全截取时也使用完整解析。未提交的 404 历史修复
可按需重建本次发送的完整请求。调试时可设置 `RUST_RESPONSES_DISK_INPUT=0`
并重启以关闭按范围重放。原生请求完成日志里的 `disk_input_bytes` 为被引用
的原始 JSON 字符串字节总数，包含引号和转义。该值不累计重试，也不代表
实际磁盘 I/O 或节省的内存。

### 幂等流式响应缓存

实时响应照常发送，供幂等重放的副本按 64 KiB 合并。达到 4 KiB 的块尝试
用 zstd 一级压缩，压缩无收益或失败时保留原文。命中缓存后随下游读取逐块
还原字节，HTTP 分块边界可以变化。TTL、淘汰与容量上限仍按原始字节计算。
运行状态中的 `idempotency.stored_bytes` 表示原始字节数，
`idempotency.cached_payload_bytes` 表示实际缓存的数据字节数，不含索引与
分配器开销。

## 系统边界

- uni-api 执行渠道配置、选路、重试与冷却，并生成请求事实。
- uni-api-web 控制台负责管理流程、配置意图的持久保存和分析。
- 0-0 的账户、余额和账务主事实，以及 OAIX 的账号池，仍属于各自系统。
- 网关异步上报请求事实，uni-api-web 在 PostgreSQL 保存并按容量淘汰历史；分析和控制台业务不搬入网关。

## 开发、构建与回归

从仓库根目录执行：

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --locked
python3 scripts/verify-http.py
docker build -t uni-api:local .
```

HTTP runner 默认运行所有 `tests/http/verify_*.py`，也可传入指定二进制：

```bash
python3 scripts/verify-http.py /absolute/path/to/uni-api-front
python3 tests/http/verify_control_restore.py target/debug/uni-api-front
```

这些测试使用本地 mock 和临时配置，不需要业务 key、真实付费请求或生产数据库。
`.dockerignore` 只允许 Cargo 文件、源码、内置资源和 README 进入构建上下文。
编译期资源统一通过 `CARGO_MANIFEST_DIR` 定位。

## 迁移对应关系

| 原路径或模块 | 当前归属 |
| --- | --- |
| `rust/uni-api-native/Cargo.*`、`.cargo/` | 仓库根目录。 |
| `rust/uni-api-native/src/bin/uni-api-front/` | `src/` 下按职责组织。 |
| `responses_native.rs` | `config/snapshot.rs`、`routing/`、`runtime/`、`upstream/responses/`。 |
| `generic_api.rs` | `api/gateway.rs`、`providers/`、`protocols/`、`upstream/generic.rs`。 |
| `proxy.rs` | `api/handler.rs`、`runtime/context.rs`、`upstream/client.rs`、`transport/`。 |
| `native_api.rs` | `api/platform.rs`。 |
| `channel_controls.rs`、`channel_settings.rs` | `control/channels.rs`、`control/settings.rs`。 |
| `static/`、`uni_api/api/*.json` | `assets/static/`、`assets/codex/`。 |
| `scripts/verify_*.py` | `tests/http/`，统一入口是 `scripts/verify-http.py`。 |
| `test/fixtures/`、`test/runtime_contracts.fixture` | `tests/fixtures/`。 |

二进制名、镜像入口、HTTP 路由、环境变量名、`/home/api.yaml`、快照格式、
恢复协议和事实格式均保留。目录迁移不应与行为改动、依赖升级或生产发布混在一起。
