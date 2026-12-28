# WebSocket + `previous_response_id` 服务端实现可行性分析

> 对照：Codex 远程仓库 `~/projects/codex`（分支 `feat/thread-title-config`，HEAD
> `62a3eddd8d`）的客户端协议；本地 `master` 的 `shifter_serve/` 服务端。
> 结论先行：**可行，中等工作量**。最大成本不是协议本身，而是服务端要为每个
> response id 保存完整的 input 历史以支持 delta 重建；KV prefill 收益有限（见 §4）。

## 1. Codex 客户端实际要求什么

### 1.1 连接与路径

- URL 由 `base_url` + `/responses` 派生，scheme `http → ws`、`https → wss`
  （`codex-client/src/provider.rs::websocket_url_for_path`，`RESPONSES_PATH = "/responses"`）。
- `supports_websockets` 为真时，`open_model_response` 先走 WebSocket；失败/升级被拒时
  回落 HTTP（`FallbackToHttp`），且回落后带冷却期。所以 WS 是**机会性优化**，
  不是正确性依赖——服务端实现错了时 Codex 仍能用 HTTP 全量输入。
- 客户端在连接时开启 `permessage_deflate`（`responses_websocket.rs::websocket_config`）。
  服务端若不宣告该扩展，客户端退回未压缩帧，功能不受影响。

### 1.2 帧与事件

- 推理请求只发一种帧：`{"type": "response.create", ...}`（`ResponsesWsRequest` 枚举
  只有一个变体，`codex-api/src/common.rs:541`；中断控制帧 `response.interrupt` 在
  `responses_websocket.rs:1193` 直接构造）。字段与 HTTP 请求一致：
  `model`、`stream`、`previous_response_id`、`input`、`tools`、`reasoning`、`store`
  （Codex 恒为 `false`）、`include`、`prompt_cache_key`、`prompt_cache_options`、
  `text`、`client_metadata`、`generate`。
- 响应事件与 HTTP SSE 完全同构（`codex-api/src/sse/responses.rs`）：核心事件为
  `response.created`、`response.output_item.added`、`response.reasoning_text.delta`、
  `response.output_text.delta`、`response.output_item.done`，并以
  `response.completed` / `response.incomplete` 收尾，`response.failed` 表示失败
  （`response.in_progress`、`response.function_call_arguments.delta` 等在
  `sse/responses.rs:656-665` 中会被客户端忽略，非必需）。
  本地已有的 `ResponsesStream`（`shifter_serve/responses.py:479`）产出的正是这组
  事件 dict，WS 层只需把它们以 JSON 文本帧发送，不必重写生成管线。
- 中断：生成中客户端在同一连接上发 `{"type": "response.interrupt", "response_id": …,
  "mode": "discard_partial_items"}`，服务端应回 `response.interrupt.accepted` /
  `response.interrupt.failed` 并停止本次生成。

### 1.3 增量续接的语义（关键）

`get_incremental_items`（`core/src/client.rs`）定义了续接条件：新请求的 `input`
必须严格扩展「上一次请求的 `input` + 上次响应的输出 items」。满足时客户端只发
delta + `previous_response_id`，且 `previous_response_id` 指向**上一次响应**的 id。
因此服务端必须按 response id 保存：

1. 本次请求收到的完整 `input`（或重建后的完整 input）；
2. 本次响应产生的输出 items（reasoning / message / function_call，含 id 与参数）。

下一次请求到达时：`完整 input = 存储的 input + 存储的输出 items + 新 delta`。
若请求不满足续接（历史被压缩/回滚/截断），客户端会以无 `previous_response_id` 的
**全量 input** 发 `response.create`（mode = `"full"`），服务端必须同样接受。

### 1.4 Warmup

启动/空闲时 Codex 会发 `generate: false` 的预热帧（带完整历史或空 input），
只做连接/路由确认，不产生推理。服务端应回 `response.created` +
空输出的 `response.completed`，并把该 id 登记进状态存储（后续真实请求用它续接）。
是否在 warmup 时真正 prefill 属于可选优化，不做也无妨。

## 2. 本地服务端的现状与缺口

- HTTP 层是 `ThreadingHTTPServer` + `BaseHTTPRequestHandler`（`app.py:160`），
  `do_POST` 走 `responses_post → _responses_locked → _chat_prepare →
  _run_with_server_tools`，事件经 `sse_resp` 写 SSE。`responses_to_chat` 当前直接
  拒绝 `previous_response_id`（`responses.py:342`）。
- 生成管线本身是传输无关的：`generation.Model.run` 接受 `client_gone` 回调，
  `Engine.lock` 保证单请求；`begin_fg_wait` / `end_fg_wait` 管理前台/抢占。
  WS 层只需复用同一管线，把 `client_gone` 换成“连接断开或收到 interrupt”。
- `resp_id` 目前是 `resp_` + 随机 uuid（`_responses_locked`），响应后不保留任何
  状态——这正是需要补齐的部分。

## 3. 拟定设计

1. **WS 端点**：在 `Handler` 里拦截 `Upgrade: websocket` 的 GET `/responses`（及
   `/v1/responses`），完成 RFC 6455 握手后把连接交给专门的 WS 处理循环。项目
   `pyproject.toml` 仅有推理基础依赖（`numpy`/`tokenizers`/`jinja2`/`pillow`/
   `huggingface-hub`），HTTP 层使用 stdlib `http.server`、未引入 Web/WS 框架：
   要么手写最小 WS 帧层（握手 SHA-1、掩码解析、分片、ping/pong、close，不支持
   permessage-deflate），要么引入 `websockets` 库——后者更稳，建议用库。
2. **状态存储**：`ResponseStore`（进程内 dict + 锁），`response_id → {input_items,
   output_items, model, created_at}`。完成一轮后写入；新请求带 `previous_response_id`
   时先查表重建完整 input，再走现有 `responses_to_chat` 路径。需要设定保留上限
   （条数 / 总 token / TTL，例如数百条或数小时——这是服务端自定策略，Codex 的
   `prompt_cache_options.ttl` 本地可忽略）；超限时按 LRU 淘汰，淘汰后客户端的
   下一帧若仍引用旧 id，服务端应报错并让客户端回落全量（或直接按全量处理）。
   注意 Codex 请求恒为 `store: false`，但这只针对 OpenAI 服务端存储语义；
   本地为支持续接必须自行保存 input 历史——这是与 `store:false` 的有意偏离，
   需在文档/注释中说明。
3. **生成与事件**：复用 `_responses_locked` 的前半部分（server tools、ephemeral
   判定、`_chat_prepare`），把 `sse_resp` 替换为 WS 文本帧发送；`on_delta` 回调
   不变。`response_id` 生成后先登记占位，完成时回填 output items。
4. **并发与中断**：WS 连接处理循环与生成线程分离；生成线程运行期间，读线程
   继续收帧，收到 `response.interrupt` 时置位中断标志并回 ack；`client_gone`
   回调改为“socket 已断开或中断标志已置”。`Engine.lock` 已串行化生成，
   多连接同时 `response.create` 时第二个应排队或报错（与 HTTP 现状一致：
   只有一个请求在跑）。
5. **错误处理**：未知 `previous_response_id` 应返回 wrapped error 帧
   `{"type": "error", "error": {"code": "previous_response_not_found", ...}}`
   （`responses_websocket.rs:448-450, 1043-1085` 会将其映射为 `ApiError::Retryable`
   以触发全量重试）；其余错误用 `response.failed` 或带 `status` 的 wrapped error 帧
   告知，由客户端按既定策略映射为 `ApiError` 或回落 HTTP。不要用 HTTP 状态码代替帧内错误。

## 4. 收益边界（重要，且与初版判断不同）

实验证明：正常会话的 miss 主要来自本地重渲染 round-trip 不保真（多段响应被
合并、嵌套 JSON 重序列化），而不是 Codex 历史改写（见
[`codex-kv-cache.md`](codex-kv-cache.md) §3）。因此：

- **朴素实现（按 response id 存 items，收到 delta 后重建完整 input 再走
  `responses_to_chat` + 模板重渲染）无 KV 收益**：分歧发生在重渲染阶段，
  delta 与全量输入走同一条路。只是省了线上传输与 JSON 序列化，局域网/回环
  下收益有限。
- **token 级实现有真实收益**：按 response id 存「上一轮 prompt ids + 生成 ids」，
  收到 delta 时跳过历史重渲染，只渲染 delta 后缀（`function_call_output`、
  新 user 消息等）并 append 到已存 token 序列，再走 `Engine.prepare`。这样
  段序合并与 JSON 重序列化都不会再破坏前缀。难点是 delta 渲染器必须与全量
  模板逐消息等价（工具名回查、段终止符由已存前缀决定），且 tools 集合变化时
  必须回落全量重渲染（否则模型看不到新工具定义）。
- **不要指望 WS 解决 Codex 自动压缩导致的 miss**：压缩后客户端本身就会发全量
  input，服务端只能靠 pinned/disk 前缀。
- **不要指望 WS 解决多会话切换**：delta 只能在 live 引擎状态等于上一响应
  末尾时增量 feed；切换会话仍要靠 `--session-slots` 停靠恢复。

## 5. 风险与工作量估计

| 风险 | 说明 | 缓解 |
|---|---|---|
| WS 帧层 bug | 手写时易错（分片/掩码/并发读写） | 引入 `websockets` 库，服务端只处理 JSON 帧 |
| 状态存储失控 | 长会话 input 历史逐轮累积，内存膨胀 | 条数 + 总 token 上限、LRU 淘汰、超限回落全量 |
| 中断时序 | `response.interrupt` 与生成线程竞态 | 单一中断标志 + 生成循环轮询 `client_gone`（已有模式） |
| 与 HTTP 路径分叉 | 两条路径行为不一致（ephemeral、server tools、preempt） | WS 只替换传输层，复用 `_responses_locked` 的准备逻辑 |
| Codex 协议演进 | 客户端事件/字段可能变化 | 保持 HTTP 路径可用作回落；WS 失败不影响服务 |

工作量估计：**约 1–2 天**（WS 端点 + 状态存储 + 复用管线 + 中断），外加
数小时用真实 Codex 会话验证（长对话续接、压缩后回落、子代理交替、标题生成
ephemeral 不应写入状态存储）。

## 6. 建议

1. **先修重渲染 round-trip**（保段序 + `--history-slots` 切片，**均已实现**）：改动小、
   HTTP 路径即受益，不依赖 WS。这是当前 miss 的直接修复。
2. WS 只在需要 token 级 delta 状态时才值得做：按 §3 分阶段——先做无
   `previous_response_id` 的 WS 全量模式验证事件兼容，再做 token 级 delta
   状态存储与后缀渲染，最后处理 interrupt/warmup。
3. 无论是否实现 WS，都应先把 `responses_to_chat` 的 `previous_response_id`
   拒绝改为可配置开关，避免将来误判。
