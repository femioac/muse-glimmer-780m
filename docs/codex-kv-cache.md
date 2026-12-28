# Codex 会话与 KV 前缀缓存的对照分析

> 调查对象：远程仓库 `scotty@192.168.1.5:~/projects/codex`（分支 `feat/thread-title-config`，
> HEAD `62a3eddd8d`），对照本地 `master` 分支的 `shifter_serve/` 服务端实现。
> 本文只记录只读核查结论，不含代码改动。

## 1. 传输层：本地必然走 HTTP 全量输入

- Codex 只支持 `wire_api = "responses"`，`codex-rs/core/src/client.rs` 优先尝试 WebSocket
  增量续接：`previous_response_id` + 只发送新增的 delta（`get_incremental_items` 会校验
  新 `input` 是否严格扩展了上一请求的 `input` + 上次响应输出）。
- 本地服务没有 WebSocket 端点，`/v1/models` 返回 `prefer_websockets: False`
  （`shifter_serve/http_api.py:142`），且 `shifter_serve/responses.py:342` 直接拒绝
  `previous_response_id`。请求构造里 `store: false`（`client.rs` 的
  `build_responses_request`）。
- 因此实际必然回落到 `ResponsesHttpExecutor::stream_responses_http`，**每次采样都把
  完整 `input` 发一遍**。本地 KV 前缀缓存只能靠 token 前缀本身稳定，而非 Codex 的
  续接机制；`previous_response_id` 的服务端实现见
  [`websocket-previous-response-id.md`](websocket-previous-response-id.md)。

## 2. 会触发未命中 / 释放的 Codex 行为

| 场景 | Codex 侧机制 | 本地表现 |
|---|---|---|
| **自动压缩** | `codex-rs/core/src/session/context_window.rs` 达到 `model_auto_compact_token_limit` / 上下文百分比阈值后，`compact.rs` 用摘要替换历史（`replace_compacted_history`），只保留 system 前缀 + 尾部保留消息 | 旧 `live`/`snap` 全部失效，**只能命中 pinned/disk 的 system+tools 前缀**，其余全量 prefill。这是最大、最确定的破坏点，且是 Codex 客户端侧压缩，与本地 `--compaction` 无关 |
| **会话恢复 / resume / fork** | 从 rollout 重建历史，`restored_history`，首次请求无前文 | live 为空或属于别的会话 → 全量 prefill，仅可能命中 pinned/disk 前缀 |
| **Rollback / 编辑最后一轮** | `trim_pre_turn_context_updates` 切掉历史尾部并清除 `reference_context_item`，下次全量重注入初始上下文 | 新 prompt 短于 live 或中段分歧 → `miss` / reset |
| **子代理 / 多线程交替** | 子代理是独立 `Session`，请求交替打到单实例服务 | 默认 `--session-slots=0` 时每次切换全量 prefill；`scripts/serve-muse-int4-multi.sh` 的 `--session-slots 2` 时可停靠（需 ≥ 2048 token） |
| **模型 / tools / base_instructions 变化** | `build_responses_request` 的前缀随配置变化（`input.splice` 注入 base instructions、`tools` 列表） | system+tools 前缀 token 不同 → pinned 失效 |

## 3. 正常会话的真实分歧源：重渲染 round-trip 不保真

Codex 侧历史确实 append-only，但本地服务端每轮都把 Responses items 重新转换
（`responses_to_chat`）并用 Jinja 模板重渲染 prompt。实验（真实模板 + `MuseParser` +
`responses_to_chat`，模拟「生成 → 回传 → 重渲染」）表明：

- 单段 `self` + 单个工具调用（str/int 参数）、`self` + commentary + 工具：**前缀逐 token 一致**。
- **多段响应分歧（已修复）**：一次生成里出现 `self → tool → self → tool`（工具段以
  `< |eom|>` 结束时生成继续，EOS 只有 `< |eot|>`）时，旧版 `MuseParser` 把所有
  `self` 段合并成一个 reasoning、`final_events` 只发一个 reasoning item，
  重渲染时两个 reasoning 段被合并到首段之后 → 在第一个工具调用处分歧。
  在固定 4 槽（`sys`/`query`/`preuser`/`split`）下：单步分歧可由上一轮 `split`
  （及本轮 `query`）兜底，但若分歧落在更早轮次（已有后续新 user 消息）则
  `query`/`preuser`/`split` 均在分歧点之后，会回落到 `sys`（pinned）前缀。
  现已通过 `MuseParser.segments` 保段序输出、`responses_to_chat` 不再把
  `tool_calls` 之后的 `reasoning`/`message` 合并进前一条 assistant 消息，以及
  `--history-slots`（默认 6 个 `kv=False` 历史切片槽）修复。
- **嵌套 JSON 参数分歧**：模型若以紧凑 JSON（`{"mode":"fast","n":2}`）发出对象
  参数，`_record_atem` 解析成 dict 后由模板 `tojson`（默认分隔符带空格）重序列化，
  空格差异导致分歧。模型是否常发紧凑 JSON 未证实（训练渲染用带空格格式），
  但只要出现一次，该轮及之后所有历史前缀都失效。
- 其余正常会话分歧源：Codex 会话内 tools 集合变化（`inference_tools_changed`），
  本地把 tools 渲染进 system 前缀 → system 前缀整体变化；模板 `current_date`
  跨午夜变化。
- **世界状态变化**（cwd、git、插件等）：用 baseline diff 追加 patch 到尾部
  （`render_step_world_state`），不回改前缀。
- **Steer**：同 turn 内追加输入，不改历史。
- **Reasoning 回传**：Codex 对非 OpenAI provider（`client.rs:1487-1504`）会清掉
  非 Reasoning/Compaction item 的 `encrypted_content` 以及 `FunctionCall` 的
  `encrypted_function_args`，对 `ResponseItem::Reasoning` 本身**保留**
  `encrypted_content`；本地服务端响应里 `encrypted_content` 为空串，因此实际
  回传的是 `content`/`summary`，本地转成 `reasoning_content` 写入 assistant 消息。
  命中依赖该文本与本地实际生成的 reasoning 逐字一致；若 summary 被截断/改写，
  会在对应 assistant 轮分歧。
- **标题生成**：独立临时线程（`TemporaryThreadKind::Title`，`tui/src/app/thread_title.rs`），
  本地按 `client_metadata["x-codex-turn-metadata"]` 中的 `thread_source == "thread_title"`
  识别为 ephemeral，不污染 live——已被规避。

## 4. 超时释放：不会触发

- Codex 侧没有会话空闲超时清历史的机制，历史常驻内存、rollout 落盘。
- Codex 的 `prompt_cache_ttl`（`30m` / `12h`，`protocol/src/turn_input.rs` 的
  `PromptCacheTtl`）只是 Responses 请求字段 `prompt_cache_options`，本地
  `responses_to_chat` 不解析它，对 KV 生命周期无任何影响。
- 本地侧同样没有 TTL。唯一相关的是默认关闭的 `--worker-stall-timeout`，只管请求
  进行中 worker 挂死，与会话空闲无关。

## 5. 对本地配置的启示

1. 正常会话的 miss 主要来自重渲染 round-trip 不保真（多段合并、JSON 重序列化），
   而非 Codex 历史改写；**保段序重渲染**（`MuseParser.segments` + 流式/非流式按段序输出
   + `responses_to_chat` 不跨 `tool_calls` 合并）与 **`--history-slots` 历史切片**
   均已落地。
2. Codex 自动压缩仍是 KV 损失的最大单点，本地 `--compaction` 无法避免；
   只能保证 system+tools 前缀的 pinned/disk 命中。
3. 多会话 / 子代理并行场景应启用 `--session-slots` 停靠（multi 脚本已配 2 槽）。
4. WebSocket + `previous_response_id` 的收益取决于实现：只做 item 重建重渲染
   则无 KV 收益；按 response id 存 token 级状态、只渲染 delta 后缀则可绕过
   历史重渲染，见可行性分析。
