# Muse-Glimmer-1.5-30B + DFlash-2 on AMD Radeon 780M (Vulkan RADV)

本文档记录在 AMD Radeon 780M（`gfx1103`，RDNA3，32 GB 统一内存，纯 Vulkan / Mesa RADV，无 ROCm 依赖）上针对 **Muse-Glimmer-1.5-30B** 及其块扩散投机解码器 **DFlash-2** 完成的端到端极致优化工作、实测数据以及后续可继续推进的优化方向。

---

## 1. 目标模型与硬件基线

- **硬件平台**：AMD Ryzen 7 255 + Radeon 780M (`gfx1103`)，32 GB RAM（OS 可见 `30 GiB`，Vulkan `device-local 19.00 GiB` + `host 9.50 GiB`，`maxMemoryAllocationSize = 4 GiB`），Linux 7.0 + Mesa RADV 26.1.3（Vulkan 1.4）。
- **底层算力与带宽基线**：
  - INT8 WMMA：`6.48 TOPS`（`bench_gemm_vk`）
  - FP16 FlashAttention：`8.74 TFLOPS`（`bench_fa`）
  - 单 token 解码有效 DRAM 带宽：`~93–100 GB/s`（`gemv_shi4` / `gemv_i8`）
- **模型规格**：
  - **目标模型**：Muse-Glimmer-1.5-30B（29.8B 稠密架构，纯文本线性层约 26.51B，52 层，`H=6656`，`FFN=19968`，3:1 混合注意力：39 层 SWA-2048 + RoPE，13 层 Global NoPE；16:1 GQA，`hd=128`；词汇表 `200704`）。所有线性维度（`4096/6656/19968/33280`）均为 `512` 的整数倍，天然契合 Shifter `H512` Hadamard 旋转。
  - **投机模型**：Muse-Glimmer-1.5-30B-DFlash-2（5 层块扩散解码器，block size = 16，SWA-2048，动态分组卷积 `kernel=2, group=16`，256-rank BF16 码本选择器，注入目标模型 `[1, 13, 25, 37, 49]` 层隐藏特征并共享 `lm_head`）。
  - **视觉编码器（ViT-G/14）**：按阶段规划延后，本期聚焦纯文本 + DFlash-2 + OpenAI 服务全链路。

---

## 2. 本次完成的工作

### 2.1 BF16 → SHI4-G8（H512）离线量化转换与打包

- **泛化 GPU 旋转与拟合管线**（`src/shaders/fit_rotate.comp`、`src/shaders/fit_rows.comp`、`src/vk_fit.cpp`）：
  - 突破原 `K <= 4096` 限制，支持任意 `512` 倍数维度（`4096 / 6656 / 19968 / 33280`）。
  - 在 `vk_fit.cpp` 中增加 512 MiB 自动行分块机制，规避 Radeon 780M 单次 Vulkan 内存分配 4 GiB 上限。
- **专用转换器与 GGUF 打包器**（`tools/convert_muse_shi4.cpp`、`tools/pack_muse_shi4.py`、`Makefile`）：
  - 将本地 BF16 权重直接转换为 Shifter `SHI4-G8`（`H512`）GGUF，并融合 `attn_qkv_gate` 与 `ffn_gate_up` 投影。
  - 精确对齐 Muse 架构细节：4 个每层 LayerNorm 折叠 `+1.0` 偏移（`output_norm` 保持 `+0.0`）；`lm_head` 与 CPU mmap `token_embd` 使用 `int8-channel-v1`；保留 DFlash-2 的 BF16 码本、动态卷积基底与 `int8-channel-v1` 卷积投影。
  - **产物体积**（保存在本地 `models/muse-glimmer/`，已由 `.gitignore` 忽略，不入库）：
    - 目标模型 `Muse-Glimmer-1.5-30B-SHI4.gguf`：**15.71 GiB**（1255 张量）
    - 投机模型 `Muse-Glimmer-1.5-30B-DFlash2-SHI4.gguf`：**1.64 GiB**（160 张量）

### 2.2 Muse-Glimmer 纯 Vulkan RDNA3 目标模型推理引擎

核心实现位于 `src/muse.cpp`，接入 `src/checkpoint.*`、`src/model.*`、`src/prefill.cpp`、`src/spec.cpp`、`src/inkling.cpp`、`src/main.cpp`，配套专用 RDNA3 着色器：

- `src/shaders/muse_quant_wide.comp`：13-wave 寄存器驻留宽维度量化内核，单次完成 `K=19968` / `K=33280` 的 H512 旋转、A8 量化与 SwiGLU 激活。
- `src/shaders/muse_attn_prep.comp`：`hd=128` 无缩放 QK-RMSNorm（`eps=1e-5`）+ `qk_scale_factor=3.87` + SWA 层条件 NEOX RoPE（`theta=500000`）+ 环形 SWA / 稀疏 Global KV 写入（支持 FP16 与 `ENGINE_KV_Q8=1`）。
- `src/shaders/muse_attn_dec.comp`：8-wave FP16 WMMA 1-token 解码内核，利用 16:1 GQA 特性将全部 16 个 Q 头恰好填满单个 `16×16` WMMA tile。
- `src/shaders/muse_attn_fa.comp` & `src/shaders/muse_attn_merge.comp`：8-wave 转置 FP16 WMMA FlashAttention（`hd=128, G=16, BN=32`），支持 Split-K、SWA 环形索引、`KVQ8` 解压并融合 `sigmoid(gate) * O`。
- `src/shaders/muse_post_norm_res.comp`：融合 `rms_norm(1e-8)*wPost + residual -> next_pre_norm(1e-5)*wNext`，并在目标层 `[1, 13, 25, 37, 49]` 同步导出 DFlash-2 特征 tap。
- `src/shaders/muse_softcap.comp`：目标模型 `output_multiplier = 0.19611613513818404` 与 `tanh` softcap（`20.0`）。
- `src/shaders/gemm_shi4_m16.comp` & `src/shaders/gemm_i8_m16.comp`：针对投机验证与小批（`T <= 16`）设计的 RDNA3 INT8 WMMA 内核（`TN=64, TM=16, KS=128`），实现 100% 64B 缓存行合并读取，并在 Workgroup 内做无额外 barrier 的并行清零、去重 FP32 异常值并集与 4 路展开 `weight_at()`，将 T=16 验证耗时从初版 `627 ms` 压至 **`243 ms`**。
- `src/shaders/gemm_sq128.comp` & `src/shaders/dspark_prep_kv.comp`：向后兼容新增 `A8_REC_STRIDE` 常量支持宽 K，以及 `RING_CTX` 环形 SWA 偏移支持。
- **零开销 SWA 回滚**：39 层局部注意力采用 `MuseSwaCap = 2048 + 16 = 2064` 环形槽位容量，投机验证被拒绝的草稿 token（`<= 15`）永远不会覆盖有效 SWA-2048 历史窗口，回滚无需重算。

### 2.3 DFlash-2 块扩散投机解码引擎

核心实现位于 `src/dflash2.hpp` / `src/dflash2.cpp`，配套着色器：

- `src/shaders/dflash2_conv.comp`：融合动态分组卷积（`kernel=2, group=16`）。
- `src/shaders/dflash2_attn.comp`：2-Phase Wave-Split FP16 WMMA 非因果 SWA 注意力（覆盖 `[ctx, block]`）。
- `src/shaders/dflash2_selector.comp`：2-Pass GPU Top-16 + 成对 256-rank BF16 码本网格打分选择器。
- **关键架构对齐（经实测 A/B 验证）**：
  - 目标模型 `embed_tokens` 后接无缩放 `embd_norm(1e-5)`，而 DFlash-2 使用**原始未归一化** `embed_tokens`（`--check-mtp` 平均接受长度从 `3.86` 提升至 `5.12`）。
  - DFlash-2 共享 `lm_head` 时**不施加**目标模型的 `output_multiplier` 与 `softcap`（`step1` 准确率从 `72%` 提升至 `82%`，平均接受长度从 `3.06` 提升至 `5.12`）。

### 2.4 OpenAI 兼容服务端集成

- `shifter_serve/output.py`：新增 `MuseParser`，支持流式与非流式按 recipient 路由（`to=self` → `reasoning_content`，`to=user` / `to=commentary` → `content`，`<atem:function_calls>` → OpenAI `tool_calls`）。
- `shifter_serve/generation.py` & `shifter_serve/http_api.py`：新增 `is_muse` 识别、双 EOS（`200008, 200001`）、侧车 `chat_template.jinja` 加载与 `strftime_now` 全局函数、DFlash-2 自动检测（默认 `--spec-k 15 --mtp-vocab 0`）及 `<|start|>user<|message|>` 前缀缓存切分。
- `scripts/serve-muse.sh`：一键启动脚本（默认开启 `ENGINE_KV_Q8=1` 与 DFlash-2 `K=15` 投机解码）。

---

## 3. 实测验证结果（Radeon 780M 32 GB）

### 3.1 显存与内存占用

| 配置 | Resident GPU | SWA KV | Global KV（13 层稀疏分页） | DFlash-2 KV |
| --- | ---: | ---: | --- | ---: |
| 仅目标模型（`ENGINE_KV_Q8=1`） | **15.08 GiB** | 78.6 MiB（固定） | `136 B/row`（按需分配） | — |
| 目标 + DFlash-2（FP16 Global KV） | **16.93 GiB** | 78.6 MiB（固定） | `256 B/row`（按需分配） | 40.0 MiB |
| 目标 + DFlash-2（`ENGINE_KV_Q8=1`，`serve-muse.sh` 默认） | **16.91 GiB** | 78.6 MiB（固定） | `136 B/row`（按需分配） | 40.0 MiB |

### 3.2 精度门禁与回归测试

| 测试项 | 结果 |
| --- | --- |
| `--check-decode`（FP16 Global KV） | `KL(prefill\|\|decode) = 9.947e-04`，`argmax` 100% 一致 |
| `--check-decode`（`ENGINE_KV_Q8=1`） | `KL(prefill\|\|decode) = 1.018e-03`，`argmax 20437 == 20437` |
| `--check-verify`（`T=2..16` + 全部部分回滚） | 100% `argmax=OK`，`maxKL <= 2.41e-03`（T=16 `verify=242.98 ms`） |
| `--check-mtp`（DFlash-2 原始 logits） | `step1=82.0%`，`c2=68%`，`c3=56%`，`avg_toks=5.12` |
| `shifter_serve` 单元测试（`tests/test_*.py`） | **169/169 OK**（`3.54 s`） |

### 3.3 实测吞吐性能

| 场景 | 实测速度 | 关键指标 / 加速比 |
| --- | ---: | --- |
| Prefill（5001 tokens，含 DFlash-2 特征注入） | **189.8 tok/s** | `26.343 s`（有效算力 `~10.0 TOPS`） |
| 单 token 解码（无投机） | **5.9 tok/s** | `167–172 ms/tok`（`~93 GB/s` DRAM 带宽） |
| DFlash-2 `K=15` Python 代码生成（256 tok） | **21.7 tok/s** | `avg=6.71 tok/rnd`，`draft=46.5 ms`，`verify=253.8 ms`（**3.7×**） |
| DFlash-2 `K=15` 5K 上下文代码续写（256 tok） | **44.0 tok/s** | `avg=14.17 tok/rnd`，接受率 `89.8%`（**7.4×**） |
| `scripts/serve-muse.sh` HTTP 非流式（`reasoning_effort=low`） | **18.7 tok/s** | `spec 5.52/rnd`，HTTP 200，`MuseParser` 正确分离 `reasoning_content` |
| `scripts/serve-muse.sh` HTTP 多轮 SSE 流式 | **13.1 tok/s** | `snap@162` 前缀快照缓存命中（仅增量 prefill 17 tokens） |

---

## 4. 构建与运行

```bash
# 1. 编译引擎与着色器
make -j$(nproc) build/engine build/spv/.stamp

# 2. 启动 OpenAI 兼容服务（默认启用 ENGINE_KV_Q8=1 + DFlash-2 K=15）
./scripts/serve-muse.sh --port 8080 --capacity 32768

# 3. 精度自检
./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-SHI4.gguf --spv build/spv --check-verify
ENGINE_KV_Q8=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-SHI4.gguf --spv build/spv --check-decode
```

---

## 5. 后续可继续推进的优化方向

按预期收益与工程优先级划分：

### P0 — 推理吞吐与质量核心突破

1. **压缩 Verify 与 Draft 关键路径延迟**
   - 当前投机每轮约 `305 ms`（`verify 243–254 ms` 占 ~83%，`draft 46 ms` 占 ~15%，`commit 5 ms` 占 ~2%）。
   - **目标模型 Verify（`gemm_shi4_m16.comp`）**：评估软件流水双缓冲（`KS=128` 预取下一块权重到寄存器/LDS）进一步隐藏 DRAM 延迟；针对小 `T`（或自适应 `K`）增加 `TM=8` 变体减少无效 compute；探索 `lm_head` 与采样阶段按需计算以降低 200K 词表 `I8` 投影占比。
   - **DFlash-2 Drafter（`46 ms → <30 ms`）**：融合 `dflash2_conv` 与后续投影减少内存往返与 barrier；针对 5 层小维度 `T=16` 优化 WG 分块提升 CU occupancy；评估将 `commit` 与下一轮草稿提交做时间重叠。
   - **自适应草稿长度（Dynamic `K`）**：根据近期接受率或 `dflash2_selector` 置信度在 `K ∈ {7, 11, 15}` 间动态切换，避免开放式创意文本低接受率时浪费草稿与验证算力。
2. **原生支持 Meta 官方 QAD `W4A8-g256` 量化格式**
   - 在复用现有 Muse 张量布局与注意力/投机管线的前提下，新增 QAD `W4A8-g256` 权重加载器与 RDNA3 INT8 WMMA 解包内核，免去离线 Hadamard 旋转拟合，消除后训练量化精度损失并对比其与 `SHI4-G8` 的 PPL、代码通过率及投机接受率。

### P1 — 多模态、超长上下文与协议完善

3. **ViT-G/14 视觉编码器（`perception_encoder`）接入**
   - 将 Muse-Glimmer 原始权重中的视觉塔转换为 Vulkan 兼容格式，复用/扩展 `src/vision.cpp` 管线，并在 `shifter_serve/` 打通 OpenAI 多模态 `image_url` 输入与图像前缀缓存。
4. **超长上下文（64K–200K）与 DFlash-2 会话快照优化**
   - 对 13 层 Global NoPE 注意力评估 KV Q4 量化（每行再减半，进一步释放 32 GB 统一内存余量）。
   - 将 DFlash-2 的 40 MiB `swa=2048` 上下文 KV 状态纳入 `shifter_serve` 会话快照/恢复流程，消除多轮对话切换会话后的 drafter 上下文冷启动损耗。
5. **工具调用语法约束（Grammar-Constrained Decoding）**
   - 将 Muse 的 `<atem:function_calls>` 协议接入 `src/tool_grammar.cpp`，并在 DFlash-2 投机验证路径上支持 token mask 校验，确保结构化函数调用 100% 符合 JSON Schema。

### P2 — 性能剖析与自动化回归

6. **扩大 Vulkan 时间戳查询池（`src/vk.cpp`）**
   - 当前 `maxTimestamps` 在 52 层全量开启 `--timing` 时会被截断；扩容后可获得逐层、逐算子精确 GPU 耗时剖析，指导上述 P0 内核微调。
7. **专项单元测试与标准精度基准**
   - 新增 `tests/test_muse_parser.py` 覆盖 `MuseParser` 跨 chunk 切分、多段 `to=self`/`to=user` 切换与 `<atem:function_calls>` 边界场景。
   - 固化 WikiText-2 PPL 与代码/推理集投机接受率自动化回归脚本，便于定量评估每次内核与量化迭代。
