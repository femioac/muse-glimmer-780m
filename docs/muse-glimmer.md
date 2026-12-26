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
| `--check-verify`（`T=2..16` + 全部部分回滚） | 100% `argmax=OK`，`maxKL <= 1.82e-03`（T=16 `verify=217.40 ms`，较初版 `242.98 ms` 降 `25.6 ms`） |
| `--check-mtp`（DFlash-2 原始 logits） | `step1=82.0%`，`c2=68%`，`c3=56%`，`avg_toks=5.12` |
| `shifter_serve` 单元测试（`tests/test_*.py`） + `test-grammar` | **170/170 OK** + `tool grammar: all checks passed` |

### 3.3 实测吞吐性能

| 场景 | 实测速度 | 关键指标 / 加速比 |
| --- | ---: | --- |
| Prefill（5001 tokens，含 DFlash-2 特征注入） | **189.8 tok/s** | `26.343 s`（有效算力 `~10.0 TOPS`） |
| 单 token 解码（无投机） | **5.9 tok/s** | `167–172 ms/tok`（`~93 GB/s` DRAM 带宽） |
| DFlash-2 `K=15` Python 代码生成（256 tok） | **21.7 tok/s** | `avg=6.71 tok/rnd`，`draft=46.5 ms`，`verify=253.8 ms`（**3.7×**） |
| DFlash-2 `K=15` 5K 上下文代码续写（256 tok） | **44.0 tok/s** | `avg=14.17 tok/rnd`，接受率 `89.8%`（**7.4×**） |
| `scripts/serve-muse.sh` HTTP 非流式（`reasoning_effort=low`） | **18.7 tok/s** | `spec 5.52/rnd`，HTTP 200，`MuseParser` 正确分离 `reasoning_content` |
| `scripts/serve-muse.sh` HTTP 多轮 SSE 流式 | **13.1 tok/s** | `snap@162` 前缀快照缓存命中（仅增量 prefill 17 tokens） |
| 102K 超长上下文 Prefill（`102,202 tok`） | **153–199 tok/s** | 1% 时 `199 tok/s`，100% 时 `153 tok/s`（均速 `152.8 tok/s`，相对 llama.cpp 提速 ~100%） |
| Codex 真实工程 12 轮（31.4K→50.5K，P0 后） | **15.2 tok/s（峰值 30.9）** | 12/12 `live@` 100% 命中，累计 `9,600 tok`（`spec 5.01/rnd`，代码轮 `17.4–30.9 tok/s` / `5.7–10.2/rnd`） |
| P1 验证/采样优化后 `Engine` 端到端（`T=1.0`，LRU 代码 256 tok） | **17.3 tok/s（峰值 33.4）** | 单轮端到端 **`310.0 → 269.4 ms/rnd`（`-40.6 ms`，`+15.1%`）**，GPU 单轮 `298.3 → 259.5 ms`（`verify 215.8 ms`，`draft 39.1 ms`） |

---

## 4. 构建与运行

```bash
# 1. 编译引擎与着色器
make -j$(nproc) build/engine build/spv/.stamp

# 2. 启动 OpenAI 兼容服务（默认启用 ENGINE_KV_Q4=1 + DFlash-2 K=15）
./scripts/serve-muse-int4.sh --port 8080 --capacity 32768   # 推荐：Meta QAD 原生 INT4 (FQ4-G256 + Global KV Q4, 15.1 GiB)
./scripts/serve-muse.sh --port 8080 --capacity 32768        # 备选：BF16 PTQ SHI4-G8 (16.9 GiB)

# 3. 精度自检
ENGINE_KV_Q4=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf --spv build/spv --check-decode
ENGINE_KV_Q4=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf --spv build/spv --check-verify
```

---

## 5. P0 / P1 已落地优化记录

### 5.1 已完成的 P0（采样分布、缓存一致性、可观测性与 Codex 适配，已提交 `478d7cc`）

1. **DFlash-2 非贪婪概率投机采样对齐**（`src/dflash2.hpp`、`src/dflash2.cpp`、`src/serve.cpp`）：
   - 修复 `serve.cpp` 在 `T=1.0` 下对 DFlash-2 硬编码点质量 `q=1.0` 导致接受率腰斩的问题；导出 Top-16 网格 `scores`，严格按 `llama.cpp` 原始 `scores` 尺度走无损拒绝采样 `min(1, p/q)`，代码轮次从 `~2.9/rnd` 拉升至 `4.8–10.2/rnd`。
2. **Muse 前缀缓存与 DFlash-2 快照一致性修复**（`src/model.cpp`、`src/muse.cpp`、`shifter_serve/engine.py`）：
   - `Model::snapshot`/`restore` 在 `saveKv=false`（`snap@N`、中断回滚）时同步保存/恢复 DFlash-2 40 MiB 环形 KV；`save_snapshot`/`load_snapshot` 补全 DFlash-2 KV 落盘及 `!isMuse_` 校验，修复磁盘前缀缓存此前必 `miss` 的问题。
   - `shifter_serve/engine.py` 将缓存/ephemeral 保活上限从固定 `32768` tok 改为按 1 GiB KV 字节预算（Muse `ENGINE_KV_Q8=1` 每 token 仅 `7072 B`，上限自动扩至 `151,830` tok）。
   - `muse_prefill` 跳过最后 `2048` 窗口之前无用的 DFlash-2 特征 tap 与 `store_context_kv`。
3. **实时解码观测、时间戳扩容与 Codex `/v1/models` 适配**（`shifter_serve/engine.py`、`shifter_serve/http_api.py`、`src/vk.cpp`）：
   - 增加每秒实时 `decode:` 进度日志（瞬时 tok/s、均值 tok/s、`spec/rnd`）；`src/vk.cpp` 时间戳池扩至 `8192` 并加越界保护。
   - `GET /v1/models` 在保留 OpenAI `data` 字段的同时补充 Codex `models` 目录及 `default_reasoning_level` / `supported_reasoning_levels`（Muse 暴露 `low/medium/high/xhigh` 四档），支持 Codex 直连 `/v1/responses` 选择思考强度。

### 5.2 已完成的 P1（Verify / Draft / CPU 采样热点优化）

4. **Verify / Draft 核心着色器重写**（`src/shaders/gemm_shi4_m16.comp`、`src/shaders/gemm_i8_m16.comp`、`src/shaders/gemm_shi4_m16_k256.comp`、`src/muse.cpp`、`src/dflash2.cpp`）：
   - **K-loop 内 LDS 直读异常值权重**：在 K-loop 中直接从已解码的 `Wp`（LDS）读取异常值权重，彻底消除原先 `weight_at()` 的随机 1 字节 DRAM 读取与串行去重（异常值重负载提速 `2.9–4.1×`），同时将 `gemm_shi4_m16` 压至 `VGPR 160→96`、`LDS 20.5→12.3 KB`、`Subgroups/SIMD 6→10`，并引入 `corr` 32B 合并加载与前置 VMEM 预取。
   - **消除 `K=4096`（`attn.out`）2048B 2 的幂缓存组冲突**：新增 `TN=32, KS=256`（8 lanes/row 128B 合并读取）的 `gemm_shi4_m16_k256.comp`，将 `attn.out` 52 层总耗时压低约 34%。
   - **CPU 202K 词表采样加速**（`src/sampler.cpp`）：在无 grammar 掩码路径下以无拷贝 `k`-元素小顶堆替代每 token 一次的 `202,048` 长度分配与 `partial_sort`（与原实现逐 bit 等价）。
   - **实测总收益**：单轮端到端延迟 **`310.0 → 269.4 ms/rnd`（`-40.6 ms/rnd`，`+15.1%`）**；`--check-verify T=2..16` 100% `argmax=OK` 且 `maxKL <= 1.82e-03`。

### 5.3 已完成的 P2：原生接入 Meta QAD `W4A8-g256`（`FQ4-G256`，免 H512 旋转与异常值分支）

已基于 Meta 官方 `Muse-Glimmer-1.5-30B-INT4` 与 `Muse-Glimmer-1.5-30B-INT4-assistant` 完成原生无损接入（原有 `SHI4-G8` 权重完整保留在 `models/muse-glimmer/` 中未覆盖）：

- **无损直搬打包器**（`tools/pack_muse_fq4.py`）：
  - 直接从官方 safetensors 流式打包 `fractional_q4`（`group_size=256`，原始 `uint4` 码流 + 交错 `fp16 (scale, offset)` 对），融合 `attn_qkv_gate` / `ffn_gate_up`，折叠 4 个每层 LayerNorm `+1.0` 偏移；`token_embd` 与共享 `lm_head` 亦保持原生 `fq4-g256-v1`（CPU `embed_token` 直接从 mmap 按行解码，零额外宿主内存）。
  - **转换耗时与产物体积**：免离线 GPU H512 旋转拟合，全量转换仅 **`16.1 s`**（Target `14.6 s` → **`13.38 GiB`** / 629 张量；DFlash-2 `1.5 s` → **`1.53 GiB`** / 97 张量）。
- **纯 Vulkan RDNA3 `FQ4-G256` 着色器与运行时**（`src/shaders/quant_fq4.comp`、`src/shaders/gemv_fq4.comp`、`src/shaders/gemm_fq4_m16.comp`、`src/shaders/gemm_fq4_m16_k256.comp`、`src/shaders/gemm_fq4_m64.comp`、`src/checkpoint.*`、`src/model.*`、`src/muse.cpp`、`src/dflash2.*`、`shifter_serve/generation.py`、`scripts/serve-muse-int4.sh`）：
  - `quant_fq4.comp`：严格对齐 `qat_quantization_spec.json`（`scale = fp16(max(amax/127, 2^-24))`，对称 `rtne` INT8，单 barrier），并在现有 512B A8 头部内精确写入 `int16_t groupSum[K/256]`（范围严格在 `[-32512, 32512]`），彻底消除 H512 旋转与异常值分支。
  - `gemv_fq4` / `gemm_fq4_m16` / `gemm_fq4_m16_k256` / `gemm_fq4_m64`：每 256 列将 INT32 WMMA 累加器在 wave 私有 LDS 内折叠为 `(dot + groupSum * offset) * scale` 累加到 FP32，经单元测试与 CPU 精确参考误差 `relL2 = 2.9e-7`；同步修复 `muse_prefill` 在 `--ppl` 模式下未初始化 `lpOut_` 及满 chunk 末层 `xn` FP32 缓冲容量问题。
- **同机实测 A/B 对比（Radeon 780M，`K=15`，`T=1.0, top_p=0.95, top_k=64`；`FQ4` 启用 Meta QAT 原配 `ENGINE_KV_Q4=1` + P3 优化）**：

| 指标 | BF16 → PTQ `SHI4-G8` (`KV Q8`) | Meta QAD `FQ4-G256` (`KV Q4`) | 变化 |
| --- | ---: | ---: | ---: |
| 离线转换耗时 | ~20+ min | **16.1 s** | ~75× 更快 |
| 产物总大小（Target + DFlash-2） | 17.35 GiB | **14.91 GiB** | **-2.44 GiB** |
| GPU 常驻显存（Target + DFlash-2） | 16.95 GiB | **14.92 GiB**（P3 为 `15.11 GiB`） | **-2.03 GiB** |
| Global KV 每行 / 每 token 显存 | `136 B` / `7072 B`（100K ≈ 675 MiB） | **`80 B` / `4160 B`（100K ≈ 397 MiB）** | **-41.2%** |
| PPL（12×512 = 3072 scored tok） | 4.7826 | **4.7867**（Q8 为 4.7862） | +0.08%（持平） |
| `--check-decode`（174 tok 真实 prompt） | — | **`KL=1.644e-06`，argmax 100%** | — |
| 5001-token Prefill | 188.7 tok/s | **209.8 tok/s**（热机持续 `199.6 tok/s`，P3 为 `174.0 tok/s`） | **+11.2%** |
| 单 token 解码（5K ctx，含 DFlash-2 ctx） | 172.5 ms (5.80 tok/s) | **168.7 ms (5.93 tok/s)** | **-3.8 ms** |
| `T=16` Verify GPU 耗时 | 216.81 ms | **191.9 ms**（P3 为 `195.9 ms`） | **-24.9 ms (-11.5%)** |
| DFlash-2 Draft 耗时（共享 `lm_head`） | 42.98 ms（`df.head` 15.88 ms） | **33.55 ms**（`df.head` **8.70 ms**, `df.sel` **0.80 ms**） | **-9.4 ms (-21.9%)** |
| `--check-mtp`（174 tok 代码 prompt） | `step1=96.2%`，`avg=10.77` | **`step1=96.2%`，`avg=10.38`** | 接受率持平，draft 快 22% |
| 端到端 LRU 代码（256 tok，`T=1.0`） | 15.61 tok/s（`268.9 ms/rnd`, `4.20/rnd`） | **20.17 tok/s（`239.4 ms/rnd`, `4.83/rnd`）** | **+29.2%（单轮 -29.5 ms）** |
| 端到端 5K 续写（256 tok，`T=1.0`） | 10.47 tok/s（`284.4 ms/rnd`, `2.98/rnd`） | **24.55 tok/s（`248.3 ms/rnd`, `6.10/rnd`）** | **+134.5%（单轮 -36.1 ms）** |
| 端到端推理+代码（`medium`, 384 tok） | 16.76 tok/s（`272.7 ms/rnd`） | **17.77 tok/s（`237.5 ms/rnd`, `4.22/rnd`）** | **+6.0%（单轮 -35.2 ms）** |

### 5.4 已完成的 P3（Meta QAT 原生 Global `KV Q4 (g=32)`、DFlash-2 单遍选择器与 FQ4 微调）

- **原生 Global `KV Q4 (g=32)`**（`src/shaders/muse_attn_prep.comp`、`src/shaders/muse_attn_dec.comp`、`src/shaders/muse_attn_fa.comp`、`src/shaders/muse_attn_fa_h16.comp`、`src/muse.cpp`、`scripts/serve-muse-int4.sh`）：
  - 严格按 Meta `qat_quantization_spec.json` 实现 13 层 Global NoPE 非对称 `fractional_q4`（`group_size=32`，`80 B/row`，64B 码流 + 16B `fp16 (scale, offset)`），`ENGINE_KV_Q4=1` 默认开启；16K Prefill 注意力耗时反而低于 Q8（`6060` vs `6154 ms`），PPL `4.7867`（相对 Q8 仅 `+0.0005`），100K Global KV 显存降至 `397 MiB`（`shifter_serve` 1 GiB 预算下自动扩展至 ~258K tok）。
  - 新增 16-wave 合并 KV 读取内核 `muse_attn_fa_h16.comp`，在 Global 层超 L2 阈值（`pos >= 8192, T <= 64`）时仅读一次 Global KV（16 个 Q 头共享同一 WG）。
- **DFlash-2 与 FQ4 内核微调**（`src/shaders/dflash2_selector.comp`、`src/shaders/gemm_fq4_m16.comp`、`src/shaders/gemm_fq4_m64.comp`、`src/dflash2.cpp`）：
  - `dflash2_selector.comp` 改为单遍寄存器 Top-16 扫描（16× 降低 202K logits 读取），`df.sel` 从 `1.86 ms` 降至 **`0.80 ms`**；`df.head` 跳过无用 `t=0` 行减少 808 KB 写回。
  - `gemm_fq4_m16` 引入 `scaleOff` 提前预取与 `Ctmp` 17-stride 去 LDS bank 冲突，`gemm_fq4_m64` 引入 `scaleOff` 提前预取（5K Prefill `170.3 → 174.0 tok/s`）。实测验证 `TM=128` 变体因寄存器溢出变慢、`W4A16` FP16 WMMA DFlash-2 较 `W4A8` 慢且接受长度略低，均已按实测择优舍弃。

### 5.5 已完成的 P4（ATEM 工具调用语法约束、DFlash-2 融合/延迟提交与测试完善）

- **Muse `<atem:function_calls>` 语法约束解码（含 DFlash-2 投机解码无损校验）**（`src/tool_grammar.hpp`、`src/tool_grammar.cpp`、`src/serve.cpp`、`shifter_serve/tool_grammar.py`、`shifter_serve/generation.py`）：
  - 新增 `GrammarFormat::Atem` 自动机：在 `to=self` / `to=user` / `to=commentary` 段保持零开销自由解码；一旦 `<|start|>...to=<tool><|message|>` 进入工具调用消息，按 Muse 模板精确约束 `<atem:function_calls>\n<atem:invoke name="...">\n(<atem:parameter name="...">...</atem:parameter>\n)*</atem:invoke>\n</atem:function_calls>`，支持 `to=<tool_name>` 锁定目标工具、`to=tool` 开放全部已声明工具（含 `namespace` 工具 `ns.fn`）、必填/防重参数校验及值内特殊 token 屏蔽，无缝接入 DFlash-2 概率/贪婪投机路径。
  - 780M 实测带 ATEM 语法约束 + DFlash-2 `K=15` 工具调用端到端 **`45.2 tok/s`**（`spec 10.89/rnd`，`89/129` 接受，JSON 参数与类型 100% 合规）。
- **DFlash-2 `conv+res+norm` 融合与 `commit` 延迟合并**（`src/shaders/dflash2_conv_res_norm.comp`、`src/dflash2.*`、`src/model.*`、`src/muse.cpp`）：
  - 将每子层输出侧 `dflash2_conv (side=1)` + 残差加 + 下一层/最终 `RMSNorm` 融合为单内核 `dflash2_conv_res_norm.comp`（单次 `draft_block` 省去 20 次 dispatch 与 20 次 barrier）；`store_context_kv` 在 `FQ4` 路径下 5 层共享单次 `quant_fq4_6656`（省去 4 次量化与 barrier）。
  - `muse_verify_commit` 将 DFlash-2 上下文 KV 注入延迟合并到下一轮 `draft_block` 同一 Vulkan command buffer 头部执行（在 `snapshot`/`step`/`prefill`/`verify_forward` 前自动 flush，`reset`/`restore` 时丢弃），省去每轮一次同步 fence 等待并即时向客户端流式返回已验证 token。
  - **780M 实测收益**：DFlash-2 草稿块耗时 **`33.55 → 32.16 ms`**（`-1.4 ms`），LRU 代码生成单轮端到端延迟 **`239.4 → 230.1 ms/rnd`**（**`-9.3 ms/rnd`**，`-3.9%`）。
- **专项单元测试补充**（`tests/tool_grammar_test.cpp`、`tests/test_tool_grammar.py`、`tests/test_muse_parser.py`）：
  - 补全 C++ ATEM 语法自动机与掩码等价性回归（`make test-grammar` 全通过）、Python ATEM/namespace 测试以及 `MuseParser` 跨 chunk 切分/多段路由/类型保留/`finalize` 边界测试（`unittest` **178/178 OK**）。

### 5.6 已完成的 P5（ViT-G/14 视觉编码器原生 INT4/INT8 接入与多模态服务打通）

- **无损直搬打包器**（`tools/pack_muse_vision.py`）：
  - 直接从 Meta `Muse-Glimmer-1.5-30B-INT4` shard 4 提取 50 层 ViT-G/14 视觉塔、`vision_adapter` 与 `vision_projection`，原样保留 IMATRIX 校准的 `int4_affine (g=32)`（`q_proj+k_proj` 融合为 `attn_qk`、`attn.proj`、`mlp.fc1`）与 `int8_symmetric (g=32)`（`v_proj`、`mlp.fc2`），零重静态反量化损失；`patch_embedding` 折叠 `pt=2` 静态图像双帧并对齐到 32 列。
  - **转换耗时与产物体积**：全量 959 张量仅 **`1.99 s`** 打包至 `models/muse-glimmer/mmproj-Muse-Glimmer-1.5-INT4.gguf`（**`1.545 GiB`**）。
- **纯 Vulkan RDNA3 视觉着色器与运行时**（`src/shaders/vit_gemm_q4g32.comp`、`src/shaders/vit_gemm_q8g32.comp`、`src/shaders/vit_attn_d96.comp`、`src/shaders/vit_pixel_shuffle.comp`、`src/shaders/vit_qkv_rope.comp`、`src/shaders/vit_gelu_tanh.comp`、`src/vision.*`、`src/muse.cpp`、`src/prefill.cpp`）：
  - `vit_gemm_q4g32` / `vit_gemm_q8g32`：`KS=32` 精确对齐 `group_size=32`，在 LDS 阶段反量化至 FP16 供 8-wave WMMA 计算，权重带宽分别降 `3.2×` / `1.88×`。
  - `vit_attn_d96`：支持 `dHead=96` 双向 FlashAttention，37 层局部窗口层按 `32×32` 窗口切片零浪费分派，13 层全局层全序列分派；配合 `align_corners=false` 双线性位置编码插值、1-indexed `(pos_w, pos_h)` 2D RoPE、精确 `erf` GELU 及通道外置 2×2 `vit_pixel_shuffle`。
  - `shifter_serve`（`shifter_serve/prompt.py`、`shifter_serve/generation.py`）：自动探测 `mmproj-Muse-Glimmer-1.5-INT4.gguf`，实现 `muse_glimmer_grid_size(factor=28)`、绕过模板 `esc()` 注入 `<|image_start|>`/`<|patch|>`/`<|image_end|>` 并支持图像哈希 KV 前缀缓存（同时覆盖 `/v1/chat/completions` 与 `/v1/responses`）。
- **780M 实测验证结果**：
  - **显存占用**：Target FQ4 + DFlash-2 + 50 层 ViT-G/14 全量常驻总显存 **`16.63 GiB`**（视觉塔仅 `1.65 GB`，仍低于旧版纯文本 `SHI4-G8` 的 `16.95 GiB`）。
  - **编码速度与多窗口精度**：`448×224`（512 patches / 128 视觉 token）编码 **`461 ms`**（解码 `22.5 tok/s`，二轮 `live@407` 零重编码命中）；`1008×560`（2880 patches / 6 个稀疏窗口 / 720 视觉 token）编码 **`3.27 s`**（解码 **`24.2 tok/s`**，`spec 5.76/rnd`），四角图形与颜色 100% 准确识别。

### 5.7 已完成的 P6（超长上下文 KV Q4 vs Q8 专项回归与基准固化）

新增自动化长上下文回归脚本 `bench/bench_muse_longctx.py`，在 Radeon 780M 上针对 `Muse-Glimmer-1.5-30B-FQ4` + DFlash-2 完成了严格超出 SWA-2048 窗口的 `Global KV Q4` vs `Global KV Q8` 同机实测 A/B：

| 测试项（严格超出 SWA-2048 窗口） | Global `KV Q4 (g=32)` | Global `KV Q8` | 对比结论 |
| --- | ---: | ---: | --- |
| 16K NIAH 精确召回（16,322 tok，针距 ~13.9K） | **PASS**（Prefill `170.0 tok/s`，`249.8 ms/rnd`，`4.74/rnd`，`15.40 GiB`） | **PASS**（Prefill `168.9 tok/s`，`273.1 ms/rnd`，`6.60/rnd`，`15.49 GiB`） | 均 100% 精确命中；Q4 单轮快 `23.3 ms` |
| 32K NIAH 精确召回（32,697 tok，针距 ~27.8K） | **PASS**（Prefill `166.3 tok/s`，`261.3 ms/rnd`，`5.80/rnd`，`15.46 GiB`） | **PASS**（Prefill `165.5 tok/s`，`265.5 ms/rnd`，`6.54/rnd`，`15.55 GiB`） | 均 100% 精确命中；Q4 显存省 `92 MiB` |
| 8K 长上下文 PPL（`pos 4096..8191`，4096 scored tok） | **`6.5492`** | **`6.4746`** | **`+0.0746`（`+1.15%`）**，无崩溃、轻微抬升 |

- **选型建议**：默认 `ENGINE_KV_Q4=1` 兼顾 100% 深距召回、更低单轮耗时与 -41.2% Global KV 显存（尤其适合同时常驻 ViT-G/14 或 64K–100K+ 上下文）；若 16K–32K 代码任务希望换取这 `~1.15%` 长上下文 PPL 与略高 `spec/rnd`（仅多占 ~90–280 MiB），可直接运行 `ENGINE_KV_Q4=0 ENGINE_KV_Q8=1 ./scripts/serve-muse-int4.sh`。

### 5.8 已完成的 P7（Prefill 深度提速、Verify 寄存器直折与 SWA 环覆盖修复）

基于 Radeon 780M 实测硬件算力屋顶（纯寄存器微基准：INT8 WMMA **`15.09 TOPS`** @ ~2456 MHz vs FP16 WMMA **`13.42 TOPS`** @ ~2184 MHz，因 APU 功耗墙下 INT8 WMMA 维持更高频率），对路线图方案 A / B / C / D 逐项完成实现与同机实测择优：

- **方案 A 落地（优胜，零精度损失）**：
  - `src/shaders/gemm_fq4_m64.comp`：采用 RDNA3 wave32 `coopmat` 寄存器直折（彻底消除每 256 列的 LDS `coopMatStore` 与 8 次 `subgroupBarrier`）、`Wp0/Wp1` + `Ap0/Ap1` 双缓冲 2× 展开（每 64K 仅 1 次 `barrier()` 且 LDS 基址编译期常量化），并将 `gsNext` 与 `soWordA/B` 全局预取移至 `barrier()` 之后与 WMMA 完全重叠；单核吞吐从 `9.4 TOPS` 拉升至 **`12.1–12.2 TOPS`**（实测 `mlp.gu` `12.20`、`mlp.dn` `12.16`、`attn.in` `12.07`、`attn.out` `11.51 TOPS`，达硬件屋顶 ~81%，FP32 参考 `relL2 = 1.0e-7`）。
  - 实测对比 8-wave `128×128`（Pre-Sched `181 VGPRs` 跌至 4 waves/SIMD、`9.97 TOPS`）、`KS=128`（`132 VGPRs` 跌至 4 waves/SIMD、`9.45 TOPS`）与 16-wave `128×128`（`10.39 TOPS`），均不如 8-wave 双缓冲 `128×64`（`128 VGPRs` 满 8 waves/SIMD），按实测择优保留。
  - 同步将 `src/shaders/gemm_fq4_m16.comp` 与 `src/shaders/gemm_fq4_m16_k256.comp` 升级为寄存器直折 + `gsNext` 预取（`m16` 省去 4.3 KB `Ctmp` LDS），`T=16` Verify GPU 耗时从 `195.9 ms` 降至 **`191.9 ms`**（32K 端到端单轮 `261.3 → 253.5 ms/rnd`）。
- **方案 B 实测评估（择优舍弃）**：实测纯 Vulkan `W4A16` FP16 WMMA `128×128`（免 `quant_fq4`）在 4 个形状均仅 `9.74–11.19 TOPS`（受 FP16 WMMA 功耗墙屋顶 `13.42 TOPS` 限制），全形状落后于含 `quant_fq4` 的双缓冲 INT8 WMMA（`11.5–12.2 TOPS`），且无需承担 QAD 激活分布偏移风险，故不切换。
- **方案 D 落地与重大 SWA 正确性修复**（`src/muse.cpp`、`src/shaders/muse_attn_fa_h16.comp`）：
  - **修复 `MuseSwaCap` 块内 SWA 环形覆盖缺陷**：原 `MuseSwaCap = 2048 + 16 = 2064` 在 `pos >= 2048` 执行 `chunk=1024` Prefill 时，`muse_attn_prep` 会提前覆写块内前段 token 尚需读取的 SWA-2048 槽位；扩至 `MuseSwaCap = 2048 + 1024 = 3072`（`117.0 MiB`）后，`chunk=256` 与 `chunk=1024` 在 5K 序列上输出完全一致，**8K 长上下文 PPL 从 `6.5492` 大幅改善至 `4.7221`（`-27.9%`）**。
  - **修复 `part` 显存过分配 + 双缓冲异步 CPU 嵌入重叠 + `layersPerSubmit=4`**：`batch_` 的 split-K `part` 缓冲仅在 `T <= 64` 使用，按上限 `64` 分配直接省下 **250 MiB** 显存（Target+DFlash-2 常驻显存净降至 **`14.92 GiB`**）；`io_` 分配双槽位并以 `std::async` 重叠下一 chunk 的 CPU `embed_token + rmsnorm` 与当前 GPU 计算。
  - **`muse_attn_fa_h16.comp` LDS 压缩至 `29.2 KB`**（`Ps` 改用 `uvec2` 5-stride 降破 32 KB 门槛解锁 2 WGs/CU = 32 waves/CU），在 `pos0 >= 16384` 的长上下文 Prefill 启用 16-wave 合并 KV 读取（实测 `BN=64` 因 `160 VGPRs` 占空比减半慢 ~11% 已舍弃）。
- **方案 C 状态（待环境支持）**：当前主机未安装 `clang` / ROCm (`libhsa-runtime64`)，纯 Vulkan 不开放 `v_wmma_i32_16x16x16_iu4`；后续若部署 ROCm/HSA 工具链，可基于仓库现有 `hip/a4.hip` + `WITH_HSA=1` 基础设施继续对 FFN 探索 `W4A4`（目标 `~310–360 tok/s`）。

| P7 实测对比（Radeon 780M，`FQ4 + Global KV Q4`） | P6 基线 | P7 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 5K Prefill（`5001 tok`，纯文本） | 174.0 tok/s（`28.74 s`） | **209.8 tok/s**（`23.84 s`；热机连续 `199.6 tok/s`） | **+20.6%** |
| 16K NIAH Prefill（`16,322 tok`，含 DFlash-2） | 170.0 tok/s（`15.40 GiB`） | **190.5 tok/s**（PASS，`15.30 GiB`） | **+12.1%**，VRAM `-102 MiB` |
| 32K NIAH Prefill（`32,697 tok`，含 DFlash-2） | 166.3 tok/s（`261.3 ms/rnd`，`15.46 GiB`） | **185.1 tok/s**（PASS，`253.5 ms/rnd`，`15.36 GiB`） | **+11.3%**，`-7.8 ms/rnd` |
| 8K 长上下文 PPL（`pos 4096..8191`，4096 tok） | 6.5492（旧 SWA 环覆盖） | **4.7221** | **-1.8271（-27.9%）** |
| 单测与回归 | `test-grammar` + `178/178` | **`test-grammar` OK + `178/178` OK** | 全绿 |

---

## 6. 全链路已闭环能力清单

至此，Muse-Glimmer-1.5-30B 在 AMD Radeon 780M（32 GB 统一内存、纯 Vulkan RADV）上已完成全部核心阶段闭环：
- 原生 Meta QAD `FQ4-G256` 目标模型 + DFlash-2 块扩散投机解码 + 原生 `Global KV Q4 (g=32)` / `KV Q8`；
- 原生 Meta INT4/INT8 50 层 ViT-G/14 视觉编码器 + `/v1/chat/completions` & `/v1/responses` 多模态输入与图像哈希前缀缓存（总常驻显存 `16.63 GiB`）；
- Muse `<atem:function_calls>` 工具调用语法约束解码（无缝支持 DFlash-2 投机验证）与 Codex 推理档位/命名空间工具适配；
- C++ / Python 自动化单测（`make test-grammar`、`unittest` 178/178）与长上下文 NIAH / PPL 回归脚本（`bench/bench_muse_longctx.py`）。

---

## 7. 已完成的 P8：HSA 原生 `INT4 WMMA`（`W4A4`）FFN Prefill 加速

纯 Vulkan 路径下 `gemm_fq4_m64` 已达 `12.1–12.2 TOPS`（约 81% INT8 WMMA 硬件屋顶 `15.09 TOPS`）。在部署 ROCm 10.0（`/opt/rocm/llvm/bin/clang` + `libhsa-runtime64.so`）并确认内核参数 `amdgpu.cwsr_enable=0` 后，彻底消除了 `gfx1103` MES 固件在 Vulkan↔HSA dma-buf 互操作时的 `REMOVE_QUEUE` 驱逐卡死（连续 30+ 分钟满载 16K/32K/8K 压测零重置，单层切换开销仅 `~1.1 ms`），完成了方案 C（HSA 原生 `v_wmma_i32_16x16x16_iu4`）的全链路实现、内核压榨与精度/吞吐 Pareto 标定。

### 7.1 内核实现与微基准（780M `gfx1103`）

- **内核与运行时接入**（`hip/fq4_w4a4.hip`、`hip/bench_fq4_w4a4.cpp`、`src/hsa_rt.*`、`src/model.*`、`src/muse.cpp`、`Makefile`）：
  - 直接消费 Meta QAD `FQ4-G256` 原始 `uint4` 权重（`a_sign=true, b_sign=false`，免 nibble 解包），配套 128-bit 向量化无 LDS/无 barrier 的 `quant_a4`（含融合 SwiGLU）与 `dispatch_batch` 单次 doorbell 4-kernel 批量提交；编译开关 `WITH_HSA=1`，运行期通过 `ENGINE_MUSE_W4A4=32|64|128|256`（`=1` 默认 `32`，默认跳过首尾敏感层 `layers=1..50`，可通过 `ENGINE_MUSE_W4A4_LAYERS` / `ENGINE_MUSE_W4A4_DN` / `ENGINE_MUSE_W4A4_CLIP` / `ENGINE_MUSE_W4A4_MIN_T` 覆盖）启用，默认关闭不影响纯 Vulkan 路径。
  - **消除 scratch 溢出**：修复 `store_epilogue` 中 `unroll(disable)` 导致的 `facc[2][2][8]` 私有栈溢出（`private_segment_fixed_size: 144 → 0`），并针对 `G=32` 设计整型子缩放内核 **`g32m`**（每 256 组打包 16B `v4i` 元数据，8 组 32 元素子缩放以 `u8` 乘数经 `v_mad_i32_i24` 在 INT32 累加，免去内循环 `v_cvt_f32_i32`），同步规避了 ROCm 10.0 clang 对 `__builtin_bit_cast(float, vec[1])` 的代码生成缺陷。
  - 缺少系统 `hsa.h` 时将同版本 `amdrocm-runtime-dev10.0` 头文件解压至 `build/rocm-dev/`（`.gitignore` 忽略），`Makefile` 自动探测。
- **780M 独立微基准实测**（`build/bench_fq4_w4a4 build/hip/fq4_w4a4.hsaco`，`T=1024` FP16 输出）：
  - INT4 WMMA 纯寄存器算力屋顶：**`30.59 TOPS`**（INT8 WMMA 的 `2.03×`）。
  - 精度自检：`G=256 / 128 / 64 / 32 / 32m` 全部 bit-exact（`gemm_relL2 = 8.19e-8 / 9.48e-8 / 1.07e-7 / 1.42e-7 / 1.14e-7`，`fp16_max <= 3.91e-3`）。
  - Muse FFN 精确形状（对比 Vulkan INT8 `mlp.gu 44.6 ms / 12.20 TOPS`、`mlp.dn 22.4 ms / 12.16 TOPS`）：
    - `G=256`（`k64`，0 spill）：`mlp.gu` **`26.99 ms`（20.17 TOPS）**、`mlp.dn` **`14.11 ms`（19.29 TOPS）**
    - `G=128`（`k128_gacc`，0 spill）：`mlp.gu` **`29.69 ms`（18.33 TOPS）**、`mlp.dn` **`13.99 ms`（19.46 TOPS）**
    - `G= 64`（`k64`）：`mlp.gu` **`31.45 ms`（17.31 TOPS）**、`mlp.dn` **`15.15 ms`（17.96 TOPS）**
    - `G=32m`（`v_mad_i32_i24`，0 spill）：`mlp.gu` **`39.86 ms`（13.66 TOPS）**、`mlp.dn` **`18.57 ms`（14.66 TOPS）**

### 7.2 端到端吞吐、8K PPL 与 16K/32K NIAH 实测（`FQ4 + Global KV Q4`，`cwsr_enable=0`）

实测关键发现：Muse-Glimmer 激活离群值对精度高度敏感（`clip < 1.0` 与 L2 MSE 裁剪均会劣化 PPL），保留 `clip=1.0` 完整离群值、将激活分组缩至 `G=32` 并跳过首尾两层（`layers=1..50`）可在不增显存的前提下同时通过 `< 1%` PPL 与 16K/32K NIAH 双门禁：

| 配置 | 5K Prefill（热机） | 16K NIAH（含 DFlash-2） | 32K NIAH（含 DFlash-2） | 8K PPL（`pos 4096..8191`） | 显存（16K/32K） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 纯 Vulkan `W4A8`（P7 基线） | `198.6 tok/s` | PASS（`190.5 tok/s`） | PASS（`185.1 tok/s`） | **`4.7221`**（基线） | `15.30 / 15.36 GiB` |
| **`ENGINE_MUSE_W4A4=32`（`g32m`，`L=1..50`，默认推荐）** | **`231.5 tok/s`（`+16.6%`）** | **PASS（`224.2 tok/s`，`+17.7%`）** | **PASS（`216.5 tok/s`，`+17.0%`）** | **`4.7526`（`+0.65%`）** | `15.30 / 15.36 GiB` |
| `ENGINE_MUSE_W4A4=32` + `DN=64`（`L=1..50`） | `242.9 tok/s`（`+22.3%`） | — | — | `4.7875`（`+1.38%`） | — |
| **`ENGINE_MUSE_W4A4=64`（`L=1..50`，极速档）** | **`266.0 tok/s`（`+33.9%`）** | **PASS（`256.5 tok/s`，`+34.6%`）** | **PASS（`245.3 tok/s`，`+32.5%`）** | `4.7900`（`+1.44%`） | `15.30 / 15.36 GiB` |
| `ENGINE_MUSE_W4A4=64`（`L=0..51`） | `270.4 tok/s`（`+36.2%`） | — | — | `4.8495`（`+2.70%`） | — |
| `ENGINE_MUSE_W4A4=128`（`L=0..51`） | `276.8 tok/s`（`+39.4%`） | — | — | `4.9790`（`+5.44%`） | — |
| `ENGINE_MUSE_W4A4=256`（`L=0..51`） | `280.9 tok/s`（`+41.4%`） | — | — | `5.2871`（`+11.96%`） | — |

- **回归验证**：`make test-grammar` 全通过、`unittest` **178/178 OK**。
- **使用方式**（需 `WITH_HSA=1` 编译且 `amdgpu.cwsr_enable=0`）：
  ```bash
  make -j$(nproc) WITH_HSA=1 build/engine build/spv/.stamp
  ENGINE_MUSE_W4A4=32 ./scripts/serve-muse-int4.sh --port 8080 --capacity 32768  # 精度优先：+17% Prefill，8K PPL +0.65%
  ENGINE_MUSE_W4A4=64 ./scripts/serve-muse-int4.sh --port 8080 --capacity 32768  # 速度优先：+34% Prefill，8K PPL +1.44%，32K NIAH PASS
  ```
