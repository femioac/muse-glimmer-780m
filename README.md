# shifter-780m — Muse-Glimmer-1.5-30B & MoE Edition

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux_AMD_RDNA3_(Radeon_780M)-red.svg)](#hardware--prerequisites)
[![Backend](https://img.shields.io/badge/Backend-Pure_Vulkan_RADV_%2B_Optional_HSA_INT4-orange.svg)](#optional-hsa-native-int4-wmma-prefill-w4a4)
[![OpenAI API](https://img.shields.io/badge/API-OpenAI_Chat_%26_Responses_(Codex)-green.svg)](#openai--codex-server-highlights)

A fast, self-contained **pure-Vulkan** multimodal LLM inference engine and OpenAI-compatible server built for **Linux on AMD Zen 4 APUs (Radeon 780M / `gfx1103`, Mesa RADV)** — with zero ROCm/HIP/CUDA dependencies required by default, plus an **opt-in HSA native `INT4 WMMA` (`W4A4`) prefill accelerator** and automatic Wave32 fallback for **RDNA2 APUs (Radeon 680M / `gfx1033`)**.

This repository extends [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) with **end-to-end native support and RDNA3 optimization for Meta's 30B dense multimodal model [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)** (text + 50-layer ViT-G/14 vision + **DFlash-2** block-diffusion speculative decoding + native `FQ4-G256` & `Global KV Q4` + ATEM tool grammar + Codex `/v1/responses`), while retaining full support for **Qwen4-35B-A3B**, **Inkling-2-Mini**, and **Qwen3.6-35B-A3B**.

---

## Highlights — Muse-Glimmer-1.5-30B on Radeon 780M (32 GB UMA)

- **Native Meta QAD `FQ4-G256` (zero requantization loss):** Streams official `Muse-Glimmer-1.5-30B-INT4` + `DFlash-2` safetensors directly into RDNA3-aligned GGUF in **16.1 s** (`14.92 GiB` GPU resident for Target + DFlash-2, or `16.63 GiB` with the full 50-layer ViT-G/14 vision tower).
- **DFlash-2 Block-Diffusion Speculative Decoding (`K=15`) + Lossless Lattice Tree Verification:** Fused dynamic grouped conv (`conv+res+norm`), single-pass Top-16 codebook lattice selector (`0.80 ms`), entropy-adaptive `T=16` tree verification with in-place GPU KV/tap compaction (`muse_compact_kv.comp`), zero-copy verify logits, and mathematically lossless multi-branch residual rejection sampling — boosting high-entropy `T=1.0` generation by **+9.5%** (`13.00 → 14.23 tok/s`, up to **+30.6%** on hard prompts; **20–45 tok/s** on code/greedy workloads, **3.4×–7.4×** over 5.9 tok/s 1-token decode).
- **Hand-tuned RDNA3 `INT8` & `FP16` WMMA Vulkan Shaders:** Double-buffered register-fold `gemm_fq4_m64` reaches **12.1–12.2 TOPS** (~81% of 780M INT8 WMMA hardware ceiling), sustaining **199–210 tok/s** prefill at 5K and **185–191 tok/s** at 16K–32K context.
- **Native QAT Global `KV Q4 (g=32)`:** Cuts 13-layer Global NoPE KV cache to **`80 B/row`** (`397 MiB` at 100K context, `-41%` vs Q8) with **100% PASS** on 16K and 32K Needle-in-a-Haystack (NIAH) retrieval.
- **Native INT4/INT8 50-layer ViT-G/14 Vision:** Preserves Meta's IMATRIX-calibrated `q4_g32` / `q8_g32` vision weights bit-for-bit (`1.55 GiB`, packed in **2.0 s**), encoding `448×224` in **`461 ms`** and `1008×560` (6 sparse windows) in **`3.27 s`** with SHA-256 image-hash KV prefix caching.
- **ATEM Tool Grammar & Codex `/v1/responses`:** Deterministic `<atem:function_calls>` constrained decoding compatible with DFlash-2 speculation (**45.2 tok/s** end-to-end tool calls), recipient-aware streaming parser (`to=self` → `reasoning_content`, `to=user` → `content`), and `low / medium / high / xhigh` reasoning effort levels.
- **Opt-in HSA Native `INT4 WMMA` (`W4A4`) Prefill:** When built with `WITH_HSA=1` on `amdgpu.cwsr_enable=0`, accelerates Muse FFN prefill via `v_wmma_i32_16x16x16_iu4` by **+17%** (`ENGINE_MUSE_W4A4=32`, 8K PPL `+0.65%`) or **+34%** (`ENGINE_MUSE_W4A4=64`, 8K PPL `+1.44%`), with 100% PASS on 16K/32K NIAH and zero change to decode/verify accuracy.

---

## Performance Benchmarks (AMD Radeon 780M, 32 GB RAM)

### Muse-Glimmer-1.5-30B (`FQ4-G256` + `Global KV Q4` + `DFlash-2 K=15`)

| Prefill Backend / Mode | 5K Prefill | 16K NIAH (w/ DFlash-2) | 32K NIAH (w/ DFlash-2) | 8K Long-Ctx PPL (`pos 4096..8191`) | VRAM (16K / 32K) |
|---|---:|---:|---:|---:|---:|
| **Pure Vulkan `W4A8` (Default)** | `198.6 tok/s` *(cold `209.8`)* | **PASS** (`190.5 tok/s`) | **PASS** (`185.1 tok/s`) | **`4.7221`** *(baseline)* | `15.30 / 15.36 GiB` |
| **HSA `W4A4=32` (`g32m`, `L=1..50`)** | **`231.5 tok/s`** *(`+16.6%`)* | **PASS** (`224.2 tok/s`, `+17.7%`) | **PASS** (`216.5 tok/s`, `+17.0%`) | **`4.7526`** *(`+0.65%`)* | `15.30 / 15.36 GiB` |
| **HSA `W4A4=64` (`L=1..50`)** | **`266.0 tok/s`** *(`+33.9%`)* | **PASS** (`256.5 tok/s`, `+34.6%`) | **PASS** (`245.3 tok/s`, `+32.5%`) | `4.7900` *(`+1.44%`)* | `15.30 / 15.36 GiB` |

| Muse-Glimmer Generation / Multimodal Workload | Measured Throughput | Key Metrics |
|---|---:|---|
| 1-token Decode (no speculation, 5K ctx) | **5.9 tok/s** | `168.7 ms/tok` (~93 GB/s effective DRAM BW) |
| High-Entropy Reasoning (`T=1.0, top_p=0.95`, `Tree-16`, 4×2 runs) | **14.23 tok/s** *(+9.5% vs linear)* | `223.9 ms/rnd`, `3.19 tok/rnd` (100% lossless target dist) |
| Code Generation (`T=1.0`, `DFlash-2 K=15`, 256 tok) | **20.2–24.6 tok/s** | `230 ms/rnd`, `4.8–6.1 tok/rnd` (5K continuation) |
| Greedy Code Continuation (`5K` ctx, `DFlash-2 K=15`) | **44.0 tok/s** | `14.17 tok/rnd` (89.8% draft acceptance, **7.4×**) |
| ATEM Tool-Call Grammar + `DFlash-2 K=15` | **45.2 tok/s** | `10.89 tok/rnd`, 100% schema-valid JSON args |
| Multimodal Vision (`448×224` / `1008×560` + `DFlash-2`) | **22.5 / 24.2 tok/s** | ViT encode **`461 ms`** / **`3.27 s`**, `16.63 GiB` total |

*Measured on AMD Ryzen 7 255 / Radeon 780M (`gfx1103`), 32 GB RAM, Linux 7.0 + Mesa RADV 26.1.3. Full engineering log and ablations in [`docs/muse-glimmer.md`](docs/muse-glimmer.md).*

### All Supported Models

| Model | Architecture & Weights | Prefill (`4K–8K`) | Decode (1-tok) | Decode (Speculative) | Memory | Docs |
|---|---|---:|---:|---:|---|---|
| **Muse-Glimmer-1.5-30B** *(Text + Vision)* | 30B Dense, `FQ4-G256` + `DFlash-2` + ViT-G/14 | **199–210 tok/s** *(Vulkan)* / **232–266** *(HSA W4A4)* | **5.9 tok/s** | **20–45 tok/s** *(`DFlash-2 K=15`)* | `14.92 GiB` *(+`1.65 GiB` ViT)* | [`docs/muse-glimmer.md`](docs/muse-glimmer.md) |
| **Qwen4-35B-A3B (`EXL3 4.17bpw`)** *(Text + Vision)* | 35B-A3B MoE + Engram + F16 ViT | **995–1,036 tok/s** *(warm)* | **25.0 tok/s** *(29.5 w/ `DENSE_SQ=4`)* | **43.6–47.1 tok/s** *(MTP `K=3`)* | `~20.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Qwen4-35B-A3B (`SHI4`)** *(Text + Vision)* | 35B-A3B MoE + Engram + F16 ViT | **1,017–1,026 tok/s** *(warm)* | **22.1–22.5 tok/s** | **39.3–40.4 tok/s** *(MTP `K=3`)* | `~22.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Inkling-2-Mini** *(Looped MoE)* | `SHI4` + `DSpark` | **702–715 tok/s** | **18.9 tok/s** | **41.7 tok/s** *(`DSpark K=7`)* | `16.70 GiB` + `406 MiB` | [`docs/inkling2.md`](docs/inkling2.md) |
| **Qwen3.6-35B-A3B** | `SQ4` + MTP | **1,168–1,205 tok/s** *(`2.8–3.4× llama.cpp`)* | **27.4 tok/s** | **49.7–54.9 tok/s** *(MTP `K=3`)* | `~21.8 GiB` | [`docs/qwen36.md`](docs/qwen36.md) |

<details>
<summary>Upstream MoE throughput charts (Qwen4, Qwen3.6, Inkling-2-Mini vs llama.cpp Vulkan)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/prefill-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/prefill-light.svg">
  <img alt="Prompt prefill throughput on Radeon 780M: Qwen3.6 vs llama.cpp Vulkan and Qwen4 EXL3 vs SHI4" src="docs/charts/prefill-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/decode-light.svg">
  <img alt="Decode and speculative generation throughput on Radeon 780M across Qwen4, Qwen3.6, and Inkling-2-Mini" src="docs/charts/decode-light.svg">
</picture>

*On **RDNA2 / Radeon 680M (`gfx1033`)**, the automatic Wave32 fallback path reaches **522 tok/s** prefill (`3.67× llama.cpp`) and **31–34 tok/s** MTP decode on Qwen4 EXL3 `3.17bpw` (contributed by [`@milkboyinchina`](https://github.com/milkboyinchina)). See [`PERFORMANCE.md`](PERFORMANCE.md).*

</details>

---

## Hardware & Prerequisites

- **GPU / OS:** Linux with Mesa RADV (`libvulkan`), AMD Radeon 780M (`gfx1103`) or Radeon 680M (`gfx1033`).
- **RAM:** 32 GB unified memory recommended for Muse-Glimmer-1.5-30B (`14.9–16.6 GiB` resident) and Qwen4/Qwen3.6 (`21–23 GiB`). 24 GB systems can run Inkling-2-Mini (`~17 GiB`) or Qwen4 Unsloth `UD-IQ2_S` (`~16.6 GiB`).
- **Build tools:** `g++` (C++20), `glslc` (from `shaderc`), Python 3.10+ with [`uv`](https://docs.astral.sh/uv/).
- **Optional (only for HSA `W4A4` prefill):** ROCm `clang` (`/opt/rocm/llvm/bin/clang`), `libhsa-runtime64`, and kernel boot parameter `amdgpu.cwsr_enable=0`.

---

## Quick Start — Muse-Glimmer-1.5-30B

### 1. Clone and build

```sh
git clone https://github.com/femioac/muse-glimmer-780m.git
cd muse-glimmer-780m

# Pure-Vulkan build (default, zero ROCm dependency)
make -j$(nproc) build/engine build/spv/.stamp
uv sync

# Optional: include HSA native INT4 WMMA kernels for ENGINE_MUSE_W4A4
# make -j$(nproc) WITH_HSA=1 build/engine build/spv/.stamp
```

### 2. Download & losslessly pack Meta QAD INT4 weights (~18 seconds total)

Download Meta's official INT4 checkpoints ([`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)), then pack them directly without requantization:

```sh
.venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir /path/to/Muse-Glimmer-1.5-30B-INT4
.venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir /path/to/Muse-Glimmer-1.5-30B-INT4-assistant

mkdir -p models/muse-glimmer

# 1. Target 30B FQ4-G256 (~14.6 s -> 13.38 GiB)
.venv/bin/python tools/pack_muse_fq4.py --mode target \
  --src /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --out models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf

# 2. DFlash-2 speculative drafter (~1.5 s -> 1.53 GiB)
.venv/bin/python tools/pack_muse_fq4.py --mode dflash \
  --src /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --out models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-FQ4.gguf

# 3. Optional: 50-layer ViT-G/14 vision tower (~2.0 s -> 1.55 GiB, auto-detected if present)
.venv/bin/python tools/pack_muse_vision.py \
  --src /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --out models/muse-glimmer/mmproj-Muse-Glimmer-1.5-INT4.gguf
```

### 3. Start the OpenAI / Codex server

```sh
# Recommended default: Pure Vulkan W4A8 + Global KV Q4 + DFlash-2 K=15 + Tree-16 + auto ViT-G/14
./scripts/serve-muse-int4.sh --port 8080 --capacity 32768

# Multi-session preset (262K ctx + 2 parked GPU session slots up to 131K each, avoids re-prefill on session switch)
./scripts/serve-muse-int4-multi.sh --port 8080

# Optional: disable vision encoder to save 1.65 GiB VRAM
./scripts/serve-muse-int4.sh --port 8080 --capacity 32768 --mmproj none
```

#### Optional: HSA Native `INT4 WMMA` Prefill (`W4A4`)

Requires building with `WITH_HSA=1` and booting Linux with `amdgpu.cwsr_enable=0` (verify via `cat /sys/module/amdgpu/parameters/cwsr_enable`). Affects **Prefill (`T >= 64`) only**; decode and DFlash-2 verification remain 100% pure-Vulkan `W4A8`.

```sh
# Quality-first (+17% prefill, 8K PPL +0.65%, 16K/32K NIAH PASS)
ENGINE_MUSE_W4A4=32 ./scripts/serve-muse-int4.sh --port 8080 --capacity 32768

# Speed-first (+34% prefill, 8K PPL +1.44%, 16K/32K NIAH PASS)
ENGINE_MUSE_W4A4=64 ./scripts/serve-muse-int4.sh --port 8080 --capacity 32768
```

### 4. Test text, reasoning effort & vision

```sh
# Text chat with reasoning effort (low / medium / high / xhigh)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Write an O(1) LRU cache with TTL in Python."}],
    "reasoning_effort": "low",
    "max_tokens": 512
  }'

# Multimodal image input (supports data:image/...;base64, http(s)://, and local file:// on loopback)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe what is shown in this image."},
        {"type": "image_url", "image_url": {"url": "file:///path/to/image.png"}}
      ]
    }],
    "reasoning_effort": "low",
    "max_tokens": 256
  }'
```

---

## Runtime Environment Variables (Muse-Glimmer)

| Variable | Default (`serve-muse-int4.sh`) | Purpose |
|---|---|---|
| `ENGINE_KV_Q4` | `1` | Meta QAT 4-bit Global KV cache (`80 B/row`, `-41%` KV VRAM vs Q8). Set `0` to disable. |
| `ENGINE_KV_Q8` | `0` | 8-bit Global KV cache (`136 B/row`). Use `ENGINE_KV_Q4=0 ENGINE_KV_Q8=1` for ~1% lower long-ctx PPL. |
| `ENGINE_TREE_NODES` | `16` | Lossless DFlash-2 lattice tree verification budget (`2..32`, default `16` optimal on 780M; `0` = linear chain). |
| `ENGINE_TREE_MAX_BRANCH` | `3` | Max sibling branches per tree node during stochastic tree expansion. |
| `ENGINE_MUSE_W4A4` | `0` *(off)* | Opt-in HSA `INT4 WMMA` FFN prefill (`32` = quality-first `+17%`, `64` = speed-first `+34%`; `1` aliases `32`). Requires `WITH_HSA=1` & `cwsr_enable=0`. |
| `ENGINE_MUSE_W4A4_LAYERS` | `1-50` | Layer range using `W4A4` (skips outlier-sensitive first & last layers by default). |
| `ENGINE_MUSE_W4A4_DN` | same as `W4A4` | Override `ffn_down` activation group size independently (`0` keeps `ffn_down` on Vulkan `W4A8`). |

---

## Other Supported Models (Qwen4 / Inkling-2-Mini / Qwen3.6)

<details>
<summary>Quick start commands for Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.6-35B-A3B, and GGUF quants</summary>

- **Qwen4-35B-A3B (`SHI4` + SSD Engram + Vision):**
  ```sh
  .venv/bin/hf download chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF Qwen4-35B-A3B-SHI4.gguf --local-dir models/qwen4
  .venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file mmproj-F16.gguf --local-dir models/qwen4
  mv models/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file models/qwen4/
  ./scripts/serve-qwen4.sh
  ```
- **Qwen4-35B-A3B (`EXL3 4.17bpw` direct safetensors):**
  ```sh
  .venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --local-dir models/qwen4-exl3-4.17bpw
  ./scripts/serve-qwen4-exl3.sh
  ```
- **Inkling-2-Mini (`SHI4 + DSpark K=7`):**
  ```sh
  .venv/bin/hf download chrisjaustin/Inkling-2-Mini-SHI4-GGUF Inkling-2-Mini-SHI4.gguf Inkling-2-Mini-DSpark.gguf --local-dir models/inkling2
  ./scripts/serve-inkling.sh
  ```
- **Qwen3.6-35B-A3B (`SQ4 + MTP`):**
  ```sh
  .venv/bin/hf download hif1000/Qwen3.6-35B-A3B-SQ4-GGUF Qwen3.6-35B-A3B-SQ4.gguf --local-dir models
  ./scripts/serve-qwen36.sh
  ```
- **Qwen4-35B-A3B standard llama.cpp GGUF (`UD-IQ2_S` for 24 GB machines):** See [`docs/gguf.md`](docs/gguf.md).

</details>

---

## OpenAI & Codex Server Highlights

- **Zero-config auto-detection:** `serve.py` automatically detects architecture, tokenizer, chat template, tool-call grammar (`ATEM` for Muse, XML/JSON for Qwen/Inkling), speculative drafter defaults, and companion vision/engram files.
- **OpenAI `/v1/chat/completions` & `/v1/responses`:** Exposes Codex-compatible `/v1/models` metadata (`default_reasoning_level`, `supported_reasoning_levels`), namespace tools (`ns.fn`), and streaming `"prefill"` progress heartbeats every ~0.5 s so coding agents never time out on long prompts.
- **4-tier KV prefix cache & instant client-abort recovery:** Reuses live GPU state, GPU snapshots, pinned system prompts, and disk caches (`~/.cache/shifter-780m/`), including full DFlash-2 ring-KV snapshots, SHA-256 image-hash prefix matching, live divergence logging, and `SIGUSR1` mid-prefill/decode cancellation on client disconnect (e.g. Codex `Esc`) with automatic checkpoint rewind.
- **Desktop-friendly async compute:** Dispatches on a low-priority Vulkan async-compute queue (`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`) with sparse paged virtual KV allocation (`--capacity 204800` max) and automatic GTT spillover.

---

## Verification & Regression Suite

```sh
# 1. Muse numerical parity gates (prefill vs decode, verify T=2..16 & partial rollbacks, DFlash-2 acceptance)
ENGINE_KV_Q4=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf --spv build/spv --check-decode
ENGINE_KV_Q4=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf --spv build/spv --check-verify
ENGINE_KV_Q4=1 ./build/engine --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf \
  --draft models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-FQ4.gguf --spv build/spv --check-mtp

# 2. Long-context 16K/32K NIAH + 8K PPL regression (strictly past SWA-2048)
.venv/bin/python bench/bench_muse_longctx.py --modes q4,q8 --lengths 16384,32768 --ppl-ctx 8192

# 3. C++ tool-grammar suite & 178 Python unit tests
make test-grammar
.venv/bin/python -m unittest discover -s tests -q
```

---

## Documentation

- **Model deep-dives:**
  - [`docs/muse-glimmer.md`](docs/muse-glimmer.md) — **Muse-Glimmer-1.5-30B** full P0–P8 engineering record (FQ4-G256, Global KV Q4, DFlash-2, ViT-G/14, ATEM grammar, SWA-3072 fix, HSA `W4A4` kernels & Pareto benchmarks).
  - [`docs/qwen4.md`](docs/qwen4.md) — Qwen4-35B-A3B (`qwen4exp`) architecture, SSD engram, F16 ViT + 3D MRoPE.
  - [`docs/inkling2.md`](docs/inkling2.md) — Inkling-2-Mini + DSpark (`inkling2_loop`) architecture & benchmarks.
  - [`docs/qwen36.md`](docs/qwen36.md) — Qwen3.6-35B-A3B (`qwen35`) benchmarks vs. `llama.cpp` Vulkan.
  - [`docs/gguf.md`](docs/gguf.md) — Running standard llama.cpp GGUF quants on 24 GB machines.
- **Engine & serving:**
  - [`SERVING.md`](SERVING.md) — Full `serve.py` & `build/engine` CLI flags, API schema, and agent client setup.
  - [`PERFORMANCE.md`](PERFORMANCE.md) — Kernel timings and `llama.cpp` Vulkan comparisons.
  - [`ARCHITECTURE.md`](ARCHITECTURE.md) — RDNA3 pure-Vulkan shader architecture, sparse paged KV, and HSA interop.
  - [`INT4.md`](INT4.md) — Native `gfx1103` INT4 WMMA (`v_wmma_i32_16x16x16_iu4`) research notes.

---

## Acknowledgments & License

Built on [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) and standing on the shoulders of:

- **Meta** for [`Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), `DFlash-2`, and the QAD `FQ4-G256` / `KV Q4` / ViT-G/14 checkpoints.
- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000)) for [Shifter](https://github.com/yufenghuang/shifter) and `SQ4`/`SHI4` native-integer quantization ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)).
- **turboderp** ([`exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3 trellis quantization and checkpoints.
- **Qwen Team**, **Thinking Machines Lab**, **Intuit**, **Unsloth**, **Ashley Hart** ([`TensorFold`](https://github.com/ashhart/TensorFold)), and all upstream `shifter-780m` contributors (`@MikManenti`, `@crisco-13`, `@luispabon`, `@takoa`, `@milkboyinchina`, `@enricotagliavini`).

Licensed under **Apache License 2.0** — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
