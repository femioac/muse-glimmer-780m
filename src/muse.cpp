// Muse-Glimmer-1.5-30B pure-Vulkan RDNA3 target engine (52-layer dense, 3:1 SWA-2048 / Global NoPE,
// 16:1 GQA, gated attention, pre/post RMSNorm, SHI4-G8 H512 linears, I8 head/embed, DFlash-2 tap hooks).
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#ifdef WITH_HSA
#include <unistd.h>
#endif

namespace eng {

namespace {
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct QuantWidePush { uint64_t x, signs, scaleIn, out; uint32_t K, xStride, outStride; };
struct QuantFq4Push { uint64_t x, out; uint32_t K, xStride, outStride; };
struct GemvShi4Push { uint64_t w, corr, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvFq4Push { uint64_t w, scaleOff, a8, out; uint32_t K, rows, rowBase, a8Stride, outStride; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemmShi4M16Push { uint64_t w, corr, a8, scaleOut, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmFq4Push { uint64_t w, scaleOff, a8, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmI8M16Push { uint64_t w, a8, scaleOut, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct PostNormResPush { uint64_t x, add, wPost, wNext, xn, tapOut; uint32_t n, tapStride; float epsPost, epsPre; };
struct MusePrepPush { uint64_t x, qh, kcache, vcache; uint32_t nh, nkv, pos0, capacity, swa, xStride, useRope; float eps, theta, qkScale; uint64_t treeBuf = 0; };
struct MuseFaPush { uint64_t qh, kcache, vcache, gate, out, part; uint32_t nh, nkv, pos0, capacity, T, swa, gateStride, gateOff, kbPer, pad_; uint64_t treeBuf = 0; };
struct MuseCompactPush { uint64_t swaBuf, globBuf, tapBuf, pathBuf; uint32_t pos0, keep, swaCap, globCap, swaSlices, globSlices, kvElemBytes, tapFloats; };
struct MuseDecPush { uint64_t qh, kcache, vcache, part; uint32_t nh, nkv, pos, capacity, swa, chunks; };
struct MuseMergePush { uint64_t part, gate, out; uint32_t nh, T, chunks, gateStride, gateOff; };
struct SoftcapPush { uint64_t logits; uint32_t total; float scale, invCap, cap; };
struct LogprobPush { uint64_t logits, targets, out; uint32_t V, T; };

constexpr uint32_t Rec4k = 4608;
constexpr uint32_t Rec6k = 7168;
constexpr uint32_t Rec20k = 20480;
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t MuseMaxVerify = 32;
// SWA ring capacity = 2048 + 1024 so a full 1024-token prefill chunk (and up to 15 rejected
// verify tokens) never overwrites any entry still needed inside the SWA-2048 window (0 ms rollback!).
constexpr uint32_t MuseMaxChunk = 1024u;
constexpr uint32_t MuseSwaCap = 2048u + MuseMaxChunk;

uint32_t muse_a8_stride(uint32_t K) {
  if (K == 4096u) return Rec4k;
  if (K == 6656u) return Rec6k;
  if (K == 19968u) return Rec20k;
  throw sq::Error("muse: unsupported K=" + std::to_string(K));
}

void rmsnorm_cpu_inplace(float *v, uint32_t n, float eps) {
  double ss = 0.0;
  for (uint32_t i = 0; i < n; ++i) ss += double(v[i]) * v[i];
  float inv = 1.0f / std::sqrt(float(ss / double(n)) + eps);
  for (uint32_t i = 0; i < n; ++i) v[i] *= inv;
}
} // namespace

void Model::muse_init(const std::filesystem::path &spv) {
  const auto &c = ck_.config();
  if (c.hidden != 6656u || c.intermediate != 19968u || c.heads != 32u || c.kvHeads != 2u || c.headDim != 128u)
    throw sq::Error("muse_init: unexpected Muse-Glimmer geometry");
  if (!gpu_.info().cooperativeMatrix)
    throw sq::Error("muse_init: RDNA3 cooperative matrix support required");

  // Cap prefill chunk to MuseMaxChunk (1024) so SWA ring capacity (2048 + 1024) is never overwritten
  // mid-chunk while keeping scratch compact (~180 MiB) and peak GEMM throughput.
  if (opt_.chunk > MuseMaxChunk) opt_.chunk = MuseMaxChunk;
  if (opt_.layersPerSubmit == 2u) opt_.layersPerSubmit = 4u;

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  pipe_["quant_4096"] = mk("quant", sizeof(QuantPush), {4096u / 16u, 0u, 0u, 512u, 4u});
  pipe_["quant_4096_h"] = mk("quant", sizeof(QuantPush), {4096u / 16u, 0u, 1u, 512u, 4u});
  pipe_["quant_6656"] = mk("quant", sizeof(QuantPush), {6656u / 16u, 0u, 0u, 512u, 4u});
  pipe_["quant_6656_h"] = mk("quant", sizeof(QuantPush), {6656u / 16u, 0u, 1u, 512u, 4u});
  pipe_["quant_swiglu_19968"] = mk("muse_quant_wide", sizeof(QuantWidePush), {3u, 1u, 0u});
  pipe_["quant_swiglu_19968_h"] = mk("muse_quant_wide", sizeof(QuantWidePush), {3u, 1u, 1u});
  pipe_["quant_fq4_4096"] = mk("quant_fq4", sizeof(QuantFq4Push), {256u, 1u, 0u, 0u});
  pipe_["quant_fq4_4096_h"] = mk("quant_fq4", sizeof(QuantFq4Push), {256u, 1u, 0u, 1u});
  pipe_["quant_fq4_6656"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 1u, 0u, 0u});
  pipe_["quant_fq4_6656_h"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 1u, 0u, 1u});
  pipe_["quant_fq4_swiglu_19968"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 3u, 1u, 0u});
  pipe_["quant_fq4_swiglu_19968_h"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 3u, 1u, 1u});

  pipe_["shi4_32"] = mk("gemv_shi4", sizeof(GemvShi4Push), {32u});
  pipe_["gemv_fq4"] = mk("gemv_fq4", sizeof(GemvFq4Push));
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push));

  pipe_["shi4_m16_4096"] = mk("gemm_shi4_m16_k256", sizeof(GemmShi4M16Push), {0u, Rec4k});
  pipe_["shi4_m16_4096_h"] = mk("gemm_shi4_m16_k256", sizeof(GemmShi4M16Push), {1u, Rec4k});
  pipe_["shi4_m16_6656"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {0u, Rec6k});
  pipe_["shi4_m16_6656_h"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {1u, Rec6k});
  pipe_["shi4_m16_19968"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {0u, Rec20k});
  pipe_["shi4_m16_19968_h"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {1u, Rec20k});
  pipe_["fq4_m16_4096"] = mk("gemm_fq4_m16_k256", sizeof(GemmFq4Push), {0u, Rec4k});
  pipe_["fq4_m16_4096_h"] = mk("gemm_fq4_m16_k256", sizeof(GemmFq4Push), {1u, Rec4k});
  pipe_["fq4_m16_6656"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {0u, Rec6k});
  pipe_["fq4_m16_6656_h"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {1u, Rec6k});
  pipe_["fq4_m16_19968"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {0u, Rec20k});
  pipe_["fq4_m16_19968_h"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {1u, Rec20k});
  pipe_["fq4_m32_4096"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {0u, Rec4k});
  pipe_["fq4_m32_4096_h"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {1u, Rec4k});
  pipe_["fq4_m32_6656"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {0u, Rec6k});
  pipe_["fq4_m32_6656_h"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {1u, Rec6k});
  pipe_["fq4_m32_19968"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {0u, Rec20k});
  pipe_["fq4_m32_19968_h"] = mk("gemm_fq4_m32", sizeof(GemmFq4Push), {1u, Rec20k});
  pipe_["fq4_m64_4096"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {0u, Rec4k});
  pipe_["fq4_m64_4096_h"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {1u, Rec4k});
  pipe_["fq4_m64_6656"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {0u, Rec6k});
  pipe_["fq4_m64_6656_h"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {1u, Rec6k});
  pipe_["fq4_m64_19968"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {0u, Rec20k});
  pipe_["fq4_m64_19968_h"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {1u, Rec20k});
  pipe_["i8_m16_6656"] = mk("gemm_i8_m16", sizeof(GemmI8M16Push), {0u, Rec6k});

  pipe_["shi4_m128_4096"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u, Rec4k});
  pipe_["shi4_m128_4096_h"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u, Rec4k});
  pipe_["shi4_m128_6656"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u, Rec6k});
  pipe_["shi4_m128_6656_h"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u, Rec6k});
  pipe_["shi4_m128_19968"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u, Rec20k});
  pipe_["shi4_m128_19968_h"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u, Rec20k});

  pipe_["rmsnorm_f32"] = mk("rmsnorm", sizeof(NormPush), {1u, 0u, 0u});
  pipe_["rmsnorm_f32_nh"] = mk("rmsnorm", sizeof(NormPush), {1u, 0u, 1u});
  pipe_["post_norm_res"] = mk("muse_post_norm_res", sizeof(PostNormResPush), {0u, 0u});
  pipe_["post_norm_res_ah"] = mk("muse_post_norm_res", sizeof(PostNormResPush), {1u, 0u});
  pipe_["post_norm_res_nh"] = mk("muse_post_norm_res", sizeof(PostNormResPush), {0u, 1u});
  pipe_["post_norm_res_anh"] = mk("muse_post_norm_res", sizeof(PostNormResPush), {1u, 1u});

  pipe_["muse_prep"] = mk("muse_attn_prep", sizeof(MusePrepPush), {0u, 0u});
  pipe_["muse_prep_h"] = mk("muse_attn_prep", sizeof(MusePrepPush), {1u, 0u});
  pipe_["muse_prep_q8"] = mk("muse_attn_prep", sizeof(MusePrepPush), {0u, 1u});
  pipe_["muse_prep_h_q8"] = mk("muse_attn_prep", sizeof(MusePrepPush), {1u, 1u});
  pipe_["muse_prep_q4"] = mk("muse_attn_prep", sizeof(MusePrepPush), {0u, 2u});
  pipe_["muse_prep_h_q4"] = mk("muse_attn_prep", sizeof(MusePrepPush), {1u, 2u});

  for (uint32_t km = 0u; km <= 2u; ++km) {
    const std::string ks = (km == 0u) ? "" : (km == 1u ? "_q8" : "_q4");
    pipe_["muse_fa" + ks] = mk("muse_attn_fa", sizeof(MuseFaPush), {0u, 0u, km});
    pipe_["muse_fa_h" + ks] = mk("muse_attn_fa", sizeof(MuseFaPush), {1u, 0u, km});
    pipe_["muse_fa_s" + ks] = mk("muse_attn_fa", sizeof(MuseFaPush), {0u, 1u, km});
    pipe_["muse_fa_s_h" + ks] = mk("muse_attn_fa", sizeof(MuseFaPush), {1u, 1u, km});
    pipe_["muse_fa16" + ks] = mk("muse_attn_fa_h16", sizeof(MuseFaPush), {0u, 0u, km});
    pipe_["muse_fa16_h" + ks] = mk("muse_attn_fa_h16", sizeof(MuseFaPush), {1u, 0u, km});
    pipe_["muse_fa16_s" + ks] = mk("muse_attn_fa_h16", sizeof(MuseFaPush), {0u, 1u, km});
    pipe_["muse_fa16_s_h" + ks] = mk("muse_attn_fa_h16", sizeof(MuseFaPush), {1u, 1u, km});
    pipe_["muse_dec" + ks] = mk("muse_attn_dec", sizeof(MuseDecPush), {km});
  }
  pipe_["muse_merge_dec"] = mk("muse_attn_merge", sizeof(MuseMergePush), {0u, 0u});
  pipe_["muse_merge_fa"] = mk("muse_attn_merge", sizeof(MuseMergePush), {0u, 1u});
  pipe_["muse_merge_fa_h"] = mk("muse_attn_merge", sizeof(MuseMergePush), {1u, 1u});
  pipe_["muse_compact_kv"] = mk("muse_compact_kv", sizeof(MuseCompactPush));
  pipe_["muse_softcap"] = mk("muse_softcap", sizeof(SoftcapPush));
  pipe_["logprob"] = mk("logprob", sizeof(LogprobPush));

#ifdef WITH_HSA
  if (const char *w4 = std::getenv("ENGINE_MUSE_W4A4"); w4 && w4[0] && w4[0] != '0') {
    if (ck_.weight("blk.0.ffn_gate_up").codec != sq::Codec::FQ4)
      throw sq::Error("ENGINE_MUSE_W4A4 requires Meta QAD FQ4-G256 weights");
    uint32_t g = uint32_t(std::strtoul(w4, nullptr, 10));
    museW4A4Group_ = (g == 32u || g == 64u || g == 128u || g == 256u) ? g : 32u;
    museW4A4DnGroup_ = museW4A4Group_;
    museW4A4Lo_ = 1u;
    museW4A4Hi_ = (c.layers >= 2u) ? (c.layers - 2u) : (c.layers - 1u);
    if (const char *dn = std::getenv("ENGINE_MUSE_W4A4_DN"); dn && *dn) {
      uint32_t gd = uint32_t(std::strtoul(dn, nullptr, 10));
      museW4A4DnGroup_ = (gd == 0u || gd == 32u || gd == 64u || gd == 128u || gd == 256u) ? gd : museW4A4Group_;
    }
    if (const char *cl = std::getenv("ENGINE_MUSE_W4A4_CLIP"); cl && *cl) {
      float cv = std::strtof(cl, nullptr);
      museW4A4Clip_ = (cv <= 0.0f) ? 0.0f : std::max(0.1f, std::min(1.0f, cv));
    }
    if (const char *mt = std::getenv("ENGINE_MUSE_W4A4_MIN_T"); mt && *mt)
      museW4A4MinT_ = std::max(17u, uint32_t(std::strtoul(mt, nullptr, 10)));
    if (const char *lr = std::getenv("ENGINE_MUSE_W4A4_LAYERS"); lr && *lr) {
      unsigned lo = 0, hi = c.layers - 1u;
      if (std::sscanf(lr, "%u-%u", &lo, &hi) >= 1) {
        museW4A4Lo_ = lo;
        museW4A4Hi_ = hi;
      }
    }
  }
#endif

  muse_upload_weights();

  // Count SWA vs Global layers
  uint32_t swaCount = 0u, globCount = 0u;
  museLayerIdx_.resize(c.layers, 0u);
  for (uint32_t i = 0; i < c.layers; ++i) {
    if (c.isSwa[i]) museLayerIdx_[i] = swaCount++;
    else museLayerIdx_[i] = globCount++;
  }
  museSwaLayers_ = swaCount;
  museGlobalLayers_ = globCount;

  // SWA-2048 ring KV cache lives in `state_` (fixed ~78.6 MiB regardless of context length!).
  const uint64_t swaLayerBytes = 2ull * c.kvHeads * MuseSwaCap * c.headDim * 2ull;
  state_ = gpu_.alloc(uint64_t(swaCount) * swaLayerBytes, "muse swa kv");

  // Global NoPE layers live in `kv_` (sparse virtual paged: Q4-g32 80B/row, Q8 136B/row, or FP16 256B/row).
  if (const char *kq4 = std::getenv("ENGINE_KV_Q4"); kq4 && kq4[0] == '1') {
    museKvMode_ = 2u;
    kvQ8_ = true;
    kvElemBytes_ = 80u;
    kvSlabTokens_ = 4096u; // 4096 * 80 = 5 * 64 KiB
  } else if (const char *kq = std::getenv("ENGINE_KV_Q8"); kq && kq[0] == '1') {
    museKvMode_ = 1u;
    kvQ8_ = true;
    kvElemBytes_ = 136u;
    kvSlabTokens_ = 8192u; // 8192 * 136 = 17 * 64 KiB
  } else {
    museKvMode_ = 0u;
    kvQ8_ = false;
    kvElemBytes_ = 256u;
    kvSlabTokens_ = 1024u; // 1024 * 256 = 4 * 64 KiB
  }
  const uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  const uint64_t kvTotalBytes = uint64_t(globCount) * 2ull * c.kvHeads * sliceStride;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer sp = gpu_.alloc_sparse(kvTotalBytes, "muse global kv");
    if (sp.sparseAlign > 0 && (sliceStride % sp.sparseAlign) == 0 &&
        (uint64_t(kvSlabTokens_) * kvElemBytes_ % sp.sparseAlign) == 0) {
      kv_ = std::move(sp);
      kvCommitted_ = 0;
    } else {
      gpu_.free(sp);
      kv_ = gpu_.alloc(kvTotalBytes, "muse global kv");
      kvCommitted_ = opt_.capacity;
    }
  } else {
    kv_ = gpu_.alloc(kvTotalBytes, "muse global kv");
    kvCommitted_ = opt_.capacity;
  }

  // Scratch for single-token decode (and shared small regions)
  uint64_t at = 0;
  auto reg = [&](const char *n, uint64_t bytes) {
    off_[n] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  const uint32_t H = c.hidden, F = c.intermediate;
  const uint32_t qkvGateW = 2u * c.heads * c.headDim + 2u * c.kvHeads * c.headDim; // 8704
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1u) / AttnChunk;
  reg("x", H * 4ull);
  reg("xn", H * 4ull);
  reg("a8", Rec20k);
  reg("qkvg", qkvGateW * 4ull);
  reg("qh", uint64_t(c.heads) * c.headDim * 2ull);
  reg("part", uint64_t(c.heads) * maxChunks * 130ull * 4ull);
  reg("attn_o", uint64_t(c.heads) * c.headDim * 4ull);
  reg("gu", 2ull * F * 4ull);
  reg("tmp", H * 4ull);
  reg("lp", 32ull * 4ull);
  scratch_ = gpu_.alloc(at, "muse scratch");

  muse_alloc_batch();
#ifdef WITH_HSA
  if (museW4A4Group_)
    muse_init_w4a4(spv);
#endif

  // Optional DFlash-2 drafter
  if (!opt_.draft.empty()) {
    const auto &lm = ck_.weight("lm_head");
    dflash2_ = std::make_unique<Dflash2Engine>(
        opt_.draft, spv, gpu_, addr(lm.core), addr(lm.outputScale),
        lm.codec == sq::Codec::FQ4, c.logitScale, c.logitSoftcap, opt_.chunk, opt_.verbose);
    dflash2_->set_timing(opt_.timing);
    mtpEnabled_ = true;
    if (opt_.specK == 0u) opt_.specK = dflash2_->max_draft();
    specTaps_ = gpu_.alloc(uint64_t(MuseMaxVerify) * dflash2_->num_taps() * H * 4ull, "muse verify taps");
  }
  if (!opt_.mmproj.empty())
    vision_ = std::make_unique<VisionModel>(gpu_, opt_.mmproj, spv, opt_.verbose);

  uint64_t logitsRegion = uint64_t(mtpEnabled_ ? MuseMaxVerify : 1u) * c.vocab * 4ull;
  ioLogitsOff_ = H * 4ull + 256ull;
  ioEmbedOff_ = (ioLogitsOff_ + logitsRegion + uint64_t(c.layers) * H * 4ull + 4095ull) & ~4095ull;
  // Two host embed slots so CPU embed_token+rmsnorm of chunk c+1 overlaps GPU prefill of chunk c.
  io_ = gpu_.alloc_host(ioEmbedOff_ + 2ull * uint64_t(opt_.chunk) * H * 4ull, "muse io");
  treeIo_ = gpu_.alloc_host(512ull, "muse tree io");

  auto emb = ck_.weight("token_embd");
  embed_ = ck_.tensor(emb.core).data;
  if (emb.codec == sq::Codec::FQ4) {
    embedIsFq4_ = true;
    embedScaleOff_ = reinterpret_cast<const uint32_t *>(ck_.tensor(emb.outputScale).data);
  } else {
    embedIsFq4_ = false;
    embedScaleOut_ = ck_.bf16_vector(emb.outputScale);
    embedScaleIn_ = ck_.bf16_vector(emb.inputScale);
  }

  reset();
  if (opt_.verbose)
    std::fprintf(stderr,
                 "muse: %u layers (%u swa-2048 + %u global), resident %.2f GiB, swa %.1f MiB, global kv %s (%u pos, %u B/row)%s%s\n",
                 c.layers, swaCount, globCount, gpu_.allocated() / 1073741824.0,
                 state_.size / 1048576.0, kv_.sparse ? "sparse" : "eager",
                 opt_.capacity, kvElemBytes_, dflash2_ ? " + DFlash-2" : "",
                 vision_ ? " + Vision" : "");
}

void Model::muse_upload_weights() {
  const auto &c = ck_.config();
  std::vector<std::string> names;
  auto addW = [&](const std::string &wn) {
    const auto &w = ck_.weight(wn);
    names.push_back(w.core);
    if (!w.corrections.empty()) names.push_back(w.corrections);
    if (!w.inputScale.empty()) names.push_back(w.inputScale);
    if (!w.outputScale.empty()) names.push_back(w.outputScale);
    if (!w.signs.empty()) names.push_back(w.signs);
  };
  addW("lm_head");
  names.push_back("output_norm");
  for (uint32_t i = 0; i < c.layers; ++i) {
    std::string p = "blk." + std::to_string(i) + ".";
    names.push_back(p + "attn_norm");
    names.push_back(p + "attn_post_norm");
    names.push_back(p + "ffn_norm");
    names.push_back(p + "ffn_post_norm");
    addW(p + "attn_qkv_gate");
    addW(p + "attn_output");
    addW(p + "ffn_gate_up");
    addW(p + "ffn_down");
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  std::stable_sort(names.begin(), names.end(),
                   [&](const std::string &a, const std::string &b) { return ck_.tensor_size(a) > ck_.tensor_size(b); });

  const uint64_t arenaCap = 1ull << 30;
  std::vector<uint64_t> used;
  for (const auto &n : names) {
    uint64_t sz = (ck_.tensor_size(n) + 64ull + 255ull) & ~255ull;
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > arenaCap) ++a;
    if (a == used.size()) used.push_back(0);
    weights_[n] = {a, used[a], ck_.tensor_size(n)};
    used[a] += sz;
  }
  for (uint64_t bytes : used) {
#ifdef WITH_HSA
    arenas_.push_back(museW4A4Group_ ? gpu_.alloc_exportable(bytes, "muse weights")
                                     : gpu_.alloc(bytes, "muse weights"));
#else
    arenas_.push_back(gpu_.alloc(bytes, "muse weights"));
#endif
  }
  for (const auto &n : names) {
    auto b = ck_.tensor(n);
    const auto &pl = weights_[n];
    gpu_.upload_stage(arenas_[pl.arena], pl.off, b.data, b.size);
  }
  gpu_.upload_flush();
}

void Model::muse_alloc_batch() {
  const auto &c = ck_.config();
  const uint64_t B = std::max<uint64_t>(opt_.chunk, MuseMaxVerify);
  const uint64_t H = c.hidden, F = c.intermediate;
  const uint64_t qkvGateW = 2u * c.heads * c.headDim + 2u * c.kvHeads * c.headDim; // 8704
  uint64_t at = 0;
  auto breg = [&](const char *n, uint64_t bytes) {
    boff_[n] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  breg("x", B * H * 4ull);
  breg("xn", B * H * 4ull);        // FP16 pre-norm handoff, or FP32 on final output_norm for full chunk
  breg("xn32", MuseMaxVerify * H * 4ull);
  breg("a8", B * Rec20k);
  breg("qkvg", B * qkvGateW * 2ull); // FP16
  breg("qh", B * c.heads * c.headDim * 2ull);
  breg("attn_o", B * c.heads * c.headDim * 2ull);
  breg("gu", B * 2ull * F * 2ull); // FP16
  breg("tmp", B * H * 2ull);       // FP16
  // Split-K partials are only dispatched when T <= 64 (splits <= 16): cap at 64 tokens (16.25 MiB).
  breg("part", 16ull * 64ull * c.heads * 130ull * 4ull);
#ifdef WITH_HSA
  batch_ = museW4A4Group_ ? gpu_.alloc_exportable(at, "muse batch") : gpu_.alloc(at, "muse batch");
#else
  batch_ = gpu_.alloc(at, "muse batch");
#endif
}

#ifdef WITH_HSA
void Model::muse_init_w4a4(const std::filesystem::path &spv) {
  hsa_ = std::make_unique<hrt::Runtime>();
  auto dir = opt_.hipDir.empty() ? (spv.parent_path() / "hip") : opt_.hipDir;
  hsa_->load(dir / "fq4_w4a4.hsaco");
  for (auto &a : arenas_) {
    int fd = gpu_.export_fd(a);
    std::size_t n = 0;
    arenaHsa_.push_back(static_cast<uint8_t *>(hsa_->import_dmabuf(fd, &n)));
    ::close(fd);
  }
  {
    int fd = gpu_.export_fd(batch_);
    std::size_t n = 0;
    batchHsa_ = static_cast<uint8_t *>(hsa_->import_dmabuf(fd, &n));
    ::close(fd);
  }
  if (opt_.verbose)
    std::fprintf(stderr, "muse w4a4: %s, G_gu=%u G_dn=%u clip=%.3f minT=%u layers=%u..%u (%zu arenas)\n",
                 hsa_->name().c_str(), museW4A4Group_, museW4A4DnGroup_, museW4A4Clip_, museW4A4MinT_,
                 museW4A4Lo_, std::min(museW4A4Hi_, ck_.config().layers - 1u), arenaHsa_.size());
}

void Model::muse_ffn_w4a4(uint32_t i, uint32_t T) {
  struct QuantA4Args {
    const void *x; void *codes; float *sa; float *gw;
    uint32_t K, xStride, swiglu, gAct; float clip;
  };
  struct GemmW4A4Args {
    const void *w; const uint32_t *scaleOff; const void *a; const float *sa; const float *gw; void *y;
    uint32_t N, K, T, ldy; uint32_t nWgX, nWgY;
  };
  const std::string p = "blk." + std::to_string(i) + ".";
  const auto &wGu = ck_.weight(p + "ffn_gate_up");
  const auto &wDn = ck_.weight(p + "ffn_down");
  const uint32_t H = uint32_t(wGu.k), Ngu = uint32_t(wGu.n), F = uint32_t(wDn.k);
  const uint32_t gGuAct = museW4A4Group_;
  const uint32_t gDnAct = museW4A4DnGroup_;
  auto qKernel = [&](uint32_t g, bool swiglu) -> const hrt::Kernel & {
    std::string k = (g == 32u && museW4A4Clip_ >= 0.999f) ? "quant_a4_g32m" : ("quant_a4_g" + std::to_string(g));
    if (swiglu) k += "_swiglu";
    return hsa_->kernel(k);
  };
  auto gKernel = [&](uint32_t g) -> const hrt::Kernel & {
    if (g == 32u && museW4A4Clip_ >= 0.999f) return hsa_->kernel("gemm_fq4_w4a4_g32m_f16");
    if (g == 128u) return hsa_->kernel("gemm_fq4_w4a4_k128_g128_f16");
    return hsa_->kernel("gemm_fq4_w4a4_g" + std::to_string(g) + "_f16");
  };

  // Reuse batch_.a8 (20 MiB) for W4A4 scratch (max 13.1 MiB for T=1024, K=19968, G=32)
  uint8_t *aBase = bh("a8");
  auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  const uint32_t minG = gDnAct ? std::min(gGuAct, gDnAct) : gGuAct;
  const uint64_t maxCodes = align256(uint64_t(T) * (F / 2u));
  const uint64_t maxSa = align256(uint64_t(T) * (F / minG) * 4ull);
  uint8_t *aCodes = aBase;
  float *aSa = reinterpret_cast<float *>(aBase + maxCodes);
  float *aGw = reinterpret_cast<float *>(aBase + maxCodes + maxSa);

  QuantA4Args qGu{bh("xn"), aCodes, aSa, aGw, H, H, 0u, gGuAct, museW4A4Clip_};
  GemmW4A4Args gGu{hsa(wGu.core), reinterpret_cast<const uint32_t *>(hsa(wGu.outputScale)),
                   aCodes, aSa, aGw, bh("gu"), Ngu, H, T, Ngu, (Ngu + 127u) / 128u, (T + 63u) / 64u};
  QuantA4Args qDn{bh("gu"), aCodes, aSa, aGw, F, 2u * F, 1u, gDnAct, museW4A4Clip_};
  GemmW4A4Args gDn{hsa(wDn.core), reinterpret_cast<const uint32_t *>(hsa(wDn.outputScale)),
                   aCodes, aSa, aGw, bh("tmp"), H, F, T, H, (H + 127u) / 128u, (T + 63u) / 64u};

  const auto &kQGu = qKernel(gGuAct, false);
  const auto &kGGu = gKernel(gGuAct);
  hrt::Runtime::DispatchItem items[4] = {
      {&kQGu, &qGu, sizeof qGu, ((H >> 8) + 7u) / 8u, T, 1u, 256u},
      {&kGGu, &gGu, sizeof gGu, gGu.nWgX, gGu.nWgY, 1u, 256u},
  };
  uint32_t nItems = 2u;
  if (gDnAct) {
    items[2] = {&qKernel(gDnAct, true), &qDn, sizeof qDn, ((F >> 8) + 7u) / 8u, T, 1u, 256u};
    items[3] = {&gKernel(gDnAct), &gDn, sizeof gDn, gDn.nWgX, gDn.nWgY, 1u, 256u};
    nItems = 4u;
  }
  a4_flush();
  hipSeconds("ffn", hsa_->dispatch_batch(items, nItems));
  a4_resume();
  if (!gDnAct) {
    muse_linear(p + "ffn_down", batch_.address + boff_["gu"], T, batch_.address + boff_["tmp"], true, true, true);
    stamp("mlp.dn");
  }
}
#endif

void Model::muse_linear(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t outAddr,
                        bool inFp16, bool outFp16, bool swiglu) {
  const auto &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  const uint32_t stride = muse_a8_stride(K);
  const uint64_t a8 = (T == 1u) ? (scratch_.address + off_["a8"]) : (batch_.address + boff_["a8"]);
  if (w.codec == sq::Codec::FQ4) {
    QuantFq4Push qp{inAddr, a8, K, swiglu ? (2u * K) : K, stride};
    std::string qk = (K == 19968u) ? "quant_fq4_swiglu_19968" : ("quant_fq4_" + std::to_string(K));
    if (inFp16) qk += "_h";
    gpu_.dispatch(pipe_.at(qk), qp, T);
    gpu_.barrier();
    if (T == 1u) {
      GemvFq4Push gp{addr(w.core), addr(w.outputScale), a8, outAddr, K, N, 0u, stride, N};
      gpu_.dispatch(pipe_.at("gemv_fq4"), gp, (N + 3u) / 4u);
    } else if (T <= 16u) {
      GemmFq4Push gp{addr(w.core), addr(w.outputScale), a8, outAddr, K, N, 0u, T, N, 0u};
      std::string pk = "fq4_m16_" + std::to_string(K) + (outFp16 ? "_h" : "");
      const uint32_t tn = (K == 4096u) ? 32u : 64u;
      gpu_.dispatch(pipe_.at(pk), gp, (N + tn - 1u) / tn, 1u);
    } else if (T <= 32u) {
      GemmFq4Push gp{addr(w.core), addr(w.outputScale), a8, outAddr, K, N, 0u, T, N, 0u};
      std::string pk = "fq4_m32_" + std::to_string(K) + (outFp16 ? "_h" : "");
      gpu_.dispatch(pipe_.at(pk), gp, (N + 127u) / 128u, 1u);
    } else {
      GemmFq4Push gp{addr(w.core), addr(w.outputScale), a8, outAddr, K, N, 0u, T, N, 0u};
      std::string pk = "fq4_m64_" + std::to_string(K) + (outFp16 ? "_h" : "");
      gpu_.dispatch(pipe_.at(pk), gp, (N + 127u) / 128u, (T + 63u) / 64u);
    }
    gpu_.barrier();
    return;
  }
  const uint64_t signs = w.rotated ? addr(w.signs) : 0ull;
  const uint64_t scaleIn = w.inputScale.empty() ? 0ull : addr(w.inputScale);

  if (K == 19968u) {
    QuantWidePush qp{inAddr, signs, scaleIn, a8, K, swiglu ? (2u * K) : K, stride};
    gpu_.dispatch(pipe_.at(inFp16 ? "quant_swiglu_19968_h" : "quant_swiglu_19968"), qp, T);
  } else {
    QuantPush qp{inAddr, signs, scaleIn, 0, 0, 0, a8, K, K, 0, 0, stride, 0.f, 0.f};
    std::string qk = "quant_" + std::to_string(K) + (inFp16 ? "_h" : "");
    gpu_.dispatch(pipe_.at(qk), qp, T);
  }
  gpu_.barrier();

  if (w.codec == sq::Codec::SHI4P) {
    if (T == 1u) {
      GemvShi4Push gp{addr(w.core), addr(w.corrections), a8, addr(w.outputScale), outAddr, 0, K, N, stride, N};
      gpu_.dispatch(pipe_.at("shi4_32"), gp, (N + 3u) / 4u);
    } else if (T <= 16u) {
      GemmShi4M16Push gp{addr(w.core), addr(w.corrections), a8, addr(w.outputScale), outAddr, K, N, 0u, T, N, 0u};
      std::string pk = "shi4_m16_" + std::to_string(K) + (outFp16 ? "_h" : "");
      const uint32_t tn = (K == 4096u) ? 32u : 64u;
      gpu_.dispatch(pipe_.at(pk), gp, (N + tn - 1u) / tn, 1u);
    } else {
      GemmPush gp{addr(w.core), a8, addr(w.outputScale), outAddr, 0, 0, addr(w.corrections), 0, K, N, N, 0u, T, N, 0, 0, 0};
      std::string pk = "shi4_m128_" + std::to_string(K) + (outFp16 ? "_h" : "");
      gpu_.dispatch(pipe_.at(pk), gp, (N + 127u) / 128u, (T + 127u) / 128u);
    }
  } else if (w.codec == sq::Codec::I8) {
    if (T == 1u) {
      GemvI8Push gp{addr(w.core), a8, addr(w.outputScale), outAddr, 0, K, N, stride, N};
      gpu_.dispatch(pipe_.at("gemv_i8"), gp, (N + 3u) / 4u);
    } else {
      GemmI8M16Push gp{addr(w.core), a8, addr(w.outputScale), outAddr, K, N, 0u, T, N, 0u};
      gpu_.dispatch(pipe_.at("i8_m16_6656"), gp, (N + 63u) / 64u, (T + 15u) / 16u);
    }
  } else {
    throw sq::Error("muse_linear: unsupported codec on " + wname);
  }
  gpu_.barrier();
}

void Model::muse_layer(uint32_t i, uint32_t T, uint32_t pos0, bool batchMode, uint64_t tapBase,
                       uint32_t tapStrideFloats, uint64_t treeBuf) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t qkvGateW = 2u * c.heads * c.headDim + 2u * c.kvHeads * c.headDim; // 8704
  const uint32_t gateOff = c.heads * c.headDim + 2u * c.kvHeads * c.headDim;        // 4608
  const bool fp16 = batchMode;
  auto R = [&](const char *n) { return batchMode ? (batch_.address + boff_[n]) : (scratch_.address + off_[n]); };
  const std::string p = "blk." + std::to_string(i) + ".";

  if (i == 0u) {
    NormPush nm{R("x"), addr(p + "attn_norm"), R("xn"), 0, H, 0, c.eps};
    gpu_.dispatch(pipe_.at(fp16 ? "rmsnorm_f32_nh" : "rmsnorm_f32"), nm, T);
    gpu_.barrier();
    stamp("norm");
  }

  // 1. Fused Q + K + V + Gate projection
  muse_linear(p + "attn_qkv_gate", R("xn"), T, R("qkvg"), fp16, fp16, false);
  stamp("attn.in");

  // 2. QK-norm + conditional RoPE (SWA only) + KV store
  const bool isSwa = c.isSwa[i];
  const uint32_t lidx = museLayerIdx_[i];
  uint64_t kc = 0, vc = 0;
  uint32_t kvCap = 0;
  uint32_t kvMode = 0u;
  if (isSwa) {
    const uint64_t layerBytes = 2ull * c.kvHeads * MuseSwaCap * c.headDim * 2ull;
    kc = state_.address + uint64_t(lidx) * layerBytes;
    vc = kc + layerBytes / 2ull;
    kvCap = MuseSwaCap;
  } else {
    const uint64_t halfBytes = uint64_t(c.kvHeads) * opt_.capacity * kvElemBytes_;
    kc = kv_.address + uint64_t(lidx) * 2ull * halfBytes;
    vc = kc + halfBytes;
    kvCap = opt_.capacity;
    kvMode = museKvMode_;
  }
  const std::string kvSuf = (kvMode == 0u) ? "" : (kvMode == 1u ? "_q8" : "_q4");
  MusePrepPush pp{R("qkvg"), R("qh"), kc, vc, c.heads, c.kvHeads, pos0, kvCap,
                  isSwa ? c.swaWindow : 0u, qkvGateW, isSwa ? 1u : 0u,
                  c.eps, c.ropeTheta, c.qkScale, treeBuf};
  gpu_.dispatch(pipe_.at(std::string(fp16 ? "muse_prep_h" : "muse_prep") + kvSuf), pp,
                c.heads + 2u * c.kvHeads, T);
  gpu_.barrier();
  stamp("attn.prep");

  // 3. Attention core + fused sigmoid(gate) * out
  if (!batchMode) {
    // T = 1: 16:1 GQA FP16 WMMA decode (all 16 Q heads fill 1 16x16 WMMA tile!)
    const uint32_t nKeys = isSwa ? std::min(pos0 + 1u, c.swaWindow) : (pos0 + 1u);
    const uint32_t chunks = (nKeys + AttnChunk - 1u) / AttnChunk;
    MuseDecPush dp{R("qh"), kc, vc, R("part"), c.heads, c.kvHeads, pos0, kvCap,
                   isSwa ? c.swaWindow : 0u, chunks};
    gpu_.dispatch(pipe_.at("muse_dec" + kvSuf), dp, c.kvHeads, chunks);
    gpu_.barrier();
    MuseMergePush mp{R("part"), R("qkvg"), R("attn_o"), c.heads, 1u, chunks, qkvGateW, gateOff};
    gpu_.dispatch(pipe_.at("muse_merge_dec"), mp, c.heads, 1u);
    gpu_.barrier();
  } else {
    // T >= 2 (verify & prefill): Transposed FP16 WMMA FlashAttention (with split-K for small T at long ctx!)
    const uint32_t lastPos = pos0 + T - 1u;
    const uint32_t pStart = (isSwa && pos0 + 1u > c.swaWindow) ? (pos0 + 1u - c.swaWindow) : 0u;
    const uint32_t nkb = (lastPos >> 5u) + 1u - (pStart >> 5u);
    uint32_t splits = 1u, kbPer = nkb;
    if (T <= 64u && nkb >= 16u) {
      splits = std::min<uint32_t>(16u, std::max<uint32_t>(2u, nkb / 4u));
      kbPer = (nkb + splits - 1u) / splits;
    }
    // Use 16-wave merged-group FA (29.2 KB LDS = 2 WGs/CU, reads Global KV once) for verify/small-T >= 8K
    // and for long-context prefill >= 16K where Global KV exceeds L2 cache.
    const bool useH16 = (!isSwa && ((pos0 >= 8192u && T <= 64u) || pos0 >= 16384u)) && !std::getenv("ENGINE_NO_FA16");
    const uint32_t gy = useH16 ? c.kvHeads : (c.kvHeads * 2u);
    const std::string faPref = useH16 ? "muse_fa16" : "muse_fa";
    if (splits > 1u) {
      MuseFaPush fp{R("qh"), kc, vc, R("qkvg"), R("attn_o"), R("part"),
                    c.heads, c.kvHeads, pos0, kvCap, T, isSwa ? c.swaWindow : 0u, qkvGateW, gateOff, kbPer, 0u, treeBuf};
      gpu_.dispatch(pipe_.at(faPref + (fp16 ? "_s_h" : "_s") + kvSuf), fp, (T + 15u) / 16u, gy, splits);
      gpu_.barrier();
      MuseMergePush mp{R("part"), R("qkvg"), R("attn_o"), c.heads, T, splits, qkvGateW, gateOff};
      gpu_.dispatch(pipe_.at(fp16 ? "muse_merge_fa_h" : "muse_merge_fa"), mp, c.heads, T);
      gpu_.barrier();
    } else {
      MuseFaPush fp{R("qh"), kc, vc, R("qkvg"), R("attn_o"), 0,
                    c.heads, c.kvHeads, pos0, kvCap, T, isSwa ? c.swaWindow : 0u, qkvGateW, gateOff, 0u, 0u, treeBuf};
      gpu_.dispatch(pipe_.at(faPref + (fp16 ? "_h" : "") + kvSuf), fp, (T + 15u) / 16u, gy, 1u);
      gpu_.barrier();
    }
  }
  stamp("attn.core");

  // 4. o_proj + fused post_attn_norm(1e-8) + residual + pre_ffn_norm(1e-5)
  muse_linear(p + "attn_output", R("attn_o"), T, R("tmp"), fp16, fp16, false);
  stamp("attn.out");

  PostNormResPush pn0{R("x"), R("tmp"), addr(p + "attn_post_norm"), addr(p + "ffn_norm"), R("xn"), 0,
                      H, 0, c.postNormEps, c.eps};
  gpu_.dispatch(pipe_.at(fp16 ? "post_norm_res_anh" : "post_norm_res"), pn0, T);
  gpu_.barrier();
  stamp("norm");

  // 5. Fused gate_up_proj + fused SwiGLU+quant + down_proj
#ifdef WITH_HSA
  if (museW4A4Group_ && batchMode && T >= museW4A4MinT_ && i >= museW4A4Lo_ && i <= museW4A4Hi_) {
    muse_ffn_w4a4(i, T);
  } else
#endif
  {
    muse_linear(p + "ffn_gate_up", R("xn"), T, R("gu"), fp16, fp16, false);
    stamp("mlp.gu");
    muse_linear(p + "ffn_down", R("gu"), T, R("tmp"), fp16, fp16, true);
    stamp("mlp.dn");
  }

  // 6. Fused post_ffn_norm(1e-8) + residual + next layer pre_attn_norm (or output_norm on final layer)
  //    AND optional DFlash-2 tap export if layer i is in dflash2_->target_layers()!
  uint64_t tapDst = 0;
  if (tapBase != 0 && dflash2_) {
    const auto &tl = dflash2_->target_layers();
    for (uint32_t ti = 0; ti < tl.size(); ++ti) {
      if (tl[ti] == i) {
        tapDst = tapBase + uint64_t(ti) * H * 4ull;
        break;
      }
    }
  }
  const uint64_t wNext = (i + 1u < c.layers) ? addr("blk." + std::to_string(i + 1u) + ".attn_norm") : addr("output_norm");
  // On final layer, output_norm writes FP32 xn for lm_head (or xn32 in batch mode when T <= 16)
  const bool nextIsLast = (i + 1u == c.layers);
  const bool nextFp16 = fp16 && !nextIsLast;
  const uint64_t xnDst = (batchMode && nextIsLast && T <= MuseMaxVerify) ? R("xn32") : R("xn");
  PostNormResPush pn1{R("x"), R("tmp"), addr(p + "ffn_post_norm"), wNext, xnDst, tapDst,
                      H, tapStrideFloats, c.postNormEps, c.eps};
  const char *pnPipe = fp16 ? (nextFp16 ? "post_norm_res_anh" : "post_norm_res_ah") : "post_norm_res";
  gpu_.dispatch(pipe_.at(pnPipe), pn1, T);
  gpu_.barrier();
  stamp("norm");
}

void Model::muse_head(uint64_t xnAddr, uint32_t T, uint64_t outLogits) {
  const auto &c = ck_.config();
  muse_linear("lm_head", xnAddr, T, outLogits, false, false, false);
  stamp("head");
  if (c.logitScale != 1.0f || c.logitSoftcap > 0.0f) {
    uint32_t total = T * c.vocab;
    SoftcapPush sp{outLogits, total, c.logitScale,
                   c.logitSoftcap > 0.f ? (1.f / c.logitSoftcap) : 0.f, c.logitSoftcap};
    gpu_.dispatch(pipe_.at("muse_softcap"), sp, (total + 1023u) / 1024u);
    gpu_.barrier();
  }
}

std::vector<float> Model::muse_step(uint32_t token, int stopAfter) {
  muse_flush_dflash2_commit();
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ >= opt_.capacity) throw sq::Error("KV cache full");
  ensure_kv(pos_ + 1u);

  float *hIn = static_cast<float *>(io_.map);
  embed_token(token, hIn);
  rmsnorm_cpu_inplace(hIn, H, c.eps);

  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["x"], uint64_t(H) * 4ull);
  gpu_.barrier();

  const uint32_t last = stopAfter >= 0 ? uint32_t(stopAfter) : c.layers - 1u;
  const uint64_t tapBase = dflash2_ ? dflash2_->step_taps_addr() : 0ull;
  const uint32_t tapStride = dflash2_ ? (dflash2_->num_taps() * H) : 0u;
  for (uint32_t i = 0; i <= last; ++i) {
    muse_layer(i, 1u, pos_, false, tapBase, tapStride);
    if (opt_.trace) {
      gpu_.copy(scratch_, off_["x"], io_, ioLogitsOff_ + uint64_t(c.vocab) * 4ull + uint64_t(i) * H * 4ull, uint64_t(H) * 4ull);
    }
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["x"], io_, ioLogitsOff_, uint64_t(H) * 4ull);
    gpu_.host_barrier();
    gpu_.submit_wait();
    collect_timing();
    pos_++;
    std::vector<float> out(H);
    std::memcpy(out.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_, uint64_t(H) * 4ull);
    return out;
  }

  muse_head(scratch_.address + off_["xn"], 1u, io_.address + ioLogitsOff_);
  gpu_.host_barrier();
  if (dflash2_) {
    dflash2_->store_context_kv(1u, pos_, dflash2_->step_taps_addr(), false);
    stamp("dflash.ctx");
  }
  gpu_.submit_wait();
  collect_timing();

  if (opt_.trace) {
    trace_.resize(uint64_t(c.layers) * H);
    std::memcpy(trace_.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_ + uint64_t(c.vocab) * 4ull,
                trace_.size() * 4ull);
  }
  pos_++;
  lastLogits_.resize(c.vocab);
  std::memcpy(lastLogits_.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_, uint64_t(c.vocab) * 4ull);
  return lastLogits_;
}

void Model::muse_prefill(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> *images) {
  muse_flush_dflash2_commit();
  if (ids.empty()) return;
  const bool hasImages = images && !images->empty();
  if (ids.size() == 1u && !lpTargets_ && !hasImages) {
    muse_step(ids[0], -1);
    return;
  }
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ + ids.size() > opt_.capacity) throw sq::Error("KV cache full");
  ensure_kv(pos_ + uint32_t(ids.size()));

  const uint32_t total = uint32_t(ids.size());
  if (lpTargets_) lpOut_.assign(total, 0.0f);
  const uint32_t lps = std::max(1u, opt_.layersPerSubmit);
  const uint32_t dflashSwa = dflash2_ ? dflash2_->config().swaWindow : 0u;
  const uint32_t dflashKeepStart = (dflash2_ && total > dflashSwa) ? (total - dflashSwa) : 0u;
  timing_.clear();

  const uint64_t slotBytes = uint64_t(opt_.chunk) * H * 4ull;
  auto prepChunk = [&](uint32_t cOff, uint32_t cTn, uint32_t slot) {
    float *hEmb = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_ + slot * slotBytes);
    for (uint32_t t = 0; t < cTn; ++t) {
      const uint32_t absIdx = cOff + t;
      float *dst = hEmb + uint64_t(t) * H;
      bool usedVis = false;
      if (hasImages) {
        for (const auto &sp : *images) {
          const uint32_t nVis = sp.nx * sp.ny;
          if (absIdx >= sp.tokenOffset && absIdx < sp.tokenOffset + nVis) {
            const uint32_t vIdx = absIdx - sp.tokenOffset;
            if (size_t(vIdx + 1u) * H > sp.emb.size())
              throw sq::Error("vision embedding span size mismatch");
            std::memcpy(dst, sp.emb.data() + size_t(vIdx) * H, size_t(H) * 4u);
            usedVis = true;
            break;
          }
        }
      }
      if (!usedVis)
        embed_token(ids[absIdx], dst);
      rmsnorm_cpu_inplace(dst, H, c.eps);
    }
  };

  uint32_t curSlot = 0u;
  std::future<void> nextPrep;
  prepChunk(0u, std::min(opt_.chunk, total), 0u);

  for (uint32_t off = 0u; off < total; off += opt_.chunk) {
    if (off > 0u) nextPrep.get();
    const uint32_t Tn = std::min(opt_.chunk, total - off);
    const bool lastChunk = (off + Tn == total);
    const uint64_t curEmbedOff = ioEmbedOff_ + curSlot * slotBytes;
    if (!lastChunk) {
      const uint32_t nextOff = off + Tn;
      const uint32_t nextTn = std::min(opt_.chunk, total - nextOff);
      const uint32_t nextSlot = curSlot ^ 1u;
      nextPrep = std::async(std::launch::async, prepChunk, nextOff, nextTn, nextSlot);
    }

    const bool needDflash = dflash2_ && (off + Tn > dflashKeepStart);
    const uint64_t tapBase = needDflash ? dflash2_->prefill_taps_addr() : 0ull;
    const uint32_t tapStride = needDflash ? (dflash2_->num_taps() * H) : 0u;

    for (uint32_t l0 = 0u; l0 < c.layers; l0 += lps) {
      const uint32_t l1 = std::min(c.layers, l0 + lps);
      stamps_.clear();
      gpu_.begin();
      stamp("start");
      if (l0 == 0u) {
        gpu_.copy(io_, curEmbedOff, batch_, boff_["x"], uint64_t(Tn) * H * 4ull);
        gpu_.barrier();
      }
      for (uint32_t i = l0; i < l1; ++i)
        muse_layer(i, Tn, pos_, true, tapBase, tapStride);
      gpu_.submit_wait();
      collect_timing();
      emit_prefill_progress(off, Tn, total, l1, c.layers);
    }
    curSlot ^= 1u;

    if (needDflash) {
      const uint32_t skip = (off < dflashKeepStart) ? (dflashKeepStart - off) : 0u;
      const uint64_t tapOff = uint64_t(skip) * tapStride * 4ull;
      dflash2_->store_context_kv(Tn - skip, pos_ + skip, dflash2_->prefill_taps_addr() + tapOff, true);
    }

    if (lpTargets_) {
      // Score every token in chunk via lm_head + logprob
      const uint64_t xnFinal = (Tn <= MuseMaxVerify) ? (batch_.address + boff_["xn32"]) : (batch_.address + boff_["xn"]);
      for (uint32_t t = 0; t < Tn; ++t) {
        gpu_.begin();
        muse_head(xnFinal + uint64_t(t) * H * 4ull, 1u, io_.address + ioLogitsOff_);
        gpu_.host_barrier();
        gpu_.submit_wait();
        const float *lg = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
        double mx = lg[0];
        for (uint32_t v = 1; v < c.vocab; ++v) mx = std::max<double>(mx, lg[v]);
        double s = 0.0;
        for (uint32_t v = 0; v < c.vocab; ++v) s += std::exp(double(lg[v]) - mx);
        uint32_t tgt = (*lpTargets_)[off + t];
        lpOut_[off + t] = float(double(lg[tgt]) - mx - std::log(s));
      }
    } else if (lastChunk) {
      // Compute logits ONLY for the final token of the prompt!
      const uint64_t xnFinal = (Tn <= MuseMaxVerify) ? (batch_.address + boff_["xn32"]) : (batch_.address + boff_["xn"]);
      stamps_.clear();
      gpu_.begin();
      stamp("start");
      muse_head(xnFinal + uint64_t(Tn - 1u) * H * 4ull, 1u, io_.address + ioLogitsOff_);
      gpu_.host_barrier();
      gpu_.submit_wait();
      if (opt_.timing) {
        auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
        for (std::size_t s = 1; s < stamps_.size() && s < ts.size(); ++s)
          timing_[stamps_[s]] += (ts[s] - ts[s - 1]) * 1e-6;
      }
      lastLogits_.resize(c.vocab);
      std::memcpy(lastLogits_.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_, uint64_t(c.vocab) * 4ull);
    }
    pos_ += Tn;
  }
}

void Model::muse_verify_forward(const std::vector<uint32_t> &tokens,
                                std::vector<std::vector<float>> &outLogits) {
  muse_flush_dflash2_commit();
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2u || Tn > MuseMaxVerify) throw sq::Error("muse_verify_forward: T must be 2..32");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ + Tn > opt_.capacity) throw sq::Error("KV cache full");
  ensure_kv(pos_ + Tn);

  float *hEmb = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    embed_token(tokens[t], hEmb + uint64_t(t) * H);
    rmsnorm_cpu_inplace(hEmb + uint64_t(t) * H, H, c.eps);
  }

  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["x"], uint64_t(Tn) * H * 4ull);
  gpu_.barrier();

  const uint64_t tapBase = dflash2_ ? specTaps_.address : 0ull;
  const uint32_t tapStride = dflash2_ ? (dflash2_->num_taps() * H) : 0u;
  for (uint32_t i = 0; i < c.layers; ++i)
    muse_layer(i, Tn, pos_, true, tapBase, tapStride);

  muse_head(batch_.address + boff_["xn32"], Tn, io_.address + ioLogitsOff_);
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();

  lastVerifyT_ = Tn;
  outLogits.resize(Tn);
  const float *base = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    outLogits[t].assign(base + uint64_t(t) * c.vocab, base + uint64_t(t + 1u) * c.vocab);
  }
}

void Model::muse_verify_forward_tree(const std::vector<uint32_t> &tokens,
                                     const std::vector<uint32_t> &depth,
                                     const std::vector<uint32_t> &mask) {
  muse_flush_dflash2_commit();
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2u || Tn > MuseMaxVerify || depth.size() != Tn || mask.size() != Tn)
    throw sq::Error("muse_verify_forward_tree: invalid tree size");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ + Tn > opt_.capacity) throw sq::Error("KV cache full");
  ensure_kv(pos_ + Tn);

  uint32_t *tMeta = static_cast<uint32_t *>(treeIo_.map);
  std::memcpy(tMeta, depth.data(), Tn * sizeof(uint32_t));
  std::memcpy(tMeta + 32u, mask.data(), Tn * sizeof(uint32_t));

  float *hEmb = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    embed_token(tokens[t], hEmb + uint64_t(t) * H);
    rmsnorm_cpu_inplace(hEmb + uint64_t(t) * H, H, c.eps);
  }

  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["x"], uint64_t(Tn) * H * 4ull);
  gpu_.barrier();

  const uint64_t tapBase = dflash2_ ? specTaps_.address : 0ull;
  const uint32_t tapStride = dflash2_ ? (dflash2_->num_taps() * H) : 0u;
  for (uint32_t i = 0; i < c.layers; ++i)
    muse_layer(i, Tn, pos_, true, tapBase, tapStride, treeIo_.address);

  muse_head(batch_.address + boff_["xn32"], Tn, io_.address + ioLogitsOff_);
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();
  lastVerifyT_ = Tn;
}

std::span<const float> Model::muse_verify_logits_row(uint32_t node) const {
  const uint32_t V = ck_.config().vocab;
  const float *base = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
  return std::span<const float>(base + uint64_t(node) * V, V);
}

void Model::muse_record_compact(uint32_t pos0, uint32_t keep) {
  const auto &c = ck_.config();
  const uint32_t swaSlices = museSwaLayers_ * 2u * c.kvHeads;
  const uint32_t globSlices = museGlobalLayers_ * 2u * c.kvHeads;
  const uint32_t tapFloats = dflash2_ ? (dflash2_->num_taps() * c.hidden) : 0u;
  const uint32_t tapWgs = (tapFloats + 127u) / 128u;
  MuseCompactPush cp{state_.address, kv_.address, dflash2_ ? specTaps_.address : 0ull,
                     treeIo_.address + 256ull, pos0, keep, MuseSwaCap, opt_.capacity,
                     swaSlices, globSlices, kvElemBytes_, tapFloats};
  gpu_.dispatch(pipe_.at("muse_compact_kv"), cp, swaSlices + globSlices + tapWgs);
}

void Model::muse_flush_dflash2_commit() {
  if (musePendingCompactKeep_ > 0u) {
    const uint32_t cKeep = musePendingCompactKeep_;
    const uint32_t cPos = musePendingCompactPos_;
    musePendingCompactKeep_ = 0u;
    const uint32_t pT = musePendingDflashT_;
    const uint32_t pPos = musePendingDflashPos_;
    musePendingDflashT_ = 0u;
    gpu_.begin();
    muse_record_compact(cPos, cKeep);
    gpu_.barrier();
    if (dflash2_ && pT > 0u)
      dflash2_->store_context_kv(pT, pPos, specTaps_.address, false);
    gpu_.submit_wait();
    return;
  }
  if (dflash2_ && musePendingDflashT_ > 0u) {
    dflash2_->store_context_kv(musePendingDflashT_, musePendingDflashPos_, specTaps_.address, true);
    musePendingDflashT_ = 0u;
  }
}

void Model::muse_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                               const std::vector<float> &finalLogits) {
  if (keep == 0u || keep > tokens.size()) throw sq::Error("muse_verify_commit: bad keep");
  if (dflash2_) {
    musePendingDflashT_ = keep;
    musePendingDflashPos_ = pos_;
  }
  pos_ += keep;
  lastLogits_ = finalLogits;
}

void Model::muse_verify_commit_tree(const std::vector<uint32_t> &path,
                                    std::span<const float> finalLogits) {
  const uint32_t keep = uint32_t(path.size());
  if (keep == 0u || keep > lastVerifyT_) throw sq::Error("muse_verify_commit_tree: bad path");
  bool needCompact = false;
  for (uint32_t k = 0u; k < keep; ++k) {
    if (path[k] != k) { needCompact = true; break; }
  }
  if (needCompact) {
    std::memcpy(static_cast<uint8_t *>(treeIo_.map) + 256u, path.data(), keep * sizeof(uint32_t));
    musePendingCompactKeep_ = keep;
    musePendingCompactPos_ = pos_;
  }
  if (dflash2_) {
    musePendingDflashT_ = keep;
    musePendingDflashPos_ = pos_;
  }
  pos_ += keep;
  lastLogits_.assign(finalLogits.begin(), finalLogits.end());
}

std::vector<uint32_t> Model::muse_draft_block(uint32_t anchorTok, uint32_t K, bool adaptive,
                                              Dflash2Lattice *outLattice) {
  if (!dflash2_) throw sq::Error("dflash2 not initialized");
  const uint32_t cKeep = musePendingCompactKeep_;
  const uint32_t cPos = musePendingCompactPos_;
  musePendingCompactKeep_ = 0u;
  const uint32_t pT = musePendingDflashT_;
  const uint32_t pPos = musePendingDflashPos_;
  musePendingDflashT_ = 0u;
  std::function<void()> preFn;
  if (cKeep > 0u) {
    preFn = [this, cPos, cKeep]() { muse_record_compact(cPos, cKeep); };
  }
  return dflash2_->draft_block(
      anchorTok, [this](uint32_t tok, float *dst) { embed_token(tok, dst); }, pos_, K, adaptive, outLattice,
      pT, pPos, pT ? specTaps_.address : 0ull, preFn);
}

void Model::dflash2_draft_lattice(uint32_t anchorTok, uint32_t K, Dflash2Lattice &out, bool adaptive) {
  muse_draft_block(anchorTok, K, adaptive, &out);
}

} // namespace eng
