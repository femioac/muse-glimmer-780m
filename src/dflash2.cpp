// DFlash-2 5-layer bidirectional diffusion block drafter on pure Vulkan RDNA3.
#include "dflash2.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace eng {

namespace {
using json = nlohmann::json;

struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct QuantWidePush { uint64_t x, signs, scaleIn, out; uint32_t K, xStride, outStride; };
struct QuantFq4Push { uint64_t x, out; uint32_t K, xStride, outStride; };
struct GemvFq4Push { uint64_t w, scaleOff, a8, out; uint32_t K, rows, rowBase, a8Stride, outStride; };
struct GemmShi4M16Push { uint64_t w, corr, a8, scaleOut, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmFq4Push { uint64_t w, scaleOff, a8, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmI8M16Push { uint64_t w, a8, scaleOut, y; uint32_t K, rows, rowBase, T, ldy, yCol; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct CombinePush { uint64_t x, y, wts; uint32_t n, K; };
struct ConvPush { uint64_t x, dyn, base, out; uint32_t H, T, nGroups, groupSize, side; };
struct ConvResNormPush { uint64_t x, tmp, dyn, base, wNext, xn; uint32_t H, nGroups, groupSize, side; float eps; };
struct PrepKvPush { uint64_t x, qNorm, kNorm, qOut, kOut, vOut; uint32_t nh, nkv, pos0, strideOut, xStride, T; float eps, theta; };
struct DflashAttnPush { uint64_t q, kCache, vCache, kBlk, vBlk, part, out; uint32_t nh, nkv, pos0, ctxLen, swa, T, chunks; };
struct MergePush { uint64_t part, gate, out; uint32_t nh, T, chunks, gateStride, gateOff; };
struct Bf16BPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
struct SoftcapPush { uint64_t logits; uint32_t total; float scale, invCap, cap; };
struct SelectorPush { uint64_t logits, partVal, partIdx, candIdx, candVal, gate, prevCb, nextCb, scores; uint32_t vocab, numWg, rank, anchorTok; };

constexpr uint32_t Rec4k = 4608;
constexpr uint32_t Rec6k = 7168;
constexpr uint32_t Rec20k = 20480;
constexpr uint32_t Rec33k = 33792;
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t CtxChunk = 128;
constexpr uint32_t TopkWg = 64;

struct Cursor {
  const uint8_t *p, *end;
  template <class T> T get() {
    if (p + sizeof(T) > end) throw sq::Error("truncated DFlash2 GGUF");
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string str() {
    auto n = get<uint64_t>();
    if (p + n > end) throw sq::Error("truncated DFlash2 GGUF string");
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  }
  void skip_value(uint32_t kind) {
    static const int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (kind == 8) str();
    else if (kind == 9) {
      auto sub = get<uint32_t>();
      auto n = get<uint64_t>();
      for (uint64_t i = 0; i < n; ++i) skip_value(sub);
    } else if (kind < 13) p += sizes[kind];
    else throw sq::Error("unknown GGUF value type");
  }
};

uint64_t dtype_bytes(const std::string &dt) {
  if (dt == "f32" || dt == "u32") return 4;
  if (dt == "bf16") return 2;
  if (dt == "i8") return 1;
  throw sq::Error("unsupported DFlash2 dtype: " + dt);
}

uint32_t a8_stride_for(uint32_t K) {
  if (K == 4096) return Rec4k;
  if (K == 6656) return Rec6k;
  if (K == 19968) return Rec20k;
  if (K == 33280) return Rec33k;
  throw sq::Error("unsupported DFlash2 K: " + std::to_string(K));
}
} // namespace

Dflash2Engine::Dflash2Engine(const std::filesystem::path &ggufPath, const std::filesystem::path &spvDir,
                             vk::Gpu &gpu, uint64_t targetLmCoreAddr, uint64_t targetLmScaleAddr,
                             bool targetLmIsFq4, float targetLogitScale, float targetLogitSoftcap,
                             uint32_t maxPrefillChunk, bool verbose)
    : gpu_(gpu), targetLmCoreAddr_(targetLmCoreAddr), targetLmScaleAddr_(targetLmScaleAddr),
      targetLmIsFq4_(targetLmIsFq4), targetLogitScale_(targetLogitScale),
      targetLogitSoftcap_(targetLogitSoftcap) {
  int fd = ::open(ggufPath.c_str(), O_RDONLY);
  if (fd < 0) throw sq::Error("cannot open DFlash2 draft: " + ggufPath.string());
  struct stat st {};
  fstat(fd, &st);
  std::size_t fsz = std::size_t(st.st_size);
  void *mapped = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) { ::close(fd); throw sq::Error("mmap failed: " + ggufPath.string()); }
  const uint8_t *base = static_cast<const uint8_t *>(mapped);
  struct Unmap {
    void *m; std::size_t sz; int fd;
    ~Unmap() { if (m && m != MAP_FAILED) munmap(m, sz); if (fd >= 0) ::close(fd); }
  } guard{mapped, fsz, fd};

  Cursor cur{base, base + fsz};
  if (std::memcmp(cur.p, "GGUF", 4) != 0) throw sq::Error("not a GGUF file: " + ggufPath.string());
  cur.p += 4;
  if (cur.get<uint32_t>() != 3) throw sq::Error("DFlash2 GGUF version must be 3");
  uint64_t nt = cur.get<uint64_t>(), nf = cur.get<uint64_t>();
  std::string schema, profile, mapJson;
  for (uint64_t i = 0; i < nf; ++i) {
    std::string k = cur.str();
    uint32_t kind = cur.get<uint32_t>();
    if (kind == 8 && (k == "shifter.schema" || k == "shifter.profile" || k == "shifter.dflash2_map")) {
      std::string v = cur.str();
      if (k == "shifter.schema") schema = std::move(v);
      else if (k == "shifter.profile") profile = std::move(v);
      else mapJson = std::move(v);
    } else cur.skip_value(kind);
  }
  if (schema != "shifter-ggml-0.1" || profile != "muse-dflash2-0.1" || mapJson.empty())
    throw sq::Error("unsupported DFlash2 metadata in " + ggufPath.string());

  std::map<std::string, uint64_t> table;
  for (uint64_t i = 0; i < nt; ++i) {
    std::string name = cur.str();
    uint32_t rank = cur.get<uint32_t>();
    for (uint32_t r = 0; r < rank; ++r) cur.get<uint64_t>();
    cur.get<uint32_t>();
    table[name] = cur.get<uint64_t>();
  }
  uint64_t dataStart = (uint64_t(cur.p - base) + 31ull) & ~31ull;

  json dm = json::parse(mapJson);
  const json &jc = dm["config"];
  cfg_.hidden = jc["hidden_size"];
  cfg_.intermediate = jc["intermediate_size"];
  cfg_.layers = jc["num_hidden_layers"];
  cfg_.heads = jc["num_attention_heads"];
  cfg_.kvHeads = jc["num_key_value_heads"];
  cfg_.headDim = jc["head_dim"];
  cfg_.blockSize = jc["block_size"];
  cfg_.maskTokenId = jc["mask_token_id"];
  cfg_.swaWindow = jc["sliding_window"];
  cfg_.convKernel = jc["conv_kernel_size"];
  cfg_.convGroupSize = jc["conv_group_size"];
  cfg_.selectorRank = jc["selector_rank"];
  cfg_.selectorTopK = jc["selector_top_k"];
  cfg_.vocab = jc["vocab_size"];
  cfg_.eps = jc["rms_norm_eps"].get<float>();
  cfg_.ropeTheta = jc["rope_theta"].get<float>();
  // DFlash-2 config omits output_multiplier/softcap; raw shared lm_head logits match training!
  cfg_.logitScale = 1.0f;
  cfg_.logitSoftcap = 0.0f;
  if (const char *ev = std::getenv("ENGINE_DFLASH_TARGET_LOGITS"); ev && ev[0] == '1') {
    cfg_.logitScale = targetLogitScale;
    cfg_.logitSoftcap = targetLogitSoftcap;
  }
  for (auto &id : jc["target_layer_ids"]) cfg_.targetLayerIds.push_back(id.get<uint32_t>());

  for (auto &[wn, wi] : dm["weights"].items()) {
    WeightInfo info;
    info.codec = wi["codec"].get<std::string>();
    info.N = wi["shape"][0].get<uint32_t>();
    info.K = wi["shape"][1].get<uint32_t>();
    info.core = wi["core"].get<std::string>();
    info.scaleOut = wi["scale_out"].get<std::string>();
    if (wi.contains("corr")) info.corr = wi["corr"].get<std::string>();
    if (wi.contains("scale_in")) info.scaleIn = wi["scale_in"].get<std::string>();
    if (wi.contains("signs")) info.signs = wi["signs"].get<std::string>();
    winfo_[wn] = std::move(info);
  }

  struct TInfo { uint64_t off = 0, bytes = 0; };
  std::map<std::string, TInfo> entries;
  std::vector<std::string> names;
  for (auto &[name, info] : dm["tensors"].items()) {
    auto it = table.find(name);
    if (it == table.end()) throw sq::Error("missing DFlash2 tensor: " + name);
    uint64_t ne = 1;
    for (auto &d : info["shape"]) ne *= d.get<uint64_t>();
    uint64_t bytes = ne * dtype_bytes(info["dtype"].get<std::string>());
    uint64_t off = dataStart + it->second;
    if (off + bytes > fsz) throw sq::Error("DFlash2 tensor OOB: " + name);
    entries[name] = {off, bytes};
    names.push_back(name);
  }
  std::stable_sort(names.begin(), names.end(),
                   [&](const std::string &a, const std::string &b) { return entries[a].bytes > entries[b].bytes; });

  const uint64_t arenaCap = 1ull << 30;
  std::vector<uint64_t> used;
  for (auto &n : names) {
    uint64_t sz = (entries[n].bytes + 64ull + 255ull) & ~255ull;
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > arenaCap) ++a;
    if (a == used.size()) used.push_back(0);
    placed_[n] = {a, used[a], entries[n].bytes};
    used[a] += sz;
  }
  for (std::size_t a = 0; a < used.size(); ++a) arenas_.push_back(gpu_.alloc(used[a], "dflash2 weights"));
  for (auto &n : names) {
    const auto &pl = placed_[n];
    gpu_.upload_stage(arenas_[pl.arena], pl.off, base + entries[n].off, pl.size);
  }
  gpu_.upload_flush();
  ::posix_fadvise(fd, 0, off_t(fsz), POSIX_FADV_DONTNEED);

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spvDir / (std::string(name) + ".spv"), push, std::move(spec));
  };
  pipe_["quant_4096"] = mk("quant", sizeof(QuantPush), {4096u / 16u, 0u, 0u, 512u, 4u});
  pipe_["quant_6656"] = mk("quant", sizeof(QuantPush), {6656u / 16u, 0u, 0u, 512u, 4u});
  pipe_["quant_swiglu_19968"] = mk("muse_quant_wide", sizeof(QuantWidePush), {3u, 1u, 0u});
  pipe_["quant_33280"] = mk("muse_quant_wide", sizeof(QuantWidePush), {5u, 0u, 0u});
  pipe_["quant_fq4_4096"] = mk("quant_fq4", sizeof(QuantFq4Push), {256u, 1u, 0u, 0u});
  pipe_["quant_fq4_6656"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 1u, 0u, 0u});
  pipe_["quant_fq4_swiglu_19968"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 3u, 1u, 0u});
  pipe_["quant_fq4_33280"] = mk("quant_fq4", sizeof(QuantFq4Push), {416u, 5u, 0u, 0u});

  pipe_["gemv_fq4"] = mk("gemv_fq4", sizeof(GemvFq4Push));
  pipe_["shi4_m16_4096"] = mk("gemm_shi4_m16_k256", sizeof(GemmShi4M16Push), {0u, Rec4k});
  pipe_["shi4_m16_6656"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {0u, Rec6k});
  pipe_["shi4_m16_19968"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {0u, Rec20k});
  pipe_["shi4_m16_33280"] = mk("gemm_shi4_m16", sizeof(GemmShi4M16Push), {0u, Rec33k});
  pipe_["shi4_m128_6656"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u, Rec6k});
  pipe_["shi4_m128_33280"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u, Rec33k});
  pipe_["fq4_m16_4096"] = mk("gemm_fq4_m16_k256", sizeof(GemmFq4Push), {0u, Rec4k});
  pipe_["fq4_m16_6656"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {0u, Rec6k});
  pipe_["fq4_m16_19968"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {0u, Rec20k});
  pipe_["fq4_m16_33280"] = mk("gemm_fq4_m16", sizeof(GemmFq4Push), {0u, Rec33k});
  pipe_["fq4_m64_6656"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {0u, Rec6k});
  pipe_["fq4_m64_33280"] = mk("gemm_fq4_m64", sizeof(GemmFq4Push), {0u, Rec33k});
  pipe_["i8_m16_6656"] = mk("gemm_i8_m16", sizeof(GemmI8M16Push), {0u, Rec6k});

  pipe_["rmsnorm_f32"] = mk("rmsnorm", sizeof(NormPush), {1u, 0u, 0u});
  pipe_["combine"] = mk("combine", sizeof(CombinePush));
  pipe_["dflash2_conv"] = mk("dflash2_conv", sizeof(ConvPush));
  pipe_["dflash2_conv_res_norm"] = mk("dflash2_conv_res_norm", sizeof(ConvResNormPush));
  pipe_["prep_kv_blk"] = mk("dspark_prep_kv", sizeof(PrepKvPush), {0u, 0u});
  pipe_["prep_kv_ctx"] = mk("dspark_prep_kv", sizeof(PrepKvPush), {1u, 1u});
  pipe_["dflash2_attn"] = mk("dflash2_attn", sizeof(DflashAttnPush));
  pipe_["attn_merge"] = mk("muse_attn_merge", sizeof(MergePush), {0u, 1u});
  pipe_["bf16_b16"] = mk("gemv_bf16_b", sizeof(Bf16BPush), {8u});
  pipe_["softcap"] = mk("muse_softcap", sizeof(SoftcapPush));
  pipe_["sel_p1"] = mk("dflash2_selector", sizeof(SelectorPush), {0u});
  pipe_["sel_p2"] = mk("dflash2_selector", sizeof(SelectorPush), {1u});
  pipe_["sel_score"] = mk("dflash2_selector", sizeof(SelectorPush), {2u});

  // Fixed SWA-2048 ring KV cache: 5 layers * 2 (K,V) * 8 kvHeads * 2048 * 128 * 2 B = 40 MiB!
  const uint64_t kvLayerBytes = 2ull * cfg_.kvHeads * cfg_.swaWindow * cfg_.headDim * 2ull;
  kvCache_ = gpu_.alloc(cfg_.layers * kvLayerBytes, "dflash2 swa kv");

  const uint32_t nTaps = num_taps();
  const uint64_t tapStride = uint64_t(nTaps) * cfg_.hidden;
  stepTaps_ = gpu_.alloc(uint64_t(cfg_.blockSize) * tapStride * 4ull, "dflash2 step taps");
  prefillTaps_ = gpu_.alloc(uint64_t(std::max(maxPrefillChunk, cfg_.blockSize)) * tapStride * 4ull, "dflash2 prefill taps");

  // Scratch workspace
  uint64_t at = 0;
  auto reg = [&](const char *n, uint64_t bytes) {
    woff_[n] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  const uint32_t B = cfg_.blockSize;
  const uint32_t H = cfg_.hidden, F = cfg_.intermediate;
  const uint32_t maxChunks = (cfg_.swaWindow + B + AttnChunk - 1u) / AttnChunk;
  reg("x", uint64_t(B) * H * 4);
  reg("xn", uint64_t(B) * H * 4);
  reg("xc", uint64_t(B) * H * 4);
  reg("tmp", uint64_t(B) * H * 4);
  reg("dyn", uint64_t(B) * (2u * cfg_.convKernel * (H / cfg_.convGroupSize)) * 4);
  reg("qkv", uint64_t(std::max(B, CtxChunk)) * (cfg_.heads + 2u * cfg_.kvHeads) * cfg_.headDim * 4);
  reg("q", uint64_t(B) * cfg_.heads * cfg_.headDim * 2);
  reg("kblk", uint64_t(cfg_.kvHeads) * B * cfg_.headDim * 2);
  reg("vblk", uint64_t(cfg_.kvHeads) * B * cfg_.headDim * 2);
  reg("part", uint64_t(maxChunks) * B * cfg_.heads * 130ull * 4);
  reg("attn_o", uint64_t(B) * cfg_.heads * cfg_.headDim * 4);
  reg("gu", uint64_t(B) * 2ull * F * 4);
  reg("a8", uint64_t(std::max<uint32_t>(B, CtxChunk)) * Rec33k);
  reg("inp_g", uint64_t(CtxChunk) * H * 4);
  reg("logits", uint64_t(B) * cfg_.vocab * 4);
  reg("gate", uint64_t(B) * cfg_.selectorRank * 4);
  reg("partVal", uint64_t(B) * TopkWg * cfg_.selectorTopK * 4);
  reg("partIdx", uint64_t(B) * TopkWg * cfg_.selectorTopK * 4);
  reg("candIdx", uint64_t(B) * cfg_.selectorTopK * 4);
  reg("candVal", uint64_t(B) * cfg_.selectorTopK * 4);
  reg("scores", uint64_t(B) * cfg_.selectorTopK * cfg_.selectorTopK * 4);
  work_ = gpu_.alloc(at, "dflash2 work");

  uint64_t embBytes = uint64_t(B) * H * 4;
  ioCandIdxOff_ = (embBytes + 255ull) & ~255ull;
  uint64_t candBytes = uint64_t(B) * cfg_.selectorTopK * 4;
  ioScoresOff_ = (ioCandIdxOff_ + candBytes + 255ull) & ~255ull;
  uint64_t scoresBytes = uint64_t(B) * cfg_.selectorTopK * cfg_.selectorTopK * 4;
  hostIo_ = gpu_.alloc_host(ioScoresOff_ + scoresBytes + 256ull, "dflash2 io");

  if (verbose)
    std::fprintf(stderr, "dflash2: %u layers, block=%u, swa=%u (kv %.1f MiB, work %.1f MiB)\n",
                 cfg_.layers, cfg_.blockSize, cfg_.swaWindow,
                 kvCache_.size / 1048576.0, work_.size / 1048576.0);
}

Dflash2Engine::~Dflash2Engine() {
  gpu_.free(hostIo_);
  gpu_.free(work_);
  gpu_.free(prefillTaps_);
  gpu_.free(stepTaps_);
  gpu_.free(kvCache_);
  for (auto &a : arenas_) gpu_.free(a);
}

uint64_t Dflash2Engine::addr(const std::string &name) const {
  const auto &pl = placed_.at(name);
  return arenas_[pl.arena].address + pl.off;
}

void Dflash2Engine::stamp(const char *what) {
  if (!timing_) return;
  gpu_.write_ts(uint32_t(stamps_.size()));
  stamps_.push_back(what);
}

void Dflash2Engine::linear_fq4(uint64_t wAddr, uint64_t soAddr, uint32_t K, uint32_t N, uint64_t inAddr,
                               uint32_t T, uint64_t outAddr, uint32_t rowBase, bool swiglu,
                               const char *stage, bool prequant) {
  const uint32_t stride = a8_stride_for(K);
  const uint64_t a8 = work_.address + woff_["a8"];
  if (!prequant) {
    QuantFq4Push qp{inAddr, a8, K, swiglu ? (2u * K) : K, stride};
    const char *qname = (K == 4096u) ? "quant_fq4_4096"
                      : (K == 6656u) ? "quant_fq4_6656"
                      : (K == 19968u) ? "quant_fq4_swiglu_19968"
                      : "quant_fq4_33280";
    gpu_.dispatch(pipe_.at(qname), qp, T);
    gpu_.barrier();
  }
  if (T == 1u) {
    GemvFq4Push gp{wAddr, soAddr, a8, outAddr, K, N, rowBase, stride, N};
    gpu_.dispatch(pipe_.at("gemv_fq4"), gp, (N + 3u) / 4u);
  } else if (T <= 16u) {
    GemmFq4Push gp{wAddr, soAddr, a8, outAddr, K, N, rowBase, T, N, 0u};
    const char *pname = (K == 4096u) ? "fq4_m16_4096"
                      : (K == 6656u) ? "fq4_m16_6656"
                      : (K == 19968u) ? "fq4_m16_19968"
                      : "fq4_m16_33280";
    const uint32_t tn = (K == 4096u) ? 32u : 64u;
    gpu_.dispatch(pipe_.at(pname), gp, (N + tn - 1u) / tn, 1u);
  } else {
    GemmFq4Push gp{wAddr, soAddr, a8, outAddr, K, N, rowBase, T, N, 0u};
    gpu_.dispatch(pipe_.at(K == 33280u ? "fq4_m64_33280" : "fq4_m64_6656"), gp,
                  (N + 127u) / 128u, (T + 63u) / 64u);
  }
  gpu_.barrier();
  if (stage) stamp(stage);
}

void Dflash2Engine::linear_shi4(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t outAddr,
                                uint32_t rowBase, uint32_t rows, bool swiglu, const char *stage) {
  const auto &w = winfo_.at(wname);
  const uint32_t K = w.K;
  const uint32_t N = rows ? rows : w.N;
  if (w.codec == "fq4-g256-v1") {
    linear_fq4(addr(w.core), addr(w.scaleOut), K, N, inAddr, T, outAddr, rowBase, swiglu, stage);
    return;
  }
  const uint32_t stride = a8_stride_for(K);
  const uint64_t a8 = work_.address + woff_["a8"];
  if (K == 19968u) {
    QuantWidePush qp{inAddr, addr(w.signs), addr(w.scaleIn), a8, K, swiglu ? (2u * K) : K, stride};
    gpu_.dispatch(pipe_.at("quant_swiglu_19968"), qp, T);
  } else if (K == 33280u) {
    QuantWidePush qp{inAddr, addr(w.signs), addr(w.scaleIn), a8, K, K, stride};
    gpu_.dispatch(pipe_.at("quant_33280"), qp, T);
  } else {
    QuantPush qp{inAddr, addr(w.signs), addr(w.scaleIn), 0, 0, 0, a8, K, K, 0, 0, stride, 0.f, 0.f};
    gpu_.dispatch(pipe_.at(K == 4096u ? "quant_4096" : "quant_6656"), qp, T);
  }
  gpu_.barrier();
  if (T <= 16u) {
    GemmShi4M16Push gp{addr(w.core), addr(w.corr), a8, addr(w.scaleOut), outAddr, K, N, rowBase, T, N, 0u};
    const char *pname = (K == 4096u) ? "shi4_m16_4096" : (K == 6656u) ? "shi4_m16_6656" : (K == 19968u) ? "shi4_m16_19968" : "shi4_m16_33280";
    const uint32_t tn = (K == 4096u) ? 32u : 64u;
    gpu_.dispatch(pipe_.at(pname), gp, (N + tn - 1u) / tn, 1u);
  } else {
    GemmPush gp{addr(w.core), a8, addr(w.scaleOut), outAddr, 0, 0, addr(w.corr), 0, K, N, N, rowBase, T, N, 0, 0, 0};
    gpu_.dispatch(pipe_.at(K == 33280u ? "shi4_m128_33280" : "shi4_m128_6656"), gp, (N + 127u) / 128u, (T + 127u) / 128u);
  }
  gpu_.barrier();
  if (stage) stamp(stage);
}

void Dflash2Engine::linear_i8(uint64_t wAddr, uint64_t soAddr, uint32_t K, uint32_t N, uint64_t inAddr,
                              uint32_t T, uint64_t outAddr, const char *stage) {
  const uint32_t stride = a8_stride_for(K);
  const uint64_t a8 = work_.address + woff_["a8"];
  QuantPush qp{inAddr, 0, 0, 0, 0, 0, a8, K, K, 0, 0, stride, 0.f, 0.f};
  gpu_.dispatch(pipe_.at("quant_6656"), qp, T);
  gpu_.barrier();
  GemmI8M16Push gp{wAddr, a8, soAddr, outAddr, K, N, 0u, T, N, 0u};
  gpu_.dispatch(pipe_.at("i8_m16_6656"), gp, (N + 63u) / 64u, (T + 15u) / 16u);
  gpu_.barrier();
  if (stage) stamp(stage);
}

void Dflash2Engine::store_context_kv(uint32_t T, uint32_t pos0, uint64_t tapAddr, bool submitNow) {
  if (T == 0u) return;
  const uint32_t H = cfg_.hidden;
  const uint64_t tapStrideBytes = uint64_t(num_taps()) * H * 4ull;
  const uint64_t kvLayerBytes = 2ull * cfg_.kvHeads * cfg_.swaWindow * cfg_.headDim * 2ull;
  const uint64_t kvHalfBytes = kvLayerBytes / 2ull;
  const uint32_t kvDim = cfg_.kvHeads * cfg_.headDim;
  const uint32_t qDim = cfg_.heads * cfg_.headDim;

  for (uint32_t off = 0u; off < T; off += CtxChunk) {
    uint32_t tn = std::min(CtxChunk, T - off);
    if (submitNow) gpu_.begin();
    // 1. fc [6656, 33280] -> inp_g [tn, 6656]
    linear_shi4("fc", tapAddr + uint64_t(off) * tapStrideBytes, tn, work_.address + woff_["inp_g"]);
    // 2. hidden_norm -> inp_g in-place
    NormPush np{work_.address + woff_["inp_g"], addr("hidden_norm"), work_.address + woff_["inp_g"], 0, H, 0, cfg_.eps};
    gpu_.dispatch(pipe_["rmsnorm_f32"], np, tn);
    gpu_.barrier();
    // 3. Per-layer KV projection (rows [qDim .. qDim + 2*kvDim) of qkv_proj) + K-norm + RoPE -> SWA ring KV
    const bool shareFq4Quant = (cfg_.layers > 0u && winfo_.at("layers.0.qkv_proj").codec == "fq4-g256-v1");
    if (shareFq4Quant) {
      QuantFq4Push qp{work_.address + woff_["inp_g"], work_.address + woff_["a8"], H, H, a8_stride_for(H)};
      gpu_.dispatch(pipe_.at("quant_fq4_6656"), qp, tn);
      gpu_.barrier();
    }
    for (uint32_t l = 0u; l < cfg_.layers; ++l) {
      std::string lp = "layers." + std::to_string(l) + ".";
      if (shareFq4Quant) {
        const auto &w = winfo_.at(lp + "qkv_proj");
        linear_fq4(addr(w.core), addr(w.scaleOut), w.K, 2u * kvDim, work_.address + woff_["inp_g"], tn,
                   work_.address + woff_["qkv"], qDim, false, nullptr, true);
      } else {
        linear_shi4(lp + "qkv_proj", work_.address + woff_["inp_g"], tn, work_.address + woff_["qkv"],
                    qDim, 2u * kvDim);
      }
      uint64_t kc = kvCache_.address + uint64_t(l) * kvLayerBytes;
      uint64_t vc = kc + kvHalfBytes;
      PrepKvPush pp{work_.address + woff_["qkv"], 0, addr(lp + "k_norm"), 0, kc, vc,
                    cfg_.heads, cfg_.kvHeads, pos0 + off, cfg_.swaWindow, 2u * kvDim, tn,
                    cfg_.eps, cfg_.ropeTheta};
      gpu_.dispatch(pipe_["prep_kv_ctx"], pp, cfg_.kvHeads, tn);
      gpu_.barrier();
    }
    if (submitNow) gpu_.submit_wait();
  }
}

void Dflash2Engine::record_snapshot_kv(const vk::Buffer &dst) const {
  gpu_.copy(kvCache_, 0, dst, 0, kvCache_.size);
}

void Dflash2Engine::record_restore_kv(const vk::Buffer &src) {
  gpu_.copy(src, 0, kvCache_, 0, kvCache_.size);
}

std::vector<uint32_t> Dflash2Engine::draft_block(uint32_t anchorTok,
                                                 const std::function<void(uint32_t, float *)> &embedRawFn,
                                                 uint32_t pos0, uint32_t K, bool /*adaptive*/,
                                                 Dflash2Lattice *outLattice,
                                                 uint32_t pendingCtxT, uint32_t pendingCtxPos0,
                                                 uint64_t pendingCtxTapAddr,
                                                 const std::function<void()> &preCtxFn) {
  K = std::min(K, cfg_.blockSize - 1u);
  const uint32_t T = 1u + K;
  const uint32_t H = cfg_.hidden;
  const uint32_t qDim = cfg_.heads * cfg_.headDim;
  const uint32_t kvDim = cfg_.kvHeads * cfg_.headDim;
  const uint32_t qkvDim = qDim + 2u * kvDim;
  const uint32_t nGroups = H / cfg_.convGroupSize;
  const uint64_t kvLayerBytes = 2ull * cfg_.kvHeads * cfg_.swaWindow * cfg_.headDim * 2ull;
  const uint64_t kvHalfBytes = kvLayerBytes / 2ull;

  // Build noise-block input embeddings on host: [anchor, mask, mask, ...] (raw target embeddings, no embd_norm).
  float *hEmb = static_cast<float *>(hostIo_.map);
  embedRawFn(anchorTok, hEmb);
  embedRawFn(cfg_.maskTokenId, hEmb + H);
  if (const char *ev = std::getenv("ENGINE_DFLASH_EMBD_NORM"); ev && ev[0] == '1') {
    auto normRow = [&](float *v) {
      double ss = 0.0;
      for (uint32_t i = 0; i < H; ++i) ss += double(v[i]) * v[i];
      float inv = 1.0f / std::sqrt(float(ss / double(H)) + cfg_.eps);
      for (uint32_t i = 0; i < H; ++i) v[i] *= inv;
    };
    normRow(hEmb);
    normRow(hEmb + H);
  }
  for (uint32_t t = 2u; t < T; ++t) std::memcpy(hEmb + uint64_t(t) * H, hEmb + H, H * 4ull);

  stamps_.clear();
  gpu_.begin();
  stamp("start");
  if (preCtxFn) {
    preCtxFn();
    gpu_.barrier();
  }
  if (pendingCtxT > 0u) {
    store_context_kv(pendingCtxT, pendingCtxPos0, pendingCtxTapAddr, false);
    stamp("df.ctx");
  }
  gpu_.copy(hostIo_, 0, work_, woff_["x"], uint64_t(T) * H * 4ull);
  gpu_.barrier();

  auto W = [&](const char *n) { return work_.address + woff_[n]; };
  const uint32_t ctxLen = std::min(pos0, cfg_.swaWindow);
  const uint32_t totalKeys = ctxLen + T;
  const uint32_t chunks = (totalKeys + AttnChunk - 1u) / AttnChunk;

  // Pre-attn norm for layer 0 (subsequent norms are fused into dflash2_conv_res_norm).
  NormPush np0{W("x"), addr("layers.0.input_layernorm"), W("xn"), 0, H, 0, cfg_.eps};
  gpu_.dispatch(pipe_["rmsnorm_f32"], np0, T);
  gpu_.barrier();

  for (uint32_t l = 0u; l < cfg_.layers; ++l) {
    std::string lp = "layers." + std::to_string(l) + ".";

    // Dynamic attn conv (side 0 = input)
    const auto &acp = winfo_.at(lp + "attn_conv_proj");
    linear_i8(addr(acp.core), addr(acp.scaleOut), acp.K, acp.N, W("xn"), T, W("dyn"), "df.conv_p");
    ConvPush cp0{W("xn"), W("dyn"), addr(lp + "attn_conv_base"), W("xc"), H, T, nGroups, cfg_.convGroupSize, 0u};
    gpu_.dispatch(pipe_["dflash2_conv"], cp0, (H + 255u) / 256u, T);
    gpu_.barrier();

    // QKV projection + prep_kv_blk
    linear_shi4(lp + "qkv_proj", W("xc"), T, W("qkv"), 0, 0, false, "df.qkv");
    PrepKvPush pp{W("qkv"), addr(lp + "q_norm"), addr(lp + "k_norm"), W("q"), W("kblk"), W("vblk"),
                  cfg_.heads, cfg_.kvHeads, pos0, T, qkvDim, T, cfg_.eps, cfg_.ropeTheta};
    gpu_.dispatch(pipe_["prep_kv_blk"], pp, cfg_.heads + cfg_.kvHeads, T);
    gpu_.barrier();

    // Bidirectional SWA attention over [ctxLen, T]
    uint64_t kc = kvCache_.address + uint64_t(l) * kvLayerBytes;
    uint64_t vc = kc + kvHalfBytes;
    DflashAttnPush ap{W("q"), kc, vc, W("kblk"), W("vblk"), W("part"), W("attn_o"),
                      cfg_.heads, cfg_.kvHeads, pos0, ctxLen, cfg_.swaWindow, T, chunks};
    gpu_.dispatch(pipe_["dflash2_attn"], ap, cfg_.kvHeads * 2u, chunks);
    gpu_.barrier();
    if (chunks > 1u) {
      MergePush mp{W("part"), 0, W("attn_o"), cfg_.heads, T, chunks, 0, 0};
      gpu_.dispatch(pipe_["attn_merge"], mp, cfg_.heads, T);
      gpu_.barrier();
    }
    stamp("df.attn");

    // Fused o_proj -> dynamic attn conv (side 1) + residual add + post_attention_layernorm
    linear_shi4(lp + "o_proj", W("attn_o"), T, W("tmp"), 0, 0, false, "df.o");
    ConvResNormPush crn0{W("x"), W("tmp"), W("dyn"), addr(lp + "attn_conv_base"),
                         addr(lp + "post_attention_layernorm"), W("xn"),
                         H, nGroups, cfg_.convGroupSize, 1u, cfg_.eps};
    gpu_.dispatch(pipe_["dflash2_conv_res_norm"], crn0, T);
    gpu_.barrier();

    // Dynamic ffn conv (side 0)
    const auto &fcp = winfo_.at(lp + "ffn_conv_proj");
    linear_i8(addr(fcp.core), addr(fcp.scaleOut), fcp.K, fcp.N, W("xn"), T, W("dyn"), "df.fconv_p");
    ConvPush cp2{W("xn"), W("dyn"), addr(lp + "ffn_conv_base"), W("xc"), H, T, nGroups, cfg_.convGroupSize, 0u};
    gpu_.dispatch(pipe_["dflash2_conv"], cp2, (H + 255u) / 256u, T);
    gpu_.barrier();

    // SwiGLU MLP + fused dynamic ffn conv (side 1) + residual add + next layer/final norm
    linear_shi4(lp + "gate_up_proj", W("xc"), T, W("gu"), 0, 0, false, "df.mlp_gu");
    linear_shi4(lp + "down_proj", W("gu"), T, W("tmp"), 0, 0, true, "df.mlp_dn");
    const uint64_t nextNormW = (l + 1u < cfg_.layers)
                                   ? addr("layers." + std::to_string(l + 1u) + ".input_layernorm")
                                   : addr("norm");
    ConvResNormPush crn1{W("x"), W("tmp"), W("dyn"), addr(lp + "ffn_conv_base"),
                         nextNormW, W("xn"),
                         H, nGroups, cfg_.convGroupSize, 1u, cfg_.eps};
    gpu_.dispatch(pipe_["dflash2_conv_res_norm"], crn1, T);
    gpu_.barrier();
  }

  // Skip anchor row t=0: dflash2_selector only reads logits[1..K] (saves 808 KB DRAM writes).
  if (targetLmIsFq4_)
    linear_fq4(targetLmCoreAddr_, targetLmScaleAddr_, H, cfg_.vocab,
               W("xn") + uint64_t(H) * 4ull, K, W("logits") + uint64_t(cfg_.vocab) * 4ull,
               0u, false, "df.head");
  else
    linear_i8(targetLmCoreAddr_, targetLmScaleAddr_, H, cfg_.vocab,
              W("xn") + uint64_t(H) * 4ull, K, W("logits") + uint64_t(cfg_.vocab) * 4ull, "df.head");
  if (cfg_.logitScale != 1.0f || cfg_.logitSoftcap > 0.0f) {
    uint32_t total = T * cfg_.vocab;
    SoftcapPush sp{W("logits"), total, cfg_.logitScale, cfg_.logitSoftcap > 0.f ? (1.f / cfg_.logitSoftcap) : 0.f, cfg_.logitSoftcap};
    gpu_.dispatch(pipe_["softcap"], sp, (total + 1023u) / 1024u);
    gpu_.barrier();
  }

  // Selector gate: [T, 256] = selector_hidden [256, 6656] @ xn [T, 6656]
  // Run in chunks of <= 8 tokens through gemv_bf16_b (BT=8)
  for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
    uint32_t bt = std::min(8u, T - t0);
    // Pad tail by repeating last valid token? Safer: bf16_b reads bt slots up to 8; since W("xn") has >= 16 rows
    // and W("gate") has >= 16 rows, dispatching with BT=8 for t0=0 and t0=8 is always in-bounds when T <= 16!
    (void)bt;
    Bf16BPush bp{addr("selector_hidden"), W("xn") + uint64_t(t0) * H * 4ull,
                 W("gate") + uint64_t(t0) * cfg_.selectorRank * 4ull, 0,
                 H, H, H, cfg_.selectorRank, cfg_.selectorRank};
    gpu_.dispatch(pipe_["bf16_b16"], bp, (cfg_.selectorRank + 3u) / 4u);
  }
  gpu_.barrier();

  // Selector Top-K + pairwise lattice scoring
  SelectorPush selP{W("logits"), W("partVal"), W("partIdx"), W("candIdx"), W("candVal"),
                    W("gate"), addr("selector_prev"), addr("selector_next"), W("scores"),
                    cfg_.vocab, TopkWg, cfg_.selectorRank, anchorTok};
  gpu_.dispatch(pipe_["sel_p1"], selP, TopkWg, K);
  gpu_.barrier();
  gpu_.dispatch(pipe_["sel_p2"], selP, 1u, K);
  gpu_.barrier();
  gpu_.dispatch(pipe_["sel_score"], selP, cfg_.selectorTopK, K);
  gpu_.barrier();
  stamp("df.sel");

  gpu_.copy(work_, woff_["candIdx"], hostIo_, ioCandIdxOff_, uint64_t(K) * cfg_.selectorTopK * 4ull);
  gpu_.copy(work_, woff_["scores"], hostIo_, ioScoresOff_, uint64_t(K) * cfg_.selectorTopK * cfg_.selectorTopK * 4ull);
  gpu_.submit_wait();

  if (timing_) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    lastTiming_.clear();
    for (std::size_t i = 1; i < stamps_.size() && i < ts.size(); ++i)
      lastTiming_[stamps_[i]] += (ts[i] - ts[i - 1]) * 1e-6;
  }

  // Greedy lattice walk on CPU (matches llama.cpp common_speculative_impl_draft_dflash2)
  const uint32_t topK = cfg_.selectorTopK;
  const uint32_t *candIdx = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(hostIo_.map) + ioCandIdxOff_);
  const float *scores = reinterpret_cast<const float *>(static_cast<const uint8_t *>(hostIo_.map) + ioScoresOff_);

  if (outLattice) {
    outLattice->K = K;
    outLattice->topK = topK;
    outLattice->candIdx.assign(candIdx, candIdx + uint64_t(K) * topK);
    outLattice->scores.assign(scores, scores + uint64_t(K) * topK * topK);
  }

  std::vector<uint32_t> draft;
  draft.reserve(K);
  uint32_t pred = 0u;
  for (uint32_t pos = 0u; pos < K; ++pos) {
    const float *row = scores + (uint64_t(pos) * topK + (pos == 0u ? 0u : pred)) * topK;
    uint32_t best = 0u;
    float bestVal = row[0];
    for (uint32_t k = 1u; k < topK; ++k) {
      if (row[k] > bestVal) { bestVal = row[k]; best = k; }
    }
    draft.push_back(candIdx[pos * topK + best]);
    pred = best;
  }
  return draft;
}

} // namespace eng
