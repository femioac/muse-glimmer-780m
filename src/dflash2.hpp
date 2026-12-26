// DFlash-2 5-layer bidirectional diffusion block drafter + dynamic conv + low-rank candidate selector
// for Muse-Glimmer-1.5-30B on pure Vulkan RDNA3.
#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace eng {

struct Dflash2Config {
  uint32_t hidden = 6656;
  uint32_t intermediate = 19968;
  uint32_t layers = 5;
  uint32_t heads = 32;
  uint32_t kvHeads = 8;
  uint32_t headDim = 128;
  uint32_t blockSize = 16;
  uint32_t maskTokenId = 201818;
  uint32_t swaWindow = 2048;
  uint32_t convKernel = 2;
  uint32_t convGroupSize = 16;
  uint32_t selectorRank = 256;
  uint32_t selectorTopK = 16;
  uint32_t vocab = 202048;
  float eps = 1e-5f;
  float ropeTheta = 500000.0f;
  float logitScale = 1.0f;
  float logitSoftcap = 0.0f;
  std::vector<uint32_t> targetLayerIds; // 0-indexed target layers whose outputs are tapped
};

struct Dflash2Lattice {
  uint32_t K = 0;
  uint32_t topK = 16;
  std::vector<uint32_t> candIdx; // [K * topK]
  std::vector<float> scores;     // [K * topK * topK]
};

class Dflash2Engine {
public:
  Dflash2Engine(const std::filesystem::path &ggufPath, const std::filesystem::path &spvDir,
                vk::Gpu &gpu, uint64_t targetLmCoreAddr, uint64_t targetLmScaleAddr,
                bool targetLmIsFq4, float targetLogitScale, float targetLogitSoftcap,
                uint32_t maxPrefillChunk, bool verbose);
  ~Dflash2Engine();
  Dflash2Engine(const Dflash2Engine &) = delete;
  Dflash2Engine &operator=(const Dflash2Engine &) = delete;

  const Dflash2Config &config() const { return cfg_; }
  uint32_t block_size() const { return cfg_.blockSize; }
  uint32_t max_draft() const { return cfg_.blockSize - 1u; }
  const std::vector<uint32_t> &target_layers() const { return cfg_.targetLayerIds; }
  uint32_t num_taps() const { return uint32_t(cfg_.targetLayerIds.size()); }

  // Inject target layer taps for T committed tokens at positions [pos0 .. pos0 + T - 1].
  // `tapBuf` stores tokens as [T, num_taps * hidden] contiguous FP32 at `tapBaseOff`.
  void store_context_kv(uint32_t T, uint32_t pos0, uint64_t tapAddr, bool submitNow = true);

  // Draft K tokens (1 <= K <= blockSize - 1) from anchorTok at pos0.
  // `embedRawFn(tok, dst)` writes raw (un-normalized) target embedding [hidden] FP32.
  std::vector<uint32_t> draft_block(uint32_t anchorTok,
                                    const std::function<void(uint32_t, float *)> &embedRawFn,
                                    uint32_t pos0, uint32_t K, bool adaptive = true,
                                    Dflash2Lattice *outLattice = nullptr,
                                    uint32_t pendingCtxT = 0, uint32_t pendingCtxPos0 = 0,
                                    uint64_t pendingCtxTapAddr = 0,
                                    const std::function<void()> &preCtxFn = {});

  uint64_t kv_snapshot_bytes() const { return kvCache_.size; }
  void record_snapshot_kv(const vk::Buffer &dst) const;
  void record_restore_kv(const vk::Buffer &src);

  void set_timing(bool on) { timing_ = on; }
  const std::map<std::string, double> &last_timing() const { return lastTiming_; }

  uint64_t step_taps_addr() const { return stepTaps_.address; }
  const vk::Buffer &step_taps_buf() const { return stepTaps_; }
  uint64_t prefill_taps_addr() const { return prefillTaps_.address; }
  const vk::Buffer &prefill_taps_buf() const { return prefillTaps_; }

private:
  struct WeightInfo {
    std::string codec;
    uint32_t N = 0, K = 0;
    std::string core, corr, scaleIn, scaleOut, signs;
  };
  struct Placed {
    uint32_t arena = 0;
    uint64_t off = 0;
    uint64_t size = 0;
  };
  uint64_t addr(const std::string &name) const;
  void stamp(const char *what);
  void linear_shi4(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t outAddr,
                   uint32_t rowBase = 0, uint32_t rows = 0, bool swiglu = false,
                   const char *stage = nullptr);
  void linear_fq4(uint64_t wAddr, uint64_t soAddr, uint32_t K, uint32_t N, uint64_t inAddr,
                  uint32_t T, uint64_t outAddr, uint32_t rowBase = 0, bool swiglu = false,
                  const char *stage = nullptr, bool prequant = false);
  void linear_i8(uint64_t wAddr, uint64_t soAddr, uint32_t K, uint32_t N, uint64_t inAddr,
                 uint32_t T, uint64_t outAddr, const char *stage = nullptr);

  vk::Gpu &gpu_;
  Dflash2Config cfg_;
  bool timing_ = false;
  std::vector<const char *> stamps_;
  std::map<std::string, double> lastTiming_;
  uint64_t targetLmCoreAddr_ = 0;
  uint64_t targetLmScaleAddr_ = 0;
  bool targetLmIsFq4_ = false;
  float targetLogitScale_ = 1.0f;
  float targetLogitSoftcap_ = 0.0f;

  std::map<std::string, vk::Pipeline> pipe_;
  std::vector<vk::Buffer> arenas_;
  std::map<std::string, Placed> placed_;
  std::map<std::string, WeightInfo> winfo_;

  vk::Buffer kvCache_;     // [layers, 2 (K,V), kvHeads, swaWindow, 128] FP16 (40 MiB fixed!)
  vk::Buffer stepTaps_;    // [blockSize, numTaps * hidden] FP32
  vk::Buffer prefillTaps_; // [maxPrefillChunk, numTaps * hidden] FP32
  vk::Buffer work_;
  vk::Buffer hostIo_;
  std::map<std::string, uint64_t> woff_;
  uint64_t ioCandIdxOff_ = 0, ioScoresOff_ = 0;
};

} // namespace eng
