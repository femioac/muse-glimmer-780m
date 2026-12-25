#include "../src/vk_fit.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(r >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct StShard {
  int fd = -1;
  const uint8_t *base = nullptr;
  std::size_t size = 0;
  std::size_t dataStart = 0;
  ~StShard() {
    if (base) ::munmap(const_cast<uint8_t *>(base), size);
    if (fd >= 0) ::close(fd);
  }
  void drop_cache(std::size_t off, std::size_t len) const {
    if (fd >= 0 && len > 0) ::posix_fadvise(fd, off_t(off), off_t(len), POSIX_FADV_DONTNEED);
  }
};

struct StTensor {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t off = 0, bytes = 0;
  uint32_t shard = 0;
};

class SafetensorsStore {
public:
  explicit SafetensorsStore(const fs::path &dirOrFile) {
    if (fs::is_regular_file(dirOrFile)) {
      add_shard(dirOrFile);
      return;
    }
    fs::path idx = dirOrFile / "model.safetensors.index.json";
    if (fs::exists(idx)) {
      json j = json::parse(std::ifstream(idx));
      std::map<std::string, uint32_t> seen;
      for (auto &[k, v] : j["weight_map"].items()) {
        std::string fn = v.get<std::string>();
        if (!seen.count(fn)) {
          seen[fn] = uint32_t(shards_.size());
          add_shard(dirOrFile / fn);
        }
      }
    } else {
      add_shard(dirOrFile / "model.safetensors");
    }
  }

  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  const StTensor &info(const std::string &name) const { return tensors_.at(name); }
  const uint8_t *ptr(const std::string &name) const {
    const auto &t = info(name);
    const auto &sh = *shards_.at(t.shard);
    return sh.base + sh.dataStart + t.off;
  }
  void release(const std::string &name) const {
    const auto &t = info(name);
    const auto &sh = *shards_.at(t.shard);
    sh.drop_cache(sh.dataStart + t.off, t.bytes);
  }

  std::vector<float> read_f32(const std::string &name) const {
    const auto &t = info(name);
    uint64_t n = 1;
    for (auto d : t.shape) n *= d;
    std::vector<float> out(n);
    const uint8_t *p = ptr(name);
    if (t.dtype == "BF16") {
      const uint16_t *u = reinterpret_cast<const uint16_t *>(p);
      for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(u[i]);
    } else if (t.dtype == "F32") {
      std::memcpy(out.data(), p, n * 4);
    } else {
      throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
    }
    release(name);
    return out;
  }

  void copy_bf16_rows(const std::string &name, uint16_t *dst) const {
    const auto &t = info(name);
    if (t.dtype != "BF16") throw std::runtime_error("expected BF16 for " + name);
    std::memcpy(dst, ptr(name), t.bytes);
    release(name);
  }

private:
  void add_shard(const fs::path &p) {
    auto sh = std::make_unique<StShard>();
    sh->fd = ::open(p.c_str(), O_RDONLY);
    if (sh->fd < 0) throw std::runtime_error("cannot open " + p.string());
    struct stat st {};
    fstat(sh->fd, &st);
    sh->size = std::size_t(st.st_size);
    void *m = ::mmap(nullptr, sh->size, PROT_READ, MAP_SHARED, sh->fd, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + p.string());
    sh->base = static_cast<const uint8_t *>(m);
    uint64_t hlen = 0;
    std::memcpy(&hlen, sh->base, 8);
    sh->dataStart = 8 + hlen;
    json hdr = json::parse(sh->base + 8, sh->base + 8 + hlen);
    uint32_t sid = uint32_t(shards_.size());
    for (auto &[k, v] : hdr.items()) {
      if (k == "__metadata__") continue;
      StTensor t;
      t.dtype = v["dtype"].get<std::string>();
      t.shape = v["shape"].get<std::vector<uint64_t>>();
      t.off = v["data_offsets"][0].get<uint64_t>();
      t.bytes = v["data_offsets"][1].get<uint64_t>() - t.off;
      t.shard = sid;
      tensors_[k] = std::move(t);
    }
    shards_.push_back(std::move(sh));
  }

  std::vector<std::unique_ptr<StShard>> shards_;
  std::map<std::string, StTensor> tensors_;
};

std::vector<float> signs_for(uint32_t K, uint64_t seed) {
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + K);
  std::vector<float> s(K);
  for (auto &v : s) v = (rng() & 1) ? 1.0f : -1.0f;
  return s;
}

void write_file(const fs::path &p, const void *d, std::size_t n) {
  std::ofstream o(p, std::ios::binary);
  o.write(static_cast<const char *>(d), std::streamsize(n));
  if (!o) throw std::runtime_error("write failed: " + p.string());
}

void save_manifest(const fs::path &outDir, const json &manifest) {
  fs::path tmp = outDir / "manifest.json.tmp";
  {
    std::ofstream o(tmp);
    o << manifest.dump(2);
  }
  fs::rename(tmp, outDir / "manifest.json");
}

void fit_shi4_concat(const SafetensorsStore &st, fit::VkFitter &fitter,
                     const std::vector<std::string> &srcNames, const std::string &outName,
                     const fs::path &outDir, uint32_t hadamardBlock, int iterations, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  uint64_t totalN = 0, K = 0;
  for (const auto &sn : srcNames) {
    const auto &ti = st.info(sn);
    if (ti.shape.size() != 2) throw std::runtime_error("expected 2D tensor: " + sn);
    if (K == 0) K = ti.shape[1];
    else if (K != ti.shape[1]) throw std::runtime_error("K mismatch in concat for " + outName);
    totalN += ti.shape[0];
  }
  std::vector<uint16_t> bf16(totalN * K);
  uint64_t rowOff = 0;
  for (const auto &sn : srcNames) {
    const auto &ti = st.info(sn);
    st.copy_bf16_rows(sn, bf16.data() + rowOff * K);
    rowOff += ti.shape[0];
  }

  auto signs = signs_for(uint32_t(K), 1);
  auto res = fitter.fit(bf16.data(), 1u, uint32_t(totalN), uint32_t(K), signs, iterations, hadamardBlock);

  const uint64_t G = K / 8;
  std::vector<uint8_t> codes(totalN * K / 2), corr(totalN * K / 16, 0);
  std::vector<uint16_t> so(totalN), si(K), sg(K);
  for (uint64_t k = 0; k < K; ++k) {
    sg[k] = f32_to_bf16(signs[k]);
    si[k] = f32_to_bf16(res.ci[k]);
  }
  for (uint64_t r = 0; r < totalN; ++r) {
    for (uint64_t g = 0; g < G; ++g) {
      uint32_t qw = res.q[r * G + g];
      std::memcpy(&codes[r * K / 2 + g * 4], &qw, 4);
      uint8_t nib = uint8_t(res.r[r * G + g]) & 15u;
      corr[r * K / 16 + g / 2] |= uint8_t(nib << (4 * (g % 2)));
    }
    so[r] = f32_to_bf16(res.co[r]);
  }

  write_file(outDir / (outName + ".codes"), codes.data(), codes.size());
  write_file(outDir / (outName + ".corr"), corr.data(), corr.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  write_file(outDir / (outName + ".signs"), sg.data(), sg.size() * 2);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(res.loss[0] / std::max(res.norm[0], 1e-30));
  manifest[outName] = {
      {"shape", {totalN, K}},
      {"segments", {{{"begin", 0}, {"end", totalN}, {"scale_index", 0}, {"part", "all"}}}},
      {"rel_error", rel},
      {"codec", "shi4-g8-planar-v1"},
      {"hadamard_block", hadamardBlock},
      {"seconds", sec},
  };
  std::printf("%-38s %6llu x %5llu  [SHI4 H%u] rel %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)totalN, (unsigned long long)K, hadamardBlock, rel, sec);
  std::fflush(stdout);
}

void encode_i8_tensor(const SafetensorsStore &st, const std::string &srcName, const std::string &outName,
                      const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const auto &ti = st.info(srcName);
  const uint64_t N = ti.shape[0], K = ti.shape[1];
  const uint16_t *src = reinterpret_cast<const uint16_t *>(st.ptr(srcName));

  std::vector<int8_t> codes(N * K);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f));
  const uint32_t nThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<double> thLoss(nThreads, 0.0), thNorm(nThreads, 0.0);
  std::vector<std::thread> pool;
  for (uint32_t th = 0; th < nThreads; ++th) {
    uint64_t r0 = N * th / nThreads, r1 = N * (th + 1) / nThreads;
    pool.emplace_back([&, th, r0, r1]() {
      double loss = 0.0, norm = 0.0;
      for (uint64_t r = r0; r < r1; ++r) {
        const uint16_t *row = src + r * K;
        float peak = 0.0f;
        for (uint64_t k = 0; k < K; ++k) peak = std::max(peak, std::fabs(bf16_to_f32(row[k])));
        uint16_t sBf = f32_to_bf16(std::max(peak / 127.0f, 1e-30f));
        float s = bf16_to_f32(sBf), inv = 1.0f / s;
        so[r] = sBf;
        int8_t *dst = &codes[r * K];
        for (uint64_t k = 0; k < K; ++k) {
          float v = bf16_to_f32(row[k]);
          long q = std::clamp(std::lrint(double(v) * double(inv)), -127L, 127L);
          dst[k] = int8_t(q);
          double d = double(v) - double(q) * double(s);
          loss += d * d;
          norm += double(v) * double(v);
        }
      }
      thLoss[th] = loss;
      thNorm[th] = norm;
    });
  }
  for (auto &t : pool) t.join();
  st.release(srcName);

  double lossAll = 0.0, normAll = 0.0;
  for (uint32_t th = 0; th < nThreads; ++th) {
    lossAll += thLoss[th];
    normAll += thNorm[th];
  }

  write_file(outDir / (outName + ".i8"), codes.data(), codes.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {N, K}},
      {"segments", {{{"begin", 0}, {"end", N}, {"scale_index", 0}, {"part", "all"}}}},
      {"rel_error", rel},
      {"codec", "int8-channel-v1"},
      {"seconds", sec},
  };
  std::printf("%-38s %6llu x %5llu  [I8]      rel %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)N, (unsigned long long)K, rel, sec);
  std::fflush(stdout);
}

void write_f32_tensor(const SafetensorsStore &st, const std::string &srcName, const std::string &outName,
                      const fs::path &outDir, float shift, json &manifest) {
  if (manifest.contains(outName)) return;
  auto v = st.read_f32(srcName);
  if (shift != 0.0f) {
    for (float &x : v) x += shift;
  }
  write_file(outDir / (outName + ".f32"), v.data(), v.size() * 4);
  manifest[outName] = {
      {"shape", st.info(srcName).shape},
      {"codec", "fp32"},
  };
}

void write_bf16_tensor(const SafetensorsStore &st, const std::string &srcName, const std::string &outName,
                       const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  const auto &ti = st.info(srcName);
  write_file(outDir / (outName + ".bf16"), st.ptr(srcName), ti.bytes);
  st.release(srcName);
  manifest[outName] = {
      {"shape", ti.shape},
      {"codec", "bf16"},
  };
}

} // namespace

int main(int argc, char **argv) try {
  std::string mode = "target";
  fs::path srcPath, outDir, spvDir = "build/spv";
  uint32_t hadamardBlock = 512;
  int iterations = 4;
  int l0 = 0, l1 = -1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode") mode = argv[++i];
    else if (a == "--src") srcPath = argv[++i];
    else if (a == "--out") outDir = argv[++i];
    else if (a == "--spv") spvDir = argv[++i];
    else if (a == "--hadamard") hadamardBlock = uint32_t(std::stoul(argv[++i]));
    else if (a == "--iters") iterations = std::stoi(argv[++i]);
    else if (a == "--layers") {
      std::string s = argv[++i];
      auto dash = s.find('-');
      if (dash == std::string::npos) l0 = l1 = std::stoi(s);
      else { l0 = std::stoi(s.substr(0, dash)); l1 = std::stoi(s.substr(dash + 1)); }
    } else {
      throw std::runtime_error("unknown arg: " + a);
    }
  }
  if (srcPath.empty() || outDir.empty())
    throw std::runtime_error("usage: convert_muse_shi4 --mode target|dflash --src DIR --out DIR [--spv build/spv]");

  fs::create_directories(outDir);
  json manifest = json::object();
  if (fs::exists(outDir / "manifest.json")) manifest = json::parse(std::ifstream(outDir / "manifest.json"));

  SafetensorsStore st(srcPath);
  vk::Gpu gpu(false);
  fit::VkFitter fitter(gpu, spvDir);

  if (mode == "target") {
    json cfg = json::parse(std::ifstream(srcPath / "config.json"));
    const int nLayers = cfg["text_config"]["num_hidden_layers"].get<int>();
    if (l1 < 0 || l1 >= nLayers) l1 = nLayers - 1;

    encode_i8_tensor(st, "model.language_model.embed_tokens.weight", "token_embd", outDir, manifest);
    encode_i8_tensor(st, "lm_head.weight", "lm_head", outDir, manifest);
    write_f32_tensor(st, "model.language_model.norm.weight", "output_norm", outDir, 0.0f, manifest);
    save_manifest(outDir, manifest);

    for (int i = l0; i <= l1; ++i) {
      std::string hp = "model.language_model.layers." + std::to_string(i) + ".";
      std::string op = "blk." + std::to_string(i) + ".";
      write_f32_tensor(st, hp + "input_layernorm.weight", op + "attn_norm", outDir, 1.0f, manifest);
      write_f32_tensor(st, hp + "post_attention_layernorm.weight", op + "attn_post_norm", outDir, 1.0f, manifest);
      write_f32_tensor(st, hp + "pre_feedforward_layernorm.weight", op + "ffn_norm", outDir, 1.0f, manifest);
      write_f32_tensor(st, hp + "post_feedforward_layernorm.weight", op + "ffn_post_norm", outDir, 1.0f, manifest);

      fit_shi4_concat(st, fitter,
                      {hp + "self_attn.q_proj.weight", hp + "self_attn.k_proj.weight",
                       hp + "self_attn.v_proj.weight", hp + "self_attn.gate_proj.weight"},
                      op + "attn_qkv_gate", outDir, hadamardBlock, iterations, manifest);
      fit_shi4_concat(st, fitter, {hp + "self_attn.o_proj.weight"}, op + "attn_output", outDir, hadamardBlock,
                      iterations, manifest);
      fit_shi4_concat(st, fitter, {hp + "mlp.gate_proj.weight", hp + "mlp.up_proj.weight"}, op + "ffn_gate_up",
                      outDir, hadamardBlock, iterations, manifest);
      fit_shi4_concat(st, fitter, {hp + "mlp.down_proj.weight"}, op + "ffn_down", outDir, hadamardBlock, iterations,
                      manifest);
      save_manifest(outDir, manifest);
    }
  } else if (mode == "dflash") {
    json cfg = json::parse(std::ifstream(srcPath / "config.json"));
    const int nLayers = cfg["num_hidden_layers"].get<int>();
    if (l1 < 0 || l1 >= nLayers) l1 = nLayers - 1;

    fit_shi4_concat(st, fitter, {"fc.weight"}, "fc", outDir, hadamardBlock, iterations, manifest);
    write_f32_tensor(st, "hidden_norm.weight", "hidden_norm", outDir, 0.0f, manifest);
    write_f32_tensor(st, "norm.weight", "norm", outDir, 0.0f, manifest);
    write_bf16_tensor(st, "candidate_selector.hidden_projection.weight", "selector_hidden", outDir, manifest);
    write_bf16_tensor(st, "candidate_selector.predecessor_codebook", "selector_prev", outDir, manifest);
    write_bf16_tensor(st, "candidate_selector.successor_codebook", "selector_next", outDir, manifest);
    save_manifest(outDir, manifest);

    for (int i = l0; i <= l1; ++i) {
      std::string hp = "layers." + std::to_string(i) + ".";
      std::string op = "layers." + std::to_string(i) + ".";
      write_f32_tensor(st, hp + "input_layernorm.weight", op + "input_layernorm", outDir, 0.0f, manifest);
      write_f32_tensor(st, hp + "post_attention_layernorm.weight", op + "post_attention_layernorm", outDir, 0.0f,
                       manifest);
      write_f32_tensor(st, hp + "self_attn.q_norm.weight", op + "q_norm", outDir, 0.0f, manifest);
      write_f32_tensor(st, hp + "self_attn.k_norm.weight", op + "k_norm", outDir, 0.0f, manifest);
      write_f32_tensor(st, hp + "attention_conv.base_kernel", op + "attn_conv_base", outDir, 0.0f, manifest);
      write_f32_tensor(st, hp + "mlp_conv.base_kernel", op + "ffn_conv_base", outDir, 0.0f, manifest);
      encode_i8_tensor(st, hp + "attention_conv.kernel_projection.weight", op + "attn_conv_proj", outDir, manifest);
      encode_i8_tensor(st, hp + "mlp_conv.kernel_projection.weight", op + "ffn_conv_proj", outDir, manifest);

      fit_shi4_concat(st, fitter,
                      {hp + "self_attn.q_proj.weight", hp + "self_attn.k_proj.weight",
                       hp + "self_attn.v_proj.weight"},
                      op + "qkv_proj", outDir, hadamardBlock, iterations, manifest);
      fit_shi4_concat(st, fitter, {hp + "self_attn.o_proj.weight"}, op + "o_proj", outDir, hadamardBlock, iterations,
                      manifest);
      fit_shi4_concat(st, fitter, {hp + "mlp.gate_proj.weight", hp + "mlp.up_proj.weight"}, op + "gate_up_proj",
                      outDir, hadamardBlock, iterations, manifest);
      fit_shi4_concat(st, fitter, {hp + "mlp.down_proj.weight"}, op + "down_proj", outDir, hadamardBlock, iterations,
                      manifest);
      save_manifest(outDir, manifest);
    }
  } else {
    throw std::runtime_error("unknown mode: " + mode);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
