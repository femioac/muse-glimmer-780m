#include "vk_fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fit {

namespace {
struct RotPush { uint64_t src, signs, dst; uint32_t K, rowOffset, H; };
struct RowsPush { uint64_t w, ci, q, r, co, loss; uint32_t N, K, rowOffset; };
struct StatsPush { uint64_t w, q, r, co, num, den; uint32_t N, K, M, idxOffset; };
constexpr uint64_t RowsPerSubmit = 4096;
constexpr uint64_t StatWork = 1u << 24;

float bf16_round(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  std::memcpy(&x, &u, 4);
  return x;
}
} // namespace

VkFitter::VkFitter(vk::Gpu &gpu, const std::filesystem::path &spv) : gpu_(gpu) {
  rotate_ = gpu_.pipeline(spv / "fit_rotate.spv", sizeof(RotPush));
  rows_ = gpu_.pipeline(spv / "fit_rows.spv", sizeof(RowsPush));
  stats_ = gpu_.pipeline(spv / "fit_stats.spv", sizeof(StatsPush));
}

VkFitter::~VkFitter() {
  for (auto &b : buf_) gpu_.free(b);
}

vk::Buffer &VkFitter::buffer(int slot, std::size_t bytes) {
  if (buf_[slot].size < bytes) {
    gpu_.free(buf_[slot]);
    buf_[slot] = gpu_.alloc(bytes + bytes / 8 + 256, "fit buffer");
  }
  return buf_[slot];
}

Result VkFitter::fit(const uint16_t *bf16, uint32_t M, uint32_t N, uint32_t K, const std::vector<float> &signs,
                     int iterations, uint32_t hadamardBlock) {
  if ((hadamardBlock != 128 && hadamardBlock != 256 && hadamardBlock != 512) || K % hadamardBlock ||
      signs.size() != K)
    throw vk::Error("fit: K must be a multiple of hadamardBlock (128/256/512)");
  const uint64_t rows = uint64_t(M) * N, G = K / 8;
  const uint64_t maxChunkBytes = 512ull << 20; // keep per-buffer GPU allocs well under 4 GiB
  if (M == 1 && rows * K * 4 > maxChunkBytes) {
    const uint32_t chunkN = std::max<uint32_t>(256u, uint32_t(maxChunkBytes / (uint64_t(K) * 4)));
    auto &src = buffer(0, uint64_t(chunkN) * K * 2), &w = buffer(1, uint64_t(chunkN) * K * 4),
         &sg = buffer(2, K * 4), &ci = buffer(3, uint64_t(K) * 4),
         &q = buffer(4, uint64_t(chunkN) * G * 4), &r = buffer(5, uint64_t(chunkN) * G),
         &co = buffer(6, uint64_t(chunkN) * 4), &loss = buffer(7, uint64_t(chunkN) * 4),
         &num = buffer(8, uint64_t(K) * 8), &den = buffer(9, uint64_t(K) * 8);
    gpu_.upload(sg, 0, signs.data(), K * 4);
    Result best;
    best.q.resize(rows * G);
    best.r.resize(rows * G);
    best.co.resize(rows);
    best.ci.resize(K);
    best.loss.assign(1, INFINITY);
    best.norm.assign(1, 0.0);
    // Compute total Frobenius norm squared once (Hadamard is orthogonal so norm(W_rot) == norm(W)).
    for (uint64_t i = 0; i < rows * K; ++i) {
      uint32_t u = uint32_t(bf16[i]) << 16;
      float fv;
      std::memcpy(&fv, &u, 4);
      best.norm[0] += double(fv) * fv;
    }
    std::vector<float> ciHost(K, 1.0f);
    std::vector<uint32_t> qAll(rows * G);
    std::vector<int8_t> rAll(rows * G);
    std::vector<float> coAll(rows), lossh(chunkN);
    std::vector<double> numc(K), denc(K), numTot(K), denTot(K);
    for (int it = 0; it <= iterations; ++it) {
      gpu_.upload(ci, 0, ciHost.data(), K * 4);
      double totalLoss = 0.0;
      std::fill(numTot.begin(), numTot.end(), 0.0);
      std::fill(denTot.begin(), denTot.end(), 0.0);
      for (uint32_t n0 = 0; n0 < N; n0 += chunkN) {
        const uint32_t cn = std::min<uint32_t>(chunkN, N - n0);
        gpu_.upload(src, 0, bf16 + uint64_t(n0) * K, uint64_t(cn) * K * 2);
        for (uint32_t r0 = 0; r0 < cn; r0 += 32768) {
          gpu_.begin();
          RotPush rp{src.address, sg.address, w.address, K, r0, hadamardBlock};
          gpu_.dispatch(rotate_, rp, std::min<uint32_t>(32768, cn - r0));
          gpu_.submit_wait();
        }
        const uint32_t rps = std::max<uint32_t>(256u, uint32_t(RowsPerSubmit * 4096ull / std::max<uint32_t>(K, 4096u)));
        for (uint32_t r0 = 0; r0 < cn; r0 += rps) {
          gpu_.begin();
          RowsPush rp{w.address, ci.address, q.address, r.address, co.address, loss.address, cn, K, r0};
          gpu_.dispatch(rows_, rp, std::min<uint32_t>(rps, cn - r0));
          gpu_.submit_wait();
        }
        gpu_.download(loss, 0, lossh.data(), uint64_t(cn) * 4);
        for (uint32_t i = 0; i < cn; ++i) totalLoss += lossh[i];
        gpu_.download(q, 0, qAll.data() + uint64_t(n0) * G, uint64_t(cn) * G * 4);
        gpu_.download(r, 0, rAll.data() + uint64_t(n0) * G, uint64_t(cn) * G);
        gpu_.download(co, 0, coAll.data() + n0, uint64_t(cn) * 4);
        if (it < iterations) {
          const uint64_t step = std::max<uint64_t>(256, StatWork / cn / 256 * 256);
          for (uint64_t i0 = 0; i0 < K; i0 += step) {
            gpu_.begin();
            StatsPush sp{w.address, q.address, r.address, co.address, num.address, den.address, cn, K, 1u, uint32_t(i0)};
            gpu_.dispatch(stats_, sp, uint32_t((std::min<uint64_t>(step, K - i0) + 255) / 256));
            gpu_.submit_wait();
          }
          gpu_.download(num, 0, numc.data(), uint64_t(K) * 8);
          gpu_.download(den, 0, denc.data(), uint64_t(K) * 8);
          for (uint32_t k = 0; k < K; ++k) {
            numTot[k] += numc[k];
            denTot[k] += denc[k];
          }
        }
      }
      if (totalLoss < best.loss[0]) {
        best.loss[0] = totalLoss;
        best.q = qAll;
        best.r = rAll;
        best.co = coAll;
        best.ci = ciHost;
      }
      if (it == iterations) break;
      std::vector<double> lg(K);
      for (uint32_t k = 0; k < K; ++k)
        lg[k] = std::log2(std::max(numTot[k] / std::max(denTot[k], 1e-30), 1e-30));
      std::vector<double> sorted = lg;
      std::nth_element(sorted.begin(), sorted.begin() + K / 2, sorted.end());
      double med = sorted[K / 2];
      if (K % 2 == 0) med = 0.5 * (med + *std::max_element(sorted.begin(), sorted.begin() + K / 2));
      for (uint32_t k = 0; k < K; ++k)
        ciHost[k] = bf16_round(float(std::clamp(std::exp2(lg[k] - med), 0.25, 4.0)));
    }
    return best;
  }
  auto &src = buffer(0, rows * K * 2), &w = buffer(1, rows * K * 4), &sg = buffer(2, K * 4);
  auto &ci = buffer(3, uint64_t(M) * K * 4), &q = buffer(4, rows * G * 4), &r = buffer(5, rows * G);
  auto &co = buffer(6, rows * 4), &loss = buffer(7, rows * 4), &num = buffer(8, uint64_t(M) * K * 8),
       &den = buffer(9, uint64_t(M) * K * 8);
  gpu_.upload(src, 0, bf16, rows * K * 2);
  gpu_.upload(sg, 0, signs.data(), K * 4);
  for (uint64_t r0 = 0; r0 < rows; r0 += 32768) {
    gpu_.begin();
    RotPush rp{src.address, sg.address, w.address, K, uint32_t(r0), hadamardBlock};
    gpu_.dispatch(rotate_, rp, uint32_t(std::min<uint64_t>(32768, rows - r0)));
    gpu_.submit_wait();
  }

  Result best;
  best.q.resize(rows * G);
  best.r.resize(rows * G);
  best.co.resize(rows);
  best.ci.resize(uint64_t(M) * K);
  best.loss.assign(M, INFINITY);
  best.norm.assign(M, 0.0);
  {
    std::vector<float> wr(rows * K);
    gpu_.download(w, 0, wr.data(), rows * K * 4);
    for (uint32_t m = 0; m < M; ++m)
      for (uint64_t i = uint64_t(m) * N * K; i < uint64_t(m + 1) * N * K; ++i)
        best.norm[m] += double(wr[i]) * wr[i];
  }
  std::vector<float> ciHost(uint64_t(M) * K, 1.0f);
  std::vector<uint32_t> qh(rows * G);
  std::vector<int8_t> rh(rows * G);
  std::vector<float> coh(rows), lossh(rows);
  std::vector<double> numh(uint64_t(M) * K), denh(uint64_t(M) * K);
  for (int it = 0; it <= iterations; ++it) {
    gpu_.upload(ci, 0, ciHost.data(), ciHost.size() * 4);
    for (uint64_t r0 = 0; r0 < rows; r0 += RowsPerSubmit) {
      gpu_.begin();
      RowsPush rp{w.address, ci.address, q.address, r.address, co.address, loss.address, N, K, uint32_t(r0)};
      gpu_.dispatch(rows_, rp, uint32_t(std::min<uint64_t>(RowsPerSubmit, rows - r0)));
      gpu_.submit_wait();
    }
    gpu_.download(loss, 0, lossh.data(), rows * 4);
    std::vector<char> take(M, 0);
    for (uint32_t m = 0; m < M; ++m) {
      double l = 0;
      for (uint32_t n = 0; n < N; ++n) l += lossh[uint64_t(m) * N + n];
      if (l < best.loss[m]) best.loss[m] = l, take[m] = 1;
    }
    if (std::any_of(take.begin(), take.end(), [](char c) { return c; })) {
      gpu_.download(q, 0, qh.data(), qh.size() * 4);
      gpu_.download(r, 0, rh.data(), rh.size());
      gpu_.download(co, 0, coh.data(), rows * 4);
      for (uint32_t m = 0; m < M; ++m) {
        if (!take[m]) continue;
        uint64_t a = uint64_t(m) * N;
        std::copy(qh.begin() + a * G, qh.begin() + (a + N) * G, best.q.begin() + a * G);
        std::copy(rh.begin() + a * G, rh.begin() + (a + N) * G, best.r.begin() + a * G);
        std::copy(coh.begin() + a, coh.begin() + a + N, best.co.begin() + a);
        std::copy(ciHost.begin() + uint64_t(m) * K, ciHost.begin() + uint64_t(m + 1) * K, best.ci.begin() + uint64_t(m) * K);
      }
    }
    if (it == iterations)
      break;
    const uint64_t cols = uint64_t(M) * K;
    const uint64_t step = std::max<uint64_t>(256, StatWork / N / 256 * 256);
    for (uint64_t i0 = 0; i0 < cols; i0 += step) {
      gpu_.begin();
      StatsPush sp{w.address, q.address, r.address, co.address, num.address, den.address, N, K, M, uint32_t(i0)};
      gpu_.dispatch(stats_, sp, uint32_t((std::min(step, cols - i0) + 255) / 256));
      gpu_.submit_wait();
    }
    gpu_.download(num, 0, numh.data(), numh.size() * 8);
    gpu_.download(den, 0, denh.data(), denh.size() * 8);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<double> lg(K);
      for (uint32_t k = 0; k < K; ++k)
        lg[k] = std::log2(std::max(numh[uint64_t(m) * K + k] / std::max(denh[uint64_t(m) * K + k], 1e-30), 1e-30));
      std::vector<double> sorted = lg;
      std::nth_element(sorted.begin(), sorted.begin() + K / 2, sorted.end());
      double med = sorted[K / 2];
      if (K % 2 == 0) med = 0.5 * (med + *std::max_element(sorted.begin(), sorted.begin() + K / 2));
      for (uint32_t k = 0; k < K; ++k)
        ciHost[uint64_t(m) * K + k] = bf16_round(float(std::clamp(std::exp2(lg[k] - med), 0.25, 4.0)));
    }
  }
  return best;
}

} // namespace fit
