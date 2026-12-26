// Microbenchmark & exactness check for hip/fq4_w4a4.hip on Muse-Glimmer-1.5-30B FFN shapes.
#include "../src/hsa_rt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct QuantA4Args {
  const void *x;
  void *codes;
  float *sa;
  float *gw;
  uint32_t K, xStride, swiglu, gAct;
  float clip;
};
struct GemmW4A4Args {
  const void *w;
  const uint32_t *scaleOff;
  const void *a;
  const float *sa;
  const float *gw;
  void *y;
  uint32_t N, K, T, ldy;
  uint32_t nWgX, nWgY;
};

static uint16_t f32_to_f16(float f) {
  _Float16 h = static_cast<_Float16>(f);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
static float f16_to_f32(uint16_t u) {
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return float(h);
}

int main(int argc, char **argv) {
  hrt::Runtime rt;
  rt.load(argc > 1 ? argv[1] : "build/hip/fq4_w4a4.hsaco");
  std::printf("%s, %u CUs\n", rt.name().c_str(), rt.compute_units());

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_int_distribution<int> u8d(0, 255);

  // 1. Exact correctness check (small shape, compare GPU quant+GEMM against exact CPU quant+GEMM)
  for (uint32_t gAct : {256u, 128u, 64u, 32u}) {
    const uint32_t N = 256, K = 512, T = 128;
    const uint32_t nG = K / 256, nSub = K / gAct;
    std::vector<uint8_t> hW(size_t(N) * K / 2);
    for (auto &b : hW) b = uint8_t(u8d(rng));
    std::vector<uint32_t> hSO(size_t(N) * nG);
    for (auto &u : hSO) {
      uint16_t sc = f32_to_f16(0.02f + 0.01f * std::fabs(nd(rng)));
      uint16_t of = f32_to_f16(-7.5f + 0.5f * nd(rng));
      u = uint32_t(sc) | (uint32_t(of) << 16);
    }
    std::vector<uint16_t> hX(size_t(T) * K);
    for (auto &x : hX) x = f32_to_f16(nd(rng));

    void *dW = rt.alloc_device(hW.size());
    uint32_t *dSO = static_cast<uint32_t *>(rt.alloc_device(hSO.size() * 4));
    void *dX = rt.alloc_device(hX.size() * 2);
    void *dA = rt.alloc_device(size_t(T) * K / 2);
    float *dSa = static_cast<float *>(rt.alloc_device(size_t(T) * nSub * 4));
    float *dGw = static_cast<float *>(rt.alloc_device(size_t(T) * nG * 4));
    float *dY = static_cast<float *>(rt.alloc_device(size_t(T) * N * 4));
    uint16_t *dYh = static_cast<uint16_t *>(rt.alloc_device(size_t(T) * N * 2));
    rt.copy(dW, hW.data(), hW.size());
    rt.copy(dSO, hSO.data(), hSO.size() * 4);
    rt.copy(dX, hX.data(), hX.size() * 2);

    QuantA4Args qa{dX, dA, dSa, dGw, K, K, 0u, gAct, 1.0f};
    std::string qname = "quant_a4_g" + std::to_string(gAct);
    rt.dispatch(rt.kernel(qname), &qa, sizeof qa, (nG + 7u) / 8u, T, 1, 256);

    GemmW4A4Args ga{dW, dSO, dA, dSa, dGw, dY, N, K, T, N, N / 128, (T + 63) / 64};
    std::string gname = "gemm_fq4_w4a4_g" + std::to_string(gAct);
    rt.dispatch(rt.kernel(gname + "_f32"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);
    ga.y = dYh;
    rt.dispatch(rt.kernel(gname + "_f16"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);

    std::vector<uint8_t> hA(size_t(T) * K / 2);
    std::vector<float> hSa(size_t(T) * nSub), hGw(size_t(T) * nG), hY(size_t(T) * N);
    std::vector<uint16_t> hYh(size_t(T) * N);
    rt.copy(hA.data(), dA, hA.size());
    rt.copy(hSa.data(), dSa, hSa.size() * 4);
    rt.copy(hGw.data(), dGw, hGw.size() * 4);
    rt.copy(hY.data(), dY, hY.size() * 4);
    rt.copy(hYh.data(), dYh, hYh.size() * 2);

    double errSum = 0, refSum = 0, qErrSum = 0, hErrMax = 0;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t n = 0; n < N; ++n) {
        double refQ = 0, refExact = 0;
        for (uint32_t k = 0; k < K; ++k) {
          uint32_t g = k / 256, s = k / gAct;
          uint32_t so = hSO[size_t(n) * nG + g];
          double wsc = f16_to_f32(uint16_t(so & 0xFFFF)), woff = f16_to_f32(uint16_t(so >> 16));
          int wu = (hW[size_t(n) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          double wf = wsc * (double(wu) + woff);
          int ai = (hA[size_t(t) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          if (ai >= 8) ai -= 16;
          double aq = double(ai) * hSa[size_t(t) * nSub + s];
          double xf = f16_to_f32(hX[size_t(t) * K + k]);
          refQ += wf * aq;
          refExact += wf * xf;
        }
        double d = double(hY[size_t(t) * N + n]) - refQ;
        errSum += d * d;
        refSum += refExact * refExact;
        double qd = refQ - refExact;
        qErrSum += qd * qd;
        hErrMax = std::max(hErrMax, std::fabs(double(f16_to_f32(hYh[size_t(t) * N + n])) - refQ));
      }
    }
    std::printf("G=%3u check: gemm_relL2=%.2e (fp16_max=%.2e), quant_relL2=%.4f\n",
                gAct, std::sqrt(errSum / refSum), hErrMax, std::sqrt(qErrSum / refSum));
    if (gAct == 32u) {
      rt.dispatch(rt.kernel("quant_a4_g32m"), &qa, sizeof qa, (nG + 7u) / 8u, T, 1, 256);
      ga.y = dY;
      rt.dispatch(rt.kernel("gemm_fq4_w4a4_g32m_f32"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);
      ga.y = dYh;
      rt.dispatch(rt.kernel("gemm_fq4_w4a4_g32m_f16"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);
      rt.copy(hA.data(), dA, hA.size());
      std::vector<uint32_t> hMeta(size_t(T) * nG * 4);
      rt.copy(hMeta.data(), dSa, hMeta.size() * 4);
      rt.copy(hY.data(), dY, hY.size() * 4);
      rt.copy(hYh.data(), dYh, hYh.size() * 2);
      double e2 = 0, q2 = 0, hm = 0;
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t n = 0; n < N; ++n) {
          double refQ = 0, refE = 0;
          for (uint32_t k = 0; k < K; ++k) {
            uint32_t g = k / 256, s = (k % 256) / 32;
            uint32_t so = hSO[size_t(n) * nG + g];
            double wsc = f16_to_f32(uint16_t(so & 0xFFFF)), woff = f16_to_f32(uint16_t(so >> 16));
            int wu = (hW[size_t(n) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
            double wf = wsc * (double(wu) + woff);
            int ai = (hA[size_t(t) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
            if (ai >= 8) ai -= 16;
            const uint32_t *rec = &hMeta[(size_t(t) * nG + g) * 4];
            float sUnit; std::memcpy(&sUnit, &rec[0], 4);
            uint32_t ms = (rec[2 + (s >> 2)] >> (8 * (s & 3))) & 255u;
            double aq = double(ai) * double(sUnit) * double(ms);
            double xf = f16_to_f32(hX[size_t(t) * K + k]);
            refQ += wf * aq; refE += wf * xf;
          }
          double d = double(hY[size_t(t) * N + n]) - refQ;
          e2 += d * d;
          double qd = refQ - refE;
          q2 += qd * qd;
          hm = std::max(hm, std::fabs(double(f16_to_f32(hYh[size_t(t) * N + n])) - refQ));
        }
      }
      std::printf("G=32m check: gemm_relL2=%.2e (fp16_max=%.2e), quant_relL2=%.4f\n",
                  std::sqrt(e2 / refSum), hm, std::sqrt(q2 / refSum));
    }
    if (gAct <= 128u) {
      rt.dispatch(rt.kernel(qname), &qa, sizeof qa, (nG + 7u) / 8u, T, 1, 256);
      ga.y = dY;
      rt.dispatch(rt.kernel("gemm_fq4_w4a4_k128_g" + std::to_string(gAct) + "_f32"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);
      rt.copy(hY.data(), dY, hY.size() * 4);
      rt.copy(hA.data(), dA, hA.size());
      rt.copy(hSa.data(), dSa, hSa.size() * 4);
      double e2 = 0;
      for (uint32_t t = 0; t < T; ++t) for (uint32_t n = 0; n < N; ++n) {
        double refQ = 0;
        for (uint32_t k = 0; k < K; ++k) {
          uint32_t g = k / 256, s = k / gAct;
          uint32_t so = hSO[size_t(n) * nG + g];
          double wsc = f16_to_f32(uint16_t(so & 0xFFFF)), woff = f16_to_f32(uint16_t(so >> 16));
          int wu = (hW[size_t(n) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          int ai = (hA[size_t(t) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          if (ai >= 8) ai -= 16;
          refQ += wsc * (double(wu) + woff) * double(ai) * hSa[size_t(t) * nSub + s];
        }
        double d = double(hY[size_t(t) * N + n]) - refQ; e2 += d * d;
      }
      std::printf("k128_g%u check: gemm_relL2=%.2e\n", gAct, std::sqrt(e2 / refSum));
    }
    rt.free(dW); rt.free(dSO); rt.free(dX); rt.free(dA); rt.free(dSa); rt.free(dGw); rt.free(dY); rt.free(dYh);
  }

  // 2. Throughput on Muse-Glimmer-1.5-30B exact FFN shapes (T = 1024, FP16 out)
  struct Shape { const char *name; uint32_t N, K, swiglu; };
  const uint32_t T = 1024;
  for (Shape sh : {Shape{"mlp.gu 39936x6656", 39936, 6656, 0}, Shape{"mlp.dn 6656x19968", 6656, 19968, 1}}) {
    const uint32_t nG = sh.K / 256;
    const uint32_t xStride = sh.swiglu ? (2 * sh.K) : sh.K;
    void *dW = rt.alloc_device(size_t(sh.N) * sh.K / 2);
    uint32_t *dSO = static_cast<uint32_t *>(rt.alloc_device(size_t(sh.N) * nG * 4));
    void *dX = rt.alloc_device(size_t(T) * xStride * 2);
    void *dA = rt.alloc_device(size_t(T) * sh.K / 2);
    float *dSa = static_cast<float *>(rt.alloc_device(size_t(T) * (sh.K / 32) * 4));
    float *dGw = static_cast<float *>(rt.alloc_device(size_t(T) * nG * 4));
    void *dY = rt.alloc_device(size_t(T) * sh.N * 2);

    double ops = 2.0 * sh.N * sh.K * T;
    for (uint32_t gAct : {256u, 128u, 64u, 32u}) {
      std::string qname = "quant_a4_g" + std::to_string(gAct) + (sh.swiglu ? "_swiglu" : "");
      std::string gname = "gemm_fq4_w4a4_g" + std::to_string(gAct) + "_f16";
      QuantA4Args qa{dX, dA, dSa, dGw, sh.K, xStride, sh.swiglu, gAct, 1.0f};
      GemmW4A4Args ga{dW, dSO, dA, dSa, dGw, dY, sh.N, sh.K, T, sh.N, sh.N / 128, (T + 63) / 64};
      auto &kq = rt.kernel(qname);
      auto &kg = rt.kernel(gname);
      double bestQ = 1e9, bestG = 1e9;
      for (int r = 0; r < 6; ++r) {
        bestQ = std::min(bestQ, rt.dispatch(kq, &qa, sizeof qa, (nG + 7u) / 8u, T, 1, 256));
        bestG = std::min(bestG, rt.dispatch(kg, &ga, sizeof ga, sh.N / 128, (T + 63) / 64, 1, 256));
      }
      std::printf("%-18s G=%3u | quant %5.2f ms | k64 %6.2f ms (%5.2f TOPS)",
                  sh.name, gAct, bestQ * 1e3, bestG * 1e3, ops / bestG / 1e12);
      if (gAct <= 128u) {
        auto &kg2 = rt.kernel("gemm_fq4_w4a4_k128_g" + std::to_string(gAct) + "_f16");
        double bestG2 = 1e9;
        for (int r = 0; r < 6; ++r)
          bestG2 = std::min(bestG2, rt.dispatch(kg2, &ga, sizeof ga, sh.N / 128, (T + 63) / 64, 1, 256));
        std::printf(" | k128_gacc %6.2f ms (%5.2f TOPS)",
                    bestG2 * 1e3, ops / bestG2 / 1e12);
      }
      if (gAct == 32u) {
        auto &kqm = rt.kernel(sh.swiglu ? "quant_a4_g32m_swiglu" : "quant_a4_g32m");
        auto &kgm = rt.kernel("gemm_fq4_w4a4_g32m_f16");
        double bQm = 1e9, bGm = 1e9;
        for (int r = 0; r < 6; ++r) {
          bQm = std::min(bQm, rt.dispatch(kqm, &qa, sizeof qa, (nG + 7u) / 8u, T, 1, 256));
          bGm = std::min(bGm, rt.dispatch(kgm, &ga, sizeof ga, sh.N / 128, (T + 63) / 64, 1, 256));
        }
        std::printf(" | g32m q=%.2f %6.2f ms (%5.2f TOPS, eff %5.2f)",
                    bQm * 1e3, bGm * 1e3, ops / bGm / 1e12, ops / (bQm + bGm) / 1e12);
      }
      std::printf("\n");
    }
    rt.free(dW); rt.free(dSO); rt.free(dX); rt.free(dA); rt.free(dSa); rt.free(dGw); rt.free(dY);
  }
  return 0;
}
