// Native gfx1103 W4A4 kernels for Meta QAD FQ4-G256 weights:
//   W[n, k] = scale_w[n, k/256] * (w_u4[n, k] + offset_w[n, k/256]), w_u4 in [0, 15]
//   x[t, k] ~ sa[t, k/G] * a_i4[t, k], a_i4 in [-7, 7] (G in {64, 128, 256})
// - Vectorized 128-bit wave-resident quant_a4 (1 wave = 256 elems, zero LDS/barriers)
// - Double-buffered Ws0/Ws1, As0/As1, tokGw[2], tokSa[2] (zero WAR races), SW=2 L2 swizzle
// - G=256 uses KS=128 (S=72); G=128 & G=64 use KS=64 (S=40, 17-18 KB LDS, <=128 VGPRs, 2 WGs/CU)
#include "hipmini.h"

typedef _Float16 f16;
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

DEV int mad_i24(int a, int b, int c) {
  int r;
  asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}
DEV v8i wmma_i4u4(v2i a_s4, v2i b_u4, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_s4, false, b_u4, c, false);
}
DEV float shfl_xor_f(float v, u32 mask) {
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
      int(((tid_x() & 31u) ^ mask) << 2), __builtin_bit_cast(int, v)));
}
DEV int shfl_xor_i(int v, u32 mask) {
  return __builtin_amdgcn_ds_bpermute(int(((tid_x() & 31u) ^ mask) << 2), v);
}
DEV float fast_silu(float x) {
  return x / (1.0f + __builtin_exp2f(-x * 1.4426950408889634f));
}
DEV int q_i4(float x, float invS) {
  float r = __builtin_rintf(x * invS);
  return int(r < -7.0f ? -7.0f : (r > 7.0f ? 7.0f : r));
}

struct QuantA4Args {
  const f16 *x; u8 *codes; float *sa; float *gw;
  u32 K, xStride, swiglu, gAct; float clip;
};

template <u32 GACT, bool SWIGLU>
DEV void quant_a4_vec(QuantA4Args p) {
  const u32 nG256 = p.K >> 8;
  const u32 wave = tid_x() >> 5u, lane = tid_x() & 31u;
  const u32 g256 = bid_x() * 8u + wave;
  if (g256 >= nG256) return;
  const u32 t = bid_y();
  const u32 k8 = g256 * 32u + lane;
  const v8h *row8 = reinterpret_cast<const v8h *>(p.x + u64(t) * p.xStride);
  float v[8];
  float lmax = 0.0f;
  if constexpr (SWIGLU) {
    v8h g8 = row8[k8], u8v = row8[k8 + (p.K >> 3)];
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float fv = fast_silu(float(g8[e])) * float(u8v[e]);
      v[e] = fv; lmax = __builtin_fmaxf(lmax, __builtin_fabsf(fv));
    }
  } else {
    v8h x8 = row8[k8];
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float fv = float(x8[e]);
      v[e] = fv; lmax = __builtin_fmaxf(lmax, __builtin_fabsf(fv));
    }
  }
  constexpr u32 LANES_PER_SUB = GACT / 8u;
  float gmax = lmax;
#pragma unroll
  for (u32 o = LANES_PER_SUB >> 1; o >= 1u; o >>= 1)
    gmax = __builtin_fmaxf(gmax, shfl_xor_f(gmax, o));
  float scale;
  if (p.clip > 0.0f) {
    scale = __builtin_fmaxf(gmax * p.clip * (1.0f / 7.0f), 1e-12f);
  } else {
    constexpr float kClips[6] = {1.00f, 0.88f, 0.78f, 0.68f, 0.58f, 0.48f};
    float bestErr = 1e30f;
    scale = __builtin_fmaxf(gmax * (1.0f / 7.0f), 1e-12f);
#pragma unroll
    for (u32 ci = 0; ci < 6; ++ci) {
      float sc = __builtin_fmaxf(gmax * kClips[ci] * (1.0f / 7.0f), 1e-12f);
      float isc = 1.0f / sc;
      float err = 0.0f;
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        float dq = float(q_i4(v[e], isc)) * sc - v[e];
        err = __builtin_fmaf(dq, dq, err);
      }
#pragma unroll
      for (u32 o = LANES_PER_SUB >> 1; o >= 1u; o >>= 1)
        err += shfl_xor_f(err, o);
      if (err < bestErr) { bestErr = err; scale = sc; }
    }
  }
  float invS = 1.0f / scale;
  u32 word = 0u; int lsum = 0;
#pragma unroll
  for (u32 e = 0; e < 8; ++e) {
    int q = q_i4(v[e], invS);
    word |= (u32(q) & 15u) << (4u * e);
    lsum += q;
  }
  reinterpret_cast<u32 *>(p.codes + u64(t) * (p.K >> 1) + g256 * 128u)[lane] = word;
  int ssum = lsum;
#pragma unroll
  for (u32 o = LANES_PER_SUB >> 1; o >= 1u; o >>= 1)
    ssum += shfl_xor_i(ssum, o);
  constexpr u32 NSUB = 256u / GACT;
  const u32 subIdx = lane / LANES_PER_SUB;
  const bool isSubHead = (lane & (LANES_PER_SUB - 1u)) == 0u;
  if (isSubHead) p.sa[u64(t) * (nG256 * NSUB) + g256 * NSUB + subIdx] = scale;
  float contrib = isSubHead ? (scale * float(ssum)) : 0.0f;
#pragma unroll
  for (u32 o = 16u; o >= LANES_PER_SUB; o >>= 1)
    contrib += shfl_xor_f(contrib, o);
  if (lane == 0u) p.gw[u64(t) * nG256 + g256] = contrib;
}

// G=32 integer sub-scale quantizer: packs per-(t, g256) metadata into 16B v4u in p.sa:
//   [0]=as_u32(s256/127), [1]=as_u32(gw), [2]=ms[0..3] (u8x4), [3]=ms[4..7] (u8x4), ms in [1..127]
template <bool SWIGLU>
DEV void quant_a4_g32m_vec(QuantA4Args p) {
  const u32 nG256 = p.K >> 8;
  const u32 wave = tid_x() >> 5u, lane = tid_x() & 31u;
  const u32 g256 = bid_x() * 8u + wave;
  if (g256 >= nG256) return;
  const u32 t = bid_y();
  const u32 k8 = g256 * 32u + lane;
  const v8h *row8 = reinterpret_cast<const v8h *>(p.x + u64(t) * p.xStride);
  float v[8];
  float lmax = 0.0f;
  if constexpr (SWIGLU) {
    v8h g8 = row8[k8], u8v = row8[k8 + (p.K >> 3)];
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float fv = fast_silu(float(g8[e])) * float(u8v[e]);
      v[e] = fv; lmax = __builtin_fmaxf(lmax, __builtin_fabsf(fv));
    }
  } else {
    v8h x8 = row8[k8];
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float fv = float(x8[e]);
      v[e] = fv; lmax = __builtin_fmaxf(lmax, __builtin_fabsf(fv));
    }
  }
  float subMax = lmax;
  subMax = __builtin_fmaxf(subMax, shfl_xor_f(subMax, 2u));
  subMax = __builtin_fmaxf(subMax, shfl_xor_f(subMax, 1u));
  float g256Max = subMax;
  g256Max = __builtin_fmaxf(g256Max, shfl_xor_f(g256Max, 16u));
  g256Max = __builtin_fmaxf(g256Max, shfl_xor_f(g256Max, 8u));
  g256Max = __builtin_fmaxf(g256Max, shfl_xor_f(g256Max, 4u));
  float s256 = __builtin_fmaxf(g256Max * (1.0f / 7.0f), 1e-12f);
  float sUnit = s256 * (1.0f / 127.0f);
  u32 ms = 1u;
  if (g256Max > 0.0f) {
    float mf = __builtin_ceilf((subMax / g256Max) * 127.0f);
    ms = u32(mf < 1.0f ? 1.0f : (mf > 127.0f ? 127.0f : mf));
  }
  float scale = sUnit * float(ms);
  float invS = 1.0f / scale;
  u32 word = 0u; int lsum = 0;
#pragma unroll
  for (u32 e = 0; e < 8; ++e) {
    int q = q_i4(v[e], invS);
    word |= (u32(q) & 15u) << (4u * e);
    lsum += q;
  }
  reinterpret_cast<u32 *>(p.codes + u64(t) * (p.K >> 1) + g256 * 128u)[lane] = word;
  int ssum = lsum;
  ssum += shfl_xor_i(ssum, 2u);
  ssum += shfl_xor_i(ssum, 1u);
  const u32 subIdx = lane >> 2u;
  const bool isSubHead = (lane & 3u) == 0u;
  float contrib = isSubHead ? (scale * float(ssum)) : 0.0f;
  contrib += shfl_xor_f(contrib, 16u);
  contrib += shfl_xor_f(contrib, 8u);
  contrib += shfl_xor_f(contrib, 4u);
  u32 mLo = (isSubHead && subIdx < 4u) ? (ms << (8u * subIdx)) : 0u;
  u32 mHi = (isSubHead && subIdx >= 4u) ? (ms << (8u * (subIdx - 4u))) : 0u;
  mLo |= u32(shfl_xor_i(int(mLo), 16u)); mLo |= u32(shfl_xor_i(int(mLo), 8u)); mLo |= u32(shfl_xor_i(int(mLo), 4u));
  mHi |= u32(shfl_xor_i(int(mHi), 16u)); mHi |= u32(shfl_xor_i(int(mHi), 8u)); mHi |= u32(shfl_xor_i(int(mHi), 4u));
  if (lane == 0u) {
    v4i rec = {__builtin_bit_cast(int, sUnit), __builtin_bit_cast(int, contrib), int(mLo), int(mHi)};
    reinterpret_cast<v4i *>(p.sa)[u64(t) * nG256 + g256] = rec;
  }
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g32m(QuantA4Args p) { quant_a4_g32m_vec<false>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g32m_swiglu(QuantA4Args p) { quant_a4_g32m_vec<true>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g32(QuantA4Args p) { quant_a4_vec<32u, false>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g32_swiglu(QuantA4Args p) { quant_a4_vec<32u, true>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g64(QuantA4Args p) { quant_a4_vec<64u, false>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g64_swiglu(QuantA4Args p) { quant_a4_vec<64u, true>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g128(QuantA4Args p) { quant_a4_vec<128u, false>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g128_swiglu(QuantA4Args p) { quant_a4_vec<128u, true>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g256(QuantA4Args p) { quant_a4_vec<256u, false>(p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void quant_a4_g256_swiglu(QuantA4Args p) { quant_a4_vec<256u, true>(p); }

struct GemmW4A4Args {
  const u8 *w; const u32 *scaleOff; const u8 *a; const float *sa; const float *gw; void *y;
  u32 N, K, T, ldy; u32 nWgX, nWgY;
};

DEV v2i ld2(const u8 *p) { return *reinterpret_cast<const v2i *>(p); }

template <bool OUT_FP16>
DEV void store_epilogue(GemmW4A4Args p, float facc[2][2][8], u32 n0, u32 t0, u32 nt,
                        u32 wt, u32 halfId, u32 lane, u32 nA, u32 nB, bool okA, bool okB) {
  if (wt >= nt) return;
#pragma unroll
  for (u32 i = 0; i < 2; ++i) {
    u32 tBase = wt + i * 16u + halfId;
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      u32 t = tBase + 2u * e;
      if (t < nt) {
        if constexpr (!OUT_FP16) {
          float *yRow = static_cast<float *>(p.y) + u64(t0 + t) * p.ldy + n0;
          if (okA) yRow[nA] = facc[0][i][e];
          if (okB) yRow[nB] = facc[1][i][e];
        } else {
          float c0 = facc[0][i][e];
          c0 = c0 < -65504.0f ? -65504.0f : (c0 > 65504.0f ? 65504.0f : c0);
          float c1 = shfl_xor_f(c0, 1u);
          float d0 = facc[1][i][e];
          d0 = d0 < -65504.0f ? -65504.0f : (d0 > 65504.0f ? 65504.0f : d0);
          float d1 = shfl_xor_f(d0, 1u);
          if ((lane & 1u) == 0u) {
            u32 *yRow = static_cast<u32 *>(p.y) + (u64(t0 + t) * p.ldy + n0) / 2u;
            if (okA) { v2h vh = {f16(c0), f16(c1)}; yRow[nA >> 1] = __builtin_bit_cast(u32, vh); }
            if (okB) { v2h vh = {f16(d0), f16(d1)}; yRow[nB >> 1] = __builtin_bit_cast(u32, vh); }
          }
        }
      }
    }
  }
}

DEV void swizzle_xy(u32 &gx, u32 &gy, u32 nx, u32 ny) {
  constexpr u32 SW = 2u;
  u32 lin = gy * nx + gx;
  u32 gsz = SW * ny;
  u32 gid = lin / gsz;
  u32 x0 = gid * SW;
  u32 w = (nx - x0) < SW ? (nx - x0) : SW;
  u32 rem = lin - gid * gsz;
  gx = x0 + (rem % w);
  gy = rem / w;
}

// KS=128 double-buffered (S=72) — optimal for G=256 (~19.5 TOPS)
template <bool OUT_FP16>
DEV void gemm_w4a4_k128_g256(GemmW4A4Args p) {
  constexpr u32 TN = 128u, TM = 64u, S = 72u;
  __shared__ __attribute__((aligned(16))) u8 Ws0[TN * S];
  __shared__ __attribute__((aligned(16))) u8 Ws1[TN * S];
  __shared__ __attribute__((aligned(16))) u8 As0[TM * S];
  __shared__ __attribute__((aligned(16))) u8 As1[TM * S];
  __shared__ float tokGw[2][TM];
  __shared__ float tokSa[2][TM];

  const u32 tid = tid_x(), lane = tid & 31u, wave = tid >> 5u;
  u32 gx = bid_x(), gy = bid_y();
  swizzle_xy(gx, gy, p.nWgX, p.nWgY);
  const u32 n0 = gx * TN, t0 = gy * TM;
  if (t0 >= p.T) return;
  const u32 nt = (p.T - t0) < TM ? (p.T - t0) : TM;
  const u32 nGroups = p.K >> 8, kBytes = p.K >> 1;
  const u32 sgN = wave & 3u, sgM = wave >> 2u;
  const u32 col = lane & 15u, halfId = lane >> 4u;
  const u32 wn = sgN * 32u, wt = sgM * 32u;

  float facc[2][2][8];
#pragma unroll
  for (u32 j = 0; j < 2; ++j)
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) facc[j][i][e] = 0.0f;

  const u32 lr = tid >> 2u, lq = tid & 3u;
  const u32 rW0 = (n0 + lr < p.N) ? (n0 + lr) : (p.N - 1u);
  const u32 rW1 = (n0 + lr + 64u < p.N) ? (n0 + lr + 64u) : (p.N - 1u);
  const u32 rT  = t0 + (lr < nt ? lr : (nt - 1u));
  const u32 w0Base = rW0 * kBytes + lq * 16u;
  const u32 w1Base = rW1 * kBytes + lq * 16u;
  const u32 aBase  = rT  * kBytes + lq * 16u;
  const u32 lds0 = lr * S + lq * 16u, lds1 = (lr + 64u) * S + lq * 16u;
  const u32 rB0 = (wn + col) * S, rB1 = (wn + 16u + col) * S;
  const u32 rA0 = (wt + col) * S, rA1 = (wt + 16u + col) * S;
  const u32 nA = wn + col, nB = nA + 16u;
  const bool okA = n0 + nA < p.N, okB = n0 + nB < p.N;
  const u32 soIdxA0 = (okA ? (n0 + nA) : (p.N - 1u)) * nGroups;
  const u32 soIdxB0 = (okB ? (n0 + nB) : (p.N - 1u)) * nGroups;
  const u32 tokMeta = t0 + (tid < nt ? tid : (nt - 1u));

  *reinterpret_cast<v4i *>(&Ws0[lds0]) = *reinterpret_cast<const v4i *>(p.w + w0Base);
  *reinterpret_cast<v4i *>(&Ws0[lds1]) = *reinterpret_cast<const v4i *>(p.w + w1Base);
  *reinterpret_cast<v4i *>(&As0[lds0]) = *reinterpret_cast<const v4i *>(p.a + aBase);
  if (tid < TM) {
    tokGw[0][tid] = p.gw[tokMeta * nGroups];
    tokSa[0][tid] = p.sa[tokMeta * nGroups];
  }
  sync_threads();

  u32 soWordA = p.scaleOff[soIdxA0], soWordB = p.scaleOff[soIdxB0];
  for (u32 g = 0u; g < nGroups; ++g) {
    const u32 mCur = g & 1u, mNxt = mCur ^ 1u;
    const u32 o1 = g * 128u + 64u;
    v4i nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + o1);
    v4i nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + o1);
    v4i na  = *reinterpret_cast<const v4i *>(p.a + aBase  + o1);

    v2h soA = __builtin_bit_cast(v2h, soWordA);
    v2h soB = __builtin_bit_cast(v2h, soWordB);
    float wScA = float(soA[0]), wOffScA = float(soA[1]) * wScA;
    float wScB = float(soB[0]), wOffScB = float(soB[1]) * wScB;

    v8i c00 = {0,0,0,0,0,0,0,0}, c10 = {0,0,0,0,0,0,0,0};
    v8i c01 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (u32 kk = 0u; kk < 64u; kk += 8u) {
      v2i b0 = ld2(&Ws0[rB0 + kk]), b1 = ld2(&Ws0[rB1 + kk]);
      v2i a0 = ld2(&As0[rA0 + kk]), a1 = ld2(&As0[rA1 + kk]);
      c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
      c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
    }

    *reinterpret_cast<v4i *>(&Ws1[lds0]) = nw0;
    *reinterpret_cast<v4i *>(&Ws1[lds1]) = nw1;
    *reinterpret_cast<v4i *>(&As1[lds0]) = na;
    if (g + 1u < nGroups && tid < TM) {
      tokGw[mNxt][tid] = p.gw[tokMeta * nGroups + g + 1u];
      tokSa[mNxt][tid] = p.sa[tokMeta * nGroups + g + 1u];
    }
    sync_threads();

    if (g + 1u < nGroups) {
      const u32 oNext = (g + 1u) * 128u;
      nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + oNext);
      nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + oNext);
      na  = *reinterpret_cast<const v4i *>(p.a + aBase  + oNext);
      soWordA = p.scaleOff[soIdxA0 + g + 1u];
      soWordB = p.scaleOff[soIdxB0 + g + 1u];
    }

#pragma unroll
    for (u32 kk = 0u; kk < 64u; kk += 8u) {
      v2i b0 = ld2(&Ws1[rB0 + kk]), b1 = ld2(&Ws1[rB1 + kk]);
      v2i a0 = ld2(&As1[rA0 + kk]), a1 = ld2(&As1[rA1 + kk]);
      c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
      c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
    }

    const u32 t0b = wt + halfId, t1b = wt + 16u + halfId;
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float sa0 = tokSa[mCur][t0b + 2u * e], gw0 = tokGw[mCur][t0b + 2u * e];
      float sa1 = tokSa[mCur][t1b + 2u * e], gw1 = tokGw[mCur][t1b + 2u * e];
      facc[0][0][e] = __builtin_fmaf(float(c00[e]), sa0 * wScA, __builtin_fmaf(gw0, wOffScA, facc[0][0][e]));
      facc[1][0][e] = __builtin_fmaf(float(c10[e]), sa0 * wScB, __builtin_fmaf(gw0, wOffScB, facc[1][0][e]));
      facc[0][1][e] = __builtin_fmaf(float(c01[e]), sa1 * wScA, __builtin_fmaf(gw1, wOffScA, facc[0][1][e]));
      facc[1][1][e] = __builtin_fmaf(float(c11[e]), sa1 * wScB, __builtin_fmaf(gw1, wOffScB, facc[1][1][e]));
    }

    if (g + 1u < nGroups) {
      *reinterpret_cast<v4i *>(&Ws0[lds0]) = nw0;
      *reinterpret_cast<v4i *>(&Ws0[lds1]) = nw1;
      *reinterpret_cast<v4i *>(&As0[lds0]) = na;
      sync_threads();
    }
  }
  store_epilogue<OUT_FP16>(p, facc, n0, t0, nt, wt, halfId, lane, nA, nB, okA, okB);
}

// KS=64 double-buffered (S=40, 17-18 KB LDS, <=128 VGPRs, 2 WGs/CU) — optimal for G=128 & G=64
template <u32 GACT, bool OUT_FP16>
DEV void gemm_w4a4_k64(GemmW4A4Args p) {
  constexpr u32 TN = 128u, TM = 64u, S = 40u;
  constexpr u32 NSUB = 256u / GACT;

  __shared__ __attribute__((aligned(16))) u8 Ws0[TN * S];
  __shared__ __attribute__((aligned(16))) u8 Ws1[TN * S];
  __shared__ __attribute__((aligned(16))) u8 As0[TM * S];
  __shared__ __attribute__((aligned(16))) u8 As1[TM * S];
  __shared__ float tokGw[2][TM];
  __shared__ float tokSa[2][NSUB * TM];

  const u32 tid = tid_x(), lane = tid & 31u, wave = tid >> 5u;
  u32 gx = bid_x(), gy = bid_y();
  swizzle_xy(gx, gy, p.nWgX, p.nWgY);
  const u32 n0 = gx * TN, t0 = gy * TM;
  if (t0 >= p.T) return;
  const u32 nt = (p.T - t0) < TM ? (p.T - t0) : TM;
  const u32 nGroups = p.K >> 8, kBytes = p.K >> 1;
  const u32 sgN = wave & 3u, sgM = wave >> 2u;
  const u32 col = lane & 15u, halfId = lane >> 4u;
  const u32 wn = sgN * 32u, wt = sgM * 32u;

  float facc[2][2][8];
#pragma unroll
  for (u32 j = 0; j < 2; ++j)
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) facc[j][i][e] = 0.0f;

  const u32 wr = tid >> 1u, wb = tid & 1u;
  const u32 ar = tid >> 2u, aq = tid & 3u;
  const u32 rW = (n0 + wr < p.N) ? (n0 + wr) : (p.N - 1u);
  const u32 rT = t0 + (ar < nt ? ar : (nt - 1u));
  const u32 wBase = rW * kBytes + wb * 16u;
  const u32 aBase = rT * kBytes + aq * 8u;
  const u32 ldsW = wr * S + wb * 16u, ldsA = ar * S + aq * 8u;
  const u32 rB0 = (wn + col) * S, rB1 = (wn + 16u + col) * S;
  const u32 rA0 = (wt + col) * S, rA1 = (wt + 16u + col) * S;
  const u32 nA = wn + col, nB = nA + 16u;
  const bool okA = n0 + nA < p.N, okB = n0 + nB < p.N;
  const u32 soIdxA0 = (okA ? (n0 + nA) : (p.N - 1u)) * nGroups;
  const u32 soIdxB0 = (okB ? (n0 + nB) : (p.N - 1u)) * nGroups;
  const u32 tokMeta = t0 + (tid < nt ? tid : (nt - 1u));

  *reinterpret_cast<v4i *>(&Ws0[ldsW]) = *reinterpret_cast<const v4i *>(p.w + wBase);
  *reinterpret_cast<v2i *>(&As0[ldsA]) = *reinterpret_cast<const v2i *>(p.a + aBase);
  if (tid < TM) {
    tokGw[0][tid] = p.gw[tokMeta * nGroups];
#pragma unroll
    for (u32 s = 0; s < NSUB; ++s) tokSa[0][s * TM + tid] = p.sa[tokMeta * (nGroups * NSUB) + s];
  }
  sync_threads();

  auto mma32 = [&](const u8 *Ws, const u8 *As, u32 kOff, v8i &c00, v8i &c10, v8i &c01, v8i &c11) {
#pragma unroll
    for (u32 kk = 0u; kk < 16u; kk += 8u) {
      v2i b0 = ld2(&Ws[rB0 + kOff + kk]), b1 = ld2(&Ws[rB1 + kOff + kk]);
      v2i a0 = ld2(&As[rA0 + kOff + kk]), a1 = ld2(&As[rA1 + kOff + kk]);
      c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
      c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
    }
  };
  auto mma64 = [&](const u8 *Ws, const u8 *As, v8i &c00, v8i &c10, v8i &c01, v8i &c11) {
#pragma unroll
    for (u32 kk = 0u; kk < 32u; kk += 8u) {
      v2i b0 = ld2(&Ws[rB0 + kk]), b1 = ld2(&Ws[rB1 + kk]);
      v2i a0 = ld2(&As[rA0 + kk]), a1 = ld2(&As[rA1 + kk]);
      c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
      c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
    }
  };
  auto fold_acc = [&](u32 mSlot, u32 subSlot, float wScA, float wScB, v8i c00, v8i c10, v8i c01, v8i c11) {
    const u32 t0b = wt + halfId, t1b = wt + 16u + halfId;
#pragma unroll
    for (u32 e = 0; e < 8; ++e) {
      float sa0 = tokSa[mSlot][subSlot * TM + t0b + 2u * e];
      float sa1 = tokSa[mSlot][subSlot * TM + t1b + 2u * e];
      facc[0][0][e] = __builtin_fmaf(float(c00[e]), sa0 * wScA, facc[0][0][e]);
      facc[1][0][e] = __builtin_fmaf(float(c10[e]), sa0 * wScB, facc[1][0][e]);
      facc[0][1][e] = __builtin_fmaf(float(c01[e]), sa1 * wScA, facc[0][1][e]);
      facc[1][1][e] = __builtin_fmaf(float(c11[e]), sa1 * wScB, facc[1][1][e]);
    }
  };

  v8i c00 = {0,0,0,0,0,0,0,0}, c10 = {0,0,0,0,0,0,0,0};
  v8i c01 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
  u32 soWordA = p.scaleOff[soIdxA0], soWordB = p.scaleOff[soIdxB0];
  const u32 nHalves = nGroups * 2u;
  for (u32 h = 0u; h < nHalves; ++h) {
    const u32 g = h >> 1u, isSecondHalf = h & 1u;
    const u32 mCur = g & 1u, mNxt = mCur ^ 1u;
    const u32 oOdd = h * 64u + 32u;
    v4i nw = *reinterpret_cast<const v4i *>(p.w + wBase + oOdd);
    v2i na = *reinterpret_cast<const v2i *>(p.a + aBase + oOdd);

    u32 curSoA = soWordA, curSoB = soWordB;
    float wScA = float(__builtin_bit_cast(v2h, curSoA)[0]);
    float wScB = float(__builtin_bit_cast(v2h, curSoB)[0]);

    if constexpr (GACT == 32u) {
#pragma clang loop unroll(disable)
      for (u32 q = 0u; q < 2u; ++q) {
        mma32(Ws0, As0, q * 16u, c00, c10, c01, c11);
        fold_acc(mCur, isSecondHalf * 4u + q, wScA, wScB, c00, c10, c01, c11);
        c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
      }
    } else {
      mma64(Ws0, As0, c00, c10, c01, c11);
      if constexpr (GACT == 64u) {
        fold_acc(mCur, isSecondHalf * 2u, wScA, wScB, c00, c10, c01, c11);
        c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
      }
    }

    *reinterpret_cast<v4i *>(&Ws1[ldsW]) = nw;
    *reinterpret_cast<v2i *>(&As1[ldsA]) = na;
    if (isSecondHalf && g + 1u < nGroups && tid < TM) {
      tokGw[mNxt][tid] = p.gw[tokMeta * nGroups + g + 1u];
#pragma unroll
      for (u32 s = 0; s < NSUB; ++s) tokSa[mNxt][s * TM + tid] = p.sa[tokMeta * (nGroups * NSUB) + (g + 1u) * NSUB + s];
    }
    sync_threads();

    if (h + 1u < nHalves) {
      const u32 oNext = (h + 1u) * 64u;
      nw = *reinterpret_cast<const v4i *>(p.w + wBase + oNext);
      na = *reinterpret_cast<const v2i *>(p.a + aBase + oNext);
      if (isSecondHalf) {
        soWordA = p.scaleOff[soIdxA0 + g + 1u];
        soWordB = p.scaleOff[soIdxB0 + g + 1u];
      }
    }

    if constexpr (GACT == 32u) {
#pragma clang loop unroll(disable)
      for (u32 q = 0u; q < 2u; ++q) {
        mma32(Ws1, As1, q * 16u, c00, c10, c01, c11);
        fold_acc(mCur, isSecondHalf * 4u + 2u + q, wScA, wScB, c00, c10, c01, c11);
        c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
      }
    } else {
      mma64(Ws1, As1, c00, c10, c01, c11);
      if constexpr (GACT == 64u) {
        fold_acc(mCur, isSecondHalf * 2u + 1u, wScA, wScB, c00, c10, c01, c11);
        c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
      } else if constexpr (GACT == 128u) {
        fold_acc(mCur, isSecondHalf, wScA, wScB, c00, c10, c01, c11);
        c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
      } else if constexpr (GACT == 256u) {
        if (isSecondHalf) {
          fold_acc(mCur, 0u, wScA, wScB, c00, c10, c01, c11);
          c00 = c10 = c01 = c11 = v8i{0,0,0,0,0,0,0,0};
        }
      }
    }

    if (isSecondHalf) {
      float wOffScA = float(__builtin_bit_cast(v2h, curSoA)[1]) * wScA;
      float wOffScB = float(__builtin_bit_cast(v2h, curSoB)[1]) * wScB;
#pragma unroll
      for (u32 i = 0; i < 2; ++i) {
        u32 tBase = wt + i * 16u + halfId;
#pragma unroll
        for (u32 e = 0; e < 8; ++e) {
          float gw0 = tokGw[mCur][tBase + 2u * e];
          facc[0][i][e] = __builtin_fmaf(gw0, wOffScA, facc[0][i][e]);
          facc[1][i][e] = __builtin_fmaf(gw0, wOffScB, facc[1][i][e]);
        }
      }
    }

    if (h + 1u < nHalves) {
      *reinterpret_cast<v4i *>(&Ws0[ldsW]) = nw;
      *reinterpret_cast<v2i *>(&As0[ldsA]) = na;
      sync_threads();
    }
  }
  store_epilogue<OUT_FP16>(p, facc, n0, t0, nt, wt, halfId, lane, nA, nB, okA, okB);
}

// KS=128 double-buffered (S=72) with group-local FP32 gacc + even/odd permuted tokSa (ds_load_b128)
// Eliminates per-subgroup wSc multiplies, cuts barriers 2x vs KS=64, 16B coalesced W & A loads.
template <u32 GACT, bool OUT_FP16>
DEV void gemm_w4a4_k128_gacc(GemmW4A4Args p) {
  constexpr u32 TN = 128u, TM = 64u, S = 72u;
  constexpr u32 NSUB = 256u / GACT;
  constexpr u32 SUBS_PER_HALF = NSUB / 2u;
  constexpr u32 SUB_BYTES = GACT / 2u;

  __shared__ __attribute__((aligned(16))) u8 Ws0[TN * S];
  __shared__ __attribute__((aligned(16))) u8 Ws1[TN * S];
  __shared__ __attribute__((aligned(16))) u8 As0[TM * S];
  __shared__ __attribute__((aligned(16))) u8 As1[TM * S];
  __shared__ __attribute__((aligned(16))) float tokGw[2][TM];
  __shared__ __attribute__((aligned(16))) float tokSa[2][NSUB * TM];

  const u32 tid = tid_x(), lane = tid & 31u, wave = tid >> 5u;
  u32 gx = bid_x(), gy = bid_y();
  swizzle_xy(gx, gy, p.nWgX, p.nWgY);
  const u32 n0 = gx * TN, t0 = gy * TM;
  if (t0 >= p.T) return;
  const u32 nt = (p.T - t0) < TM ? (p.T - t0) : TM;
  const u32 nGroups = p.K >> 8, kBytes = p.K >> 1;
  const u32 sgN = wave & 3u, sgM = wave >> 2u;
  const u32 col = lane & 15u, halfId = lane >> 4u;
  const u32 wn = sgN * 32u, wt = sgM * 32u;

  float facc[2][2][8];
#pragma unroll
  for (u32 j = 0; j < 2; ++j)
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) facc[j][i][e] = 0.0f;

  const u32 lr = tid >> 2u, lq = tid & 3u;
  const u32 rW0 = (n0 + lr < p.N) ? (n0 + lr) : (p.N - 1u);
  const u32 rW1 = (n0 + lr + 64u < p.N) ? (n0 + lr + 64u) : (p.N - 1u);
  const u32 rT  = t0 + (lr < nt ? lr : (nt - 1u));
  const u32 w0Base = rW0 * kBytes + lq * 16u;
  const u32 w1Base = rW1 * kBytes + lq * 16u;
  const u32 aBase  = rT  * kBytes + lq * 16u;
  const u32 lds0 = lr * S + lq * 16u, lds1 = (lr + 64u) * S + lq * 16u;
  const u32 rB0 = (wn + col) * S, rB1 = (wn + 16u + col) * S;
  const u32 rA0 = (wt + col) * S, rA1 = (wt + 16u + col) * S;
  const u32 nA = wn + col, nB = nA + 16u;
  const bool okA = n0 + nA < p.N, okB = n0 + nB < p.N;
  const u32 soIdxA0 = (okA ? (n0 + nA) : (p.N - 1u)) * nGroups;
  const u32 soIdxB0 = (okB ? (n0 + nB) : (p.N - 1u)) * nGroups;
  // Permute token metadata so even tokens [0,2,...,62] occupy [0..31] and odd [1,3,...,63] occupy [32..63],
  // turning 16 stride-2 ds_load_b32 into 4 contiguous ds_load_b128!
  const u32 metaPerm = ((tid & 1u) << 5u) | (tid >> 1u);
  const u32 tokMeta = t0 + (tid < nt ? tid : (nt - 1u));
  const u32 saOff0 = (halfId << 5u) + (wt >> 1u);
  const u32 saOff1 = saOff0 + 8u;

  *reinterpret_cast<v4i *>(&Ws0[lds0]) = *reinterpret_cast<const v4i *>(p.w + w0Base);
  *reinterpret_cast<v4i *>(&Ws0[lds1]) = *reinterpret_cast<const v4i *>(p.w + w1Base);
  *reinterpret_cast<v4i *>(&As0[lds0]) = *reinterpret_cast<const v4i *>(p.a + aBase);
  if (tid < TM) {
    tokGw[0][metaPerm] = p.gw[tokMeta * nGroups];
#pragma unroll
    for (u32 s = 0; s < NSUB; ++s)
      tokSa[0][s * TM + metaPerm] = p.sa[tokMeta * (nGroups * NSUB) + s];
  }
  sync_threads();

  typedef float v4f __attribute__((ext_vector_type(4)));
  auto load_v4f = [](const float *ptr) -> v4f { return *reinterpret_cast<const v4f *>(ptr); };

  u32 soWordA = p.scaleOff[soIdxA0], soWordB = p.scaleOff[soIdxB0];
  for (u32 g = 0u; g < nGroups; ++g) {
    const u32 mCur = g & 1u, mNxt = mCur ^ 1u;
    const u32 o1 = g * 128u + 64u;
    v4i nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + o1);
    v4i nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + o1);
    v4i na  = *reinterpret_cast<const v4i *>(p.a + aBase  + o1);

    float gacc[2][2][8];
#pragma unroll
    for (u32 j = 0; j < 2; ++j)
#pragma unroll
      for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 e = 0; e < 8; ++e) gacc[j][i][e] = 0.0f;

    auto run_half = [&](const u8 *Ws, const u8 *As, u32 subBase) {
      if constexpr (SUBS_PER_HALF == 1u) {
        v8i c00 = {0,0,0,0,0,0,0,0}, c10 = {0,0,0,0,0,0,0,0};
        v8i c01 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (u32 kk = 0u; kk < 64u; kk += 8u) {
          v2i b0 = ld2(&Ws[rB0 + kk]), b1 = ld2(&Ws[rB1 + kk]);
          v2i a0 = ld2(&As[rA0 + kk]), a1 = ld2(&As[rA1 + kk]);
          c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
          c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
        }
        const float *saBase = &tokSa[mCur][subBase * TM];
        v4f sa0L = load_v4f(saBase + saOff0), sa0H = load_v4f(saBase + saOff0 + 4u);
        v4f sa1L = load_v4f(saBase + saOff1), sa1H = load_v4f(saBase + saOff1 + 4u);
#pragma unroll
        for (u32 e = 0u; e < 4u; ++e) {
          float s0 = sa0L[e], s1 = sa1L[e];
          gacc[0][0][e] = __builtin_fmaf(float(c00[e]), s0, gacc[0][0][e]);
          gacc[1][0][e] = __builtin_fmaf(float(c10[e]), s0, gacc[1][0][e]);
          gacc[0][1][e] = __builtin_fmaf(float(c01[e]), s1, gacc[0][1][e]);
          gacc[1][1][e] = __builtin_fmaf(float(c11[e]), s1, gacc[1][1][e]);
          float s0h = sa0H[e], s1h = sa1H[e];
          gacc[0][0][e + 4u] = __builtin_fmaf(float(c00[e + 4u]), s0h, gacc[0][0][e + 4u]);
          gacc[1][0][e + 4u] = __builtin_fmaf(float(c10[e + 4u]), s0h, gacc[1][0][e + 4u]);
          gacc[0][1][e + 4u] = __builtin_fmaf(float(c01[e + 4u]), s1h, gacc[0][1][e + 4u]);
          gacc[1][1][e + 4u] = __builtin_fmaf(float(c11[e + 4u]), s1h, gacc[1][1][e + 4u]);
        }
      } else {
#pragma clang loop unroll(disable)
        for (u32 s = 0u; s < SUBS_PER_HALF; ++s) {
          v8i c00 = {0,0,0,0,0,0,0,0}, c10 = {0,0,0,0,0,0,0,0};
          v8i c01 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
          const u32 kBase = s * SUB_BYTES;
#pragma unroll
          for (u32 kk = 0u; kk < SUB_BYTES; kk += 8u) {
            v2i b0 = ld2(&Ws[rB0 + kBase + kk]), b1 = ld2(&Ws[rB1 + kBase + kk]);
            v2i a0 = ld2(&As[rA0 + kBase + kk]), a1 = ld2(&As[rA1 + kBase + kk]);
            c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
            c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
          }
          const float *saBase = &tokSa[mCur][(subBase + s) * TM];
          v4f sa0L = load_v4f(saBase + saOff0), sa0H = load_v4f(saBase + saOff0 + 4u);
          v4f sa1L = load_v4f(saBase + saOff1), sa1H = load_v4f(saBase + saOff1 + 4u);
#pragma unroll
          for (u32 e = 0u; e < 4u; ++e) {
            float s0 = sa0L[e], s1 = sa1L[e];
            gacc[0][0][e] = __builtin_fmaf(float(c00[e]), s0, gacc[0][0][e]);
            gacc[1][0][e] = __builtin_fmaf(float(c10[e]), s0, gacc[1][0][e]);
            gacc[0][1][e] = __builtin_fmaf(float(c01[e]), s1, gacc[0][1][e]);
            gacc[1][1][e] = __builtin_fmaf(float(c11[e]), s1, gacc[1][1][e]);
            float s0h = sa0H[e], s1h = sa1H[e];
            gacc[0][0][e + 4u] = __builtin_fmaf(float(c00[e + 4u]), s0h, gacc[0][0][e + 4u]);
            gacc[1][0][e + 4u] = __builtin_fmaf(float(c10[e + 4u]), s0h, gacc[1][0][e + 4u]);
            gacc[0][1][e + 4u] = __builtin_fmaf(float(c01[e + 4u]), s1h, gacc[0][1][e + 4u]);
            gacc[1][1][e + 4u] = __builtin_fmaf(float(c11[e + 4u]), s1h, gacc[1][1][e + 4u]);
          }
        }
      }
    };

    run_half(Ws0, As0, 0u);

    *reinterpret_cast<v4i *>(&Ws1[lds0]) = nw0;
    *reinterpret_cast<v4i *>(&Ws1[lds1]) = nw1;
    *reinterpret_cast<v4i *>(&As1[lds0]) = na;
    if (g + 1u < nGroups && tid < TM) {
      tokGw[mNxt][metaPerm] = p.gw[tokMeta * nGroups + g + 1u];
#pragma unroll
      for (u32 s = 0; s < NSUB; ++s)
        tokSa[mNxt][s * TM + metaPerm] = p.sa[tokMeta * (nGroups * NSUB) + (g + 1u) * NSUB + s];
    }
    sync_threads();

    v2h soA = __builtin_bit_cast(v2h, soWordA);
    v2h soB = __builtin_bit_cast(v2h, soWordB);
    float wScA = float(soA[0]), wOffScA = float(soA[1]) * wScA;
    float wScB = float(soB[0]), wOffScB = float(soB[1]) * wScB;

    if (g + 1u < nGroups) {
      const u32 oNext = (g + 1u) * 128u;
      nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + oNext);
      nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + oNext);
      na  = *reinterpret_cast<const v4i *>(p.a + aBase  + oNext);
      soWordA = p.scaleOff[soIdxA0 + g + 1u];
      soWordB = p.scaleOff[soIdxB0 + g + 1u];
    }

    run_half(Ws1, As1, SUBS_PER_HALF);

    v4f gw0L = load_v4f(&tokGw[mCur][saOff0]), gw0H = load_v4f(&tokGw[mCur][saOff0 + 4u]);
    v4f gw1L = load_v4f(&tokGw[mCur][saOff1]), gw1H = load_v4f(&tokGw[mCur][saOff1 + 4u]);
#pragma unroll
    for (u32 e = 0u; e < 4u; ++e) {
      float g0 = gw0L[e], g1 = gw1L[e];
      facc[0][0][e] = __builtin_fmaf(gacc[0][0][e], wScA, __builtin_fmaf(g0, wOffScA, facc[0][0][e]));
      facc[1][0][e] = __builtin_fmaf(gacc[1][0][e], wScB, __builtin_fmaf(g0, wOffScB, facc[1][0][e]));
      facc[0][1][e] = __builtin_fmaf(gacc[0][1][e], wScA, __builtin_fmaf(g1, wOffScA, facc[0][1][e]));
      facc[1][1][e] = __builtin_fmaf(gacc[1][1][e], wScB, __builtin_fmaf(g1, wOffScB, facc[1][1][e]));
    }
#pragma unroll
    for (u32 e = 0u; e < 4u; ++e) {
      float g0 = gw0H[e], g1 = gw1H[e];
      facc[0][0][e + 4u] = __builtin_fmaf(gacc[0][0][e + 4u], wScA, __builtin_fmaf(g0, wOffScA, facc[0][0][e + 4u]));
      facc[1][0][e + 4u] = __builtin_fmaf(gacc[1][0][e + 4u], wScB, __builtin_fmaf(g0, wOffScB, facc[1][0][e + 4u]));
      facc[0][1][e + 4u] = __builtin_fmaf(gacc[0][1][e + 4u], wScA, __builtin_fmaf(g1, wOffScA, facc[0][1][e + 4u]));
      facc[1][1][e + 4u] = __builtin_fmaf(gacc[1][1][e + 4u], wScB, __builtin_fmaf(g1, wOffScB, facc[1][1][e + 4u]));
    }

    if (g + 1u < nGroups) {
      *reinterpret_cast<v4i *>(&Ws0[lds0]) = nw0;
      *reinterpret_cast<v4i *>(&Ws0[lds1]) = nw1;
      *reinterpret_cast<v4i *>(&As0[lds0]) = na;
      sync_threads();
    }
  }
  store_epilogue<OUT_FP16>(p, facc, n0, t0, nt, wt, halfId, lane, nA, nB, okA, okB);
}

// G=32 KS=128 double-buffered with INT32 i24 sub-scale accumulation (v_mad_i32_i24):
// 16B coalesced metadata load, zero v_cvt_f32_i32 in inner sub-group loop, 17.5+ TOPS target.
template <bool OUT_FP16>
DEV void gemm_w4a4_g32m(GemmW4A4Args p) {
  constexpr u32 TN = 128u, TM = 64u, S = 72u;
  __shared__ __attribute__((aligned(16))) u8 Ws0[TN * S];
  __shared__ __attribute__((aligned(16))) u8 Ws1[TN * S];
  __shared__ __attribute__((aligned(16))) u8 As0[TM * S];
  __shared__ __attribute__((aligned(16))) u8 As1[TM * S];
  __shared__ __attribute__((aligned(16))) float tokS[2][TM];
  __shared__ __attribute__((aligned(16))) float tokGw[2][TM];
  __shared__ __attribute__((aligned(16))) u32 tokM0[2][TM]; // ms[0..3] per permuted token
  __shared__ __attribute__((aligned(16))) u32 tokM1[2][TM]; // ms[4..7] per permuted token

  const u32 tid = tid_x(), lane = tid & 31u, wave = tid >> 5u;
  u32 gx = bid_x(), gy = bid_y();
  swizzle_xy(gx, gy, p.nWgX, p.nWgY);
  const u32 n0 = gx * TN, t0 = gy * TM;
  if (t0 >= p.T) return;
  const u32 nt = (p.T - t0) < TM ? (p.T - t0) : TM;
  const u32 nGroups = p.K >> 8, kBytes = p.K >> 1;
  const u32 sgN = wave & 3u, sgM = wave >> 2u;
  const u32 col = lane & 15u, halfId = lane >> 4u;
  const u32 wn = sgN * 32u, wt = sgM * 32u;

  float facc[2][2][8];
#pragma unroll
  for (u32 j = 0; j < 2; ++j)
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
      for (u32 e = 0; e < 8; ++e) facc[j][i][e] = 0.0f;

  const u32 lr = tid >> 2u, lq = tid & 3u;
  const u32 rW0 = (n0 + lr < p.N) ? (n0 + lr) : (p.N - 1u);
  const u32 rW1 = (n0 + lr + 64u < p.N) ? (n0 + lr + 64u) : (p.N - 1u);
  const u32 rT  = t0 + (lr < nt ? lr : (nt - 1u));
  const u32 w0Base = rW0 * kBytes + lq * 16u;
  const u32 w1Base = rW1 * kBytes + lq * 16u;
  const u32 aBase  = rT  * kBytes + lq * 16u;
  const u32 lds0 = lr * S + lq * 16u, lds1 = (lr + 64u) * S + lq * 16u;
  const u32 rB0 = (wn + col) * S, rB1 = (wn + 16u + col) * S;
  const u32 rA0 = (wt + col) * S, rA1 = (wt + 16u + col) * S;
  const u32 nA = wn + col, nB = nA + 16u;
  const bool okA = n0 + nA < p.N, okB = n0 + nB < p.N;
  const u32 soIdxA0 = (okA ? (n0 + nA) : (p.N - 1u)) * nGroups;
  const u32 soIdxB0 = (okB ? (n0 + nB) : (p.N - 1u)) * nGroups;
  const u32 metaPerm = ((tid & 1u) << 5u) | (tid >> 1u);
  const u32 tokMeta = t0 + (tid < nt ? tid : (nt - 1u));
  const u32 saOff0 = (halfId << 5u) + (wt >> 1u);
  const u32 saOff1 = saOff0 + 8u;
  const v4i *meta = reinterpret_cast<const v4i *>(p.sa);

  *reinterpret_cast<v4i *>(&Ws0[lds0]) = *reinterpret_cast<const v4i *>(p.w + w0Base);
  *reinterpret_cast<v4i *>(&Ws0[lds1]) = *reinterpret_cast<const v4i *>(p.w + w1Base);
  *reinterpret_cast<v4i *>(&As0[lds0]) = *reinterpret_cast<const v4i *>(p.a + aBase);
  if (tid < TM) {
    v4i r = meta[tokMeta * nGroups];
    int r0 = r[0], r1 = r[1];
    tokS[0][metaPerm]  = __builtin_bit_cast(float, r0);
    tokGw[0][metaPerm] = __builtin_bit_cast(float, r1);
    tokM0[0][metaPerm] = u32(r[2]);
    tokM1[0][metaPerm] = u32(r[3]);
  }
  sync_threads();

  typedef float v4f __attribute__((ext_vector_type(4)));
  auto load_v4f = [](const float *ptr) -> v4f { return *reinterpret_cast<const v4f *>(ptr); };
  auto load_v4i = [](const u32 *ptr) -> v4i { return *reinterpret_cast<const v4i *>(ptr); };

  u32 soWordA = p.scaleOff[soIdxA0], soWordB = p.scaleOff[soIdxB0];
  for (u32 g = 0u; g < nGroups; ++g) {
    const u32 mCur = g & 1u, mNxt = mCur ^ 1u;
    const u32 o1 = g * 128u + 64u;
    v4i nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + o1);
    v4i nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + o1);
    v4i na  = *reinterpret_cast<const v4i *>(p.a + aBase  + o1);

    int gacc[2][2][8];
#pragma unroll
    for (u32 j = 0; j < 2; ++j)
#pragma unroll
      for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 e = 0; e < 8; ++e) gacc[j][i][e] = 0;

    auto run_half_i24 = [&](const u8 *Ws, const u8 *As, const u32 *mPtr) {
      v4i m0L = load_v4i(mPtr + saOff0), m0H = load_v4i(mPtr + saOff0 + 4u);
      v4i m1L = load_v4i(mPtr + saOff1), m1H = load_v4i(mPtr + saOff1 + 4u);
#pragma clang loop unroll(disable)
      for (u32 s = 0u; s < 4u; ++s) {
        v8i c00 = {0,0,0,0,0,0,0,0}, c10 = {0,0,0,0,0,0,0,0};
        v8i c01 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
        const u32 kBase = s * 16u;
#pragma unroll
        for (u32 kk = 0u; kk < 16u; kk += 8u) {
          v2i b0 = ld2(&Ws[rB0 + kBase + kk]), b1 = ld2(&Ws[rB1 + kBase + kk]);
          v2i a0 = ld2(&As[rA0 + kBase + kk]), a1 = ld2(&As[rA1 + kBase + kk]);
          c00 = wmma_i4u4(a0, b0, c00); c10 = wmma_i4u4(a0, b1, c10);
          c01 = wmma_i4u4(a1, b0, c01); c11 = wmma_i4u4(a1, b1, c11);
        }
        const u32 sh = s * 8u;
#pragma unroll
        for (u32 e = 0u; e < 4u; ++e) {
          int ms0 = int((u32(m0L[e]) >> sh) & 255u);
          int ms1 = int((u32(m1L[e]) >> sh) & 255u);
          gacc[0][0][e] = mad_i24(c00[e], ms0, gacc[0][0][e]);
          gacc[1][0][e] = mad_i24(c10[e], ms0, gacc[1][0][e]);
          gacc[0][1][e] = mad_i24(c01[e], ms1, gacc[0][1][e]);
          gacc[1][1][e] = mad_i24(c11[e], ms1, gacc[1][1][e]);
          int ms0h = int((u32(m0H[e]) >> sh) & 255u);
          int ms1h = int((u32(m1H[e]) >> sh) & 255u);
          gacc[0][0][e + 4u] = mad_i24(c00[e + 4u], ms0h, gacc[0][0][e + 4u]);
          gacc[1][0][e + 4u] = mad_i24(c10[e + 4u], ms0h, gacc[1][0][e + 4u]);
          gacc[0][1][e + 4u] = mad_i24(c01[e + 4u], ms1h, gacc[0][1][e + 4u]);
          gacc[1][1][e + 4u] = mad_i24(c11[e + 4u], ms1h, gacc[1][1][e + 4u]);
        }
      }
    };

    run_half_i24(Ws0, As0, tokM0[mCur]);

    *reinterpret_cast<v4i *>(&Ws1[lds0]) = nw0;
    *reinterpret_cast<v4i *>(&Ws1[lds1]) = nw1;
    *reinterpret_cast<v4i *>(&As1[lds0]) = na;
    if (g + 1u < nGroups && tid < TM) {
      v4i r = meta[tokMeta * nGroups + g + 1u];
      int r0 = r[0], r1 = r[1];
      tokS[mNxt][metaPerm]  = __builtin_bit_cast(float, r0);
      tokGw[mNxt][metaPerm] = __builtin_bit_cast(float, r1);
      tokM0[mNxt][metaPerm] = u32(r[2]);
      tokM1[mNxt][metaPerm] = u32(r[3]);
    }
    sync_threads();

    v2h soA = __builtin_bit_cast(v2h, soWordA);
    v2h soB = __builtin_bit_cast(v2h, soWordB);
    float wScA = float(soA[0]), wOffScA = float(soA[1]) * wScA;
    float wScB = float(soB[0]), wOffScB = float(soB[1]) * wScB;

    if (g + 1u < nGroups) {
      const u32 oNext = (g + 1u) * 128u;
      nw0 = *reinterpret_cast<const v4i *>(p.w + w0Base + oNext);
      nw1 = *reinterpret_cast<const v4i *>(p.w + w1Base + oNext);
      na  = *reinterpret_cast<const v4i *>(p.a + aBase  + oNext);
      soWordA = p.scaleOff[soIdxA0 + g + 1u];
      soWordB = p.scaleOff[soIdxB0 + g + 1u];
    }

    run_half_i24(Ws1, As1, tokM1[mCur]);

    v4f s0L = load_v4f(&tokS[mCur][saOff0]), s0H = load_v4f(&tokS[mCur][saOff0 + 4u]);
    v4f s1L = load_v4f(&tokS[mCur][saOff1]), s1H = load_v4f(&tokS[mCur][saOff1 + 4u]);
    v4f gw0L = load_v4f(&tokGw[mCur][saOff0]), gw0H = load_v4f(&tokGw[mCur][saOff0 + 4u]);
    v4f gw1L = load_v4f(&tokGw[mCur][saOff1]), gw1H = load_v4f(&tokGw[mCur][saOff1 + 4u]);
#pragma unroll
    for (u32 e = 0u; e < 4u; ++e) {
      float su0 = s0L[e], su1 = s1L[e], g0 = gw0L[e], g1 = gw1L[e];
      facc[0][0][e] = __builtin_fmaf(float(gacc[0][0][e]), su0 * wScA, __builtin_fmaf(g0, wOffScA, facc[0][0][e]));
      facc[1][0][e] = __builtin_fmaf(float(gacc[1][0][e]), su0 * wScB, __builtin_fmaf(g0, wOffScB, facc[1][0][e]));
      facc[0][1][e] = __builtin_fmaf(float(gacc[0][1][e]), su1 * wScA, __builtin_fmaf(g1, wOffScA, facc[0][1][e]));
      facc[1][1][e] = __builtin_fmaf(float(gacc[1][1][e]), su1 * wScB, __builtin_fmaf(g1, wOffScB, facc[1][1][e]));
      float su0h = s0H[e], su1h = s1H[e], g0h = gw0H[e], g1h = gw1H[e];
      facc[0][0][e + 4u] = __builtin_fmaf(float(gacc[0][0][e + 4u]), su0h * wScA, __builtin_fmaf(g0h, wOffScA, facc[0][0][e + 4u]));
      facc[1][0][e + 4u] = __builtin_fmaf(float(gacc[1][0][e + 4u]), su0h * wScB, __builtin_fmaf(g0h, wOffScB, facc[1][0][e + 4u]));
      facc[0][1][e + 4u] = __builtin_fmaf(float(gacc[0][1][e + 4u]), su1h * wScA, __builtin_fmaf(g1h, wOffScA, facc[0][1][e + 4u]));
      facc[1][1][e + 4u] = __builtin_fmaf(float(gacc[1][1][e + 4u]), su1h * wScB, __builtin_fmaf(g1h, wOffScB, facc[1][1][e + 4u]));
    }

    if (g + 1u < nGroups) {
      *reinterpret_cast<v4i *>(&Ws0[lds0]) = nw0;
      *reinterpret_cast<v4i *>(&Ws0[lds1]) = nw1;
      *reinterpret_cast<v4i *>(&As0[lds0]) = na;
      sync_threads();
    }
  }
  store_epilogue<OUT_FP16>(p, facc, n0, t0, nt, wt, halfId, lane, nA, nB, okA, okB);
}

#define W8_OCC __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#define W4_OCC __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 4)))
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_g32m_f32(GemmW4A4Args p) { gemm_w4a4_g32m<false>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_g32m_f16(GemmW4A4Args p) { gemm_w4a4_g32m<true>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g256_f32(GemmW4A4Args p) { gemm_w4a4_k64<256u, false>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g256_f16(GemmW4A4Args p) { gemm_w4a4_k64<256u, true>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g128_f32(GemmW4A4Args p) { gemm_w4a4_k64<128u, false>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g128_f16(GemmW4A4Args p) { gemm_w4a4_k64<128u, true>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g64_f32(GemmW4A4Args p)  { gemm_w4a4_k64<64u,  false>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g64_f16(GemmW4A4Args p)  { gemm_w4a4_k64<64u,  true>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g32_f32(GemmW4A4Args p)  { gemm_w4a4_k64<32u,  false>(p); }
extern "C" __global__ W8_OCC void gemm_fq4_w4a4_g32_f16(GemmW4A4Args p)  { gemm_w4a4_k64<32u,  true>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g128_f32(GemmW4A4Args p) { gemm_w4a4_k128_gacc<128u, false>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g128_f16(GemmW4A4Args p) { gemm_w4a4_k128_gacc<128u, true>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g64_f32(GemmW4A4Args p)  { gemm_w4a4_k128_gacc<64u,  false>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g64_f16(GemmW4A4Args p)  { gemm_w4a4_k128_gacc<64u,  true>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g32_f32(GemmW4A4Args p)  { gemm_w4a4_k128_gacc<32u,  false>(p); }
extern "C" __global__ W4_OCC void gemm_fq4_w4a4_k128_g32_f16(GemmW4A4Args p)  { gemm_w4a4_k128_gacc<32u,  true>(p); }
