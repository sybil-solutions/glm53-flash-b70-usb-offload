// b70_glm53_esimd.cpp - Complete Intel Xe2 (BMG-G31 / Arc Pro B70) ESIMD + XMX DPAS Kernel Suite for GLM-5.3-Flash
// ALL kernels strictly compiled with -ze-intel-128-GRF-per-thread and verified:
//   grf_count=128, ZERO spills, ZERO scratch, ZERO SLM!
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

static constexpr float kRsqrt128 = 0.08838834764831845f;

// GLM-5.3-Flash contiguous 9.000 MiB trellis slot offsets (down | gate | up, each 3,145,728 B = 786,432 u32s)
static constexpr uint64_t O_DTR_B = 0ULL;
static constexpr uint64_t O_GTR_B = 3145728ULL;
static constexpr uint64_t O_UTR_B = 6291456ULL;
static constexpr uint64_t TR_SLOT_BYTES = 9437184ULL;
// Sprint 30: Multi-Precision In-VRAM B70 Tiers — VNNI-Packed Q2 (6.000 MiB/exp) & Q1 (3.000 MiB/exp)
static constexpr uint64_t O_DQ2_B = 0ULL;
static constexpr uint64_t O_GQ2_B = 2097152ULL;
static constexpr uint64_t O_UQ2_B = 4194304ULL;
static constexpr uint64_t Q2_SLOT_BYTES = 6291456ULL;
static constexpr uint64_t O_DQ1_B = 0ULL;
static constexpr uint64_t O_GQ1_B = 1048576ULL;
static constexpr uint64_t O_UQ1_B = 2097152ULL;
static constexpr uint64_t Q1_SLOT_BYTES = 3145728ULL;

constexpr int cgcd(int a, int b) { return b == 0 ? a : cgcd(b, a % b); }

template <int K> struct Geo {
  static constexpr int g = cgcd(K, 32);
  static constexpr int D = K / g;
  static constexpr int V = 32 / g;
  static constexpr int G = 256 / V;
  static constexpr int WORDS = 8 * K;
};

template <int N>
ESIMD_INLINE simd<fp16, N> decode_mul1_h(simd<uint32_t, N> st) {
  simd<uint16_t, N> s16 = convert<uint16_t>(st);
  simd<uint32_t, N> lo = s16 * simd<uint16_t, N>(0xD12Du);
  simd<uint16_t, N> hi = s16 * simd<uint16_t, N>(0x83DCu);
  simd<uint32_t, N> x = lo + (convert<uint32_t>(hi) << 16);
  simd<uint32_t, N> bs = dp4a<uint32_t, uint32_t, uint32_t, uint32_t, N>(
      simd<uint32_t, N>(0x6400u), x, simd<uint32_t, N>(0x01010101u));
  return bs.template bit_cast_view<fp16>().template select<N, 2>(0) * fp16(0.00676727294921875f)
         + fp16(-10.3828125f);
}

template <int K, int u, int TP, bool PL>
ESIMD_INLINE simd<uint32_t, Geo<K>::G * TP> tile_states(
    simd<uint32_t, Geo<K>::WORDS * TP> dw,
    simd<uint32_t, Geo<K>::WORDS * TP> prev) {
  using Gm = Geo<K>;
  constexpr int D = Gm::D, G = Gm::G * TP;
  constexpr int SS = PL ? 1 : D;
  constexpr int PS = PL ? G : 1;
  constexpr int e = (u + 1) * K;
  constexpr int i1 = (e - 1) / 32;
  constexpr int b0 = e - 16;
  constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
  constexpr int s = (i1 + 1) * 32 - e;
  simd<uint32_t, G> B = dw.template select<G, SS>(i1 * PS);
  simd<uint32_t, G> st;
  if constexpr (i0 == i1) {
    st = B >> s;
  } else {
    simd<uint32_t, G> A;
    if constexpr (i0 >= 0) A = dw.template select<G, SS>(i0 * PS);
    else A = prev.template select<G, SS>(0);
    if constexpr (s == 0) st = B;
    else st = (A << (32 - s)) | (B >> s);
  }
  return st & 0xFFFFu;
}

template <int NT, int W>
ESIMD_INLINE void load_words(const uint32_t* p, simd<uint32_t, NT * W>& words,
                             simd<uint32_t, NT * W>& prev) {
  words = block_load<uint32_t, NT * W>(p);
  prev.template select<NT * W - 1, 1>(1) = words.template select<NT * W - 1, 1>(0);
#pragma unroll
  for (int j = 0; j < NT; ++j) prev[j * W] = words[j * W + W - 1];
}

template <int NGRP, int D, int GV>
ESIMD_INLINE void planarize(simd<uint32_t, NGRP * D * GV>& v) {
  simd<uint32_t, NGRP * D * GV> t = v;
#pragma unroll
  for (int jp = 0; jp < NGRP; ++jp)
#pragma unroll
    for (int i = 0; i < D; ++i)
      v.template select<GV, 1>(jp * D * GV + i * GV) = t.template select<GV, D>(jp * D * GV + i);
}

ESIMD_INLINE void fwht128(simd<float, 128>& v) {
#define BFLY(H) { \
    auto m = v.template bit_cast_view<float, 128 / (2 * H), 2 * H>(); \
    simd<float, 64> a = m.template select<128 / (2 * H), 1, H, 1>(0, 0).read(); \
    simd<float, 64> b = m.template select<128 / (2 * H), 1, H, 1>(0, H).read(); \
    m.template select<128 / (2 * H), 1, H, 1>(0, 0) = a + b; \
    m.template select<128 / (2 * H), 1, H, 1>(0, H) = a - b; \
  }
  BFLY(1) BFLY(2) BFLY(4) BFLY(8) BFLY(16) BFLY(32) BFLY(64)
#undef BFLY
}

// =========================================================================
// 1. Hadamard Input / Output Helpers
// =========================================================================

// Grid 1D = Mp * (K_dim / 128)
struct EsimdHadInBatch {
  const fp16* x; const fp16* suh; fp16* xh_blk; int M, K_dim, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int kb_n = K_dim >> 7;
    int kb = id % kb_n;
    int m  = id / kb_n;
    if (m >= Mp) return;
    simd<fp16, 128> vh = 0;
    if (m < M) {
      simd<fp16, 128> xi = block_load<fp16, 128>(x + (size_t)m * K_dim + kb * 128);
      simd<fp16, 128> su = block_load<fp16, 128>(suh + kb * 128);
      simd<float, 128> v = convert<float>(xi * su);
      fwht128(v);
      vh = convert<fp16>(v * kRsqrt128);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      block_store<fp16, 16>(xh_blk + ((size_t)(kb * 8 + i) * Mp + m) * 16, vh.template select<16, 1>(i * 16));
  }
};

// Grid 1D = M * (N_dim / 128)
struct EsimdReduceFwhtBatch {
  const float* part; const fp16* svh; float* y_out; int M, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nb_n = N_dim >> 7;
    int nb = id % nb_n;
    int m  = id / nb_n;
    if (m >= M) return;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p)
      acc += block_load<float, 128>(part + ((size_t)p * M + m) * N_dim + nb * 128);
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + nb * 128));
    block_store<float, 128>(y_out + (size_t)m * N_dim + nb * 128, acc * kRsqrt128 * sv);
  }
};

// Same as above but outputs FP16 directly (2x less memory traffic!)
// Grid 1D = M * (N_dim / 128)
struct EsimdReduceFwhtF16Batch {
  const float* part; const fp16* svh; fp16* y_out; int M, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nb_n = N_dim >> 7;
    int nb = id % nb_n;
    int m  = id / nb_n;
    if (m >= M) return;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p)
      acc += block_load<float, 128>(part + ((size_t)p * M + m) * N_dim + nb * 128);
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + nb * 128));
    block_store<fp16, 128>(y_out + (size_t)m * N_dim + nb * 128, convert<fp16>(acc * kRsqrt128 * sv));
  }
};

// =========================================================================
// 2. EXL3 M=1 Fast Vector GEMV Core (K=3, 4, 5, 6)
// =========================================================================
template <int K, int NT = 4>
struct Exl3GemvCore {
  static constexpr int G = Geo<K>::G, V = Geo<K>::V, W = Geo<K>::WORDS, D = Geo<K>::D;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int TP = (G >= 32) ? 1 : (32 / G);
  static constexpr int GV = G * TP;
  static constexpr int NP = NT / TP;
  static constexpr int ACC = NP * 2 * GV;

  template <int u>
  static ESIMD_INLINE void step(simd<uint32_t, NT * W>& words, simd<uint32_t, NT * W>& prev,
                                simd<fp16, 16>& xr, simd<fp16, ACC>& hacc) {
    if constexpr (u < V) {
      constexpr int h = (u >> 2) & 1;
      constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
      constexpr int STR = (V == 8) ? 2 : ((V == 16) ? 4 : 1);
      constexpr int R0 = 8 * ((u >> 1) & 1) + 2 * ((u >> 3) & 3) + (u & 1);
#pragma unroll
      for (int jp = 0; jp < NP; ++jp) {
        simd<uint32_t, W * TP> dw = words.template select<W * TP, 1>(jp * W * TP);
        simd<uint32_t, W * TP> pw = prev.template select<W * TP, 1>(jp * W * TP);
        simd<fp16, GV> v = decode_mul1_h<GV>(tile_states<K, u, TP, PLANAR>(dw, pw));
        auto a = hacc.template select<GV, 1>((jp * 2 + h) * GV);
        a += v * xr.template replicate_vs_w_hs<GV / P, 0, P, STR>(R0);
      }
      step<u + 1>(words, prev, xr, hacc);
    }
  }

  static ESIMD_INLINE void run_strip(const fp16* xh, const uint32_t* tr, float* dst,
                                     int tiles_n, int tile_n0, int r0, int r1) {
    simd<float, ACC> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prev;
      load_words<NT, W>(tr + t0 * W, words, prev);
      if constexpr (PLANAR) { planarize<NP, D, GV>(words); planarize<NP, D, GV>(prev); }
      simd<fp16, 16> xr = block_load<fp16, 16>(xh + (size_t)r * 16);
      simd<fp16, ACC> hacc = 0;
      step<0>(words, prev, xr, hacc);
      acc += convert<float>(hacc);
    }
    constexpr int L = 32 / V;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      simd<float, 16> o;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int base = ((j / TP) * 2 + h) * GV + (j % TP) * G;
        simd<float, 8> s = acc.template select<8, L>(base);
#pragma unroll
        for (int l = 1; l < L; ++l) s += acc.template select<8, L>(base + l);
        o.template select<8, 1>(h * 8) = s;
      }
      block_store<float, 16>(dst + j * 16, o);
    }
  }
};

// Grid 1D = (N_dim / 64) * P (all GLM53 N_dims 512, 1536, 2048, 4096, 12288, 16384, 24576, 154880 are mult of 64!)
#define DEF_GEMV_KERNEL(NAME, KBITS) \
struct NAME { \
  const fp16* xh; const uint32_t* tr; float* part; int K_dim, N_dim, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int tiles_n = N_dim >> 4; \
    int n_strips = tiles_n >> 2; \
    int strip = id % n_strips; \
    int pid = id / n_strips; \
    if (pid >= P) return; \
    int tk = K_dim >> 4; \
    int r0 = (tk * pid) / P; \
    int r1 = (tk * (pid + 1)) / P; \
    Exl3GemvCore<KBITS, 4>::run_strip(xh, tr, part + (size_t)pid * N_dim + strip * 64, tiles_n, strip * 4, r0, r1); \
  } \
};
DEF_GEMV_KERNEL(EsimdGemvK3, 3)
DEF_GEMV_KERNEL(EsimdGemvK4, 4)
DEF_GEMV_KERNEL(EsimdGemvK5, 5)
DEF_GEMV_KERNEL(EsimdGemvK6, 6)

// =========================================================================
// 3. EXL3 XMX DPAS Core (K=3, 4, 5, 6; Streaming 8-row A for MB=4..64!)
// =========================================================================
template <int K, int MB, int NT>
struct EsimdDpasStream {
  static constexpr int G = Geo<K>::G, V = Geo<K>::V, D = Geo<K>::D, W = Geo<K>::WORDS;
  static constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
  static constexpr int MS = 4 / P;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int RVS = PLANAR ? 1 : D;
  static constexpr int RHS = PLANAR ? P : D * P;
  static constexpr int RPS = PLANAR ? G : 1;

  template <int u, class BT>
  static ESIMD_INLINE void build(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, BT&& Bv) {
    if constexpr (u < V) {
      constexpr int e = (u + 1) * K;
      constexpr int i1 = (e - 1) / 32;
      constexpr int b0 = e - 16;
      constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
      constexpr int s = (i1 + 1) * 32 - e;
      simd<uint32_t, G> Bw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i1 * RPS);
      simd<uint32_t, G> st;
      if constexpr (i0 == i1) {
        st = Bw >> s;
      } else {
        simd<uint32_t, G> Aw;
        if constexpr (i0 >= 0) Aw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i0 * RPS);
        else Aw = dwprev.template replicate_vs_w_hs<P, RVS, 8, RHS>(0);
        if constexpr (s == 0) st = Bw;
        else st = (Aw << (32 - s)) | (Bw >> s);
      }
      simd<fp16, G> v = decode_mul1_h<G>(st & 0xFFFFu);
      constexpr int h = (u >> 2) & 1;
      constexpr int R = 4 * ((u >> 1) & 1) + ((u >> 3) & 3);
      constexpr int C0 = 16 * h + (u & 1);
      auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int b = 0; b < P; ++b)
        Bm.template select<1, 1, 8, 2>(R + MS * b, C0) = v.template select<8, 1>(8 * b);
      build<u + 1>(dw, dwprev, Bv);
    }
  }

  template <int u>
  static ESIMD_INLINE simd<uint32_t, 8> extract_u8(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev) {
    constexpr int e  = (u + 1) * K;
    constexpr int i1 = (e - 1) / 32;
    constexpr int b0 = e - 16;
    constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
    constexpr int s  = (i1 + 1) * 32 - e;
    simd<uint32_t, 8> Bw = dw.template select<8, 1>(i1 * 8);
    if constexpr (i0 == i1) {
      return Bw >> s;
    } else {
      simd<uint32_t, 8> Aw;
      if constexpr (i0 >= 0) Aw = dw.template select<8, 1>(i0 * 8);
      else Aw = dwprev.template select<8, 1>(0);
      if constexpr (s == 0) return Bw;
      else return (Aw << (32 - s)) | (Bw >> s);
    }
  }

  // Batched 32-wide MUL1 decode for odd K (K=3, K=5 where V=32, G=8): 8 calls of decode_mul1_h<32>
  // instead of 32 half-width calls of decode_mul1_h<8> -> 2x Xe2 SIMD ALU utilization!
  template <int q, class BT>
  static ESIMD_INLINE void build_v32(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, BT&& Bv) {
    if constexpr (q < 8) {
      constexpr int u0 = q * 4;
      simd<uint32_t, 32> st;
      st.template select<8, 1>(0)  = extract_u8<u0 + 0>(dw, dwprev);
      st.template select<8, 1>(8)  = extract_u8<u0 + 1>(dw, dwprev);
      st.template select<8, 1>(16) = extract_u8<u0 + 2>(dw, dwprev);
      st.template select<8, 1>(24) = extract_u8<u0 + 3>(dw, dwprev);
      simd<fp16, 32> v = decode_mul1_h<32>(st);
      constexpr int h  = (u0 >> 2) & 1;
      constexpr int R0 = (u0 >> 3) & 3;
      constexpr int C0 = 16 * h;
      auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
      Bm.template select<1, 1, 8, 2>(R0,     C0)     = v.template select<8, 1>(0);
      Bm.template select<1, 1, 8, 2>(R0,     C0 + 1) = v.template select<8, 1>(8);
      Bm.template select<1, 1, 8, 2>(R0 + 4, C0)     = v.template select<8, 1>(16);
      Bm.template select<1, 1, 8, 2>(R0 + 4, C0 + 1) = v.template select<8, 1>(24);
      build_v32<q + 1>(dw, dwprev, Bv);
    }
  }

  template <class BT>
  static ESIMD_INLINE void build_k4(simd<uint32_t, W>& dw, simd<uint32_t, W>& prev, BT&& Bv) {
    simd<uint32_t, 32> lane(0, 1);
    simd<uint32_t, 32> q0 = lane & 1u, h = lane >> 4;
    simd<uint32_t, W> prev2 = prev << 2u;
#pragma unroll
    for (int q1 = 0; q1 < 2; ++q1) {
      simd<uint32_t, 32> j = q0 + 2u * q1 + 4u * h;
      simd<uint32_t, 32> sr = 28u - 4u * j;
      simd<uint32_t, 32> sl = 2u + 4u * j;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        simd<uint32_t, 32> cw, pw;
        cw.template select<16, 1>(0) = dw.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        cw.template select<16, 1>(16) = cw.template select<16, 1>(0);
        pw.template select<16, 1>(0) = prev2.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        pw.template select<16, 1>(16) = pw.template select<16, 1>(0);
        simd<uint32_t, 32> st = ((pw << sl) | (cw >> sr)) & 0xFFFFu;
        Bv.template select<32, 1>(32 * m + 128 * q1) = decode_mul1_h<32>(st);
      }
    }
  }

  static ESIMD_INLINE void run(const fp16* xh_blk, const uint32_t* tr, float* part,
                               int M, int K_dim, int N_dim, int Psplit, int Mp, int id) {
    int tiles_n = N_dim >> 4;
    int n_strips = tiles_n / NT;
    int m_blocks = Mp / MB;
    int strip = id % n_strips;
    int rest  = id / n_strips;
    int mb    = rest % m_blocks;
    int pid   = rest / m_blocks;
    int tk_total = K_dim >> 4;
    int r0 = (tk_total * pid) / Psplit;
    int r1 = (tk_total * (pid + 1)) / Psplit;
    int tile_n0 = strip * NT;
    int m0 = mb * MB;
    int mrows = M - m0; if (mrows > MB) mrows = MB;
    if (mrows <= 0) return;

    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + ((size_t)r * Mp + m0) * 16;
      constexpr int RC = (MB < 8) ? MB : 8;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        if constexpr (K == 4) build_k4(dw, dwprev, Bv);
        else if constexpr (V == 32 && PLANAR) build_v32<0>(dw, dwprev, Bv);
        else build<0>(dw, dwprev, Bv);
#pragma unroll
        for (int rb = 0; rb < MB / RC; ++rb) {
          simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16);
          auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
          c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < mrows)
          block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }

  // Group-contiguous variant: xh_blk is [K/16, MB, 16], dst is [MB, N_dim]
  static ESIMD_INLINE void run_grp_slice(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt) {
    simd<float, MB * 16 * NT> acc = 0.0f;
    constexpr int RC = (MB < 8) ? MB : 8;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + (size_t)r * (MB * 16);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        if constexpr (K == 4) build_k4(dw, dwprev, Bv);
        else if constexpr (V == 32 && PLANAR) build_v32<0>(dw, dwprev, Bv);
        else build<0>(dw, dwprev, Bv);
#pragma unroll
        for (int rb = 0; rb < MB / RC; ++rb) {
          simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16);
          auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
          c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < cnt)
          block_store<float, 16>(dst + (size_t)m * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

#define DEF_DPAS_KERNEL(NAME, KBITS, MBV, NTV) \
struct NAME { \
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    EsimdDpasStream<KBITS, MBV, NTV>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0)); \
  } \
};
DEF_DPAS_KERNEL(EsimdDpasK3MB4,  3, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK3MB8,  3, 8,  2)
DEF_DPAS_KERNEL(EsimdDpasK4MB4,  4, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK4MB8,  4, 8,  2)
DEF_DPAS_KERNEL(EsimdDpasK4MB64, 4, 64, 1)
DEF_DPAS_KERNEL(EsimdDpasK4MB32NT2, 4, 32, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB4,  5, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK5MB8,  5, 8,  2)
DEF_DPAS_KERNEL(EsimdDpasK5MB32, 5, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB64, 5, 64, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB32NT2, 5, 32, 2)
DEF_DPAS_KERNEL(EsimdDpasK6MB4,  6, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK6MB8,  6, 8,  2)

// =========================================================================
// 3b. Sprint 10D: Two-Stage EXL3 Dequant -> Pre-VNNI FP16 + Pure XMX DPAS 32x32 GEMM!
//     Eliminates 16x redundant EXL3 trellis bit-unpacking for large M (M = 1024 prefill)!
// =========================================================================
template <int K>
struct EsimdDequantExl3Vnni {
  static constexpr int W = Geo<K>::WORDS, D = Geo<K>::D, G = Geo<K>::G, V = Geo<K>::V;
  static constexpr bool PLANAR = (D > 1);
  const uint32_t* tr; // [K/16, N_tot/16, W]
  fp16* W_vnni;       // [N_slice/32, K/16, 512] pair-interleaved pre-VNNI DPAS B layout (1 KiB contiguous per r!)
  int K_dim, N_tot, n_tile_off, n_tiles_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tk = K_dim >> 4;
    int tiles_n_tot = N_tot >> 4;
    int nt_local = id % n_tiles_slice;
    int r_blk    = id / n_tiles_slice;
    int r0 = r_blk * 4;
    if (r0 >= tk) return;
    int r1 = r0 + 4; if (r1 > tk) r1 = tk;
    int nt_glob = n_tile_off + nt_local;
    int pair = nt_local >> 1;
    int half_i = nt_local & 1;
    fp16* dst_base = W_vnni + (size_t)pair * (size_t)tk * 512u + (size_t)half_i * 256u;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n_tot + nt_glob;
      simd<uint32_t, W> dw, dwprev;
      load_words<1, W>(tr + t0 * W, dw, dwprev);
      if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
      simd<fp16, 256> Bv;
      if constexpr (K == 4) EsimdDpasStream<4, 64, 1>::build_k4(dw, dwprev, Bv);
      else if constexpr (V == 32 && PLANAR) EsimdDpasStream<K, 64, 1>::template build_v32<0>(dw, dwprev, Bv);
      else EsimdDpasStream<K, 64, 1>::template build<0>(dw, dwprev, Bv);
      block_store<fp16, 256>(dst_base + (size_t)r * 512u, Bv);
    }
  }
};
#define DEF_DEQ_KERNEL(NAME, KBITS) \
struct NAME { \
  const uint32_t* tr; fp16* W_vnni; int K_dim, N_tot, n_tile_off, n_tiles_slice; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    EsimdDequantExl3Vnni<KBITS>{tr, W_vnni, K_dim, N_tot, n_tile_off, n_tiles_slice}(it); \
  } \
};
DEF_DEQ_KERNEL(EsimdDequantK3Vnni, 3)
DEF_DEQ_KERNEL(EsimdDequantK4Vnni, 4)
DEF_DEQ_KERNEL(EsimdDequantK5Vnni, 5)

ESIMD_INLINE simd<fp16, 256> load_b256_ca(const fp16* p) {
  properties props{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<16>};
  simd<uint64_t, 64> tmp = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), props);
  return tmp.template bit_cast_view<fp16>().read();
}
ESIMD_INLINE simd<fp16, 128> load_h128_ca(const fp16* p) {
  properties props{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<16>};
  simd<uint64_t, 32> tmp = block_load<uint64_t, 32>(reinterpret_cast<const uint64_t*>(p), props);
  return tmp.template bit_cast_view<fp16>().read();
}
ESIMD_INLINE simd<fp16, 64> load_h64_ca(const fp16* p) {
  properties props{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<16>};
  simd<uint64_t, 16> tmp = block_load<uint64_t, 16>(reinterpret_cast<const uint64_t*>(p), props);
  return tmp.template bit_cast_view<fp16>().read();
}
ESIMD_INLINE simd<int, 16> load_i16_ca(const int* p) {
  properties props{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<16>};
  return block_load<int, 16>(p, props);
}

// Pure XMX DPAS 32x32 GEMM consuming pair-interleaved W_vnni[N_slice/32, K/16, 512] and blocked xh_blk[K/16, Mp, 16]!
// Software-pipelined .ca.ca 512B uint64 loads + unroll_count(4) + 2D SW_N=8 L2/L1 super-tiles!
// Grid 1D = (n_tiles_slice / 2) * (Mp / 32)
struct EsimdGemmVnni32x32 {
  const fp16* xh_blk; // [K/16, Mp, 16] FP16
  const fp16* W_vnni; // [N_slice/32, K/16, 512] FP16 pre-VNNI
  float* part;        // [M, N_tot] FP32
  int M, K_dim, N_tot, Mp, n_tile_off, n_tiles_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_strips = n_tiles_slice >> 1; // 32 cols per strip
    int m_blocks = Mp >> 5;            // 32 rows per block
    constexpr int SW_N = 8;
    int sn_groups = (n_strips + SW_N - 1) / SW_N;
    int tiles_per_band = SW_N * m_blocks;
    int sg = id / tiles_per_band;
    int rem = id % tiles_per_band;
    int sw_w = n_strips - sg * SW_N;
    if (sw_w > SW_N) sw_w = SW_N;
    if (sg >= sn_groups) return;
    int mb = rem / sw_w;
    int ns = sg * SW_N + (rem % sw_w);
    int m0 = mb * 32;
    int nt_loc = ns * 2;
    if (m0 >= M || nt_loc >= n_tiles_slice) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    int tk = K_dim >> 4;
    const fp16* Wp = W_vnni + (size_t)ns * (size_t)tk * 512u;

    simd<float, 128> c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    simd<float, 128> c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    simd<fp16, 256> B0  = load_b256_ca(Wp);
    simd<fp16, 256> B1  = load_b256_ca(Wp + 256u);
    simd<fp16, 256> A01 = load_b256_ca(xh_blk + (size_t)m0 * 16u);
    simd<fp16, 256> A23 = load_b256_ca(xh_blk + (size_t)m0 * 16u + 256u);
#pragma clang loop unroll_count(4)
    for (int r = 0; r < tk - 1; ++r) {
      const fp16* Wn = Wp + (size_t)(r + 1) * 512u;
      const fp16* xn = xh_blk + ((size_t)(r + 1) * Mp + m0) * 16u;
      c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(c00, B0, A01.select<128, 1>(0).read());
      c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(c01, B0, A01.select<128, 1>(128).read());
      c02 = xmx::dpas<8, 8, float, float, fp16, fp16>(c02, B0, A23.select<128, 1>(0).read());
      c03 = xmx::dpas<8, 8, float, float, fp16, fp16>(c03, B0, A23.select<128, 1>(128).read());
      B0  = load_b256_ca(Wn);
      c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(c10, B1, A01.select<128, 1>(0).read());
      c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(c11, B1, A01.select<128, 1>(128).read());
      A01 = load_b256_ca(xn);
      c12 = xmx::dpas<8, 8, float, float, fp16, fp16>(c12, B1, A23.select<128, 1>(0).read());
      c13 = xmx::dpas<8, 8, float, float, fp16, fp16>(c13, B1, A23.select<128, 1>(128).read());
      A23 = load_b256_ca(xn + 256u);
      B1  = load_b256_ca(Wn + 256u);
    }
    c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(c00, B0, A01.select<128, 1>(0).read());
    c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(c01, B0, A01.select<128, 1>(128).read());
    c02 = xmx::dpas<8, 8, float, float, fp16, fp16>(c02, B0, A23.select<128, 1>(0).read());
    c03 = xmx::dpas<8, 8, float, float, fp16, fp16>(c03, B0, A23.select<128, 1>(128).read());
    c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(c10, B1, A01.select<128, 1>(0).read());
    c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(c11, B1, A01.select<128, 1>(128).read());
    c12 = xmx::dpas<8, 8, float, float, fp16, fp16>(c12, B1, A23.select<128, 1>(0).read());
    c13 = xmx::dpas<8, 8, float, float, fp16, fp16>(c13, B1, A23.select<128, 1>(128).read());
    int n_col0 = (n_tile_off + nt_loc) * 16;
#define STORE8(RBASE, V0, V1) do { \
      for (int m = 0; m < 8; ++m) { \
        if ((RBASE) + m < mrows) { \
          float* dst = part + (size_t)(m0 + (RBASE) + m) * N_tot + n_col0; \
          block_store<float, 16>(dst,      (V0).template select<16, 1>(m * 16)); \
          block_store<float, 16>(dst + 16, (V1).template select<16, 1>(m * 16)); \
        } \
      } \
    } while (0)
    STORE8(0,  c00, c10);
    STORE8(8,  c01, c11);
    STORE8(16, c02, c12);
    STORE8(24, c03, c13);
#undef STORE8
  }
};

// =========================================================================
// 4. GLM-5.3-Flash K=3 Grouped MoE Kernels (Decode M=1, Multi-Slot MB=4, Prefill MB=16 & MB=64!)
//    H=4096, FF=2048, contiguous 9.000 MiB trellis slot (down|gate|up)
// =========================================================================

// 4a. M=1 single-token hot-expert K=3 Gate+Up (NT=4 -> 64 cols/thread -> 32 strips for FF=2048!)
// Grid 1D = 32 * 2 * n_grps * P
struct EsimdMoeK3GuM1 {
  const fp16* xh_gu;       // [n_grps, 2, 4096]
  const uint8_t* tr_pool;  // [N_slots, 9437184]
  const int* grp_slot;     // [n_grps]
  float* part_gu;          // [n_grps, 2, P, 2048]
  int n_grps, P, slot_hi;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 31;
    int rem   = id >> 5;
    int is_up = rem & 1;
    int rem2  = rem >> 1;
    int pid   = rem2 % P;
    int g     = rem2 / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    if (slot < 0 || slot >= slot_hi) return;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + (is_up ? O_UTR_B : O_GTR_B));
    const fp16* xh = xh_gu + (size_t)(g * 2 + is_up) * 4096u;
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * 2048u + strip * 64;
    int r0 = (256 * pid) / P;
    int r1 = (256 * (pid + 1)) / P;
    Exl3GemvCore<3, 4>::run_strip(xh, tr, dst, 128, strip * 4, r0, r1);
  }
};

// 4b. M=1 single-token hot-expert K=3 Down (NT=4 -> 64 cols/thread -> 64 strips for H=4096!)
// Grid 1D = 64 * n_grps * P
struct EsimdMoeK3DownM1 {
  const fp16* xh_d;        // [n_grps, 2048]
  const uint8_t* tr_pool;  // [N_slots, 9437184]
  const int* grp_slot;     // [n_grps]
  float* part_d;           // [n_grps, P, 4096]
  int n_grps, P, slot_hi;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 63;
    int rem   = id >> 6;
    int pid   = rem % P;
    int g     = rem / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    if (slot < 0 || slot >= slot_hi) return;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + O_DTR_B);
    const fp16* xh = xh_d + (size_t)g * 2048u;
    float* dst = part_d + ((size_t)g * P + pid) * 4096u + strip * 64;
    int r0 = (128 * pid) / P;
    int r1 = (128 * (pid + 1)) / P;
    Exl3GemvCore<3, 4>::run_strip(xh, tr, dst, 256, strip * 4, r0, r1);
  }
};

// 4c. Multi-Token (1..4 tokens/group) K=3 XMX DPAS Gate+Up (NT=2 -> 32 cols/thread -> 64 strips for FF=2048)
// Grid 1D = 64 * 2 * n_grps * P
struct EsimdMoeK3GuMB4 {
  const fp16* xh_gu_blk;   // [n_grps, 2, 256, 4, 16]
  const uint8_t* tr_pool;  // [N_slots, 9437184]
  const int* grp_slot;     // [n_grps]
  const int* grp_cnt;      // [n_grps] (1..4)
  float* part_gu;          // [n_grps, 2, P, 4, 2048]
  int n_grps, P, slot_hi;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 63;
    int rem   = id >> 6;
    int is_up = rem & 1;
    int rem2  = rem >> 1;
    int pid   = rem2 % P;
    int g     = rem2 / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    int cnt  = grp_cnt[g];
    if (slot < 0 || slot >= slot_hi || cnt <= 0) return;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + (is_up ? O_UTR_B : O_GTR_B));
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (256u * 4u * 16u);
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * (4u * 2048u);
    int r0 = (256 * pid) / P;
    int r1 = (256 * (pid + 1)) / P;
    EsimdDpasStream<3, 4, 2>::run_grp_slice(xh, tr, dst, 128, 2048, strip * 2, r0, r1, cnt);
  }
};

// 4d. Multi-Token (1..4 tokens/group) K=3 XMX DPAS Down (NT=2 -> 32 cols/thread -> 128 strips for H=4096)
// Grid 1D = 128 * n_grps * P
struct EsimdMoeK3DownMB4 {
  const fp16* xh_d_blk;    // [n_grps, 128, 4, 16]
  const uint8_t* tr_pool;  // [N_slots, 9437184]
  const int* grp_slot;     // [n_grps]
  const int* grp_cnt;      // [n_grps] (1..4)
  float* part_d;           // [n_grps, P, 4, 4096]
  int n_grps, P, slot_hi;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 127;
    int rem   = id >> 7;
    int pid   = rem % P;
    int g     = rem / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    int cnt  = grp_cnt[g];
    if (slot < 0 || slot >= slot_hi || cnt <= 0) return;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + O_DTR_B);
    const fp16* xh = xh_d_blk + (size_t)g * (128u * 4u * 16u);
    float* dst = part_d + ((size_t)g * P + pid) * (4u * 4096u);
    int r0 = (128 * pid) / P;
    int r1 = (128 * (pid + 1)) / P;
    EsimdDpasStream<3, 4, 2>::run_grp_slice(xh, tr, dst, 256, 4096, strip * 2, r0, r1, cnt);
  }
};

// =========================================================================
// 4f. Sprint 30: Multi-Precision In-VRAM B70 Tiers (T1B Q2 2.00 bpw & T1C Q1 1.00 bpw)!
//     Hadamard-whitened GLM-5.3-Flash weights are near-exact N(0, 0.9855^2):
//       Q2 Lloyd-Max (6.000 MiB/exp, ZERO per-tile scales): {-1.4883h, -0.4463h, +0.4463h, +1.4883h}, W_cos=0.944!
//       Q1 Sign      (3.000 MiB/exp, ZERO per-tile scales): {-0.7861h, +0.7861h}, W_cos=0.809!
//     Stored directly in Xe2 XMX DPAS VNNI tile order (bit-planar: 16 u16 signs [+ 16 u16 mags])!
//     ALL 10 kernels strictly grf=128, spill=0, scratch=0, slm=0!
// =========================================================================
ESIMD_INLINE simd<uint16_t, 16> make_pow2_16() {
  simd<uint16_t, 16> idx(0, 1);
  return simd<uint16_t, 16>(1u) << idx;
}

ESIMD_INLINE simd<uint16_t, 32> make_pow2_32() {
  simd<uint16_t, 16> p16 = make_pow2_16();
  simd<uint16_t, 32> p32;
  p32.template select<16, 1>(0)  = p16;
  p32.template select<16, 1>(16) = p16;
  return p32;
}

ESIMD_INLINE void unpack_q2_tile(const simd<uint16_t, 32>& raw, const simd<uint16_t, 32>& pow2, simd<fp16, 256>& Bv) {
  auto Bv16 = Bv.template bit_cast_view<uint16_t>();
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    simd<uint16_t, 32> sv = raw.template replicate_vs_w_hs<2, 1, 16, 0>(2 * q);
    simd<uint16_t, 32> mv = raw.template replicate_vs_w_hs<2, 1, 16, 0>(16 + 2 * q);
    simd<uint16_t, 32> h(0x3724u);                              // +0.446289h
    h.merge(simd<uint16_t, 32>(0x3DF4u), (mv & pow2) != 0);     // +1.488281h
    h.merge(h | simd<uint16_t, 32>(0x8000u), (sv & pow2) != 0); // sign bit
    Bv16.template select<32, 1>(q * 32) = h;
  }
}

ESIMD_INLINE void unpack_q1_tile(const simd<uint16_t, 16>& raw, const simd<uint16_t, 32>& pow2, simd<fp16, 256>& Bv) {
  auto Bv16 = Bv.template bit_cast_view<uint16_t>();
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    simd<uint16_t, 32> sv = raw.template replicate_vs_w_hs<2, 1, 16, 0>(2 * q);
    simd<uint16_t, 32> h(0x3A4Au);                              // +0.786133h
    h.merge(simd<uint16_t, 32>(0xBA4Au), (sv & pow2) != 0);     // -0.786133h
    Bv16.template select<32, 1>(q * 32) = h;
  }
}

// On-GPU K=3 -> VNNI Q2 Quantizer (processes 4 flat 16x16 tiles/thread; 98,304 tiles/expert!)
// Grid 1D = (n_tiles + 3) / 4
struct EsimdQuantK3ToQ2 {
  const uint32_t* src_k3;  // [n_tiles, 24]
  uint16_t* dst_q2;        // [n_tiles, 32] (16 u16 signs + 16 u16 mags per tile)
  int n_tiles;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int t0 = it.get_global_id(0) * 4;
    if (t0 >= n_tiles) return;
    int t1 = t0 + 4; if (t1 > n_tiles) t1 = n_tiles;
    simd<uint16_t, 16> pow2 = make_pow2_16();
    for (int t = t0; t < t1; ++t) {
      simd<uint32_t, 24> dw, dwprev;
      load_words<1, 24>(src_k3 + (size_t)t * 24u, dw, dwprev);
      planarize<1, 3, 8>(dw); planarize<1, 3, 8>(dwprev);
      simd<fp16, 256> Bv;
      EsimdDpasStream<3, 64, 1>::template build_v32<0>(dw, dwprev, Bv);
      auto Bv16 = Bv.template bit_cast_view<uint16_t>();
      simd<uint16_t, 32> out16;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        simd<uint16_t, 16> u = Bv16.template select<16, 1>(c * 16).read();
        simd<uint16_t, 16> sb = 0; sb.merge(pow2, (u & 0x8000u) != 0);
        simd<uint16_t, 16> mb = 0; mb.merge(pow2, (u & 0x7FFFu) > 0x3BBDu);
        out16[c]      = (uint16_t)reduce<uint32_t>(sb, std::plus<>{});
        out16[16 + c] = (uint16_t)reduce<uint32_t>(mb, std::plus<>{});
      }
      block_store<uint16_t, 32>(dst_q2 + (size_t)t * 32u, out16);
    }
  }
};

// On-GPU K=3 -> VNNI Q1 Quantizer (processes 4 flat 16x16 tiles/thread; 98,304 tiles/expert!)
// Grid 1D = (n_tiles + 3) / 4
struct EsimdQuantK3ToQ1 {
  const uint32_t* src_k3;  // [n_tiles, 24]
  uint16_t* dst_q1;        // [n_tiles, 16] (16 u16 signs per tile)
  int n_tiles;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int t0 = it.get_global_id(0) * 4;
    if (t0 >= n_tiles) return;
    int t1 = t0 + 4; if (t1 > n_tiles) t1 = n_tiles;
    simd<uint16_t, 16> pow2 = make_pow2_16();
    for (int t = t0; t < t1; ++t) {
      simd<uint32_t, 24> dw, dwprev;
      load_words<1, 24>(src_k3 + (size_t)t * 24u, dw, dwprev);
      planarize<1, 3, 8>(dw); planarize<1, 3, 8>(dwprev);
      simd<fp16, 256> Bv;
      EsimdDpasStream<3, 64, 1>::template build_v32<0>(dw, dwprev, Bv);
      auto Bv16 = Bv.template bit_cast_view<uint16_t>();
      simd<uint16_t, 16> out16;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        simd<uint16_t, 16> u = Bv16.template select<16, 1>(c * 16).read();
        simd<uint16_t, 16> sb = 0; sb.merge(pow2, (u & 0x8000u) != 0);
        out16[c] = (uint16_t)reduce<uint32_t>(sb, std::plus<>{});
      }
      block_store<uint16_t, 16>(dst_q1 + (size_t)t * 16u, out16);
    }
  }
};

template <int BITS, int MB, int NT>
struct EsimdQuantDpasCore {
  static constexpr int W16 = (BITS == 2) ? 32 : 16;
  static constexpr int W32 = W16 / 2;
  static ESIMD_INLINE void run_m1_strip(
      const fp16* xh, const uint16_t* qp, float* dst,
      int tiles_n, int tile_n0, int r0, int r1) {
    simd<uint16_t, 32> pow2 = make_pow2_32();
    simd<float, NT * 16> acc = 0.0f;
    const uint32_t* qp32 = reinterpret_cast<const uint32_t*>(qp)
        + ((size_t)r0 * (size_t)tiles_n + (size_t)tile_n0) * (size_t)W32;
    const fp16* xp = xh + (size_t)r0 * 16u;
    const size_t q_step = (size_t)tiles_n * (size_t)W32;
    int n_r = r1 - r0;
    for (int i = 0; i < n_r; ++i) {
      simd<uint32_t, NT * W32> raw32 = block_load<uint32_t, NT * W32>(qp32);
      simd<uint16_t, NT * W16> raw = raw32.template bit_cast_view<uint16_t>().read();
      simd<fp16, 16> A = block_load<fp16, 16>(xp);
      qp32 += q_step;
      xp   += 16u;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<fp16, 256> Bv;
        if constexpr (BITS == 2) unpack_q2_tile(raw.template select<32, 1>(j * 32).read(), pow2, Bv);
        else                     unpack_q1_tile(raw.template select<16, 1>(j * 16).read(), pow2, Bv);
        auto c = acc.template select<16, 1>(j * 16);
        c = xmx::dpas<8, 1, float, float, fp16, fp16>(simd<float, 16>(c), Bv, A);
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
      block_store<float, 16>(dst + j * 16, acc.template select<16, 1>(j * 16));
  }

  static ESIMD_INLINE void run_grp_slice(
      const fp16* xh_blk, const uint16_t* qp, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt) {
    simd<uint16_t, 32> pow2 = make_pow2_32();
    simd<float, MB * 16 * NT> acc = 0.0f;
    const uint32_t* qp32 = reinterpret_cast<const uint32_t*>(qp)
        + ((size_t)r0 * (size_t)tiles_n + (size_t)tile_n0) * (size_t)W32;
    const fp16* xp = xh_blk + (size_t)r0 * (MB * 16u);
    const size_t q_step = (size_t)tiles_n * (size_t)W32;
    int n_r = r1 - r0;
    for (int i = 0; i < n_r; ++i) {
      simd<uint32_t, NT * W32> raw32 = block_load<uint32_t, NT * W32>(qp32);
      simd<uint16_t, NT * W16> raw = raw32.template bit_cast_view<uint16_t>().read();
      simd<fp16, MB * 16> A = block_load<fp16, MB * 16>(xp);
      qp32 += q_step;
      xp   += (MB * 16u);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<fp16, 256> Bv;
        if constexpr (BITS == 2) unpack_q2_tile(raw.template select<32, 1>(j * 32).read(), pow2, Bv);
        else                     unpack_q1_tile(raw.template select<16, 1>(j * 16).read(), pow2, Bv);
        auto c = acc.template select<MB * 16, 1>(j * MB * 16);
        c = xmx::dpas<8, MB, float, float, fp16, fp16>(simd<float, MB * 16>(c), Bv, A);
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < cnt)
          block_store<float, 16>(dst + (size_t)m * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

// Power-of-2 P shift (P is always 1, 2, 4, or 8 -> ZERO runtime division / ZERO call instructions!)
ESIMD_INLINE int pow2_shift_p(int P) {
  return (P >= 8) ? 3 : ((P >= 4) ? 2 : ((P >= 2) ? 1 : 0));
}

#define DEF_MOE_Q_M1(GNAME, DNAME, BITS, SLOT_B, O_D, O_G, O_U) \
struct GNAME { \
  const fp16* xh_gu; const uint8_t* q_pool; const int* grp_slot; float* part_gu; \
  int n_grps, P, slot_lo, slot_hi; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int strip = id & 31; int rem = id >> 5; int is_up = rem & 1; int rem2 = rem >> 1; \
    int sh = pow2_shift_p(P); int pid = rem2 & ((1 << sh) - 1); int g = rem2 >> sh; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; \
    if (slot < slot_lo || slot >= slot_hi) return; \
    const uint16_t* qp = reinterpret_cast<const uint16_t*>( \
        q_pool + (uint64_t)(slot - slot_lo) * (SLOT_B) + (is_up ? (O_U) : (O_G))); \
    const fp16* xh = xh_gu + (size_t)(g * 2 + is_up) * 4096u; \
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * 2048u + strip * 64; \
    int rk = 256 >> sh; \
    EsimdQuantDpasCore<BITS, 1, 4>::run_m1_strip(xh, qp, dst, 128, strip * 4, pid * rk, (pid + 1) * rk); \
  } \
}; \
struct DNAME { \
  const fp16* xh_d; const uint8_t* q_pool; const int* grp_slot; float* part_d; \
  int n_grps, P, slot_lo, slot_hi; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int strip = id & 63; int rem = id >> 6; \
    int sh = pow2_shift_p(P); int pid = rem & ((1 << sh) - 1); int g = rem >> sh; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; \
    if (slot < slot_lo || slot >= slot_hi) return; \
    const uint16_t* qp = reinterpret_cast<const uint16_t*>( \
        q_pool + (uint64_t)(slot - slot_lo) * (SLOT_B) + (O_D)); \
    const fp16* xh = xh_d + (size_t)g * 2048u; \
    float* dst = part_d + ((size_t)g * P + pid) * 4096u + strip * 64; \
    int rk = 128 >> sh; \
    EsimdQuantDpasCore<BITS, 1, 4>::run_m1_strip(xh, qp, dst, 256, strip * 4, pid * rk, (pid + 1) * rk); \
  } \
};

#define DEF_MOE_Q_MB4(GNAME, DNAME, BITS, SLOT_B, O_D, O_G, O_U) \
struct GNAME { \
  const fp16* xh_gu_blk; const uint8_t* q_pool; const int* grp_slot; const int* grp_cnt; float* part_gu; \
  int n_grps, P, slot_lo, slot_hi; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int strip = id & 63; int rem = id >> 6; int is_up = rem & 1; int rem2 = rem >> 1; \
    int sh = pow2_shift_p(P); int pid = rem2 & ((1 << sh) - 1); int g = rem2 >> sh; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; int cnt = grp_cnt[g]; \
    if (slot < slot_lo || slot >= slot_hi || cnt <= 0) return; \
    const uint16_t* qp = reinterpret_cast<const uint16_t*>( \
        q_pool + (uint64_t)(slot - slot_lo) * (SLOT_B) + (is_up ? (O_U) : (O_G))); \
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (256u * 4u * 16u); \
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * (4u * 2048u); \
    int rk = 256 >> sh; \
    EsimdQuantDpasCore<BITS, 4, 2>::run_grp_slice(xh, qp, dst, 128, 2048, strip * 2, pid * rk, (pid + 1) * rk, cnt); \
  } \
}; \
struct DNAME { \
  const fp16* xh_d_blk; const uint8_t* q_pool; const int* grp_slot; const int* grp_cnt; float* part_d; \
  int n_grps, P, slot_lo, slot_hi; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int strip = id & 127; int rem = id >> 7; \
    int sh = pow2_shift_p(P); int pid = rem & ((1 << sh) - 1); int g = rem >> sh; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; int cnt = grp_cnt[g]; \
    if (slot < slot_lo || slot >= slot_hi || cnt <= 0) return; \
    const uint16_t* qp = reinterpret_cast<const uint16_t*>( \
        q_pool + (uint64_t)(slot - slot_lo) * (SLOT_B) + (O_D)); \
    const fp16* xh = xh_d_blk + (size_t)g * (128u * 4u * 16u); \
    float* dst = part_d + ((size_t)g * P + pid) * (4u * 4096u); \
    int rk = 128 >> sh; \
    EsimdQuantDpasCore<BITS, 4, 2>::run_grp_slice(xh, qp, dst, 256, 4096, strip * 2, pid * rk, (pid + 1) * rk, cnt); \
  } \
};

DEF_MOE_Q_M1(EsimdMoeQ2GuM1,   EsimdMoeQ2DownM1,   2, Q2_SLOT_BYTES, O_DQ2_B, O_GQ2_B, O_UQ2_B)
DEF_MOE_Q_MB4(EsimdMoeQ2GuMB4, EsimdMoeQ2DownMB4,  2, Q2_SLOT_BYTES, O_DQ2_B, O_GQ2_B, O_UQ2_B)
DEF_MOE_Q_M1(EsimdMoeQ1GuM1,   EsimdMoeQ1DownM1,   1, Q1_SLOT_BYTES, O_DQ1_B, O_GQ1_B, O_UQ1_B)
DEF_MOE_Q_MB4(EsimdMoeQ1GuMB4, EsimdMoeQ1DownMB4,  1, Q1_SLOT_BYTES, O_DQ1_B, O_GQ1_B, O_UQ1_B)

// 4e. Layer-Major Prefill K=3 XMX DPAS Gate+Up (MB=16, NT=2 -> 64 strips; MB=64, NT=1 -> 128 strips!)
#define DEF_MOE_GU_GRP(NAME, MBV, NTV) \
struct NAME { \
  const fp16* xh_gu_blk; const uint8_t* tr_pool; const int* grp_slot; const int* grp_cnt; float* part_gu; int n_grps, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    constexpr int N_STRIPS = 128 / NTV; \
    int id = it.get_global_id(0); \
    int strip = id % N_STRIPS; \
    int rem   = id / N_STRIPS; \
    int is_up = rem & 1; \
    int rem2  = rem >> 1; \
    int pid   = rem2 % P; \
    int g     = rem2 / P; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; \
    int cnt  = grp_cnt[g]; \
    if (slot < 0 || cnt <= 0) return; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + (is_up ? O_UTR_B : O_GTR_B)); \
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (256u * (size_t)MBV * 16u); \
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * ((size_t)MBV * 2048u); \
    int r0 = (256 * pid) / P; \
    int r1 = (256 * (pid + 1)) / P; \
    EsimdDpasStream<3, MBV, NTV>::run_grp_slice(xh, tr, dst, 128, 2048, strip * NTV, r0, r1, cnt); \
  } \
};
#define DEF_MOE_DN_GRP(NAME, MBV, NTV) \
struct NAME { \
  const fp16* xh_d_blk; const uint8_t* tr_pool; const int* grp_slot; const int* grp_cnt; float* part_d; int n_grps, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    constexpr int N_STRIPS = 256 / NTV; \
    int id = it.get_global_id(0); \
    int strip = id % N_STRIPS; \
    int rem   = id / N_STRIPS; \
    int pid   = rem % P; \
    int g     = rem / P; \
    if (g >= n_grps) return; \
    int slot = grp_slot[g]; \
    int cnt  = grp_cnt[g]; \
    if (slot < 0 || cnt <= 0) return; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + O_DTR_B); \
    const fp16* xh = xh_d_blk + (size_t)g * (128u * (size_t)MBV * 16u); \
    float* dst = part_d + ((size_t)g * P + pid) * ((size_t)MBV * 4096u); \
    int r0 = (128 * pid) / P; \
    int r1 = (128 * (pid + 1)) / P; \
    EsimdDpasStream<3, MBV, NTV>::run_grp_slice(xh, tr, dst, 256, 4096, strip * NTV, r0, r1, cnt); \
  } \
};
DEF_MOE_GU_GRP(EsimdMoeK3GuGrp16,   16, 2)
DEF_MOE_DN_GRP(EsimdMoeK3DownGrp16, 16, 2)
DEF_MOE_GU_GRP(EsimdMoeK3GuGrp64,   64, 1)
DEF_MOE_DN_GRP(EsimdMoeK3DownGrp64, 64, 1)

// =========================================================================
// 5. Hardware 2D-Block-Load VNNI FP16 Dense XMX DPAS GEMM (32x32 & 64x16)
// =========================================================================
struct EsimdF16Gemm2D32x32 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 31) >> 5;
    int m_blks  = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 32;
    int m0 = mb * 32;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    int ncols = N_dim - n0; if (ncols > 32) ncols = 32;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<uint32_t, 128> b01 = 0, b11 = 0;
      if (ncols > 16) {
        b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0 + 16);
        b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0 + 16);
      }
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A0, A1;
        if (x_is_f32) {
          const float* xf = reinterpret_cast<const float*>(X);
          A0 = 0; A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0 + 16));
            }
          }
        } else {
          const fp16* xh = reinterpret_cast<const fp16*>(X);
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
          A0 = A01.template select<128, 1>(0);
          A1 = A01.template select<128, 1>(128);
        }
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        if (ncols > 16) {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_1, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_1, A1);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int nc = ncols - nj * 16;
      if (nc <= 0) break;
      if (nc > 16) nc = 16;
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>((nj * 32 + m) * 16);
        if (P_split == 1) {
          v = v * scale;
          if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
          else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        }
        if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + nj * 16, v);
        else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + nj * 16 + n] = v[n];
      }
    }
  }
};

struct EsimdF16Gemm2D64x16 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int m_blks  = (M + 63) >> 6;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 16;
    int m0 = mb * 64;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 64) mrows = 64;
    int nc = N_dim - n0; if (nc > 16) nc = 16;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 64 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      const fp16* xh = reinterpret_cast<const fp16*>(X);
      for (int rb = 0; rb < 8; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
        simd<fp16, 128> A0 = A01.template select<128, 1>(0);
        simd<fp16, 128> A1 = A01.template select<128, 1>(128);
        auto c = acc.template select<128, 1>(rbase * 16);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      if (P_split == 1) {
        v = v * scale;
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, v);
      else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + n] = v[n];
    }
  }
};

struct EsimdF16Gemm2D64x16OutF16 {
  const fp16* W; const fp16* X; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int nt = id % n_tiles;
    int mb = id / n_tiles;
    int n0 = nt * 16;
    int m0 = mb * 64;
    if (m0 >= M || n0 >= N_dim) return;
    int mrows = M - m0; if (mrows > 64) mrows = 64;
    int nc = N_dim - n0; if (nc > 16) nc = 16;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 64 * 16> acc = 0.0f;
#pragma clang loop unroll_count(2)
    for (int k0 = 0; k0 < K_dim; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      for (int rb2 = 0; rb2 < 4; ++rb2) {
        int rbase = rb2 * 16;
        if (rbase >= mrows) break;
        simd<fp16, 512> A = exp_esimd::lsc_load_2d<fp16, 16, 16, 2, false, false, cache_hint::cached, cache_hint::cached>(
            X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
        {
          auto c0 = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A.template select<128, 1>(0).read());
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(t0, B1, A.template select<128, 1>(256).read());
        }
        if (rbase + 8 < mrows) {
          auto c1 = acc.template select<128, 1>((rbase + 8) * 16);
          simd<float, 128> t1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B0, A.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(t1, B1, A.template select<128, 1>(384).read());
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<fp16, 16> vh = convert<fp16>(simd<float, 16>(acc.template select<16, 1>(m * 16)));
      if (nc == 16) block_store<fp16, 16>(Y + (size_t)(m0 + m) * N_dim + n0, vh);
      else for (int n = 0; n < nc; ++n) Y[(size_t)(m0 + m) * N_dim + n0 + n] = vh[n];
    }
  }
};

// =========================================================================
// 5b. High-Occupancy M=1 FP16 Vector GEMV (8 output rows/thread, K-split P -> 400+ GB/s on small N!)
//     Handles f_a (4K->128), f_b (128->8K), g_a, g_b, b_proj (4K->64), router_w (4K->288), wk, weights_proj!
//     Grid 1D = ((N_dim + 7) / 8) * P_split
// =========================================================================
struct EsimdF16GemvM1 {
  const fp16* W; const void* X; float* Y; int K_dim, N_dim, x_is_f32; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 7) >> 3;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    int n0  = nt * 8;
    if (n0 >= N_dim || pid >= P_split) return;
    int nc = N_dim - n0; if (nc > 8) nc = 8;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    simd<float, 32> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    simd<float, 32> a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const float* xf = reinterpret_cast<const float*>(X);
    const fp16*  xh = reinterpret_cast<const fp16*>(X);

    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      simd<float, 32> xv = x_is_f32 ? block_load<float, 32>(xf + k0)
                                    : convert<float>(block_load<fp16, 32>(xh + k0));
      const fp16* wp = W + (size_t)n0 * K_dim + k0;
      a0 += xv * convert<float>(block_load<fp16, 32>(wp));
      if (nc > 1) a1 += xv * convert<float>(block_load<fp16, 32>(wp + 1 * K_dim));
      if (nc > 2) a2 += xv * convert<float>(block_load<fp16, 32>(wp + 2 * K_dim));
      if (nc > 3) a3 += xv * convert<float>(block_load<fp16, 32>(wp + 3 * K_dim));
      if (nc > 4) a4 += xv * convert<float>(block_load<fp16, 32>(wp + 4 * K_dim));
      if (nc > 5) a5 += xv * convert<float>(block_load<fp16, 32>(wp + 5 * K_dim));
      if (nc > 6) a6 += xv * convert<float>(block_load<fp16, 32>(wp + 6 * K_dim));
      if (nc > 7) a7 += xv * convert<float>(block_load<fp16, 32>(wp + 7 * K_dim));
    }

    simd<float, 8> out;
    out[0] = reduce<float>(a0, std::plus<>{});
    out[1] = reduce<float>(a1, std::plus<>{});
    out[2] = reduce<float>(a2, std::plus<>{});
    out[3] = reduce<float>(a3, std::plus<>{});
    out[4] = reduce<float>(a4, std::plus<>{});
    out[5] = reduce<float>(a5, std::plus<>{});
    out[6] = reduce<float>(a6, std::plus<>{});
    out[7] = reduce<float>(a7, std::plus<>{});
    if (P_split == 1) out *= scale;
    float* Ydst = Y + (size_t)pid * (size_t)N_dim + n0;
    if (nc == 8) block_store<float, 8>(Ydst, out);
    else for (int j = 0; j < nc; ++j) Ydst[j] = out[j];
  }
};

// =========================================================================
// 6. Batched 64-Head MLA Absorption GEMM (q @ W_uk_T and o_lat @ W_uv^T -> FP16)
//    W is [64, N_dim, K_dim] FP16 (row-major per head), X is [M, 64, K_dim] FP16, Y is [M, 64, N_dim] FP16!
//    Grid 1D = 64 * (N_dim / 32) * ((M + 31) / 32)
// =========================================================================
struct EsimdMlaHeadGemm32x32 {
  const fp16* W;   // [64, N_dim, K_dim]
  const fp16* X;   // [M, 64, K_dim]
  fp16* Y;         // [M, 64, N_dim]
  int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
    int m_blks  = (M + 31) >> 5;
    int tiles_per_h = n_tiles * m_blks;
    int h   = id / tiles_per_h;
    int rem = id % tiles_per_h;
    if (h >= 64) return;
    // Sprint 18M: SW_N=4 swizzle -> 16-thread WG (lx=16) forms 4x4 (mb x nt) tile on same head h (4x L1$ reuse of W & X!)
    constexpr int SW_N = 4;
    int band = SW_N * m_blks;
    int ng   = rem / band;
    int r2   = rem % band;
    int sw_w = n_tiles - ng * SW_N;
    if (sw_w > SW_N) sw_w = SW_N;
    int mb = r2 / sw_w;
    int nt = ng * SW_N + (r2 % sw_w);
    int n0 = nt * 32;
    int m0 = mb * 32;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W + (size_t)h * N_dim * K_dim);
    const fp16* xh = X + (size_t)h * K_dim;
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned x_h_m1     = (unsigned)(M - 1);
    const unsigned x_p_m1     = (unsigned)(64 * K_dim * 2 - 1);

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = 0; k0 < K_dim; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<uint32_t, 128> b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0 + 16);
      simd<uint32_t, 128> b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0 + 16);
      simd<fp16, 256> A_cur = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
          xh, w_bytes_m1, x_h_m1, x_p_m1, k0, m0);
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A0 = A_cur.template select<128, 1>(0).read();
        simd<fp16, 128> A1 = A_cur.template select<128, 1>(128).read();
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        if (rb + 1 < 4 && (rbase + 8) < mrows) {
          A_cur = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
              xh, w_bytes_m1, x_h_m1, x_p_m1, k0, m0 + rbase + 8);
        }
        {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_1, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_1, A1);
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      fp16* yp = Y + ((size_t)(m0 + m) * 64u + h) * N_dim + n0;
      block_store<fp16, 16>(yp,      convert<fp16>(acc.template select<16, 1>(m * 16).read()));
      block_store<fp16, 16>(yp + 16, convert<fp16>(acc.template select<16, 1>((32 + m) * 16).read()));
    }
  }
};

// =========================================================================
// 7. 4-Col GRF-Resident KDA Delta Prefill (64 heads x 128 dim, per-K-dim decay!)
//    Grid 1D = 64 * 32 = 2048 threads (64 threads/Xe-core). Holds S[128, 4] in 32 GRFs -> ZERO spills!
// =========================================================================
static ESIMD_INLINE simd<float, 4> kda_dot4(
    const simd<float, 128>& v,
    const simd<float, 128>& x0, const simd<float, 128>& x1,
    const simd<float, 128>& x2, const simd<float, 128>& x3)
{
  simd<float, 128> p0 = v * x0, p1 = v * x1, p2 = v * x2, p3 = v * x3;
  simd<float, 64>  a0 = p0.select<64,1>(0) + p0.select<64,1>(64);
  simd<float, 64>  a1 = p1.select<64,1>(0) + p1.select<64,1>(64);
  simd<float, 64>  a2 = p2.select<64,1>(0) + p2.select<64,1>(64);
  simd<float, 64>  a3 = p3.select<64,1>(0) + p3.select<64,1>(64);
  simd<float, 32>  b0 = a0.select<32,1>(0) + a0.select<32,1>(32);
  simd<float, 32>  b1 = a1.select<32,1>(0) + a1.select<32,1>(32);
  simd<float, 32>  b2 = a2.select<32,1>(0) + a2.select<32,1>(32);
  simd<float, 32>  b3 = a3.select<32,1>(0) + a3.select<32,1>(32);
  simd<float, 16>  c0 = b0.select<16,1>(0) + b0.select<16,1>(16);
  simd<float, 16>  c1 = b1.select<16,1>(0) + b1.select<16,1>(16);
  simd<float, 16>  c2 = b2.select<16,1>(0) + b2.select<16,1>(16);
  simd<float, 16>  c3 = b3.select<16,1>(0) + b3.select<16,1>(16);
  simd<float, 8>   d0 = c0.select<8,1>(0)  + c0.select<8,1>(8);
  simd<float, 8>   d1 = c1.select<8,1>(0)  + c1.select<8,1>(8);
  simd<float, 8>   d2 = c2.select<8,1>(0)  + c2.select<8,1>(8);
  simd<float, 8>   d3 = c3.select<8,1>(0)  + c3.select<8,1>(8);
  simd<float, 4>   e0 = d0.select<4,1>(0)  + d0.select<4,1>(4);
  simd<float, 4>   e1 = d1.select<4,1>(0)  + d1.select<4,1>(4);
  simd<float, 4>   e2 = d2.select<4,1>(0)  + d2.select<4,1>(4);
  simd<float, 4>   e3 = d3.select<4,1>(0)  + d3.select<4,1>(4);
  simd<float, 4> res;
  res[0] = (float(e0[0]) + float(e0[1])) + (float(e0[2]) + float(e0[3]));
  res[1] = (float(e1[0]) + float(e1[1])) + (float(e1[2]) + float(e1[3]));
  res[2] = (float(e2[0]) + float(e2[1])) + (float(e2[2]) + float(e2[3]));
  res[3] = (float(e3[0]) + float(e3[1])) + (float(e3[2]) + float(e3[3]));
  return res;
}

struct EsimdKdaDeltaPrefill4 {
  const float* qkv_norm_m; // [M, 24576] FP32 (q[8192] L2-normed * 1/sqrt(128) | k[8192] L2-normed | v[8192])
  const float* decay_m;    // [M, 8192]  FP32 (exp(-5.0 / (1 + exp(-exp(A_log) * (f + dt_bias)))))
  const float* beta_m;     // [M, 64]    FP32 (sigmoid(b_proj))
  float* S_all;            // [64, 128, 128] FP32 layout: S[h, k_row=0..127, v_col=0..127]
  float* out_raw_m;        // [M, 8192]  FP32
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int h  = id >> 5;
    if (h >= 64) return;
    int j0 = cb * 4;

    simd<float, 128> S0, S1, S2, S3;
    float* Sh = S_all + (size_t)h * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
    // 4 x 2D-LSC transposed loads (each loads 32 rows x 4 cols -> [4, 32] transposed!) vs 128 scalar loads!
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(Sh, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 24576u;
      simd<float, 128> qv = block_load<float, 128>(qkv + h * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 8192u + h * 128u);
      simd<float, 128> gv = block_load<float, 128>(decay_m + (size_t)m * 8192u + h * 128u);
      float beta_h = beta_m[(size_t)m * 64u + h];
      simd<float, 4> vv = block_load<float, 4>(qkv + 16384u + h * 128u + j0);

      S0 *= gv; S1 *= gv; S2 *= gv; S3 *= gv;
      simd<float, 4> pv = kda_dot4(kv, S0, S1, S2, S3);
      simd<float, 4> dv = (vv - pv) * beta_h;
      S0 += kv * float(dv[0]);
      S1 += kv * float(dv[1]);
      S2 += kv * float(dv[2]);
      S3 += kv * float(dv[3]);
      simd<float, 4> outv = kda_dot4(qv, S0, S1, S2, S3);
      block_store<float, 4>(out_raw_m + (size_t)m * 8192u + h * 128u + j0, outv);
    }

    float* Sp = Sh + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sp + (size_t)r * 128u, row);
    }
  }
};

static ESIMD_INLINE simd<float, 4> kda_dot4_fma(
    simd<float, 128>& v,
    simd<float, 128>& x0, simd<float, 128>& x1,
    simd<float, 128>& x2, simd<float, 128>& x3)
{
  simd<float, 64> vl = v.select<64, 1>(0), vh = v.select<64, 1>(64);
  simd<float, 64> a0 = vl * x0.select<64, 1>(0) + vh * x0.select<64, 1>(64);
  simd<float, 64> a1 = vl * x1.select<64, 1>(0) + vh * x1.select<64, 1>(64);
  simd<float, 64> a2 = vl * x2.select<64, 1>(0) + vh * x2.select<64, 1>(64);
  simd<float, 64> a3 = vl * x3.select<64, 1>(0) + vh * x3.select<64, 1>(64);
  simd<float, 32> b0 = a0.select<32, 1>(0) + a0.select<32, 1>(32);
  simd<float, 32> b1 = a1.select<32, 1>(0) + a1.select<32, 1>(32);
  simd<float, 32> b2 = a2.select<32, 1>(0) + a2.select<32, 1>(32);
  simd<float, 32> b3 = a3.select<32, 1>(0) + a3.select<32, 1>(32);
  simd<float, 16> c0 = b0.select<16, 1>(0) + b0.select<16, 1>(16);
  simd<float, 16> c1 = b1.select<16, 1>(0) + b1.select<16, 1>(16);
  simd<float, 16> c2 = b2.select<16, 1>(0) + b2.select<16, 1>(16);
  simd<float, 16> c3 = b3.select<16, 1>(0) + b3.select<16, 1>(16);
  simd<float, 8>  d0 = c0.select<8, 1>(0)  + c0.select<8, 1>(8);
  simd<float, 8>  d1 = c1.select<8, 1>(0)  + c1.select<8, 1>(8);
  simd<float, 8>  d2 = c2.select<8, 1>(0)  + c2.select<8, 1>(8);
  simd<float, 8>  d3 = c3.select<8, 1>(0)  + c3.select<8, 1>(8);
  simd<float, 4>  e0 = d0.select<4, 1>(0)  + d0.select<4, 1>(4);
  simd<float, 4>  e1 = d1.select<4, 1>(0)  + d1.select<4, 1>(4);
  simd<float, 4>  e2 = d2.select<4, 1>(0)  + d2.select<4, 1>(4);
  simd<float, 4>  e3 = d3.select<4, 1>(0)  + d3.select<4, 1>(4);
  simd<float, 4> res;
  res[0] = (float(e0[0]) + float(e0[1])) + (float(e0[2]) + float(e0[3]));
  res[1] = (float(e1[0]) + float(e1[1])) + (float(e1[2]) + float(e1[3]));
  res[2] = (float(e2[0]) + float(e2[1])) + (float(e2[2]) + float(e2[3]));
  res[3] = (float(e3[0]) + float(e3[1])) + (float(e3[2]) + float(e3[3]));
  return res;
}

// Sprint 18F + 18O: FP16 Q/K/V/decay with .ca.ca 256B loads + FMA kda_dot4 + pipelined m+1 preload + unroll(2)!
struct EsimdKdaDeltaPrefill4F16 {
  const fp16*  qkv_norm_m; // [M, 24576] FP16
  const fp16*  decay_m;    // [M, 8192]  FP16
  const float* beta_m;     // [M, 64]    FP32
  float* S_all;            // [64, 128, 128] FP32
  float* out_raw_m;        // [M, 8192]  FP32
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int h  = id >> 5;
    if (h >= 64) return;
    int j0 = cb * 4;

    simd<float, 128> S0, S1, S2, S3;
    float* Sh = S_all + (size_t)h * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false, cache_hint::cached, cache_hint::cached>(
          Sh, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    if (M > 0) {
      const fp16* qkv0 = qkv_norm_m;
      simd<fp16, 128> qh = load_h128_ca(qkv0 + h * 128u);
      simd<fp16, 128> kh = load_h128_ca(qkv0 + 8192u + h * 128u);
      simd<fp16, 128> gh = load_h128_ca(decay_m + h * 128u);
      float beta_h = beta_m[h];
      simd<fp16, 4> vh = block_load<fp16, 4>(qkv0 + 16384u + h * 128u + j0);

#pragma clang loop unroll_count(2)
      for (int m = 0; m < M - 1; ++m) {
        simd<float, 128> gv = convert<float>(gh);
        S0 *= gv; S1 *= gv; S2 *= gv; S3 *= gv;
        const fp16* qkvn = qkv_norm_m + (size_t)(m + 1) * 24576u;
        gh = load_h128_ca(decay_m + (size_t)(m + 1) * 8192u + h * 128u);

        simd<float, 128> kv = convert<float>(kh);
        kh = load_h128_ca(qkvn + 8192u + h * 128u);

        simd<float, 4> pv = kda_dot4_fma(kv, S0, S1, S2, S3);
        simd<float, 4> dv = (convert<float>(vh) - pv) * beta_h;
        vh     = block_load<fp16, 4>(qkvn + 16384u + h * 128u + j0);
        beta_h = beta_m[(size_t)(m + 1) * 64u + h];

        S0 += kv * float(dv[0]);
        S1 += kv * float(dv[1]);
        S2 += kv * float(dv[2]);
        S3 += kv * float(dv[3]);
        simd<float, 128> qv = convert<float>(qh);
        qh = load_h128_ca(qkvn + h * 128u);
        simd<float, 4> outv = kda_dot4_fma(qv, S0, S1, S2, S3);
        block_store<float, 4>(out_raw_m + (size_t)m * 8192u + h * 128u + j0, outv);
      }
      {
        simd<float, 128> gv = convert<float>(gh);
        S0 *= gv; S1 *= gv; S2 *= gv; S3 *= gv;
        simd<float, 128> kv = convert<float>(kh);
        simd<float, 4> pv = kda_dot4_fma(kv, S0, S1, S2, S3);
        simd<float, 4> dv = (convert<float>(vh) - pv) * beta_h;
        S0 += kv * float(dv[0]);
        S1 += kv * float(dv[1]);
        S2 += kv * float(dv[2]);
        S3 += kv * float(dv[3]);
        simd<float, 128> qv = convert<float>(qh);
        simd<float, 4> outv = kda_dot4_fma(qv, S0, S1, S2, S3);
        block_store<float, 4>(out_raw_m + (size_t)(M - 1) * 8192u + h * 128u + j0, outv);
      }
    }

    float* Sp = Sh + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sp + (size_t)r * 128u, row);
    }
  }
};

struct EsimdKdaDeltaPrefill8 {
  const float* qkv_norm_m;
  const float* decay_m;
  const float* beta_m;
  float* S_all;
  float* out_raw_m;
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 15;
    int h  = id >> 4;
    if (h >= 64) return;
    int j0 = cb * 8;

    simd<float, 128> S0, S1, S2, S3, S4, S5, S6, S7;
    float* Sh = S_all + (size_t)h * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> b0 = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(Sh, s_bytes_m1, 127u, s_bytes_m1, j0,     rb * 32);
      simd<float, 128> b1 = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(Sh, s_bytes_m1, 127u, s_bytes_m1, j0 + 4, rb * 32);
      S0.select<32, 1>(rb * 32) = b0.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = b0.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = b0.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = b0.select<32, 1>(96);
      S4.select<32, 1>(rb * 32) = b1.select<32, 1>(0);
      S5.select<32, 1>(rb * 32) = b1.select<32, 1>(32);
      S6.select<32, 1>(rb * 32) = b1.select<32, 1>(64);
      S7.select<32, 1>(rb * 32) = b1.select<32, 1>(96);
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 24576u;
      simd<float, 128> kv = block_load<float, 128>(qkv + 8192u + h * 128u);
      simd<float, 128> gv = block_load<float, 128>(decay_m + (size_t)m * 8192u + h * 128u);
      float beta_h = beta_m[(size_t)m * 64u + h];
      simd<float, 8> vv = block_load<float, 8>(qkv + 16384u + h * 128u + j0);

      S0 *= gv; S1 *= gv; S2 *= gv; S3 *= gv;
      S4 *= gv; S5 *= gv; S6 *= gv; S7 *= gv;
      simd<float, 4> p03 = kda_dot4(kv, S0, S1, S2, S3);
      simd<float, 4> p47 = kda_dot4(kv, S4, S5, S6, S7);
      simd<float, 4> d03 = (vv.select<4, 1>(0) - p03) * beta_h;
      simd<float, 4> d47 = (vv.select<4, 1>(4) - p47) * beta_h;
      S0 += kv * float(d03[0]); S1 += kv * float(d03[1]); S2 += kv * float(d03[2]); S3 += kv * float(d03[3]);
      S4 += kv * float(d47[0]); S5 += kv * float(d47[1]); S6 += kv * float(d47[2]); S7 += kv * float(d47[3]);

      simd<float, 128> qv = block_load<float, 128>(qkv + h * 128u);
      simd<float, 8> outv;
      outv.select<4, 1>(0) = kda_dot4(qv, S0, S1, S2, S3);
      outv.select<4, 1>(4) = kda_dot4(qv, S4, S5, S6, S7);
      block_store<float, 8>(out_raw_m + (size_t)m * 8192u + h * 128u + j0, outv);
    }

    float* Sp = Sh + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 8> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      row[4] = S4[r]; row[5] = S5[r]; row[6] = S6[r]; row[7] = S7[r];
      block_store<float, 8>(Sp + (size_t)r * 128u, row);
    }
  }
};

// =========================================================================
// 8. 16x16 XMX DPAS DSA KPool Indexer Scorer (32 heads x 128 dim, weighted ReLU!)
//    scores[m, p] = sum_{h=0..31} w[q_off+m, h] * max(0, dot(idx_q[q_off+m, h], idx_k_pool[p]))
//    Grid 1D = ((n_pools + 15) / 16) * ((M_slice + 15) / 16)
// =========================================================================
struct EsimdDsaIdxScoreDpas16x16 {
  const fp16* idx_q_m;    // [M_tot, 32, 128] FP16 (post fwht128!)
  const float* idx_w_m;   // [M_tot, 32]      FP32 (already * 32^-0.5 * 128^-0.5 = 1/64!)
  const fp16* idx_k_pool; // [max_pools, 128] FP16 (post kpool softmax + fwht128!)
  float* scores_m;        // [M_slice, scores_stride] FP32
  int M_slice, q_off, n_pools, scores_stride;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int p_tiles = (n_pools + 15) >> 4;
    int pt = id % p_tiles;
    int mb = id / p_tiles;
    int p0 = pt * 16;
    int m0 = mb * 16;
    if (m0 >= M_slice || p0 >= n_pools) return;
    int mrows = M_slice - m0; if (mrows > 16) mrows = 16;
    int np = n_pools - p0; if (np > 16) np = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_pools - 1);

    // Preload ALL 128 dims of 16 pooled keys ONCE into 8 VNNI B tiles (64 GRFs)!
    // Reused across ALL 32 heads -> 32x LESS VRAM traffic, ~100 GRFs <= 128 GRFs -> ZERO spills!
    simd<uint32_t, 128> k0_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 0,  p0);
    simd<uint32_t, 128> k1_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 8,  p0);
    simd<uint32_t, 128> k2_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 16, p0);
    simd<uint32_t, 128> k3_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 24, p0);
    simd<uint32_t, 128> k4_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 32, p0);
    simd<uint32_t, 128> k5_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 40, p0);
    simd<uint32_t, 128> k6_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 48, p0);
    simd<uint32_t, 128> k7_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 56, p0);
    simd<fp16, 256> B0 = k0_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B1 = k1_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B2 = k2_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B3 = k3_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B4 = k4_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B5 = k5_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B6 = k6_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B7 = k7_.template bit_cast_view<fp16>().read();

    simd<float, 16 * 16> total = 0.0f;
    const unsigned q_pitch_m1 = 32u * 128u * 2u - 1u;
    const unsigned q_width_m1 = 128u * 2u - 1u;
    const unsigned q_h_m1 = (unsigned)(q_off + m0 + mrows - 1);
    for (int h = 0; h < 32; ++h) {
      const fp16* qh = idx_q_m + (size_t)h * 128u;
      for (int rb = 0; rb < 2; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        int nr = mrows - rbase; if (nr > 8) nr = 8;
        simd<float, 128> dp = 0.0f;
#define DO_IDX_K32(KOFF, BT0, BT1) do { \
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>( \
              qh, q_width_m1, q_h_m1, q_pitch_m1, (KOFF), q_off + m0 + rbase); \
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, (BT0), A01.template select<128, 1>(0).read()); \
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, (BT1), A01.template select<128, 1>(128).read()); \
        } while (0)
        DO_IDX_K32(0,  B0, B1);
        DO_IDX_K32(32, B2, B3);
        DO_IDX_K32(64, B4, B5);
        DO_IDX_K32(96, B6, B7);
#undef DO_IDX_K32
        for (int m = 0; m < nr; ++m) {
          float w_mh = idx_w_m[(size_t)(q_off + m0 + rbase + m) * 32u + h];
          simd<float, 16> v = dp.template select<16, 1>(m * 16);
          v = max(v, 0.0f) * w_mh;
          total.template select<16, 1>((rbase + m) * 16) += v;
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = total.template select<16, 1>(m * 16);
      float* dst = scores_m + (size_t)(m0 + m) * scores_stride + p0;
      if (np == 16) block_store<float, 16>(dst, v);
      else for (int j = 0; j < np; ++j) dst[j] = v[j];
    }
  }
};

// 8b. 32x16 XMX DPAS DSA KPool Indexer Scorer (2x k_pool reuse, 2x fewer threads, ZERO spills!)
//     Grid 1D = ((n_pools + 15) / 16) * ((M_slice + 31) / 32)
struct EsimdDsaIdxScoreDpas32x16 {
  const fp16* idx_q_m;    // [M_tot, 32, 128] FP16 (post fwht128!)
  const float* idx_w_m;   // [M_tot, 32]      FP32
  const fp16* idx_k_pool; // [max_pools, 128] FP16
  float* scores_m;        // [M_slice, scores_stride] FP32
  int M_slice, q_off, n_pools, scores_stride;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int p_tiles = (n_pools + 15) >> 4;
    int pt = id % p_tiles;
    int mb = id / p_tiles;
    int p0 = pt * 16;
    int m0 = mb * 32;
    if (m0 >= M_slice || p0 >= n_pools) return;
    int mrows = M_slice - m0; if (mrows > 32) mrows = 32;
    int np = n_pools - p0; if (np > 16) np = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_pools - 1);

    simd<uint32_t, 128> k0_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 0,  p0);
    simd<uint32_t, 128> k1_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 8,  p0);
    simd<uint32_t, 128> k2_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 16, p0);
    simd<uint32_t, 128> k3_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 24, p0);
    simd<uint32_t, 128> k4_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 32, p0);
    simd<uint32_t, 128> k5_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 40, p0);
    simd<uint32_t, 128> k6_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 48, p0);
    simd<uint32_t, 128> k7_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 56, p0);
    simd<fp16, 256> B0 = k0_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B1 = k1_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B2 = k2_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B3 = k3_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B4 = k4_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B5 = k5_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B6 = k6_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B7 = k7_.template bit_cast_view<fp16>().read();

    const unsigned q_pitch_m1 = 32u * 128u * 2u - 1u;
    const unsigned q_width_m1 = 128u * 2u - 1u;
    const unsigned q_h_m1 = (unsigned)(q_off + m0 + mrows - 1);
    const unsigned w_bytes_m1 = 32u * 4u - 1u;
    // Sprint 18C: Process 8 rows (rb) at a time -> total_rb is 8 GRFs (was 32 GRFs, -24 GRFs -> ZERO spill!)
    // + 16x transposed 2D-LSC idx_w_m loads (1024 scalar -> 16!) + pipelined A01 loads!
    for (int rb = 0; rb < 4; ++rb) {
      int rbase = rb * 8;
      if (rbase >= mrows) break;
      int nr = mrows - rbase; if (nr > 8) nr = 8;
      simd<float, 128> total_rb = 0.0f;
      unsigned ry = (unsigned)(q_off + m0 + rbase);
      for (int h0 = 0; h0 < 32; h0 += 8) {
        simd<float, 64> wb = exp_esimd::lsc_load_2d<float, 8, 8, 1, true, false>(
            idx_w_m, w_bytes_m1, q_h_m1, w_bytes_m1, (unsigned)h0, ry);
        for (int hh = 0; hh < 8; ++hh) {
          const fp16* qh = idx_q_m + (size_t)(h0 + hh) * 128u;
          simd<float, 128> dp = 0.0f;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(qh, q_width_m1, q_h_m1, q_pitch_m1, 0u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B0, A01.template select<128, 1>(0).read());
          simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(qh, q_width_m1, q_h_m1, q_pitch_m1, 32u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B1, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B2, A01.template select<128, 1>(0).read());
          A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(qh, q_width_m1, q_h_m1, q_pitch_m1, 64u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B3, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B4, A01.template select<128, 1>(0).read());
          A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(qh, q_width_m1, q_h_m1, q_pitch_m1, 96u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B5, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B6, A01.template select<128, 1>(0).read());
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B7, A01.template select<128, 1>(128).read());
          for (int m = 0; m < nr; ++m) {
            float w_mh = wb[hh * 8 + m];
            simd<float, 16> v = dp.template select<16, 1>(m * 16);
            v = max(v, 0.0f) * w_mh;
            total_rb.template select<16, 1>(m * 16) += v;
          }
        }
      }
      for (int m = 0; m < nr; ++m) {
        simd<float, 16> v = total_rb.template select<16, 1>(m * 16);
        float* dst = scores_m + (size_t)(m0 + rbase + m) * scores_stride + p0;
        if (np == 16) block_store<float, 16>(dst, v);
        else for (int j = 0; j < np; ++j) dst[j] = v[j];
      }
    }
  }
};

// Sprint 18Q + 18S: Monotonic uint16 FP16-order DSA Indexer Score + .ca.ca + unrolled post-op + A_nxt prefetch!
// 2.575 ms -> 1.739 ms (-32.5%, 112.7 TFLOPS on B70, maxdiff=0, -0.42 s across 11 DSA layers!)
struct EsimdDsaIdxScoreDpas32x16U16 {
  const fp16*  idx_q_m;    // [M_tot, 32, 128] FP16
  const float* idx_w_m;    // [M_tot, 32]      FP32
  const fp16*  idx_k_pool; // [max_pools, 128] FP16
  uint16_t*    scores_u16; // [M_slice, scores_stride] monotonic order-preserving FP16 uint16
  int M_slice, q_off, n_pools, scores_stride;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int p_tiles = (n_pools + 15) >> 4;
    int pt = id % p_tiles;
    int mb = id / p_tiles;
    int p0 = pt * 16;
    int m0 = mb * 32;
    if (m0 >= M_slice || p0 >= n_pools) return;
    int mrows = M_slice - m0; if (mrows > 32) mrows = 32;
    int np = n_pools - p0; if (np > 16) np = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_pools - 1);

    simd<uint32_t, 128> k0_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 0,  p0);
    simd<uint32_t, 128> k1_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 8,  p0);
    simd<uint32_t, 128> k2_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 16, p0);
    simd<uint32_t, 128> k3_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 24, p0);
    simd<uint32_t, 128> k4_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 32, p0);
    simd<uint32_t, 128> k5_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 40, p0);
    simd<uint32_t, 128> k6_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 48, p0);
    simd<uint32_t, 128> k7_ = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::cached, cache_hint::cached>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, 56, p0);
    simd<fp16, 256> B0 = k0_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B1 = k1_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B2 = k2_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B3 = k3_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B4 = k4_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B5 = k5_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B6 = k6_.template bit_cast_view<fp16>().read();
    simd<fp16, 256> B7 = k7_.template bit_cast_view<fp16>().read();

    const unsigned q_pitch_m1 = 32u * 128u * 2u - 1u;
    const unsigned q_width_m1 = 128u * 2u - 1u;
    const unsigned q_h_m1 = (unsigned)(q_off + m0 + mrows - 1);
    const unsigned w_bytes_m1 = 32u * 4u - 1u;

    for (int rb = 0; rb < 4; ++rb) {
      int rbase = rb * 8;
      if (rbase >= mrows) break;
      int nr = mrows - rbase; if (nr > 8) nr = 8;
      simd<float, 128> total_rb = 0.0f;
      unsigned ry = (unsigned)(q_off + m0 + rbase);
      simd<fp16, 256> A_nxt = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(idx_q_m, q_width_m1, q_h_m1, q_pitch_m1, 0u, ry);
      for (int h0 = 0; h0 < 32; h0 += 8) {
        simd<float, 64> wb = exp_esimd::lsc_load_2d<float, 8, 8, 1, true, false, cache_hint::cached, cache_hint::cached>(
            idx_w_m, w_bytes_m1, q_h_m1, w_bytes_m1, (unsigned)h0, ry);
        for (int hh = 0; hh < 8; ++hh) {
          int h = h0 + hh;
          const fp16* qh = idx_q_m + (size_t)h * 128u;
          simd<float, 128> dp = 0.0f;
          simd<fp16, 256> A01 = A_nxt;
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B0, A01.template select<128, 1>(0).read());
          simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(qh, q_width_m1, q_h_m1, q_pitch_m1, 32u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B1, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B2, A01.template select<128, 1>(0).read());
          A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(qh, q_width_m1, q_h_m1, q_pitch_m1, 64u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B3, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B4, A01.template select<128, 1>(0).read());
          A1 = A01.template select<128, 1>(128).read();
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(qh, q_width_m1, q_h_m1, q_pitch_m1, 96u, ry);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B5, A1);
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B6, A01.template select<128, 1>(0).read());
          simd<fp16, 128> A7 = A01.template select<128, 1>(128).read();
          if (h + 1 < 32) {
            A_nxt = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(
                idx_q_m + (size_t)(h + 1) * 128u, q_width_m1, q_h_m1, q_pitch_m1, 0u, ry);
          }
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, B7, A7);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            float w_mh = wb[hh * 8 + m];
            simd<float, 16> v = dp.template select<16, 1>(m * 16);
            total_rb.template select<16, 1>(m * 16) += max(v, 0.0f) * w_mh;
          }
        }
      }
      for (int m = 0; m < nr; ++m) {
        simd<float, 16> v = total_rb.template select<16, 1>(m * 16);
        v = min(max(v, -65504.0f), 65504.0f);
        simd<fp16, 16> vh = convert<fp16>(v);
        simd<uint16_t, 16> u = vh.template bit_cast_view<uint16_t>().read();
        simd<uint16_t, 16> mask = merge(simd<uint16_t, 16>(0xFFFFu), simd<uint16_t, 16>(0x8000u), (u & (uint16_t)0x8000u) != 0);
        u = u ^ mask;
        uint16_t* dst = scores_u16 + (size_t)(m0 + rbase + m) * scores_stride + p0;
        if (np == 16) block_store<uint16_t, 16>(dst, u);
        else for (int j = 0; j < np; ++j) dst[j] = u[j];
      }
    }
  }
};

// =========================================================================
// 9. Absorbed Flash-MLA XMX DPAS Attention (64 heads x 16 KV/dim -> 64x KV reuse, ZERO spills!)
// =========================================================================

// 9a. Pass 1: Score S[m, h=0..63, j0..j0+15] = sum_{k=0..511} Q_abs[m, h, k] * KV[idx(m, j), k]
//     If is_dense == 1, idx(m, j) = j (for j <= q_pos[m], masked -1e30 beyond); else idx(m, j) = sel_idx[m * sel_stride + j] (if >= 0)
//     Grid 1D = ((max_sel + 15) / 16) * M_slice
struct EsimdMlaScoreDpas64x16 {
  const fp16* q_abs;      // [M_slice, 64, 512] FP16
  const fp16* kv_cache;   // [max_ctx, 512] FP16
  const int*  sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*  n_sel_arr;  // [M_slice] int32 (exact count of valid KV tokens per row)
  float*      scores_out; // [M_slice, 64, score_stride] FP32
  int M_slice, max_sel, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int j_tiles = (max_sel + 15) >> 4;
    int jt = id % j_tiles;
    int m  = id / j_tiles;
    if (m >= M_slice) return;
    int n_sel = n_sel_arr[m];
    int j0 = jt * 16;
    if (j0 >= n_sel) return;
    int nj = n_sel - j0; if (nj > 16) nj = 16;

    // Load 16 KV token indices into register array
    int idx[16];
    if (is_dense) {
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? (j0 + j) : -1;
    } else {
      const int* sp = sel_idx + (size_t)m * sel_stride + j0;
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? sp[j] : -1;
    }

    const fp16* qm = q_abs + (size_t)m * (64u * 512u);
    simd<float, 64 * 16> acc = 0.0f;

    for (int k0 = 0; k0 < 512; k0 += 16) {
      // Pack 16 KV tokens x 16 dims into DPAS B VNNI layout: B_u32[k_pair * 16 + j] = pair(k=2*p, k=2*p+1) of token j
      simd<uint32_t, 128> B32 = 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (idx[j] >= 0) {
          simd<uint32_t, 8> kv8 = block_load<uint32_t, 8>(
              reinterpret_cast<const uint32_t*>(kv_cache + (size_t)idx[j] * 512u + k0));
          B32.template select<8, 16>(j) = kv8;
        }
      }
      simd<fp16, 256> B = B32.template bit_cast_view<fp16>().read();
      for (int rb = 0; rb < 8; ++rb) {
        simd<fp16, 128> A;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          A.template select<16, 1>(h * 16) = block_load<fp16, 16>(qm + (size_t)(rb * 8 + h) * 512u + k0);
        }
        auto c = acc.template select<128, 1>(rb * 128);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B, A);
      }
    }

    float* sm = scores_out + (size_t)m * (64u * score_stride) + j0;
    for (int h = 0; h < 64; ++h) {
      simd<float, 16> v = acc.template select<16, 1>(h * 16);
      float* dst = sm + (size_t)h * score_stride;
      if (nj == 16) block_store<float, 16>(dst, v);
      else for (int j = 0; j < nj; ++j) dst[j] = v[j];
    }
  }
};

// 9b. Pass 3: Value O_lat[m, h=0..63, d0..d0+15] = sum_{j=0..n_sel-1} P_f16[m, h, j] * KV[idx(m, j), d0..d0+15]
//     Grid 1D = (512 / 16) * M_slice = 32 * M_slice
struct EsimdMlaValueDpas64x16 {
  const fp16* p_f16;      // [M_slice, 64, score_stride] FP16 (softmax probs, zero-padded to mult of 16!)
  const fp16* kv_cache;   // [max_ctx, 512] FP16
  const int*  sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*  n_sel_arr;  // [M_slice] int32
  fp16*       o_lat_out;  // [M_slice, 64, 512] FP16
  int M_slice, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int dt = id & 31;
    int m  = id >> 5;
    if (m >= M_slice) return;
    int d0 = dt * 16;
    int n_sel = n_sel_arr[m];
    const fp16* pm = p_f16 + (size_t)m * (64u * score_stride);

    simd<float, 64 * 16> acc = 0.0f;
    for (int j0 = 0; j0 < n_sel; j0 += 16) {
      int nj = n_sel - j0; if (nj > 16) nj = 16;
      // Pack 16 KV tokens' [d0..d0+15] into DPAS B VNNI layout:
      // B_vnni[pair p = 0..7, col n = 0..15, sub = 0..1] = KV[idx(j0 + 2*p + sub), d0 + n]
      simd<fp16, 256> B = 0;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        int j_e = 2 * p, j_o = 2 * p + 1;
        int i_e = (j_e < nj) ? (is_dense ? (j0 + j_e) : sel_idx[(size_t)m * sel_stride + j0 + j_e]) : -1;
        int i_o = (j_o < nj) ? (is_dense ? (j0 + j_o) : sel_idx[(size_t)m * sel_stride + j0 + j_o]) : -1;
        simd<fp16, 16> ke = (i_e >= 0) ? block_load<fp16, 16>(kv_cache + (size_t)i_e * 512u + d0) : simd<fp16, 16>(0);
        simd<fp16, 16> ko = (i_o >= 0) ? block_load<fp16, 16>(kv_cache + (size_t)i_o * 512u + d0) : simd<fp16, 16>(0);
        B.template select<16, 2>(p * 32 + 0) = ke;
        B.template select<16, 2>(p * 32 + 1) = ko;
      }
      for (int rb = 0; rb < 8; ++rb) {
        simd<fp16, 128> A;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          A.template select<16, 1>(h * 16) = block_load<fp16, 16>(pm + (size_t)(rb * 8 + h) * score_stride + j0);
        }
        auto c = acc.template select<128, 1>(rb * 128);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B, A);
      }
    }

    fp16* om = o_lat_out + (size_t)m * (64u * 512u) + d0;
    for (int h = 0; h < 64; ++h) {
      block_store<fp16, 16>(om + (size_t)h * 512u, convert<fp16>(acc.template select<16, 1>(h * 16).read()));
    }
  }
};

// 9c. Group-32 Q8_0 MLA Score XMX DPAS (64B cacheline 4-row pool 2D-LSC + 2D-LSC Q + 32-wide dequant!)
//     Grid 1D = ((max_sel + 15) / 16) * M_slice
struct EsimdMlaScoreQ8Dpas64x16 {
  const fp16*   q_abs;      // [M_slice, 64, 512] FP16
  const int8_t* kv_q8;      // [max_ctx, 512] int8
  const fp16*   kv_sc;      // [max_ctx, 16]  FP16
  const int*    sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*    n_sel_arr;  // [M_slice] int32
  float*        scores_out; // [M_slice, 64, score_stride] FP32
  int M_slice, max_sel, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int j_tiles = (max_sel + 15) >> 4;
    int jt = id % j_tiles;
    int m  = id / j_tiles;
    if (m >= M_slice) return;
    int n_sel = n_sel_arr[m];
    int j0 = jt * 16;
    if (j0 >= n_sel) return;
    int nj = n_sel - j0; if (nj > 16) nj = 16;

    simd<int, 16> idx;
    if (is_dense) {
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? (j0 + j) : -1;
    } else if (nj == 16) {
      idx = block_load<int, 16>(sel_idx + (size_t)m * sel_stride + j0);
    } else {
      const int* sp = sel_idx + (size_t)m * sel_stride + j0;
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? sp[j] : -1;
    }

    int pool_ok[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      int i0 = idx[q * 4];
      pool_ok[q] = (i0 >= 0 && idx[q * 4 + 1] == i0 + 1 && idx[q * 4 + 2] == i0 + 2 && idx[q * 4 + 3] == i0 + 3) ? 1 : 0;
    }

    const fp16* qm = q_abs + (size_t)m * (64u * 512u);
    const unsigned q_pitch_m1 = 512u * 2u - 1u;
    simd<float, 64 * 16> acc = 0.0f;

    // Sprint 18C: Preload ALL 16x16=256 fp16 scales ONCE before g=0..15 loop (256 scalar loads -> 4 coalesced loads!)
    simd<fp16, 256> sc_all = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      int jb = q * 4;
      if (pool_ok[q]) {
        sc_all.template select<64, 1>(jb * 16) = block_load<fp16, 64>(kv_sc + (size_t)idx[jb] * 16u);
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          int ix = idx[jb + c];
          if (ix >= 0) sc_all.template select<16, 1>((jb + c) * 16) = block_load<fp16, 16>(kv_sc + (size_t)ix * 16u);
        }
      }
    }

    // Sprint 18A+18C: Hardware 2D-LSC transposed Q8 gather + 100% 16-wide SIMD byte-extract VNNI pack!
    for (int g = 0; g < 16; ++g) {
      int k_sub = g * 32;
      simd<uint32_t, 128> qt = 0; // [8 k_quads][16 tokens] of 4-packed int8
      simd<fp16, 16> sc16 = sc_all.template select<16, 16>(g).read();
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int jb = q * 4;
        if (pool_ok[q]) {
          int i0 = idx[jb];
          const uint32_t* kv_p = reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)i0 * 512u);
          simd<uint32_t, 32> blk = exp_esimd::lsc_load_2d<uint32_t, 8, 4, 1, true, false>(
              kv_p, 511u, 3u, 511u, (unsigned)(k_sub >> 2), 0u);
#pragma unroll
          for (int kq = 0; kq < 8; ++kq) {
            qt.template select<4, 1>(kq * 16 + jb) = blk.template select<4, 1>(kq * 4);
          }
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int ix = idx[jb + c];
            if (ix >= 0) {
              simd<uint32_t, 8> v = block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)ix * 512u + k_sub));
#pragma unroll
              for (int kq = 0; kq < 8; ++kq) qt[kq * 16 + jb + c] = v[kq];
            }
          }
        }
      }

      simd<fp16, 256> B0, B1;
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        simd<uint32_t, 16> u0 = qt.template select<16, 1>(kq * 16).read();
        auto ib0 = u0.template bit_cast_view<int8_t>();
        B0.template select<16, 2>((2 * kq) * 32 + 0)     = convert<fp16>(ib0.template select<16, 4>(0).read()) * sc16;
        B0.template select<16, 2>((2 * kq) * 32 + 1)     = convert<fp16>(ib0.template select<16, 4>(1).read()) * sc16;
        B0.template select<16, 2>((2 * kq + 1) * 32 + 0) = convert<fp16>(ib0.template select<16, 4>(2).read()) * sc16;
        B0.template select<16, 2>((2 * kq + 1) * 32 + 1) = convert<fp16>(ib0.template select<16, 4>(3).read()) * sc16;

        simd<uint32_t, 16> u1 = qt.template select<16, 1>((4 + kq) * 16).read();
        auto ib1 = u1.template bit_cast_view<int8_t>();
        B1.template select<16, 2>((2 * kq) * 32 + 0)     = convert<fp16>(ib1.template select<16, 4>(0).read()) * sc16;
        B1.template select<16, 2>((2 * kq) * 32 + 1)     = convert<fp16>(ib1.template select<16, 4>(1).read()) * sc16;
        B1.template select<16, 2>((2 * kq + 1) * 32 + 0) = convert<fp16>(ib1.template select<16, 4>(2).read()) * sc16;
        B1.template select<16, 2>((2 * kq + 1) * 32 + 1) = convert<fp16>(ib1.template select<16, 4>(3).read()) * sc16;
      }

      // Single-stream pipelined rb=0..7 (preload A_next while DPAS runs -> zero SWSB deadlock, zero stalls!)
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
          qm, q_pitch_m1, 63u, q_pitch_m1, (unsigned)k_sub, 0u);
      for (int rb = 0; rb < 8; ++rb) {
        auto c = acc.template select<128, 1>(rb * 128);
        simd<float, 128> cv = c;
        cv = xmx::dpas<8, 8, float, float, fp16, fp16>(cv, B0, A01.template select<128, 1>(0).read());
        simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
        if (rb + 1 < 8) {
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
              qm, q_pitch_m1, 63u, q_pitch_m1, (unsigned)k_sub, (unsigned)((rb + 1) * 8));
        }
        cv = xmx::dpas<8, 8, float, float, fp16, fp16>(cv, B1, A1);
        c = cv;
      }
    }

    float* sm = scores_out + (size_t)m * (64u * score_stride) + j0;
    for (int h = 0; h < 64; ++h) {
      simd<float, 16> v = acc.template select<16, 1>(h * 16);
      float* dst = sm + (size_t)h * score_stride;
      if (nj == 16) block_store<float, 16>(dst, v);
      else for (int j = 0; j < nj; ++j) dst[j] = v[j];
    }
  }
};

// 9d. Group-32 Q8_0 MLA Value XMX DPAS (reclaims 660 MiB VRAM + 1.88x less KV gather BW!)
//     Grid 1D = (512 / 16) * M_slice = 32 * M_slice
struct EsimdMlaValueQ8Dpas64x16 {
  const fp16*   p_f16;      // [M_slice, 64, score_stride] FP16
  const int8_t* kv_q8;      // [max_ctx, 512] int8
  const fp16*   kv_sc;      // [max_ctx, 16]  FP16
  const int*    sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*    n_sel_arr;  // [M_slice] int32
  fp16*         o_lat_out;  // [M_slice, 64, 512] FP16
  int M_slice, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int dt = id & 31;
    int m  = id >> 5;
    if (m >= M_slice) return;
    int d0 = dt * 16;
    int g  = dt >> 1;
    int n_sel = n_sel_arr[m];
    const fp16* pm = p_f16 + (size_t)m * (64u * score_stride);

    simd<float, 64 * 16> acc = 0.0f;
    for (int j0 = 0; j0 < n_sel; j0 += 16) {
      int nj = n_sel - j0; if (nj > 16) nj = 16;
      simd<fp16, 256> B = 0;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        int j_e = 2 * p, j_o = 2 * p + 1;
        int i_e = (j_e < nj) ? (is_dense ? (j0 + j_e) : sel_idx[(size_t)m * sel_stride + j0 + j_e]) : -1;
        int i_o = (j_o < nj) ? (is_dense ? (j0 + j_o) : sel_idx[(size_t)m * sel_stride + j0 + j_o]) : -1;
        simd<fp16, 16> ke = (i_e >= 0)
            ? (convert<fp16>(block_load<int8_t, 16>(kv_q8 + (size_t)i_e * 512u + d0)) * kv_sc[(size_t)i_e * 16u + g])
            : simd<fp16, 16>(0);
        simd<fp16, 16> ko = (i_o >= 0)
            ? (convert<fp16>(block_load<int8_t, 16>(kv_q8 + (size_t)i_o * 512u + d0)) * kv_sc[(size_t)i_o * 16u + g])
            : simd<fp16, 16>(0);
        B.template select<16, 2>(p * 32 + 0) = ke;
        B.template select<16, 2>(p * 32 + 1) = ko;
      }
      for (int rb = 0; rb < 8; ++rb) {
        simd<fp16, 128> A;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          A.template select<16, 1>(h * 16) = block_load<fp16, 16>(pm + (size_t)(rb * 8 + h) * score_stride + j0);
        }
        auto c = acc.template select<128, 1>(rb * 128);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B, A);
      }
    }

    fp16* om = o_lat_out + (size_t)m * (64u * 512u) + d0;
    for (int h = 0; h < 64; ++h) {
      block_store<fp16, 16>(om + (size_t)h * 512u, convert<fp16>(acc.template select<16, 1>(h * 16).read()));
    }
  }
};

// 9e. Group-32 Q8_0 MLA Value XMX DPAS 16x64 (16 heads x 64 dims/thread, full 64B cacheline KV gather + 4x L1 sharing!)
//     hb = id & 3 (innermost: 4 adjacent threads share exact same kv_q8/kv_sc/sel_idx cachelines in L1!),
//     db = (id >> 2) & 7 (64 dims/block), m = id >> 5. Grid 1D = 32 * M_slice (identical grid & args to 64x16!).
struct EsimdMlaValueQ8Dpas16x64 {
  const fp16*   p_f16;      // [M_slice, 64, score_stride] FP16
  const int8_t* kv_q8;      // [max_ctx, 512] int8
  const fp16*   kv_sc;      // [max_ctx, 16]  FP16
  const int*    sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*    n_sel_arr;  // [M_slice] int32
  fp16*         o_lat_out;  // [M_slice, 64, 512] FP16
  int M_slice, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int hb = id & 3;
    int db = (id >> 2) & 7;
    int m  = id >> 5;
    if (m >= M_slice) return;
    int h0 = hb * 16;
    int d0 = db * 64;
    int g0 = db * 2;
    int n_sel = n_sel_arr[m];
    const fp16* pm = p_f16 + (size_t)m * (64u * score_stride) + (size_t)h0 * score_stride;

    // acc layout: [sb=0..3][rb=0..1][row=0..7][col=0..15] -> 64 GRFs (exact fit in 128 GRFs!)
    simd<float, 16 * 64> acc = 0.0f;

    for (int j0 = 0; j0 < n_sel; j0 += 16) {
      int nj = n_sel - j0; if (nj > 16) nj = 16;

      // 1. Load 16 KV indices (1 single 64B coalesced load when sparse & nj==16!)
      simd<int, 16> idx;
      if (is_dense) {
#pragma unroll
        for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? (j0 + j) : -1;
      } else if (nj == 16) {
        idx = block_load<int, 16>(sel_idx + (size_t)m * sel_stride + j0);
      } else {
        const int* sp = sel_idx + (size_t)m * sel_stride + j0;
#pragma unroll
        for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? sp[j] : -1;
      }

      // 2. Load A0 (heads h0..h0+7) and A1 (heads h0+8..h0+15) ONCE via single 2D-LSC message!
      const unsigned p_pitch_m1 = (unsigned)(score_stride * 2 - 1);
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 16, 1, false, false>(
          pm, p_pitch_m1, 15u, p_pitch_m1, (unsigned)j0, 0u);
      simd<fp16, 128> A0 = A01.template select<128, 1>(0).read();
      simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();

      // 3. Full 64-byte cacheline KV gather: 4-row contiguous pool 2D-LSC (4 msgs instead of 16!) + paired scales
      simd<int8_t, 16 * 64> q_buf = 0;
      simd<uint32_t, 16> sc_u32 = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int jb = q * 4;
        int i0 = idx[jb];
        if (i0 >= 0 && idx[jb + 1] == i0 + 1 && idx[jb + 2] == i0 + 2 && idx[jb + 3] == i0 + 3) {
          const uint32_t* kv_p = reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)i0 * 512u);
          simd<uint32_t, 64> blk = exp_esimd::lsc_load_2d<uint32_t, 16, 4, 1, false, false>(
              kv_p, 511u, 3u, 511u, (unsigned)(d0 >> 2), 0u);
          q_buf.template select<256, 1>(jb * 64) = blk.template bit_cast_view<int8_t>().read();
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            sc_u32[jb + c] = block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(kv_sc + (size_t)(i0 + c) * 16u + g0))[0];
          }
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int ix = idx[jb + c];
            if (ix >= 0) {
              q_buf.template select<64, 1>((jb + c) * 64) = block_load<int8_t, 64>(kv_q8 + (size_t)ix * 512u + d0);
              sc_u32[jb + c] = block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(kv_sc + (size_t)ix * 16u + g0))[0];
            }
          }
        }
      }
      simd<fp16, 32> sc_buf = sc_u32.template bit_cast_view<fp16>().read();

      // 4. 2x32-wide dequant -> 4 sub-blocks of 16 dims each (8 XMX DPAS calls reusing A0, A1!)
#pragma unroll
      for (int sb2 = 0; sb2 < 2; ++sb2) {
        simd<fp16, 256> B0, B1;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          int je = 2 * p, jo = 2 * p + 1;
          fp16 sce = sc_buf[je * 2 + sb2];
          fp16 sco = sc_buf[jo * 2 + sb2];
          simd<fp16, 32> ke32 = convert<fp16>(q_buf.template select<32, 1>(je * 64 + sb2 * 32).read()) * sce;
          simd<fp16, 32> ko32 = convert<fp16>(q_buf.template select<32, 1>(jo * 64 + sb2 * 32).read()) * sco;
          B0.template select<16, 2>(p * 32 + 0) = ke32.template select<16, 1>(0);
          B0.template select<16, 2>(p * 32 + 1) = ko32.template select<16, 1>(0);
          B1.template select<16, 2>(p * 32 + 0) = ke32.template select<16, 1>(16);
          B1.template select<16, 2>(p * 32 + 1) = ko32.template select<16, 1>(16);
        }
        int s0 = sb2 * 2;
        auto c00 = acc.template select<128, 1>((s0 * 2 + 0) * 128);
        c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c00), B0, A0);
        auto c01 = acc.template select<128, 1>((s0 * 2 + 1) * 128);
        c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c01), B0, A1);
        auto c10 = acc.template select<128, 1>(((s0 + 1) * 2 + 0) * 128);
        c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c10), B1, A0);
        auto c11 = acc.template select<128, 1>(((s0 + 1) * 2 + 1) * 128);
        c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c11), B1, A1);
      }
    }

    // 5. Coalesced 128-byte (64 fp16) store per head!
    fp16* om = o_lat_out + (size_t)m * (64u * 512u) + (size_t)h0 * 512u + d0;
    for (int h = 0; h < 16; ++h) {
      int rb = h >> 3;
      int rr = h & 7;
      simd<fp16, 64> row_out;
#pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        row_out.template select<16, 1>(sb * 16) =
            convert<fp16>(acc.template select<16, 1>((sb * 2 + rb) * 128 + rr * 16).read());
      }
      block_store<fp16, 64>(om + (size_t)h * 512u, row_out);
    }
  }
};

// =========================================================================
// 10. Sprint 14C: Fused Prefill mHC BF16 -> sq + fn_f16 (16384 -> 24) XMX DPAS!
//     Reads streams_bf16 ONCE (eliminates 550 GB/93K d_mhc_xf16 VRAM write+read!)
//     16 tokens/thread x P_split (1,024 threads @ C=1024, P=16 -> 4x occupancy, 2x fn_f16 reuse, ZERO spills!)
//     Grid 1D = ((C + 15) / 16) * P_split
// =========================================================================
struct EsimdMhcBf16PreMixSq {
  const uint16_t* streams_bf16; // [T_tot, 16384] BF16
  const fp16*     fn_f16;       // [24, 16384] FP16
  float*          mix_part;     // [P_split, C, 24] FP32
  float*          sq_part;      // [P_split, C] FP32
  int m_off, C, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int m_blks = (C + 15) >> 4;
    int mb  = id % m_blks;
    int pid = id / m_blks;
    if (pid >= P_split) return;
    int m0 = mb * 16;
    if (m0 >= C) return;
    int mrows = C - m0; if (mrows > 16) mrows = 16;

    const int k32_tot = 16384 / 32; // 512
    const int k0_s = ((k32_tot * pid) / P_split) * 32;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) * 32;

    const uint16_t* xbase = streams_bf16 + (size_t)m_off * 16384u;
    const uint32_t* W32   = reinterpret_cast<const uint32_t*>(fn_f16);
    const unsigned w_bytes_m1 = 16384u * 2u - 1u;
    const unsigned n_rows_m1  = 23u;
    const unsigned x_h_m1     = (unsigned)(C - 1);

    simd<float, 16 * 16> acc0 = 0.0f;
    simd<float, 16 * 16> acc1 = 0.0f;
    simd<float, 128> sq_v0 = 0.0f;
    simd<float, 128> sq_v1 = 0.0f;

    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, (unsigned)kx,      0u);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, (unsigned)(kx + 8), 0u);
      simd<uint32_t, 128> b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, (unsigned)kx,      16u);
      simd<uint32_t, 128> b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, (unsigned)(kx + 8), 16u);
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

#pragma unroll
      for (int rb = 0; rb < 2; ++rb) {
        int rbase = rb * 8;
        simd<uint16_t, 256> x01 = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 2, false, false>(
            xbase, w_bytes_m1, x_h_m1, w_bytes_m1, (unsigned)k0, (unsigned)(m0 + rbase));
        simd<uint32_t, 128> u0 = convert<uint32_t>(x01.template select<128, 1>(0).read()) << 16;
        simd<float, 128> f0 = u0.template bit_cast_view<float>().read();
        simd<fp16, 128> A0 = convert<fp16>(max(min(f0, 65504.0f), -65504.0f));

        simd<uint32_t, 128> u1 = convert<uint32_t>(x01.template select<128, 1>(128).read()) << 16;
        simd<float, 128> f1 = u1.template bit_cast_view<float>().read();
        simd<fp16, 128> A1 = convert<fp16>(max(min(f1, 65504.0f), -65504.0f));

        if (rb == 0) sq_v0 += f0 * f0 + f1 * f1;
        else         sq_v1 += f0 * f0 + f1 * f1;
        {
          auto c = acc0.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        {
          auto c = acc1.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_1, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_1, A1);
        }
      }
    }

    simd<float, 16> sq_acc;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      sq_acc[r]     = reduce<float>(sq_v0.template select<16, 1>(r * 16).read(), std::plus<>{});
      sq_acc[8 + r] = reduce<float>(sq_v1.template select<16, 1>(r * 16).read(), std::plus<>{});
    }

    float* mdst = mix_part + (size_t)pid * (size_t)C * 24u;
    float* sdst = sq_part  + (size_t)pid * (size_t)C;
    for (int m = 0; m < mrows; ++m) {
      block_store<float, 16>(mdst + (size_t)(m0 + m) * 24u,      acc0.template select<16, 1>(m * 16).read());
      block_store<float, 8>( mdst + (size_t)(m0 + m) * 24u + 16, acc1.template select<8,  1>(m * 16).read());
      sdst[m0 + m] = sq_acc[m];
    }
  }
};

// =========================================================================
// 11. Sprint 14D: Group-32 Q8_0 MLA Value XMX DPAS 32x32 (32 heads x 32 dims/thread!)
//     2x LESS scattered KV int8->fp16 dequant & VNNI shuffle ALU vs 16x64,
//     1 single Q8 scale/token, and 4 adjacent threads share exact 64B kv_q8 cacheline in L1!
//     Grid 1D = 32 * M_slice (drop-in identical grid & args to EsimdMlaValueQ8Dpas16x64!)
// =========================================================================
struct EsimdMlaValueQ8Dpas32x32 {
  const fp16*   p_f16;      // [M_slice, 64, score_stride] FP16
  const int8_t* kv_q8;      // [max_ctx, 512] int8
  const fp16*   kv_sc;      // [max_ctx, 16]  FP16
  const int*    sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*    n_sel_arr;  // [M_slice] int32
  fp16*         o_lat_out;  // [M_slice, 64, 512] FP16
  int M_slice, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id    = it.get_global_id(0);
    int db_lo = id & 1;
    int hb    = (id >> 1) & 1;
    int db_hi = (id >> 2) & 7;
    int m     = id >> 5;
    if (m >= M_slice) return;
    int h0    = hb * 32;
    int db    = db_hi * 2 + db_lo; // 0..15 (exact group-32 Q8 scale index!)
    int d0    = db * 32;
    int n_sel = n_sel_arr[m];
    const fp16* pm = p_f16 + (size_t)m * (64u * score_stride) + (size_t)h0 * score_stride;
    const unsigned p_pitch_m1 = (unsigned)(score_stride * 2 - 1);

    // acc layout: [sb=0..1][rb=0..3][row=0..7][col=0..15] -> 64 GRFs!
    simd<float, 32 * 32> acc = 0.0f;

    // Sprint 18O: MlaVal32Opt (.ca.ca + 128B L1$-shared kv_sc + single 16x32x1 .ca.ca A load -> 0.483ms, -1.05s!)
    for (int j0 = 0; j0 < n_sel; j0 += 16) {
      int nj = n_sel - j0; if (nj > 16) nj = 16;

      simd<int, 16> idx;
      if (is_dense) {
#pragma unroll
        for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? (j0 + j) : -1;
      } else if (nj == 16) {
        idx = load_i16_ca(sel_idx + (size_t)m * sel_stride + j0);
      } else {
        const int* sp = sel_idx + (size_t)m * sel_stride + j0;
#pragma unroll
        for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? sp[j] : -1;
      }

      simd<fp16, 512> A = exp_esimd::lsc_load_2d<fp16, 16, 32, 1, false, false, cache_hint::cached, cache_hint::cached>(
          pm, p_pitch_m1, 31u, p_pitch_m1, (unsigned)j0, 0u);

      simd<int8_t, 16 * 32> q_buf = 0;
      simd<fp16, 16> sc_buf = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int jb = q * 4;
        int i0 = idx[jb];
        if (i0 >= 0 && idx[jb + 1] == i0 + 1 && idx[jb + 2] == i0 + 2 && idx[jb + 3] == i0 + 3) {
          const uint32_t* kv_p = reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)i0 * 512u);
          simd<uint32_t, 32> blk = exp_esimd::lsc_load_2d<uint32_t, 8, 4, 1, false, false, cache_hint::cached, cache_hint::cached>(
              kv_p, 511u, 3u, 511u, (unsigned)(d0 >> 2), 0u);
          q_buf.template select<128, 1>(jb * 32) = blk.template bit_cast_view<int8_t>().read();
          simd<fp16, 64> sc64 = load_h64_ca(kv_sc + (size_t)i0 * 16u);
          sc_buf.template select<4, 1>(jb) = sc64.template select<4, 16>(db);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int ix = idx[jb + c];
            if (ix >= 0) {
              q_buf.template select<32, 1>((jb + c) * 32) = block_load<int8_t, 32>(kv_q8 + (size_t)ix * 512u + d0);
              sc_buf[jb + c] = kv_sc[(size_t)ix * 16u + db];
            }
          }
        }
      }

      {
        simd<fp16, 256> B0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          int je = 2 * p, jo = 2 * p + 1;
          fp16 sce = sc_buf[je], sco = sc_buf[jo];
          B0.template select<16, 2>(p * 32 + 0) = convert<fp16>(q_buf.template select<16, 1>(je * 32).read()) * sce;
          B0.template select<16, 2>(p * 32 + 1) = convert<fp16>(q_buf.template select<16, 1>(jo * 32).read()) * sco;
        }
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
          auto c0 = acc.template select<128, 1>((0 * 4 + rb) * 128);
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A.template select<128, 1>(rb * 128).read());
        }
      }
      {
        simd<fp16, 256> B1;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          int je = 2 * p, jo = 2 * p + 1;
          fp16 sce = sc_buf[je], sco = sc_buf[jo];
          B1.template select<16, 2>(p * 32 + 0) = convert<fp16>(q_buf.template select<16, 1>(je * 32 + 16).read()) * sce;
          B1.template select<16, 2>(p * 32 + 1) = convert<fp16>(q_buf.template select<16, 1>(jo * 32 + 16).read()) * sco;
        }
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
          auto c1 = acc.template select<128, 1>((1 * 4 + rb) * 128);
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B1, A.template select<128, 1>(rb * 128).read());
        }
      }
    }

    fp16* om = o_lat_out + (size_t)m * (64u * 512u) + (size_t)h0 * 512u + d0;
    for (int h = 0; h < 32; ++h) {
      int rb = h >> 3;
      int rr = h & 7;
      simd<fp16, 32> row_out;
      row_out.template select<16, 1>(0)  = convert<fp16>(acc.template select<16, 1>((0 * 4 + rb) * 128 + rr * 16).read());
      row_out.template select<16, 1>(16) = convert<fp16>(acc.template select<16, 1>((1 * 4 + rb) * 128 + rr * 16).read());
      block_store<fp16, 32>(om + (size_t)h * 512u, row_out);
    }
  }
};

// =========================================================================
// 12. Sprint 15A: Exact Chunk-16 WY/XMX DPAS KDA Prefill (ZERO log/exp, FP32 state S in L2!)
//     Replaces sequential EsimdKdaDeltaPrefill4 (~6.3 s) with 100% XMX DPAS GEMMs!
// =========================================================================
static ESIMD_INLINE float kda_dot1(const simd<float, 128>& a, const simd<float, 128>& b) {
  simd<float, 128> p = a * b;
  simd<float, 64>  s64 = p.select<64, 1>(0) + p.select<64, 1>(64);
  simd<float, 32>  s32 = s64.select<32, 1>(0) + s64.select<32, 1>(32);
  simd<float, 16>  s16 = s32.select<16, 1>(0) + s32.select<16, 1>(16);
  return reduce<float>(s16, std::plus<>{});
}

// 12a. Parallel Chunk-16 Prep (Grid 1D = 64 * n_ch -> 4,096 threads @ M=1024!):
//      Computes K_dec, Q_dec, K_updT, g_end, L_kk, A_qk using ZERO log/exp (pure exact FP32 muls)!
struct EsimdKdaChunk16Prep {
  const float* qkv_norm_m; // [M, 24576] FP32 (q | k | v)
  const float* decay_m;    // [M, 8192]  FP32
  const float* beta_m;     // [M, 64]    FP32
  fp16*        K_dec_out;  // [64, n_ch, 8, 16, 16] FP16
  fp16*        Q_dec_out;  // [64, n_ch, 8, 16, 16] FP16
  fp16*        K_updT_out; // [64, n_ch, 128, 16]   FP16
  float*       g_end_out;  // [64, n_ch, 128]       FP32
  float*       L_kk_out;   // [64, n_ch, 16, 16]    FP32
  float*       A_qk_out;   // [64, n_ch, 16, 16]    FP32
  int M, n_ch;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int c  = id % n_ch;
    int h  = id / n_ch;
    if (h >= 64) return;
    int m0 = c * 16;
    int L  = M - m0; if (L > 16) L = 16;
    if (L <= 0) return;

    size_t hc = (size_t)h * (size_t)n_ch + (size_t)c;
    fp16*  Kd_base = K_dec_out  + hc * 2048u;
    fp16*  Qd_base = Q_dec_out  + hc * 2048u;
    fp16*  Ku_base = K_updT_out + hc * 2048u;
    float* ge_base = g_end_out  + hc * 128u;
    float* Lk_base = L_kk_out   + hc * 256u;
    float* Aq_base = A_qk_out   + hc * 256u;

    // Pass 1: Forward cumulative decay product -> K_dec, Q_dec, g_end
    simd<float, 128> prod_g = 1.0f;
    for (int t = 0; t < 16; ++t) {
      simd<fp16, 128> kd = 0;
      simd<fp16, 128> qd = 0;
      if (t < L) {
        const float* qkv = qkv_norm_m + (size_t)(m0 + t) * 24576u + (size_t)h * 128u;
        simd<float, 128> qv = block_load<float, 128>(qkv);
        simd<float, 128> kv = block_load<float, 128>(qkv + 8192u);
        simd<float, 128> gv = block_load<float, 128>(decay_m + (size_t)(m0 + t) * 8192u + (size_t)h * 128u);
        prod_g *= gv;
        kd = convert<fp16>(kv * prod_g);
        qd = convert<fp16>(qv * prod_g);
      }
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        block_store<fp16, 16>(Kd_base + kb * 256u + t * 16u, kd.template select<16, 1>(kb * 16).read());
        block_store<fp16, 16>(Qd_base + kb * 256u + t * 16u, qd.template select<16, 1>(kb * 16).read());
      }
    }
    block_store<float, 64>(ge_base,        prod_g.template select<64, 1>(0).read());
    block_store<float, 64>(ge_base + 64u,  prod_g.template select<64, 1>(64).read());

    // Pass 2: Backward suffix decay product -> transposed K_updT[128_d, 16_t] FP16 (4 quarters of 32 dims -> 16 GRFs!)
    for (int db = 0; db < 4; ++db) {
      int d0 = db * 32;
      simd<fp16, 32 * 16> ku_t = 0;
      simd<float, 32> suf_g = 1.0f;
      for (int t = L - 1; t >= 0; --t) {
        simd<float, 32> kt = block_load<float, 32>(qkv_norm_m + (size_t)(m0 + t) * 24576u + 8192u + (size_t)h * 128u + d0);
        ku_t.template select<32, 16>(t) = convert<fp16>(kt * suf_g);
        if (t > 0) {
          suf_g *= block_load<float, 32>(decay_m + (size_t)(m0 + t) * 8192u + (size_t)h * 128u + d0);
        }
      }
#pragma unroll
      for (int qb = 0; qb < 4; ++qb) {
        block_store<fp16, 128>(Ku_base + (size_t)(d0 + qb * 8) * 16u, ku_t.template select<128, 1>(qb * 128).read());
      }
    }

    // Pass 3: Exact lower-triangular L_kk[16, 16] and A_qk[16, 16] (ZERO log/exp!)
    simd<float, 256> Lkk = 0.0f;
    simd<float, 256> Aqk = 0.0f;
    simd<float, 16> b_ch = 0.0f;
    for (int t = 0; t < L; ++t) b_ch[t] = beta_m[(size_t)(m0 + t) * 64u + h];

    for (int i = 0; i < L; ++i) {
      const float* qkvi = qkv_norm_m + (size_t)(m0 + i) * 24576u + (size_t)h * 128u;
      simd<float, 128> qi = block_load<float, 128>(qkvi);
      simd<float, 128> ki = block_load<float, 128>(qkvi + 8192u);
      Aqk[i * 16 + i] = kda_dot1(qi, ki);
      for (int t = i + 1; t < L; ++t) {
        const float* qkvt = qkv_norm_m + (size_t)(m0 + t) * 24576u + (size_t)h * 128u;
        ki *= block_load<float, 128>(decay_m + (size_t)(m0 + t) * 8192u + (size_t)h * 128u);
        simd<float, 128> qt = block_load<float, 128>(qkvt);
        simd<float, 128> kt = block_load<float, 128>(qkvt + 8192u);
        Lkk[t * 16 + i] = float(b_ch[t]) * kda_dot1(kt, ki);
        Aqk[t * 16 + i] = kda_dot1(qt, ki);
      }
    }
#pragma unroll
    for (int qb = 0; qb < 4; ++qb) {
      block_store<float, 64>(Lk_base + qb * 64u, Lkk.template select<64, 1>(qb * 64).read());
      block_store<float, 64>(Aq_base + qb * 64u, Aqk.template select<64, 1>(qb * 64).read());
    }
  }
};

// 12b. Chunk-16 XMX DPAS State Update & Output (Grid 1D = 64 * 8 = 512 threads; 4 MiB FP32 S_all fits 4.5x in B70 L2!)
struct EsimdKdaChunk16Dpas {
  const float* qkv_norm_m; // [M, 24576] FP32 (reads v at +16384)
  const float* beta_m;     // [M, 64]    FP32
  const fp16*  K_dec;      // [64, n_ch, 8, 16, 16] FP16
  const fp16*  Q_dec;      // [64, n_ch, 8, 16, 16] FP16
  const fp16*  K_updT;     // [64, n_ch, 128, 16]   FP16
  const float* g_end;      // [64, n_ch, 128]       FP32
  const float* L_kk;       // [64, n_ch, 16, 16]    FP32
  const float* A_qk;       // [64, n_ch, 16, 16]    FP32
  float*       S_all;      // [64, 128, 128]        FP32 (in/out)
  float*       out_raw_m;  // [M, 8192]             FP32
  int M, n_ch;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int vt = id & 7;
    int h  = id >> 3;
    if (h >= 64) return;
    int v0 = vt * 16;
    float* Sh = S_all + (size_t)h * 16384u;

    for (int c = 0; c < n_ch; ++c) {
      int m0 = c * 16;
      int L  = M - m0; if (L > 16) L = 16;
      size_t hc = (size_t)h * (size_t)n_ch + (size_t)c;
      const fp16*  Kd_base = K_dec  + hc * 2048u;
      const fp16*  Qd_base = Q_dec  + hc * 2048u;
      const fp16*  Ku_base = K_updT + hc * 2048u;
      const float* ge_base = g_end  + hc * 128u;
      const float* Lk_base = L_kk   + hc * 256u;
      const float* Aq_base = A_qk   + hc * 256u;

      // 1. Inter-chunk U_0 = K_dec @ S_0 and O_0 = Q_dec @ S_0 via XMX DPAS (1 single read of L2-hot S!)
      simd<float, 128> u0 = 0.0f, u1 = 0.0f, o0 = 0.0f, o1 = 0.0f;
      for (int kb = 0; kb < 8; ++kb) {
        int k0 = kb * 16;
        simd<fp16, 256> B_s;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          simd<float, 16> se = block_load<float, 16>(Sh + (size_t)(k0 + 2 * p)     * 128u + v0);
          simd<float, 16> so = block_load<float, 16>(Sh + (size_t)(k0 + 2 * p + 1) * 128u + v0);
          B_s.template select<16, 2>(p * 32 + 0) = convert<fp16>(se);
          B_s.template select<16, 2>(p * 32 + 1) = convert<fp16>(so);
        }
        simd<fp16, 128> Ak0 = block_load<fp16, 128>(Kd_base + kb * 256u);
        simd<fp16, 128> Ak1 = block_load<fp16, 128>(Kd_base + kb * 256u + 128u);
        u0 = xmx::dpas<8, 8, float, float, fp16, fp16>(u0, B_s, Ak0);
        u1 = xmx::dpas<8, 8, float, float, fp16, fp16>(u1, B_s, Ak1);

        simd<fp16, 128> Aq0 = block_load<fp16, 128>(Qd_base + kb * 256u);
        simd<fp16, 128> Aq1 = block_load<fp16, 128>(Qd_base + kb * 256u + 128u);
        o0 = xmx::dpas<8, 8, float, float, fp16, fp16>(o0, B_s, Aq0);
        o1 = xmx::dpas<8, 8, float, float, fp16, fp16>(o1, B_s, Aq1);
      }

      // 2. Exact FP32 16x16 forward substitution -> delta[16, 16] & final out_raw_m store!
      simd<float, 256> delta = 0.0f;
      for (int t = 0; t < L; ++t) {
        simd<float, 16> vt_v = block_load<float, 16>(qkv_norm_m + (size_t)(m0 + t) * 24576u + 16384u + (size_t)h * 128u + v0);
        simd<float, 16> ut_v = (t < 8) ? u0.template select<16, 1>(t * 16).read()
                                       : u1.template select<16, 1>((t - 8) * 16).read();
        float bt = beta_m[(size_t)(m0 + t) * 64u + h];
        simd<float, 16> dt = (vt_v - ut_v) * bt;
        simd<float, 16> lrow = block_load<float, 16>(Lk_base + t * 16u);
        for (int i = 0; i < t; ++i) {
          float lij = lrow[i];
          dt -= lij * delta.template select<16, 1>(i * 16).read();
        }
        delta.template select<16, 1>(t * 16) = dt;
      }
      for (int t = 0; t < L; ++t) {
        simd<float, 16> ot_v = (t < 8) ? o0.template select<16, 1>(t * 16).read()
                                       : o1.template select<16, 1>((t - 8) * 16).read();
        simd<float, 16> arow = block_load<float, 16>(Aq_base + t * 16u);
        for (int i = 0; i <= t; ++i) {
          float aij = arow[i];
          ot_v += aij * delta.template select<16, 1>(i * 16).read();
        }
        block_store<float, 16>(out_raw_m + (size_t)(m0 + t) * 8192u + (size_t)h * 128u + v0, ot_v);
      }

      // 3. Pack delta[16_t, 16_v] -> B_d VNNI & exact FP32 decay + XMX DPAS state update!
      simd<fp16, 256> B_d;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        B_d.template select<16, 2>(p * 32 + 0) = convert<fp16>(delta.template select<16, 1>((2 * p)     * 16).read());
        B_d.template select<16, 2>(p * 32 + 1) = convert<fp16>(delta.template select<16, 1>((2 * p + 1) * 16).read());
      }
      simd<float, 128> ge;
      ge.template select<64, 1>(0)  = block_load<float, 64>(ge_base);
      ge.template select<64, 1>(64) = block_load<float, 64>(ge_base + 64u);

      for (int k0 = 0; k0 < 128; k0 += 8) {
        simd<float, 128> S8;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          float g_r = ge[k0 + r];
          S8.template select<16, 1>(r * 16) = block_load<float, 16>(Sh + (size_t)(k0 + r) * 128u + v0) * g_r;
        }
        simd<fp16, 128> Aku = block_load<fp16, 128>(Ku_base + (size_t)k0 * 16u);
        S8 = xmx::dpas<8, 8, float, float, fp16, fp16>(S8, B_d, Aku);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          block_store<float, 16>(Sh + (size_t)(k0 + r) * 128u + v0, S8.template select<16, 1>(r * 16).read());
        }
      }
    }
  }
};

// =========================================================================
// 13. Sprint 16: One-Shot In-Place EXL3 Hadamard+Scale Folding into Pre-VNNI
//     W_plain = diag(suh) * H_128 * W_tr * H_128 * diag(svh) / 128
//     Eliminates BOTH EsimdHadInBatch AND EsimdReduceFwhtBatch (~1.4 TB VRAM!)
// =========================================================================

// Pass 1 (along N): in-place fwht128 * kRsqrt128 * svh on W_vnni[N/32, K/16, 512]
// Grid 1D = (N_dim / 128) * (K_dim / 16)
struct EsimdVnniFoldN {
  fp16* W_vnni;       // [N/32, K/16, 512] FP16 pair-interleaved VNNI (in-place!)
  const fp16* svh;    // [N_dim] FP16
  int K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_blk = N_dim >> 7;
    int nb = id % n_blk;
    int r  = id / n_blk;
    int tk = K_dim >> 4;
    if (r >= tk) return;

    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + (size_t)nb * 128u)) * kRsqrt128;
    int pair0 = nb * 4;

    for (int kp = 0; kp < 8; ++kp) {
      simd<float, 128> row0, row1;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        fp16* base = W_vnni + (size_t)(pair0 + p) * (size_t)tk * 512u + (size_t)r * 512u + (size_t)kp * 32u;
        simd<fp16, 32> v0 = block_load<fp16, 32>(base);
        simd<fp16, 32> v1 = block_load<fp16, 32>(base + 256u);
        row0.template select<16, 1>(p * 32 + 0)  = convert<float>(v0.template select<16, 2>(0).read());
        row1.template select<16, 1>(p * 32 + 0)  = convert<float>(v0.template select<16, 2>(1).read());
        row0.template select<16, 1>(p * 32 + 16) = convert<float>(v1.template select<16, 2>(0).read());
        row1.template select<16, 1>(p * 32 + 16) = convert<float>(v1.template select<16, 2>(1).read());
      }
      fwht128(row0);
      fwht128(row1);
      row0 *= sv;
      row1 *= sv;
      simd<fp16, 128> h0 = convert<fp16>(row0);
      simd<fp16, 128> h1 = convert<fp16>(row1);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        fp16* base = W_vnni + (size_t)(pair0 + p) * (size_t)tk * 512u + (size_t)r * 512u + (size_t)kp * 32u;
        simd<fp16, 32> v0, v1;
        v0.template select<16, 2>(0) = h0.template select<16, 1>(p * 32 + 0);
        v0.template select<16, 2>(1) = h1.template select<16, 1>(p * 32 + 0);
        v1.template select<16, 2>(0) = h0.template select<16, 1>(p * 32 + 16);
        v1.template select<16, 2>(1) = h1.template select<16, 1>(p * 32 + 16);
        block_store<fp16, 32>(base, v0);
        block_store<fp16, 32>(base + 256u, v1);
      }
    }
  }
};

// Pass 2 (along K): in-place diag(suh) * kRsqrt128 * fwht128 on W_vnni[N/32, K/16, 512]
// Grid 1D = (N_dim / 16) * (K_dim / 128)
struct EsimdVnniFoldK {
  fp16* W_vnni;       // [N/32, K/16, 512] FP16 (in-place!)
  const fp16* suh;    // [K_dim] FP16
  int K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tiles_n = N_dim >> 4;
    int nt = id % tiles_n;
    int kb = id / tiles_n;
    int k_blk = K_dim >> 7;
    if (kb >= k_blk) return;

    int tk = K_dim >> 4;
    int pair = nt >> 1;
    int half_i = nt & 1;
    uint32_t* base_u32 = reinterpret_cast<uint32_t*>(
        W_vnni + (size_t)pair * (size_t)tk * 512u + (size_t)(kb * 8) * 512u + (size_t)half_i * 256u);

    simd<float, 128> su = convert<float>(block_load<fp16, 128>(suh + (size_t)kb * 128u)) * kRsqrt128;

    simd<uint32_t, 128> b0 = block_load<uint32_t, 128>(base_u32 + 0u * 256u);
    simd<uint32_t, 128> b1 = block_load<uint32_t, 128>(base_u32 + 1u * 256u);
    simd<uint32_t, 128> b2 = block_load<uint32_t, 128>(base_u32 + 2u * 256u);
    simd<uint32_t, 128> b3 = block_load<uint32_t, 128>(base_u32 + 3u * 256u);
    simd<uint32_t, 128> b4 = block_load<uint32_t, 128>(base_u32 + 4u * 256u);
    simd<uint32_t, 128> b5 = block_load<uint32_t, 128>(base_u32 + 5u * 256u);
    simd<uint32_t, 128> b6 = block_load<uint32_t, 128>(base_u32 + 6u * 256u);
    simd<uint32_t, 128> b7 = block_load<uint32_t, 128>(base_u32 + 7u * 256u);

    for (int c = 0; c < 16; ++c) {
      simd<uint32_t, 64> cu;
      cu.template select<8, 1>(0)  = b0.template select<8, 16>(c);
      cu.template select<8, 1>(8)  = b1.template select<8, 16>(c);
      cu.template select<8, 1>(16) = b2.template select<8, 16>(c);
      cu.template select<8, 1>(24) = b3.template select<8, 16>(c);
      cu.template select<8, 1>(32) = b4.template select<8, 16>(c);
      cu.template select<8, 1>(40) = b5.template select<8, 16>(c);
      cu.template select<8, 1>(48) = b6.template select<8, 16>(c);
      cu.template select<8, 1>(56) = b7.template select<8, 16>(c);
      simd<float, 128> col = convert<float>(cu.template bit_cast_view<fp16>().read());
      fwht128(col);
      col *= su;
      simd<fp16, 128> col_h = convert<fp16>(col);
      cu = col_h.template bit_cast_view<uint32_t>().read();
      b0.template select<8, 16>(c) = cu.template select<8, 1>(0);
      b1.template select<8, 16>(c) = cu.template select<8, 1>(8);
      b2.template select<8, 16>(c) = cu.template select<8, 1>(16);
      b3.template select<8, 16>(c) = cu.template select<8, 1>(24);
      b4.template select<8, 16>(c) = cu.template select<8, 1>(32);
      b5.template select<8, 16>(c) = cu.template select<8, 1>(40);
      b6.template select<8, 16>(c) = cu.template select<8, 1>(48);
      b7.template select<8, 16>(c) = cu.template select<8, 1>(56);
    }

    block_store<uint32_t, 128>(base_u32 + 0u * 256u, b0);
    block_store<uint32_t, 128>(base_u32 + 1u * 256u, b1);
    block_store<uint32_t, 128>(base_u32 + 2u * 256u, b2);
    block_store<uint32_t, 128>(base_u32 + 3u * 256u, b3);
    block_store<uint32_t, 128>(base_u32 + 4u * 256u, b4);
    block_store<uint32_t, 128>(base_u32 + 5u * 256u, b5);
    block_store<uint32_t, 128>(base_u32 + 6u * 256u, b6);
    block_store<uint32_t, 128>(base_u32 + 7u * 256u, b7);
  }
};

template <bool IS_F16, typename OutT>
ESIMD_INLINE void store8_vnni_direct(OutT* y_out, int m0, int rbase, int mrows, int N_tot, int n_col0,
                                     simd<float, 128>& V0, simd<float, 128>& V1) {
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (rbase + m < mrows) {
      OutT* dst = y_out + (size_t)(m0 + rbase + m) * N_tot + n_col0;
      if constexpr (IS_F16) {
        simd<fp16, 32> h32;
        h32.template select<16, 1>(0)  = convert<fp16>(V0.template select<16, 1>(m * 16).read());
        h32.template select<16, 1>(16) = convert<fp16>(V1.template select<16, 1>(m * 16).read());
        block_store<fp16, 32>(dst, h32);
      } else {
        block_store<float, 16>(dst,      V0.template select<16, 1>(m * 16).read());
        block_store<float, 16>(dst + 16, V1.template select<16, 1>(m * 16).read());
      }
    }
  }
}

// Sprint 18N: V32Sw8A32Unr4 — Direct 2D-LSC XMX 32x32 GEMM (109 TF/s on B70!)
// Explicit .ca.ca 512B uint64 B-loads + single 16x32x1 .ca.ca A-load + unroll_count(4) + SW_N=8!
// Grid 1D = (N_tot / 32) * ((M + 31) / 32)
#define DEF_VNNI_DIRECT_KERNEL(NAME, OUT_TYPE, IS_F16) \
struct NAME { \
  const fp16* x_f16; \
  const fp16* W_vnni; \
  OUT_TYPE* y_out; \
  int M, K_dim, N_tot; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int n_strips = N_tot >> 5; \
    int m_blocks = (M + 31) >> 5; \
    constexpr int SW_N = 8; \
    int sn_groups = (n_strips + SW_N - 1) / SW_N; \
    int tiles_per_band = SW_N * m_blocks; \
    int sg = id / tiles_per_band; \
    int rem = id % tiles_per_band; \
    int sw_w = n_strips - sg * SW_N; \
    if (sw_w > SW_N) sw_w = SW_N; \
    if (sg >= sn_groups) return; \
    int mb = rem / sw_w; \
    int ns = sg * SW_N + (rem % sw_w); \
    int m0 = mb * 32; \
    if (m0 >= M || ns >= n_strips) return; \
    int mrows = M - m0; if (mrows > 32) mrows = 32; \
    int tk = K_dim >> 4; \
    const fp16* Wp = W_vnni + (size_t)ns * (size_t)tk * 512u; \
    const fp16* xm = x_f16 + (size_t)m0 * (size_t)K_dim; \
    const unsigned x_pitch_m1 = (unsigned)K_dim * 2u - 1u; \
    const unsigned x_h_m1     = (unsigned)(mrows - 1); \
    simd<float, 128> c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f; \
    simd<float, 128> c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f; \
    simd<fp16, 256> B0 = load_b256_ca(Wp); \
    simd<fp16, 256> B1 = load_b256_ca(Wp + 256u); \
    simd<fp16, 512> A  = exp_esimd::lsc_load_2d<fp16, 16, 32, 1, false, false, cache_hint::cached, cache_hint::cached>(xm, x_pitch_m1, x_h_m1, x_pitch_m1, 0u, 0u); \
    _Pragma("clang loop unroll_count(4)") \
    for (int r = 0; r < tk - 1; ++r) { \
      const fp16* Wn = Wp + (size_t)(r + 1) * 512u; \
      unsigned kxn = (unsigned)((r + 1) * 16); \
      c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(c00, B0, A.template select<128, 1>(0).read()); \
      c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(c01, B0, A.template select<128, 1>(128).read()); \
      c02 = xmx::dpas<8, 8, float, float, fp16, fp16>(c02, B0, A.template select<128, 1>(256).read()); \
      c03 = xmx::dpas<8, 8, float, float, fp16, fp16>(c03, B0, A.template select<128, 1>(384).read()); \
      B0  = load_b256_ca(Wn); \
      c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(c10, B1, A.template select<128, 1>(0).read()); \
      c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(c11, B1, A.template select<128, 1>(128).read()); \
      c12 = xmx::dpas<8, 8, float, float, fp16, fp16>(c12, B1, A.template select<128, 1>(256).read()); \
      c13 = xmx::dpas<8, 8, float, float, fp16, fp16>(c13, B1, A.template select<128, 1>(384).read()); \
      A   = exp_esimd::lsc_load_2d<fp16, 16, 32, 1, false, false, cache_hint::cached, cache_hint::cached>(xm, x_pitch_m1, x_h_m1, x_pitch_m1, kxn, 0u); \
      B1  = load_b256_ca(Wn + 256u); \
    } \
    c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(c00, B0, A.template select<128, 1>(0).read()); \
    c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(c01, B0, A.template select<128, 1>(128).read()); \
    c02 = xmx::dpas<8, 8, float, float, fp16, fp16>(c02, B0, A.template select<128, 1>(256).read()); \
    c03 = xmx::dpas<8, 8, float, float, fp16, fp16>(c03, B0, A.template select<128, 1>(384).read()); \
    c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(c10, B1, A.template select<128, 1>(0).read()); \
    c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(c11, B1, A.template select<128, 1>(128).read()); \
    c12 = xmx::dpas<8, 8, float, float, fp16, fp16>(c12, B1, A.template select<128, 1>(256).read()); \
    c13 = xmx::dpas<8, 8, float, float, fp16, fp16>(c13, B1, A.template select<128, 1>(384).read()); \
    int n_col0 = ns * 32; \
    store8_vnni_direct<IS_F16>(y_out, m0,  0, mrows, N_tot, n_col0, c00, c10); \
    store8_vnni_direct<IS_F16>(y_out, m0,  8, mrows, N_tot, n_col0, c01, c11); \
    store8_vnni_direct<IS_F16>(y_out, m0, 16, mrows, N_tot, n_col0, c02, c12); \
    store8_vnni_direct<IS_F16>(y_out, m0, 24, mrows, N_tot, n_col0, c03, c13); \
  } \
};
DEF_VNNI_DIRECT_KERNEL(EsimdGemmVnniDirect32x32,    float, false)
DEF_VNNI_DIRECT_KERNEL(EsimdGemmVnniDirect32x32F16, fp16,  true)

// Sprint 17B + 18S: Group-32 Q8_0 MLA Score XMX DPAS with split B0/B1 + 16x32x1 .ca.ca Q load + .ca.ca KV/scales!
// 0.404 ms -> 0.354 ms (-12.4%, bit-exact 0.00e+00, -0.41 s across 11 DSA layers!)
// Grid 1D = ((max_sel + 15) / 16) * M_slice
struct EsimdMlaScoreQ8Dpas64x16F16 {
  const fp16*   q_abs;      // [M_slice, 64, 512] FP16
  const int8_t* kv_q8;      // [max_ctx, 512] int8
  const fp16*   kv_sc;      // [max_ctx, 16]  FP16
  const int*    sel_idx;    // [M_slice, sel_stride] int32 (unused if is_dense=1)
  const int*    n_sel_arr;  // [M_slice] int32
  fp16*         scores_out; // [M_slice, 64, score_stride] FP16 (pre-scaled by 0.0625f!)
  int M_slice, max_sel, sel_stride, score_stride, is_dense;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int j_tiles = (max_sel + 15) >> 4;
    int jt = id % j_tiles;
    int m  = id / j_tiles;
    if (m >= M_slice) return;
    int n_sel = n_sel_arr[m];
    int j0 = jt * 16;
    if (j0 >= n_sel) return;
    int nj = n_sel - j0; if (nj > 16) nj = 16;

    simd<int, 16> idx;
    if (is_dense) {
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? (j0 + j) : -1;
    } else if (nj == 16) {
      idx = block_load<int, 16>(sel_idx + (size_t)m * sel_stride + j0);
    } else {
      const int* sp = sel_idx + (size_t)m * sel_stride + j0;
#pragma unroll
      for (int j = 0; j < 16; ++j) idx[j] = (j < nj) ? sp[j] : -1;
    }

    int pool_ok[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      int i0 = idx[q * 4];
      pool_ok[q] = (i0 >= 0 && idx[q * 4 + 1] == i0 + 1 && idx[q * 4 + 2] == i0 + 2 && idx[q * 4 + 3] == i0 + 3) ? 1 : 0;
    }

    const fp16* qm = q_abs + (size_t)m * (64u * 512u);
    const unsigned q_pitch_m1 = 512u * 2u - 1u;
    simd<float, 64 * 16> acc = 0.0f;

    // Sprint 18A: Hardware 2D-LSC transposed Q8 gather + 100% 16-wide SIMD byte-extract VNNI pack!
    // Eliminates ALL 788 scalar mov(1) instructions & cuts q_buf GRFs in half (16 -> 8)!
    for (int g = 0; g < 16; ++g) {
      int k_sub = g * 32;
      simd<uint32_t, 128> qt = 0; // [8 k_quads][16 tokens] of 4-packed int8
      simd<fp16, 16> sc16 = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int jb = q * 4;
        if (pool_ok[q]) {
          int i0 = idx[jb];
          const uint32_t* kv_p = reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)i0 * 512u);
          simd<uint32_t, 32> blk = exp_esimd::lsc_load_2d<uint32_t, 8, 4, 1, true, false>(
              kv_p, 511u, 3u, 511u, (unsigned)(k_sub >> 2), 0u);
#pragma unroll
          for (int kq = 0; kq < 8; ++kq) {
            qt.template select<4, 1>(kq * 16 + jb) = blk.template select<4, 1>(kq * 4);
          }
          sc16[jb + 0] = kv_sc[(size_t)(i0 + 0) * 16u + g];
          sc16[jb + 1] = kv_sc[(size_t)(i0 + 1) * 16u + g];
          sc16[jb + 2] = kv_sc[(size_t)(i0 + 2) * 16u + g];
          sc16[jb + 3] = kv_sc[(size_t)(i0 + 3) * 16u + g];
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int ix = idx[jb + c];
            if (ix >= 0) {
              simd<uint32_t, 8> v = block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(kv_q8 + (size_t)ix * 512u + k_sub));
#pragma unroll
              for (int kq = 0; kq < 8; ++kq) qt[kq * 16 + jb + c] = v[kq];
              sc16[jb + c] = kv_sc[(size_t)ix * 16u + g];
            }
          }
        }
      }

      simd<fp16, 256> B0, B1;
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        simd<uint32_t, 16> u0 = qt.template select<16, 1>(kq * 16).read();
        auto ib0 = u0.template bit_cast_view<int8_t>();
        B0.template select<16, 2>((2 * kq) * 32 + 0)     = convert<fp16>(ib0.template select<16, 4>(0).read()) * sc16;
        B0.template select<16, 2>((2 * kq) * 32 + 1)     = convert<fp16>(ib0.template select<16, 4>(1).read()) * sc16;
        B0.template select<16, 2>((2 * kq + 1) * 32 + 0) = convert<fp16>(ib0.template select<16, 4>(2).read()) * sc16;
        B0.template select<16, 2>((2 * kq + 1) * 32 + 1) = convert<fp16>(ib0.template select<16, 4>(3).read()) * sc16;

        simd<uint32_t, 16> u1 = qt.template select<16, 1>((4 + kq) * 16).read();
        auto ib1 = u1.template bit_cast_view<int8_t>();
        B1.template select<16, 2>((2 * kq) * 32 + 0)     = convert<fp16>(ib1.template select<16, 4>(0).read()) * sc16;
        B1.template select<16, 2>((2 * kq) * 32 + 1)     = convert<fp16>(ib1.template select<16, 4>(1).read()) * sc16;
        B1.template select<16, 2>((2 * kq + 1) * 32 + 0) = convert<fp16>(ib1.template select<16, 4>(2).read()) * sc16;
        B1.template select<16, 2>((2 * kq + 1) * 32 + 1) = convert<fp16>(ib1.template select<16, 4>(3).read()) * sc16;
      }

      // Single-stream pipelined rb=0..7 (preload A_next while DPAS runs -> zero SWSB deadlock, zero stalls!)
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
          qm, q_pitch_m1, 63u, q_pitch_m1, (unsigned)k_sub, 0u);
      for (int rb = 0; rb < 8; ++rb) {
        auto c = acc.template select<128, 1>(rb * 128);
        simd<float, 128> cv = c;
        cv = xmx::dpas<8, 8, float, float, fp16, fp16>(cv, B0, A01.template select<128, 1>(0).read());
        simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
        if (rb + 1 < 8) {
          A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(
              qm, q_pitch_m1, 63u, q_pitch_m1, (unsigned)k_sub, (unsigned)((rb + 1) * 8));
        }
        cv = xmx::dpas<8, 8, float, float, fp16, fp16>(cv, B1, A1);
        c = cv;
      }
    }

    fp16* sm = scores_out + (size_t)m * (64u * score_stride) + j0;
    for (int h = 0; h < 64; ++h) {
      simd<fp16, 16> vh = convert<fp16>(acc.template select<16, 1>(h * 16).read() * 0.0625f);
      fp16* dst = sm + (size_t)h * score_stride;
      if (nj == 16) block_store<fp16, 16>(dst, vh);
      else for (int j = 0; j < nj; ++j) dst[j] = vh[j];
    }
  }
};

// =========================================================================
// Instantiate selected kernel by macro KNAME
// =========================================================================
#define INST_KERNEL(NAME) \
  void instantiate_glm53(sycl::queue& q) { \
    q.parallel_for(sycl::nd_range<1>(1, 1), NAME{}); \
  }

#ifdef K_EsimdHadInBatch
INST_KERNEL(EsimdHadInBatch)
#elif defined(K_EsimdReduceFwhtBatch)
INST_KERNEL(EsimdReduceFwhtBatch)
#elif defined(K_EsimdReduceFwhtF16Batch)
INST_KERNEL(EsimdReduceFwhtF16Batch)
#elif defined(K_EsimdGemvK3)
INST_KERNEL(EsimdGemvK3)
#elif defined(K_EsimdGemvK4)
INST_KERNEL(EsimdGemvK4)
#elif defined(K_EsimdGemvK5)
INST_KERNEL(EsimdGemvK5)
#elif defined(K_EsimdGemvK6)
INST_KERNEL(EsimdGemvK6)
#elif defined(K_EsimdDpasK3MB4)
INST_KERNEL(EsimdDpasK3MB4)
#elif defined(K_EsimdDpasK3MB8)
INST_KERNEL(EsimdDpasK3MB8)
#elif defined(K_EsimdDpasK4MB4)
INST_KERNEL(EsimdDpasK4MB4)
#elif defined(K_EsimdDpasK4MB8)
INST_KERNEL(EsimdDpasK4MB8)
#elif defined(K_EsimdDpasK4MB64)
INST_KERNEL(EsimdDpasK4MB64)
#elif defined(K_EsimdDpasK4MB32NT2)
INST_KERNEL(EsimdDpasK4MB32NT2)
#elif defined(K_EsimdDpasK5MB4)
INST_KERNEL(EsimdDpasK5MB4)
#elif defined(K_EsimdDpasK5MB8)
INST_KERNEL(EsimdDpasK5MB8)
#elif defined(K_EsimdDpasK5MB32)
INST_KERNEL(EsimdDpasK5MB32)
#elif defined(K_EsimdDpasK5MB64)
INST_KERNEL(EsimdDpasK5MB64)
#elif defined(K_EsimdDpasK5MB32NT2)
INST_KERNEL(EsimdDpasK5MB32NT2)
#elif defined(K_EsimdDpasK6MB4)
INST_KERNEL(EsimdDpasK6MB4)
#elif defined(K_EsimdDpasK6MB8)
INST_KERNEL(EsimdDpasK6MB8)
#elif defined(K_EsimdDequantK3Vnni)
INST_KERNEL(EsimdDequantK3Vnni)
#elif defined(K_EsimdDequantK4Vnni)
INST_KERNEL(EsimdDequantK4Vnni)
#elif defined(K_EsimdDequantK5Vnni)
INST_KERNEL(EsimdDequantK5Vnni)
#elif defined(K_EsimdGemmVnni32x32)
INST_KERNEL(EsimdGemmVnni32x32)
#elif defined(K_EsimdMoeK3GuM1)
INST_KERNEL(EsimdMoeK3GuM1)
#elif defined(K_EsimdMoeK3DownM1)
INST_KERNEL(EsimdMoeK3DownM1)
#elif defined(K_EsimdMoeK3GuMB4)
INST_KERNEL(EsimdMoeK3GuMB4)
#elif defined(K_EsimdMoeK3DownMB4)
INST_KERNEL(EsimdMoeK3DownMB4)
#elif defined(K_EsimdMoeK3GuGrp16)
INST_KERNEL(EsimdMoeK3GuGrp16)
#elif defined(K_EsimdMoeK3DownGrp16)
INST_KERNEL(EsimdMoeK3DownGrp16)
#elif defined(K_EsimdMoeK3GuGrp64)
INST_KERNEL(EsimdMoeK3GuGrp64)
#elif defined(K_EsimdMoeK3DownGrp64)
INST_KERNEL(EsimdMoeK3DownGrp64)
#elif defined(K_EsimdF16Gemm2D32x32)
INST_KERNEL(EsimdF16Gemm2D32x32)
#elif defined(K_EsimdF16Gemm2D64x16)
INST_KERNEL(EsimdF16Gemm2D64x16)
#elif defined(K_EsimdF16Gemm2D64x16OutF16)
INST_KERNEL(EsimdF16Gemm2D64x16OutF16)
#elif defined(K_EsimdF16GemvM1)
INST_KERNEL(EsimdF16GemvM1)
#elif defined(K_EsimdMlaHeadGemm32x32)
INST_KERNEL(EsimdMlaHeadGemm32x32)
#elif defined(K_EsimdKdaDeltaPrefill4)
INST_KERNEL(EsimdKdaDeltaPrefill4)
#elif defined(K_EsimdKdaDeltaPrefill4F16)
INST_KERNEL(EsimdKdaDeltaPrefill4F16)
#elif defined(K_EsimdKdaDeltaPrefill8)
INST_KERNEL(EsimdKdaDeltaPrefill8)
#elif defined(K_EsimdDsaIdxScoreDpas16x16)
INST_KERNEL(EsimdDsaIdxScoreDpas16x16)
#elif defined(K_EsimdDsaIdxScoreDpas32x16)
INST_KERNEL(EsimdDsaIdxScoreDpas32x16)
#elif defined(K_EsimdDsaIdxScoreDpas32x16U16)
INST_KERNEL(EsimdDsaIdxScoreDpas32x16U16)
#elif defined(K_EsimdMlaScoreDpas64x16)
INST_KERNEL(EsimdMlaScoreDpas64x16)
#elif defined(K_EsimdMlaValueDpas64x16)
INST_KERNEL(EsimdMlaValueDpas64x16)
#elif defined(K_EsimdMlaScoreQ8Dpas64x16)
INST_KERNEL(EsimdMlaScoreQ8Dpas64x16)
#elif defined(K_EsimdMlaValueQ8Dpas64x16)
INST_KERNEL(EsimdMlaValueQ8Dpas64x16)
#elif defined(K_EsimdMlaValueQ8Dpas16x64)
INST_KERNEL(EsimdMlaValueQ8Dpas16x64)
#elif defined(K_EsimdMhcBf16PreMixSq)
INST_KERNEL(EsimdMhcBf16PreMixSq)
#elif defined(K_EsimdMlaValueQ8Dpas32x32)
INST_KERNEL(EsimdMlaValueQ8Dpas32x32)
#elif defined(K_EsimdKdaChunk16Prep)
INST_KERNEL(EsimdKdaChunk16Prep)
#elif defined(K_EsimdKdaChunk16Dpas)
INST_KERNEL(EsimdKdaChunk16Dpas)
#elif defined(K_EsimdVnniFoldN)
INST_KERNEL(EsimdVnniFoldN)
#elif defined(K_EsimdVnniFoldK)
INST_KERNEL(EsimdVnniFoldK)
#elif defined(K_EsimdGemmVnniDirect32x32)
INST_KERNEL(EsimdGemmVnniDirect32x32)
#elif defined(K_EsimdGemmVnniDirect32x32F16)
INST_KERNEL(EsimdGemmVnniDirect32x32F16)
#elif defined(K_EsimdMlaScoreQ8Dpas64x16F16)
INST_KERNEL(EsimdMlaScoreQ8Dpas64x16F16)
#elif defined(K_EsimdQuantK3ToQ2)
INST_KERNEL(EsimdQuantK3ToQ2)
#elif defined(K_EsimdQuantK3ToQ1)
INST_KERNEL(EsimdQuantK3ToQ1)
#elif defined(K_EsimdMoeQ2GuM1)
INST_KERNEL(EsimdMoeQ2GuM1)
#elif defined(K_EsimdMoeQ2DownM1)
INST_KERNEL(EsimdMoeQ2DownM1)
#elif defined(K_EsimdMoeQ2GuMB4)
INST_KERNEL(EsimdMoeQ2GuMB4)
#elif defined(K_EsimdMoeQ2DownMB4)
INST_KERNEL(EsimdMoeQ2DownMB4)
#elif defined(K_EsimdMoeQ1GuM1)
INST_KERNEL(EsimdMoeQ1GuM1)
#elif defined(K_EsimdMoeQ1DownM1)
INST_KERNEL(EsimdMoeQ1DownM1)
#elif defined(K_EsimdMoeQ1GuMB4)
INST_KERNEL(EsimdMoeQ1GuMB4)
#elif defined(K_EsimdMoeQ1DownMB4)
INST_KERNEL(EsimdMoeQ1DownMB4)
#endif
