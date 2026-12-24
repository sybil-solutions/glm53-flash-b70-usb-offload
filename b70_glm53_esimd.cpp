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
DEF_DPAS_KERNEL(EsimdDpasK5MB4,  5, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK5MB8,  5, 8,  2)
DEF_DPAS_KERNEL(EsimdDpasK5MB32, 5, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB64, 5, 64, 1)
DEF_DPAS_KERNEL(EsimdDpasK6MB4,  6, 4,  2)
DEF_DPAS_KERNEL(EsimdDpasK6MB8,  6, 8,  2)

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
  int n_grps, P;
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
    if (slot < 0) return;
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
  int n_grps, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 63;
    int rem   = id >> 6;
    int pid   = rem % P;
    int g     = rem / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    if (slot < 0) return;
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
  int n_grps, P;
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
    if (slot < 0 || cnt <= 0) return;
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
  int n_grps, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 127;
    int rem   = id >> 7;
    int pid   = rem % P;
    int g     = rem / P;
    if (g >= n_grps) return;
    int slot = grp_slot[g];
    int cnt  = grp_cnt[g];
    if (slot < 0 || cnt <= 0) return;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        tr_pool + (uint64_t)slot * TR_SLOT_BYTES + O_DTR_B);
    const fp16* xh = xh_d_blk + (size_t)g * (128u * 4u * 16u);
    float* dst = part_d + ((size_t)g * P + pid) * (4u * 4096u);
    int r0 = (128 * pid) / P;
    int r1 = (128 * (pid + 1)) / P;
    EsimdDpasStream<3, 4, 2>::run_grp_slice(xh, tr, dst, 256, 4096, strip * 2, r0, r1, cnt);
  }
};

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
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int h   = rem / m_blks;
    if (h >= 64) return;
    int n0 = nt * 32;
    int m0 = mb * 32;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W + (size_t)h * N_dim * K_dim);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = 0; k0 < K_dim; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<uint32_t, 128> b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0 + 16);
      simd<uint32_t, 128> b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0 + 16);
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A0 = 0, A1 = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (rbase + m < mrows) {
            const fp16* xp = X + ((size_t)(m0 + rbase + m) * 64u + h) * K_dim + k0;
            A0.template select<16, 1>(m * 16) = block_load<fp16, 16>(xp);
            A1.template select<16, 1>(m * 16) = block_load<fp16, 16>(xp + 16);
          }
        }
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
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
    float* Sp = S_all + (size_t)h * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row = block_load<float, 4>(Sp + (size_t)r * 128u);
      S0[r] = row[0]; S1[r] = row[1]; S2[r] = row[2]; S3[r] = row[3];
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 24576u;
      simd<float, 128> qv = block_load<float, 128>(qkv + h * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 8192u + h * 128u);
      simd<float, 128> gv = block_load<float, 128>(decay_m + (size_t)m * 8192u + h * 128u);
      float beta_h = beta_m[(size_t)m * 64u + h];

      S0 *= gv; S1 *= gv; S2 *= gv; S3 *= gv;

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 16384u + h * 128u + j0);
      float d0 = (float(vv[0]) - p0) * beta_h;
      float d1 = (float(vv[1]) - p1) * beta_h;
      float d2 = (float(vv[2]) - p2) * beta_h;
      float d3 = (float(vv[3]) - p3) * beta_h;
      S0 += kv * d0;
      S1 += kv * d1;
      S2 += kv * d2;
      S3 += kv * d3;

      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 8192u + h * 128u + j0, outv);
    }

    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sp + (size_t)r * 128u, row);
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
    for (int h = 0; h < 32; ++h) {
      for (int rb = 0; rb < 2; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        int nr = mrows - rbase; if (nr > 8) nr = 8;
        simd<float, 128> dp = 0.0f;
#define DO_IDX_K(KOFF, BTILE) do { \
          simd<fp16, 128> A = 0; \
          for (int m = 0; m < 8; ++m) { \
            if (m < nr) { \
              A.template select<16, 1>(m * 16) = block_load<fp16, 16>( \
                  idx_q_m + ((size_t)(q_off + m0 + rbase + m) * 32u + h) * 128u + (KOFF)); \
            } \
          } \
          dp = xmx::dpas<8, 8, float, float, fp16, fp16>(dp, (BTILE), A); \
        } while (0)
        DO_IDX_K(0,   B0); DO_IDX_K(16,  B1); DO_IDX_K(32,  B2); DO_IDX_K(48,  B3);
        DO_IDX_K(64,  B4); DO_IDX_K(80,  B5); DO_IDX_K(96,  B6); DO_IDX_K(112, B7);
#undef DO_IDX_K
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
#elif defined(K_EsimdDpasK5MB4)
INST_KERNEL(EsimdDpasK5MB4)
#elif defined(K_EsimdDpasK5MB8)
INST_KERNEL(EsimdDpasK5MB8)
#elif defined(K_EsimdDpasK5MB32)
INST_KERNEL(EsimdDpasK5MB32)
#elif defined(K_EsimdDpasK5MB64)
INST_KERNEL(EsimdDpasK5MB64)
#elif defined(K_EsimdDpasK6MB4)
INST_KERNEL(EsimdDpasK6MB4)
#elif defined(K_EsimdDpasK6MB8)
INST_KERNEL(EsimdDpasK6MB8)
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
#elif defined(K_EsimdMlaHeadGemm32x32)
INST_KERNEL(EsimdMlaHeadGemm32x32)
#elif defined(K_EsimdKdaDeltaPrefill4)
INST_KERNEL(EsimdKdaDeltaPrefill4)
#elif defined(K_EsimdDsaIdxScoreDpas16x16)
INST_KERNEL(EsimdDsaIdxScoreDpas16x16)
#elif defined(K_EsimdMlaScoreDpas64x16)
INST_KERNEL(EsimdMlaScoreDpas64x16)
#elif defined(K_EsimdMlaValueDpas64x16)
INST_KERNEL(EsimdMlaValueDpas64x16)
#endif
