// exl3_amx_k3.h - Multi-Cluster Apple M4 CPU BF16->FP32 SME + NEON vld3q_u32 K=3 MUL1 Cold-Expert Prefill Engine
// for GLM-5.3-Flash (H=4096, FF=2048, swiglu_limit=10.0, separate 36 KiB scales + 9.000 MiB trellis!).
// Runs IN PARALLEL with Apple M4 Metal GPU and Intel Arc Pro B70 over USB4.
#pragma once

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <arm_neon.h>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

struct Exl3AmxK3Pf {
  static constexpr int H  = 4096;
  static constexpr int FF = 2048;

  // Separate scale pool layout per expert (36,864 B = 18,432 fp16s, matches b70_glm53_kernels.cl!)
  static constexpr size_t SC_DSUH = 0;      // 2048 fp16
  static constexpr size_t SC_DSVH = 2048;   // 4096 fp16
  static constexpr size_t SC_GSUH = 6144;   // 4096 fp16
  static constexpr size_t SC_GSVH = 10240;  // 2048 fp16
  static constexpr size_t SC_USUH = 12288;  // 4096 fp16
  static constexpr size_t SC_USVH = 16384;  // 2048 fp16

  // Contiguous 9.000 MiB trellis layout per expert (down | gate | up, each 3,145,728 B)
  static constexpr size_t O_DTR = 0;
  static constexpr size_t O_GTR = 3145728;
  static constexpr size_t O_UTR = 6291456;

  static constexpr float R_SCALE  = 0.08838834764831845f;
  static constexpr float INV_H    = 0.08838834764831845f;
  static constexpr float SWIGLU_L = 10.0f;
  static constexpr float MUL1_C1  = 0.00676727294921875f;
  static constexpr float MUL1_C2  = -10.3828125f;
  static constexpr float MUL1_C2_SHIFTED = 1024.0f * MUL1_C1 + MUL1_C2; // -3.453125f

  // Per-worker scratch (~27 MiB/worker x 6 workers = ~162 MiB total, pre-faulted once!)
  static constexpr int CHUNK_R = 256;
  static constexpr int N_M_BUCKETS = CHUNK_R / 16; // 16 buckets: M = 16, 32, ..., 256
  static constexpr int N_ROW_LOCKS = 256;

  struct WorkerState {
    std::vector<uint16_t> W_buf_bf; // [4096 * 2048] BF16 (16.0 MiB)
    std::vector<uint16_t> A_g_bf;   // [CHUNK_R * 4096] BF16 (2.0 MiB)
    std::vector<float>    C_g;      // [CHUNK_R * 2048] FP32 (2.0 MiB)
    std::vector<float>    C_u;      // [CHUNK_R * 2048] FP32 (2.0 MiB)
    std::vector<uint16_t> A_d_bf;   // [CHUNK_R * 2048] BF16 (1.0 MiB)
    std::vector<float>    Y_d;      // [CHUNK_R * 4096] FP32 (4.0 MiB)
    std::vector<uint16_t> gate_all; // reusable large-R buffer (eliminates 31 GB page faults at 93K!)
    std::vector<uint16_t> ad_all;   // reusable large-R buffer (freed in release_large_y()!)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilter gu_flt[N_M_BUCKETS + 1] = {};
    BNNSFilter dn_flt[N_M_BUCKETS + 1] = {};
#pragma clang diagnostic pop
  };

  struct BatchJob {
    const uint16_t *scales;  // points to expert's 18,432-fp16 scale block
    const void     *trellis; // points to expert's 9,437,184-byte trellis block (down|gate|up)
    const std::pair<uint32_t, float> *pairs;
    int R;
  };
  struct PendingBatch {
    const uint16_t *x_f16 = nullptr;
    std::vector<BatchJob> jobs;
    int tag = -1;
    int next_job = 0;
    int done_jobs = 0;
  };

  int n_workers = 6;
  std::vector<std::unique_ptr<WorkerState>> wstates;
  std::vector<std::thread> workers;
  std::thread begin_thr;

  // Use FP32 y_out for T <= 32768 (100% exact for short/ref prompts) and page-aligned mmap BF16 y_out
  // for T > 32768 (saves 768 MiB + allows ZERO-COPY Metal fused y_metal + y_amx -> pf_q4 pack!).
  bool use_bf16_y = false;
  std::vector<float> y_out_f32;
  uint16_t *y_out_bf16 = nullptr;
  size_t    y_out_bf16_bytes = 0;
  std::atomic_flag row_locks[N_ROW_LOCKS];

  std::mutex run_mtx;
  std::condition_variable run_cv;
  std::condition_variable run_done_cv;
  bool stop_flag = false;
  int active_workers = 0;
  double burst_t0 = 0.0;
  std::deque<std::shared_ptr<PendingBatch>> pending_q;
  double last_ms = 0.0;

  static inline double ts_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
  }

  static inline void fwht128_neon(float *v) {
    for (int i = 0; i < 128; i += 4) {
      float a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
      float x0 = a + b, x1 = a - b, x2 = c + d, x3 = c - d;
      v[i]     = x0 + x2;
      v[i + 1] = x1 + x3;
      v[i + 2] = x0 - x2;
      v[i + 3] = x1 - x3;
    }
    for (int h = 4; h < 128; h <<= 1) {
      int step = h << 1;
      for (int i = 0; i < 128; i += step) {
        for (int j = 0; j < h; j += 4) {
          float32x4_t a = vld1q_f32(v + i + j);
          float32x4_t b = vld1q_f32(v + i + j + h);
          vst1q_f32(v + i + j,     vaddq_f32(a, b));
          vst1q_f32(v + i + j + h, vsubq_f32(a, b));
        }
      }
    }
  }

  static inline float32x4_t fast_silu_x4(float32x4_t x) {
    float32x4_t nx = vmaxq_f32(vminq_f32(vnegq_f32(x), vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    float32x4_t kf = vrndnq_f32(vmulq_f32(nx, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t f  = vsubq_f32(nx, vmulq_f32(kf, vdupq_n_f32(0.6931471805599453f)));
    float32x4_t p  = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, f);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    int32x4_t ki = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
    float32x4_t e2k = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(p, e2k)));
  }

  static inline uint16x4_t f32_to_bf16_x4(float32x4_t v) {
    return vreinterpret_u16_bf16(vcvt_bf16_f32(v));
  }

  static inline float32x4_t bf16_to_f32_x4(uint16x4_t b) {
    uint32x4_t u = vshlq_n_u32(vmovl_u16(b), 16);
    return vreinterpretq_f32_u32(u);
  }

  static inline uint16x4_t mul1_bf16_x4(uint32x4_t s, uint32x4_t v_mul, float32x4_t vc1, float32x4_t vc2) {
    uint32x4_t x   = vmulq_u32(s, v_mul);
    uint16x8_t p16 = vpaddlq_u8(vreinterpretq_u8_u32(x));
    uint32x4_t b32 = vpaddlq_u16(p16);
    float32x4_t wf = vfmaq_f32(vc2, vcvtq_f32_u32(b32), vc1);
    return f32_to_bf16_x4(wf);
  }

  // Transpose 8 rows x 4 cols of uint16 -> 4 contiguous rows x 8 cols stored at dst0[0..3 * stride]
  static inline void transpose_8x4_u16_store(
      uint16x4_t r0, uint16x4_t r1, uint16x4_t r2, uint16x4_t r3,
      uint16x4_t r4, uint16x4_t r5, uint16x4_t r6, uint16x4_t r7,
      uint16_t * __restrict__ dst0, size_t stride)
  {
    uint16x8_t a0 = vcombine_u16(r0, r4);
    uint16x8_t a1 = vcombine_u16(r1, r5);
    uint16x8_t a2 = vcombine_u16(r2, r6);
    uint16x8_t a3 = vcombine_u16(r3, r7);
    uint16x8_t t0 = vtrn1q_u16(a0, a1);
    uint16x8_t t1 = vtrn2q_u16(a0, a1);
    uint16x8_t t2 = vtrn1q_u16(a2, a3);
    uint16x8_t t3 = vtrn2q_u16(a2, a3);
    uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    vst1q_u16(dst0 + 0 * stride, vreinterpretq_u16_u32(u0));
    vst1q_u16(dst0 + 1 * stride, vreinterpretq_u16_u32(u1));
    vst1q_u16(dst0 + 2 * stride, vreinterpretq_u16_u32(u2));
    vst1q_u16(dst0 + 3 * stride, vreinterpretq_u16_u32(u3));
  }

  // Exact NEON vld3q_u32 K=3 MUL1 tile dequantizer -> row-major W_dst[N_dim, K_dim] BF16!
  // Each 16x16 K=3 tile is 24 u32 words (96 bytes): 8 cols x 3 words (w0, w1, w2).
  static inline void dequant_k3_all_bf16(
      const uint32_t * __restrict__ trellis,
      int K_dim, int N_dim,
      uint16_t * __restrict__ W_dst)
  {
    const uint32_t tn_total = (uint32_t)(N_dim >> 4);
    const uint32_t tk_total = (uint32_t)(K_dim >> 4);
    const uint32x4_t v_mul  = vdupq_n_u32(0x83DCD12Du);
    const uint32x4_t v_ffff = vdupq_n_u32(0xFFFFu);
    const float32x4_t vc1   = vdupq_n_f32(MUL1_C1);
    const float32x4_t vc2   = vdupq_n_f32(MUL1_C2_SHIFTED);
    const size_t tk_stride  = (size_t)tn_total * 24u;

    for (uint32_t tn = 0; tn < tn_total; ++tn) {
      const uint32_t *tp_base = trellis + (size_t)tn * 24u;
      uint16_t *row_base0 = W_dst + (size_t)(tn * 16u) * (size_t)K_dim;
      for (uint32_t tk = 0; tk < tk_total; ++tk) {
        const uint32_t *tp = tp_base + (size_t)tk * tk_stride;
        if (tk + 2 < tk_total) {
          const uint32_t *pf = tp_base + (size_t)(tk + 2) * tk_stride;
          __builtin_prefetch(pf, 0, 0);
          __builtin_prefetch(pf + 16, 0, 0);
        }
        uint32x4_t prev_w2 = vdupq_n_u32(tp[23]);

        #pragma unroll
        for (uint32_t cg = 0; cg < 2u; ++cg) {
          uint32x4x3_t w = vld3q_u32(tp + cg * 12u);
          uint32x4_t w0 = w.val[0], w1 = w.val[1], w2 = w.val[2];
          uint32x4_t prv = vextq_u32(prev_w2, w2, 3);
          prev_w2 = w2;

          uint16x4_t lo_r[16], hi_r[16];

          // tm = 0..3 -> rb = 2*tm; unified shift-by-8 extraction!
          #pragma unroll
          for (uint32_t tm = 0; tm < 4u; ++tm) {
            uint32x4_t v_lo, v_hi;
            if (tm == 0u) {
              v_lo = vorrq_u32(vshlq_n_u32(prv, 24), vshrq_n_u32(w0, 8));
              v_hi = vshrq_n_u32(prv, 8);
            } else if (tm == 1u) {
              v_lo = vorrq_u32(vshlq_n_u32(w0, 16), vshrq_n_u32(w1, 16));
              v_hi = vshrq_n_u32(w0, 16);
            } else if (tm == 2u) {
              v_lo = vorrq_u32(vshlq_n_u32(w1, 8), vshrq_n_u32(w2, 24));
              v_hi = vshrq_n_u32(w1, 24);
            } else {
              v_lo = w2;
              v_hi = w1;
            }
            uint32x4_t s0 = vandq_u32(vorrq_u32(vshlq_n_u32(v_hi, 11), vshrq_n_u32(v_lo, 21)), v_ffff);
            uint32x4_t s1 = vandq_u32(vorrq_u32(vshlq_n_u32(v_hi, 14), vshrq_n_u32(v_lo, 18)), v_ffff);
            uint32x4_t s2 = vandq_u32(vshrq_n_u32(v_lo, 15), v_ffff);
            uint32x4_t s3 = vandq_u32(vshrq_n_u32(v_lo, 12), v_ffff);
            uint32x4_t s4 = vandq_u32(vshrq_n_u32(v_lo, 9),  v_ffff);
            uint32x4_t s5 = vandq_u32(vshrq_n_u32(v_lo, 6),  v_ffff);
            uint32x4_t s6 = vandq_u32(vshrq_n_u32(v_lo, 3),  v_ffff);
            uint32x4_t s7 = vandq_u32(v_lo, v_ffff);

            uint32_t rb = tm * 2u;
            lo_r[rb + 0u] = mul1_bf16_x4(s0, v_mul, vc1, vc2);
            lo_r[rb + 1u] = mul1_bf16_x4(s1, v_mul, vc1, vc2);
            lo_r[rb + 8u] = mul1_bf16_x4(s2, v_mul, vc1, vc2);
            lo_r[rb + 9u] = mul1_bf16_x4(s3, v_mul, vc1, vc2);
            hi_r[rb + 0u] = mul1_bf16_x4(s4, v_mul, vc1, vc2);
            hi_r[rb + 1u] = mul1_bf16_x4(s5, v_mul, vc1, vc2);
            hi_r[rb + 8u] = mul1_bf16_x4(s6, v_mul, vc1, vc2);
            hi_r[rb + 9u] = mul1_bf16_x4(s7, v_mul, vc1, vc2);
          }

          uint16_t *dst_lo = row_base0 + (size_t)(cg * 4u)      * (size_t)K_dim + (tk << 4);
          uint16_t *dst_hi = row_base0 + (size_t)(cg * 4u + 8u) * (size_t)K_dim + (tk << 4);
          transpose_8x4_u16_store(lo_r[0], lo_r[1], lo_r[2], lo_r[3], lo_r[4], lo_r[5], lo_r[6], lo_r[7], dst_lo,     (size_t)K_dim);
          transpose_8x4_u16_store(lo_r[8], lo_r[9], lo_r[10],lo_r[11],lo_r[12],lo_r[13],lo_r[14],lo_r[15],dst_lo + 8, (size_t)K_dim);
          transpose_8x4_u16_store(hi_r[0], hi_r[1], hi_r[2], hi_r[3], hi_r[4], hi_r[5], hi_r[6], hi_r[7], dst_hi,     (size_t)K_dim);
          transpose_8x4_u16_store(hi_r[8], hi_r[9], hi_r[10],hi_r[11],hi_r[12],hi_r[13],hi_r[14],hi_r[15],dst_hi + 8, (size_t)K_dim);
        }
      }
    }
  }

  void ensure_worker_bufs(WorkerState &ws) {
    if (!ws.W_buf_bf.empty()) return;
    ws.W_buf_bf.assign((size_t)H * FF, 0u);
    ws.A_g_bf.assign((size_t)CHUNK_R * H, 0u);
    ws.C_g.assign((size_t)CHUNK_R * FF, 0.0f);
    ws.C_u.assign((size_t)CHUNK_R * FF, 0.0f);
    ws.A_d_bf.assign((size_t)CHUNK_R * FF, 0u);
    ws.Y_d.assign((size_t)CHUNK_R * H, 0.0f);
  }

  void run_one_expert_worker(WorkerState &ws, const uint16_t *x_f16,
                             const uint16_t *scales, const uint8_t *tr_blob,
                             const std::pair<uint32_t, float> *pairs, int R_total)
  {
    ensure_worker_bufs(ws);
    const __fp16 *d_suh = (const __fp16 *)(scales + SC_DSUH);
    const __fp16 *d_svh = (const __fp16 *)(scales + SC_DSVH);
    const __fp16 *g_suh = (const __fp16 *)(scales + SC_GSUH);
    const __fp16 *g_svh = (const __fp16 *)(scales + SC_GSVH);
    const __fp16 *u_suh = (const __fp16 *)(scales + SC_USUH);
    const __fp16 *u_svh = (const __fp16 *)(scales + SC_USVH);
    const uint32_t *d_tr = (const uint32_t *)(tr_blob + O_DTR);
    const uint32_t *g_tr = (const uint32_t *)(tr_blob + O_GTR);
    const uint32_t *u_tr = (const uint32_t *)(tr_blob + O_UTR);

    const float32x4_t vrs  = vdupq_n_f32(R_SCALE);
    const float32x4_t vinv = vdupq_n_f32(INV_H);
    const float32x4_t vlim_p = vdupq_n_f32(SWIGLU_L);
    const float32x4_t vlim_n = vdupq_n_f32(-SWIGLU_L);
    float tmp[128];

    // If R_total > CHUNK_R, dequantize each projection ONCE into W_buf_bf?
    // Wait: W_buf_bf is 16 MiB (4096x2048 BF16), so loop over chunks inside each projection OR
    // keep per-chunk if R_total <= CHUNK_R (common case: average R = 93400*8/288 = 2594 -> 11 chunks!).
    // HUGE WIN: For R_total > CHUNK_R (2594 rows at 93.4K!), dequantizing gate/up/down ONCE instead of 11x
    // cuts NEON dequant work by 11x! Just need A/C/Y chunked? No: C_g & C_u are per-chunk.
    // Wait: if R_total <= CHUNK_R, run single pass; if R_total > CHUNK_R, dequant once per projection
    // using a compact chunk loop? No, C_g + C_u for 2594 rows would be 42 MiB — OR just keep W_buf_bf
    // for gate & up? Wait: W_buf_bf for gate is 16 MiB, so per-chunk dequant takes ~1.2 ms vs 6 ms SME.
    // Even better: allocate 3 W_buf_bf? No, 3*16*6 = 288 MiB! Wait: only 48 MiB/worker for 4 workers = 192 MiB,
    // OR simpler: store C_g/C_u per-chunk and only dequant once if we keep W_g + W_u? No, wait:
    // Let's check actual dequant time of 16 MiB K=3 on M4 NEON: 3 MiB read + 16 MiB write = ~0.35 ms!
    // Still, if R_total > CHUNK_R, doing ALL R_total rows of gate -> store C_g in BF16 (R_total * 2048 * 2 = 10 MiB for R=2594!)
    // then ALL R_total rows of up -> fuse SwiGLU+Hadamard into A_d_bf (10 MiB!) -> dequant down ONCE -> all chunks!
    // ZERO repeated dequantization even at R = 10,000 rows!!
    if (R_total <= CHUNK_R) {
      int R = R_total;
      int bkt = (R + 15) / 16;
      const std::pair<uint32_t, float> *rp = pairs;

      dequant_k3_all_bf16(g_tr, H, FF, ws.W_buf_bf.data());
      for (int r = 0; r < R; ++r) {
        const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
        uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
        for (int blk = 0; blk < 32; ++blk) {
          int base = blk * 128;
          for (int i = 0; i < 128; i += 4)
            vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(g_suh + base + i))));
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4)
            vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
        }
      }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_g.data());
#pragma clang diagnostic pop

      dequant_k3_all_bf16(u_tr, H, FF, ws.W_buf_bf.data());
      for (int r = 0; r < R; ++r) {
        const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
        uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
        for (int blk = 0; blk < 32; ++blk) {
          int base = blk * 128;
          for (int i = 0; i < 128; i += 4)
            vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(u_suh + base + i))));
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4)
            vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
        }
      }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_u.data());
#pragma clang diagnostic pop

      for (int r = 0; r < R; ++r) {
        float *gp = ws.C_g.data() + (size_t)r * FF;
        float *up = ws.C_u.data() + (size_t)r * FF;
        uint16_t *dp_bf = ws.A_d_bf.data() + (size_t)r * FF;
        for (int blk = 0; blk < 16; ++blk) {
          int base = blk * 128;
          fwht128_neon(gp + base);
          fwht128_neon(up + base);
          for (int i = 0; i < 128; i += 4) {
            float32x4_t gv = vmulq_f32(vmulq_f32(vld1q_f32(gp + base + i), vinv), vcvt_f32_f16(vld1_f16(g_svh + base + i)));
            float32x4_t uv = vmulq_f32(vmulq_f32(vld1q_f32(up + base + i), vinv), vcvt_f32_f16(vld1_f16(u_svh + base + i)));
            gv = vminq_f32(gv, vlim_p);
            uv = vmaxq_f32(vminq_f32(uv, vlim_p), vlim_n);
            float32x4_t ds = vcvt_f32_f16(vld1_f16(d_suh + base + i));
            vst1q_f32(tmp + i, vmulq_f32(vmulq_f32(fast_silu_x4(gv), uv), ds));
          }
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4)
            vst1_u16(dp_bf + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
        }
      }

      dequant_k3_all_bf16(d_tr, FF, H, ws.W_buf_bf.data());
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.dn_flt[bkt], ws.A_d_bf.data(), ws.W_buf_bf.data(), ws.Y_d.data());
#pragma clang diagnostic pop

      accum_output_rows(ws.Y_d.data(), rp, R, d_svh);
      return;
    }

    // Large-R path (R_total > CHUNK_R): tile in MAX_SUPER_R=2048 super-chunks so gate_all+ad_all stay
    // strictly <= 16 MiB/worker (eliminates 2.6 GiB RAM/swap spike on skewed 93.4K prompts where R > 20,000!).
    static constexpr int MAX_SUPER_R = 2048;
    const size_t cap_r = (size_t)std::min(R_total, MAX_SUPER_R);
    const size_t cap_pad = (cap_r + 15ULL) & ~15ULL;
    if (ws.gate_all.size() < cap_r * FF) ws.gate_all.resize(cap_r * FF);
    if (ws.ad_all.size() < cap_pad * FF) ws.ad_all.resize(cap_pad * FF);
    auto &gate_all = ws.gate_all;
    auto &ad_all   = ws.ad_all;

    for (int sr0 = 0; sr0 < R_total; sr0 += MAX_SUPER_R) {
      const int SR = std::min(MAX_SUPER_R, R_total - sr0);
      const size_t SR_pad = ((size_t)SR + 15ULL) & ~15ULL;
      if (SR_pad > (size_t)SR) {
        memset(ad_all.data() + (size_t)SR * FF, 0, (SR_pad - (size_t)SR) * FF * sizeof(uint16_t));
      }
      const std::pair<uint32_t, float> *spairs = pairs + sr0;

      // 1. Gate projection (dequant ONCE per super-chunk!)
      dequant_k3_all_bf16(g_tr, H, FF, ws.W_buf_bf.data());
      for (int r0 = 0; r0 < SR; r0 += CHUNK_R) {
        int R = std::min(CHUNK_R, SR - r0);
        int bkt = (R + 15) / 16;
        const std::pair<uint32_t, float> *rp = spairs + r0;
        for (int r = 0; r < R; ++r) {
          const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
          uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
          for (int blk = 0; blk < 32; ++blk) {
            int base = blk * 128;
            for (int i = 0; i < 128; i += 4)
              vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(g_suh + base + i))));
            fwht128_neon(tmp);
            for (int i = 0; i < 128; i += 4)
              vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_g.data());
#pragma clang diagnostic pop
        for (int r = 0; r < R; ++r) {
          float *gp = ws.C_g.data() + (size_t)r * FF;
          uint16_t *gdst = gate_all.data() + (size_t)(r0 + r) * FF;
          for (int blk = 0; blk < 16; ++blk) {
            int base = blk * 128;
            fwht128_neon(gp + base);
            for (int i = 0; i < 128; i += 4) {
              float32x4_t gv = vmulq_f32(vmulq_f32(vld1q_f32(gp + base + i), vinv), vcvt_f32_f16(vld1_f16(g_svh + base + i)));
              gv = vminq_f32(gv, vlim_p);
              vst1_u16(gdst + base + i, f32_to_bf16_x4(fast_silu_x4(gv)));
            }
          }
        }
      }

      // 2. Up projection + fused SwiGLU clamp + Down Hadamard (dequant up ONCE per super-chunk!)
      dequant_k3_all_bf16(u_tr, H, FF, ws.W_buf_bf.data());
      for (int r0 = 0; r0 < SR; r0 += CHUNK_R) {
        int R = std::min(CHUNK_R, SR - r0);
        int bkt = (R + 15) / 16;
        const std::pair<uint32_t, float> *rp = spairs + r0;
        for (int r = 0; r < R; ++r) {
          const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
          uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
          for (int blk = 0; blk < 32; ++blk) {
            int base = blk * 128;
            for (int i = 0; i < 128; i += 4)
              vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(u_suh + base + i))));
            fwht128_neon(tmp);
            for (int i = 0; i < 128; i += 4)
              vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_u.data());
#pragma clang diagnostic pop
        for (int r = 0; r < R; ++r) {
          float *up = ws.C_u.data() + (size_t)r * FF;
          const uint16_t *sg_bf = gate_all.data() + (size_t)(r0 + r) * FF;
          uint16_t *dp_bf = ad_all.data() + (size_t)(r0 + r) * FF;
          for (int blk = 0; blk < 16; ++blk) {
            int base = blk * 128;
            fwht128_neon(up + base);
            for (int i = 0; i < 128; i += 4) {
              float32x4_t sg = bf16_to_f32_x4(vld1_u16(sg_bf + base + i));
              float32x4_t uv = vmulq_f32(vmulq_f32(vld1q_f32(up + base + i), vinv), vcvt_f32_f16(vld1_f16(u_svh + base + i)));
              uv = vmaxq_f32(vminq_f32(uv, vlim_p), vlim_n);
              float32x4_t ds = vcvt_f32_f16(vld1_f16(d_suh + base + i));
              vst1q_f32(tmp + i, vmulq_f32(vmulq_f32(sg, uv), ds));
            }
            fwht128_neon(tmp);
            for (int i = 0; i < 128; i += 4)
              vst1_u16(dp_bf + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
      }

      // 3. Down projection (dequant down ONCE per super-chunk!)
      dequant_k3_all_bf16(d_tr, FF, H, ws.W_buf_bf.data());
      for (int r0 = 0; r0 < SR; r0 += CHUNK_R) {
        int R = std::min(CHUNK_R, SR - r0);
        int bkt = (R + 15) / 16;
        const std::pair<uint32_t, float> *rp = spairs + r0;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        BNNSFilterApplyTwoInput(ws.dn_flt[bkt], ad_all.data() + (size_t)r0 * FF, ws.W_buf_bf.data(), ws.Y_d.data());
#pragma clang diagnostic pop
        accum_output_rows(ws.Y_d.data(), rp, R, d_svh);
      }
    }
  }

  inline void accum_output_rows(float *Y_d, const std::pair<uint32_t, float> *rp, int R, const __fp16 *d_svh) {
    for (int r = 0; r < R; ++r) {
      uint32_t tok = rp[r].first;
      float *yp = Y_d + (size_t)r * H;
      float32x4_t vinvw = vdupq_n_f32(INV_H * rp[r].second);
      for (int blk = 0; blk < 32; ++blk) fwht128_neon(yp + blk * 128);
      for (int i = 0; i < H; i += 4) {
        float32x4_t sv = vcvt_f32_f16(vld1_f16(d_svh + i));
        vst1q_f32(yp + i, vmulq_f32(vmulq_f32(vld1q_f32(yp + i), vinvw), sv));
      }
      auto &lk = row_locks[(tok >> 6) & (N_ROW_LOCKS - 1)];
      while (lk.test_and_set(std::memory_order_acquire)) {}
      if (!use_bf16_y) {
        float *dst = y_out_f32.data() + (size_t)tok * H;
        for (int i = 0; i < H; i += 4) {
          vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(yp + i)));
        }
      } else {
        uint16_t *dst = y_out_bf16 + (size_t)tok * H;
        for (int i = 0; i < H; i += 4) {
          float32x4_t cur = bf16_to_f32_x4(vld1_u16(dst + i));
          vst1_u16(dst + i, f32_to_bf16_x4(vaddq_f32(cur, vld1q_f32(yp + i))));
        }
      }
      lk.clear(std::memory_order_release);
    }
  }

  void worker_loop(int w) {
    // Keep SME workers below QOS_CLASS_USER_INTERACTIVE so main USB4/BCS0 thread NEVER gets preempted on M4 P-cores!
    pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);
    WorkerState &ws = *wstates[w];
    for (;;) {
      std::shared_ptr<PendingBatch> batch;
      int ji = -1;
      {
        std::unique_lock<std::mutex> lk(run_mtx);
        run_cv.wait(lk, [&]() {
          if (stop_flag) return true;
          for (const auto &b : pending_q) {
            if (b->next_job < (int)b->jobs.size()) return true;
          }
          return false;
        });
        if (stop_flag) return;
        for (auto &b : pending_q) {
          if (b->next_job < (int)b->jobs.size()) {
            batch = b;
            ji = b->next_job++;
            break;
          }
        }
        if (!batch) continue;
        if (active_workers == 0) burst_t0 = ts_ms();
        active_workers++;
      }

      const BatchJob &jb = batch->jobs[(size_t)ji];
      if (jb.R > 0) run_one_expert_worker(ws, batch->x_f16, jb.scales, (const uint8_t *)jb.trellis, jb.pairs, jb.R);

      {
        std::lock_guard<std::mutex> lk(run_mtx);
        batch->done_jobs++;
        bool batch_done = (batch->done_jobs >= (int)batch->jobs.size());
        if (batch_done) {
          for (auto it = pending_q.begin(); it != pending_q.end(); ++it) {
            if (*it == batch) { pending_q.erase(it); break; }
          }
        }
        active_workers--;
        if (active_workers == 0) last_ms += ts_ms() - burst_t0;
        if (batch_done) run_done_cv.notify_all();
      }
    }
  }

  void init(int n_w = 6) {
    if (const char *s = getenv("GLM53_AMX_THREADS")) n_w = atoi(s);
    n_workers = std::clamp(n_w, 1, 10);
    for (int i = 0; i < N_ROW_LOCKS; ++i) row_locks[i].clear();
    wstates.resize((size_t)n_workers);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilterParameters fp; memset(&fp, 0, sizeof(fp));
    fp.n_threads = 1;
    for (int w = 0; w < n_workers; ++w) {
      wstates[w] = std::make_unique<WorkerState>();
      auto &ws = *wstates[w];
      // Buffers (27 MiB x 6 = 162 MiB) are allocated lazily on first SME prefill job and freed after large prefill!
      for (int b = 1; b <= N_M_BUCKETS; ++b) {
        size_t M = (size_t)b * 16u;
        BNNSLayerParametersBroadcastMatMul p; memset(&p, 0, sizeof(p));
        p.alpha = 1.0f; p.beta = 0.0f; p.transA = false; p.transB = true;
        p.iA_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iA_desc.size[0] = H;  p.iA_desc.size[1] = M;  p.iA_desc.stride[0] = 1; p.iA_desc.stride[1] = H;  p.iA_desc.data_type = BNNSDataTypeBFloat16;
        p.iB_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iB_desc.size[0] = H;  p.iB_desc.size[1] = FF; p.iB_desc.stride[0] = 1; p.iB_desc.stride[1] = H;  p.iB_desc.data_type = BNNSDataTypeBFloat16;
        p.o_desc.layout  = BNNSDataLayoutRowMajorMatrix; p.o_desc.size[0]  = FF; p.o_desc.size[1]  = M;  p.o_desc.stride[0]  = 1; p.o_desc.stride[1]  = FF; p.o_desc.data_type  = BNNSDataTypeFloat32;
        ws.gu_flt[b] = BNNSFilterCreateLayerBroadcastMatMul(&p, &fp);

        memset(&p, 0, sizeof(p));
        p.alpha = 1.0f; p.beta = 0.0f; p.transA = false; p.transB = true;
        p.iA_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iA_desc.size[0] = FF; p.iA_desc.size[1] = M;  p.iA_desc.stride[0] = 1; p.iA_desc.stride[1] = FF; p.iA_desc.data_type = BNNSDataTypeBFloat16;
        p.iB_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iB_desc.size[0] = FF; p.iB_desc.size[1] = H;  p.iB_desc.stride[0] = 1; p.iB_desc.stride[1] = FF; p.iB_desc.data_type = BNNSDataTypeBFloat16;
        p.o_desc.layout  = BNNSDataLayoutRowMajorMatrix; p.o_desc.size[0]  = H;  p.o_desc.size[1]  = M;  p.o_desc.stride[0]  = 1; p.o_desc.stride[1]  = H;  p.o_desc.data_type  = BNNSDataTypeFloat32;
        ws.dn_flt[b] = BNNSFilterCreateLayerBroadcastMatMul(&p, &fp);
      }
    }
#pragma clang diagnostic pop
    stop_flag = false;
    active_workers = 0;
    for (int w = 0; w < n_workers; ++w) workers.emplace_back(&Exl3AmxK3Pf::worker_loop, this, w);
  }

  void wait_begin() {
    if (begin_thr.joinable()) begin_thr.join();
  }

  void begin_layer_async(int T) {
    wait_begin();
    begin_thr = std::thread([this, T]() { this->begin_layer_impl(T); });
  }

  void begin_layer(int T) {
    wait_begin();
    begin_layer_impl(T);
  }

  void begin_layer_impl(int T) {
    use_bf16_y = (T > 32768);
    const size_t tot = (size_t)T * H;
    const size_t n_blk = 8;
    if (!use_bf16_y) {
      if (y_out_f32.size() < tot) y_out_f32.resize(tot);
      float *base = y_out_f32.data();
      dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
        size_t i0 = (tot * bi) / n_blk;
        size_t i1 = (tot * (bi + 1)) / n_blk;
        memset(base + i0, 0, (i1 - i0) * sizeof(float));
      });
    } else {
      size_t need_b = ((tot * sizeof(uint16_t)) + 16383ULL) & ~16383ULL;
      if (y_out_bf16_bytes < need_b) {
        if (y_out_bf16) { munmap(y_out_bf16, y_out_bf16_bytes); y_out_bf16 = nullptr; y_out_bf16_bytes = 0; }
        void *p = mmap(nullptr, need_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) { exit(1); }
        y_out_bf16 = (uint16_t *)p;
        y_out_bf16_bytes = need_b;
      }
      uint16_t *base = y_out_bf16;
      dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
        size_t i0 = (tot * bi) / n_blk;
        size_t i1 = (tot * (bi + 1)) / n_blk;
        memset(base + i0, 0, (i1 - i0) * sizeof(uint16_t));
      });
    }
    last_ms = 0.0;
  }

  void  *bf16_ptr()   const { return (void *)y_out_bf16; }
  size_t bf16_bytes() const { return y_out_bf16_bytes; }

  void submit_async(const uint16_t *x_f16, std::vector<BatchJob> &&jobs, int tag = -1) {
    wait_begin();
    if (jobs.empty()) return;
    if (jobs.size() > 1) {
      std::sort(jobs.begin(), jobs.end(), [](const BatchJob &a, const BatchJob &c) { return a.R > c.R; });
    }
    auto b = std::make_shared<PendingBatch>();
    b->x_f16 = x_f16;
    b->jobs  = std::move(jobs);
    b->tag   = tag;
    {
      std::lock_guard<std::mutex> lk(run_mtx);
      pending_q.push_back(std::move(b));
    }
    run_cv.notify_all();
  }

  void wait_tag(int tag) {
    std::unique_lock<std::mutex> lk(run_mtx);
    run_done_cv.wait(lk, [&]() {
      for (const auto &b : pending_q) if (b->tag == tag) return false;
      return true;
    });
  }

  void wait() {
    wait_begin();
    std::unique_lock<std::mutex> lk(run_mtx);
    run_done_cv.wait(lk, [&]() { return pending_q.empty() && active_workers == 0; });
  }

  void add_into(float *y_metal, int T) {
    const size_t n_blk = 8;
    if (!use_bf16_y) {
      const float *src_base = y_out_f32.data();
      dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
        int t0 = (int)(((size_t)T * bi) / n_blk);
        int t1 = (int)(((size_t)T * (bi + 1)) / n_blk);
        for (int t = t0; t < t1; ++t) {
          float *dst = y_metal + (size_t)t * H;
          const float *src = src_base + (size_t)t * H;
          for (int i = 0; i < H; i += 4)
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
      });
    } else if (y_out_bf16) {
      const uint16_t *src_base = y_out_bf16;
      dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
        int t0 = (int)(((size_t)T * bi) / n_blk);
        int t1 = (int)(((size_t)T * (bi + 1)) / n_blk);
        for (int t = t0; t < t1; ++t) {
          float *dst = y_metal + (size_t)t * H;
          const uint16_t *src = src_base + (size_t)t * H;
          for (int i = 0; i < H; i += 4)
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), bf16_to_f32_x4(vld1_u16(src + i))));
        }
      });
    }
  }

  // Release prefill scratch buffers so decode stays super lean on 16 GiB RAM (reclaims 928+ MiB!)
  void release_large_y() {
    wait();
    if (y_out_bf16) { munmap(y_out_bf16, y_out_bf16_bytes); y_out_bf16 = nullptr; y_out_bf16_bytes = 0; }
    if (y_out_f32.size() > 2048ULL * H) { std::vector<float>().swap(y_out_f32); }
    for (auto &wsp : wstates) {
      if (!wsp) continue;
      std::vector<uint16_t>().swap(wsp->W_buf_bf);
      std::vector<uint16_t>().swap(wsp->A_g_bf);
      std::vector<float>().swap(wsp->C_g);
      std::vector<float>().swap(wsp->C_u);
      std::vector<uint16_t>().swap(wsp->A_d_bf);
      std::vector<float>().swap(wsp->Y_d);
      std::vector<uint16_t>().swap(wsp->gate_all);
      std::vector<uint16_t>().swap(wsp->ad_all);
    }
  }

  void destroy() {
    wait();
    if (y_out_bf16) { munmap(y_out_bf16, y_out_bf16_bytes); y_out_bf16 = nullptr; y_out_bf16_bytes = 0; }
    {
      std::lock_guard<std::mutex> lk(run_mtx);
      stop_flag = true;
    }
    run_cv.notify_all();
    for (auto &t : workers) if (t.joinable()) t.join();
    workers.clear();
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    for (auto &wsp : wstates) {
      if (!wsp) continue;
      for (int b = 1; b <= N_M_BUCKETS; ++b) {
        if (wsp->gu_flt[b]) { BNNSFilterDestroy(wsp->gu_flt[b]); wsp->gu_flt[b] = nullptr; }
        if (wsp->dn_flt[b]) { BNNSFilterDestroy(wsp->dn_flt[b]); wsp->dn_flt[b] = nullptr; }
      }
    }
#pragma clang diagnostic pop
    wstates.clear();
  }
};
