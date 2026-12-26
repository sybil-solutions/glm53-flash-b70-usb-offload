// glm53_engine.cpp - Bare-Metal C++17 Three-Tier GLM-5.3-Flash (EXL3 3.05 bpw) Inference Engine
// Tier 1: Intel Arc Pro B70 (32 GiB VRAM over Chestnut ASM2464 USB4 via libb70native.dylib)
//         -> ALL 45 dense layers (34 KDA + 11 DSA/MLA + 3 Dense MLPs + 42 Shared Experts + 90 mHC + 42 Routers)
//         -> LM head (K=6) + FP16 128K MLA KV cache + DSA KPool + 4-slot KDA states
//         -> MTP Layer 45 + ALL 288 MTP routed experts (100% resident in VRAM!)
//         -> Hottest ~1,700+ main routed experts (K=3 MUL1) + 8 USB4 prefill staging slots!
// Tier 2: Mac mini M4 (16 GiB unified RAM + Apple M4 Metal libexl3metal_k3.dylib + 6-worker BF16 SME CPU)
//         -> Permanent 425 MiB scales pool (ALL 12,096 main experts)
//         -> Disjoint ~700-slot mlocked SLRU trellis cache (6.15 GiB) + 64-slot double-buffered NVMe ring!
// Tier 3: NVMe SSD (zero duplicate pack file! Direct F_NOCACHE pread from 15 safetensors shards,
//         cleanly handling both the 12,085 contiguous experts and 11 shard-boundary experts!)

#include "b70_native.h"
#include "exl3_amx_k3.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
typedef struct Exl3MetalK3 Exl3MetalK3;
Exl3MetalK3 *exl3m_k3_create(void *scales_ptr, size_t scales_bytes,
                             void *arena_ptr, size_t arena_bytes, size_t slot_stride,
                             int max_jobs, int max_rows);
const char  *exl3m_k3_device_name(Exl3MetalK3 *ctx);
int          exl3m_k3_submit_async(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                                   int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                                   const uint32_t *row_idx, const float *weights);
int          exl3m_q2_submit_async(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                                   int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                                   const uint32_t *row_idx, const float *weights);
int          exl3m_quant_k3_to_q2(Exl3MetalK3 *ctx, const void *src_k3, void *dst_q2, int n_experts);
int          exl3m_quant_k3_to_q2_bg(Exl3MetalK3 *ctx, const void *src_k3, void *dst_q2);
void         exl3m_quant_bg_wait(Exl3MetalK3 *ctx);
int          exl3m_q2_collin_to_vnni(Exl3MetalK3 *ctx, const void *src_collin, void *dst_vnni);
int          exl3m_k3_submit_async_skew(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                                        int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                                        const uint32_t *row_idx, const float *weights, const uint32_t *skews);
int          exl3m_k3_wait(Exl3MetalK3 *ctx, float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k3_run(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                          int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                          const uint32_t *row_idx, const float *weights,
                          float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k3_run_skew(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                               int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                               const uint32_t *row_idx, const float *weights, const uint32_t *skews,
                               float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k3_register_extra(Exl3MetalK3 *ctx, void *base, size_t len);
int          exl3m_k3_bind_chunk(Exl3MetalK3 *ctx, int chunk_idx, void *base, size_t len);
int          exl3m_k3_pf_ensure_cap(Exl3MetalK3 *ctx, int n_tok);
void        *exl3m_k3_pf_q4_ptr(Exl3MetalK3 *ctx);
int          exl3m_k3_pf_zero_y_async(Exl3MetalK3 *ctx, int n_tok);
int          exl3m_k3_pf_unpack_q4_slice(Exl3MetalK3 *ctx, int row_start, int n_rows);
int          exl3m_k3_pf_begin(Exl3MetalK3 *ctx, const void *x_in, int n_tok, int is_q4);
int          exl3m_k3_pf_wait_begin(Exl3MetalK3 *ctx, double *gpu_ms_out);
const uint16_t *exl3m_k3_pf_x_ptr(Exl3MetalK3 *ctx);
float       *exl3m_k3_pf_y_ptr(Exl3MetalK3 *ctx);
void         exl3m_k3_pf_release_large(Exl3MetalK3 *ctx);
int          exl3m_k3_pf_wait_slot(Exl3MetalK3 *ctx, int tbl_slot, double *gpu_ms_out);
int          exl3m_k3_pf_submit_batch(Exl3MetalK3 *ctx, int tbl_slot, int n_units,
                                      const void *const *unit_tr_ptrs, const uint32_t *unit_exp_idx,
                                      int n_pairs, const int32_t *pair_u, const int32_t *pair_row, const float *pair_w);
int          exl3m_k3_pf_wait_compute(Exl3MetalK3 *ctx, double *gpu_ms_out);
int          exl3m_k3_pf_pack_out(Exl3MetalK3 *ctx, void *y_out, int is_q4, double *gpu_ms_out);
int          exl3m_k3_pf_pack_add_bf16(Exl3MetalK3 *ctx, void *amx_bf16, size_t amx_bytes, double *gpu_ms_out);
int          exl3m_k3_pf_pack_idx_q4(Exl3MetalK3 *ctx, const uint32_t *tok_idx, int n_touched,
                                     void *amx_bf16, size_t amx_bytes, double *gpu_ms_out);
int          exl3m_k3_pf_pack_idx_q4_chunk7(Exl3MetalK3 *ctx, const uint32_t *tok_idx, int n_touched,
                                            void *amx_bf16, size_t amx_bytes, double *gpu_ms_out);
int          exl3m_k3_pf_pack_idx_q4_chunk7_slice_async(Exl3MetalK3 *ctx, const uint32_t *tok_idx_full, int n_touched_full,
                                                        int slice_off, int slice_len,
                                                        void *amx_bf16, size_t amx_bytes, int cb_slot, int copy_idx);
int          exl3m_k3_pf_pack_idx_slice_async(Exl3MetalK3 *ctx, const uint32_t *tok_idx_full, int n_touched_full,
                                              int slice_off, int slice_len,
                                              void *amx_bf16, size_t amx_bytes, int cb_slot);
int          exl3m_k3_pf_wait_pack_slice(Exl3MetalK3 *ctx, int cb_slot, int is_last, double *gpu_ms_out);
int          exl3m_k3_pf_finish(Exl3MetalK3 *ctx, void *y_out, int is_q4, double *gpu_ms_out);
void         exl3m_k3_destroy(Exl3MetalK3 *ctx);
}

static constexpr int N_LAYERS    = 45;
static constexpr int N_DENSE_L   = 3;
static constexpr int N_MOE_L     = 42;
static constexpr int N_KDA_L     = 34;
static constexpr int N_DSA_L     = 11;
static constexpr int N_EXPERT    = 288;
static constexpr int N_MAIN_EXP  = N_MOE_L * N_EXPERT; // 12,096
static constexpr int TOPK        = 8;
static constexpr int H_DIM       = 4096;
static constexpr int FF_DENSE    = 12288;
static constexpr int FF_MOE      = 2048;
static constexpr int HC_M        = 4;
static constexpr int HC_DIM      = 16384;
static constexpr int VOCAB       = 154880;
static constexpr int EOS_ID_0    = 154820;
static constexpr int EOS_ID_1    = 154827;
static constexpr int EOS_ID_2    = 154829;

static constexpr size_t SC_BYTES_PER_EXP = 36864;   // 18,432 fp16s (down.suh/svh | gate.suh/svh | up.suh/svh)
static constexpr size_t TR_PROJ_BYTES    = 3145728; // 3.000 MiB per K=3 projection
static constexpr size_t TR_SLOT_BYTES    = 9437184; // 9.000 MiB contiguous (down|gate|up), exact 4 KiB & 16 KiB multiple!
static constexpr size_t TR_SLOT_STRIDE   = TR_SLOT_BYTES + 16384ULL; // +16 KiB pad (Apple M4 VM page multiple!) for zero-copy 4K-aligned F_NOCACHE reads
static constexpr size_t EXP_TOTAL_BYTES  = TR_SLOT_BYTES + SC_BYTES_PER_EXP; // 9,474,048 B per expert (trellis + scales)
static constexpr size_t Q2_SLOT_BYTES    = 6291456; // Sprint 30: 6.000 MiB VNNI-packed Q2 (2.00 bpw, down|gate|up)
static constexpr size_t Q1_SLOT_BYTES    = 3145728; // Sprint 30: 3.000 MiB VNNI-packed Q1 (1.00 bpw, down|gate|up)
static constexpr size_t Q2_TOTAL_BYTES   = Q2_SLOT_BYTES + SC_BYTES_PER_EXP;
static constexpr size_t Q1_TOTAL_BYTES   = Q1_SLOT_BYTES + SC_BYTES_PER_EXP;
static constexpr uint64_t FIXED_STEP_BYTES = 6282000000ULL; // Fixed T1 B70 VRAM weights+state read per decode step (45L dense/attn/shared/routers + lm_head)
static constexpr size_t XPORT4_BYTES     = 2304;    // 128 groups x 18 B

static constexpr int SC_PART_BYTES[6] = { 4096, 8192, 8192, 4096, 8192, 4096 };
static constexpr int SC_PART_OFF[6]   = { 0, 4096, 12288, 20480, 24576, 32768 };

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t f32_u64(float f) {
  uint32_t u; memcpy(&u, &f, 4); return (uint64_t)u;
}
static inline float fp16_to_f32(uint16_t h) {
  __fp16 x; memcpy(&x, &h, 2); return (float)x;
}
static inline uint16_t f32_to_fp16(float f) {
  __fp16 x = (__fp16)f; uint16_t h; memcpy(&h, &x, 2); return h;
}
static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// Sprint 18G: 10-Core Apple M4 NEON Touched-Only Fused (y_metal_f32 + y_amx_bf16) -> xport4 pack!
// Eliminates 65 ms/layer (2.7 s) AGXMetal GPU page-table re-wiring stall on 765 MiB pf_amx_bf16!
// 100% bit-exact with Metal pf_pack_idx_to_q4 (round-to-nearest-even vcvtnq_s32_f32 + half scale).
static void pack_idx_to_q4_neon(const float *y_metal, const uint16_t *y_amx_bf16,
                                const uint32_t *tok_idx, int off, int len,
                                uint8_t *q4_out, int n_blk, dispatch_qos_class_t qos) {
  if (len <= 0) return;
  if (n_blk < 1) n_blk = 1;
  if (n_blk > len) n_blk = len;
  dispatch_apply((size_t)n_blk, dispatch_get_global_queue(qos, 0), ^(size_t bi) {
    int i0 = off + (int)(((size_t)len * bi) / (size_t)n_blk);
    int i1 = off + (int)(((size_t)len * (bi + 1)) / (size_t)n_blk);
    const int32x4_t vlo = vdupq_n_s32(-7);
    const int32x4_t vhi = vdupq_n_s32(7);
    const int32x4_t v8  = vdupq_n_s32(8);
    for (int i = i0; i < i1; ++i) {
      uint32_t tok = tok_idx[i];
      const float *yrow = y_metal + (size_t)tok * 4096ULL;
      const uint16_t *arow = y_amx_bf16 ? (y_amx_bf16 + (size_t)tok * 4096ULL) : nullptr;
      uint8_t *qrow = q4_out + (size_t)i * 2304ULL;
      for (int grp = 0; grp < 128; ++grp) {
        const float *yp = yrow + grp * 32;
        float32x4_t v0 = vld1q_f32(yp + 0),  v1 = vld1q_f32(yp + 4);
        float32x4_t v2 = vld1q_f32(yp + 8),  v3 = vld1q_f32(yp + 12);
        float32x4_t v4 = vld1q_f32(yp + 16), v5 = vld1q_f32(yp + 20);
        float32x4_t v6 = vld1q_f32(yp + 24), v7 = vld1q_f32(yp + 28);
        if (arow) {
          const uint16_t *ap = arow + grp * 32;
          v0 = vaddq_f32(v0, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 0)),  16)));
          v1 = vaddq_f32(v1, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 4)),  16)));
          v2 = vaddq_f32(v2, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 8)),  16)));
          v3 = vaddq_f32(v3, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 12)), 16)));
          v4 = vaddq_f32(v4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 16)), 16)));
          v5 = vaddq_f32(v5, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 20)), 16)));
          v6 = vaddq_f32(v6, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 24)), 16)));
          v7 = vaddq_f32(v7, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(ap + 28)), 16)));
        }
        float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
        float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
        float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
        float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        __fp16 sc = (amax > 1e-12f) ? (__fp16)(amax * (1.0f / 7.0f)) : (__fp16)0.0f;
        float sc_f = (float)sc;
        float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        float32x4_t vinv = vdupq_n_f32(inv);
        auto q4 = [&](float32x4_t x) -> int32x4_t {
          return vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(x, vinv)), vlo), vhi), v8);
        };
        uint16x8_t p0 = vcombine_u16(vqmovun_s32(q4(v0)), vqmovun_s32(q4(v1)));
        uint16x8_t p1 = vcombine_u16(vqmovun_s32(q4(v2)), vqmovun_s32(q4(v3)));
        uint16x8_t p2 = vcombine_u16(vqmovun_s32(q4(v4)), vqmovun_s32(q4(v5)));
        uint16x8_t p3 = vcombine_u16(vqmovun_s32(q4(v6)), vqmovun_s32(q4(v7)));
        uint8x16_t b0 = vcombine_u8(vmovn_u16(p0), vmovn_u16(p1));
        uint8x16_t b1 = vcombine_u8(vmovn_u16(p2), vmovn_u16(p3));
        uint8x16_t pk = vorrq_u8(vuzp1q_u8(b0, b1), vshlq_n_u8(vuzp2q_u8(b0, b1), 4));
        uint8_t *gptr = qrow + (size_t)grp * 18ULL;
        memcpy(gptr, &sc, 2);
        vst1q_u8(gptr + 2, pk);
      }
    }
  });
}

static inline void read_file_exact(int fd, void *dst, size_t len, uint64_t off) {
  uint8_t *p = (uint8_t *)dst;
  size_t got = 0;
  while (got < len) {
    ssize_t n = pread(fd, p + got, len - got, (off_t)(off + got));
    if (n <= 0) {
      fprintf(stderr, "glm53: pread failed fd=%d off=%llu len=%zu\n", fd, (unsigned long long)(off + got), len - got);
      exit(1);
    }
    got += (size_t)n;
  }
}

struct TensorLoc {
  uint32_t shard;
  uint32_t dtype; // 0=F16, 1=BF16, 2=F32, 3=I16, 4=I32
  uint64_t offset;
  uint64_t nbytes;
};

struct ExpertDesc {
  uint32_t sc_sid[6];
  uint64_t sc_off[6];
  uint32_t tr_sid[3];
  uint64_t tr_off[3];
  uint32_t tr_contig;
};

struct Exl3MatVA {
  uint64_t trellis = 0, suh = 0, svh = 0;
  int K_dim = 0, N_dim = 0, bits = 0;
};

struct HcSiteVA {
  uint64_t base = 0, fn_f16 = 0, scale = 0;
};

struct DsaWeightsVA {
  Exl3MatVA q_a, q_b, kv_a, o_proj, wq_b;
  uint64_t q_a_ln = 0, kv_a_ln = 0;
  uint64_t W_uk_T = 0; // [64, 512, 256] FP16
  uint64_t W_uv   = 0; // [64, 256, 512] FP16
  uint64_t wk = 0, weights_proj = 0, k_norm_w = 0, k_norm_b = 0;
  uint64_t kpool_ape = 0, kpool_gate = 0;
  // Runtime KV + KPool caches (partitioned across MAX_SLOTS via kv_base!; elastic 16K perm -> 128K lent on demand!)
  uint64_t kv_cache = 0; // [kv_cap_ctx, 512] int8 (Group-32 Q8_0!)
  uint64_t kv_sc    = 0; // [kv_cap_ctx, 16]  FP16 scales (Group-32 Q8_0!)
  uint64_t k_pool   = 0; // [kv_cap_ctx/4, 128] FP16
  uint64_t perm_kv_cache = 0, perm_kv_sc = 0, perm_k_pool = 0;
  uint64_t tail_k   = 0; // [MAX_SLOTS, 4, 128] FP32
  uint64_t tail_g   = 0; // [MAX_SLOTS, 4, 128] FP32
  // MTP checkpoint + replay buffers for Slot 0 tail (+ elastic multi-slot ckpt for C=2..4 self-spec!)
  uint64_t tail_k_ckpt = 0, tail_g_ckpt = 0;
  uint64_t tail_k_ckpt_multi = 0, tail_g_ckpt_multi = 0;
  uint64_t replay_idx_k = 0, replay_idx_g = 0; // [16, 128] FP32 (exact DSA rollback for M=2..16!)
};

struct KdaWeightsVA {
  Exl3MatVA qkv_proj, o_proj;
  uint64_t f_a = 0, f_b = 0, g_a = 0, g_b = 0, b_proj = 0;
  uint64_t conv1d = 0, A_log = 0, dt_bias = 0, o_norm = 0;
  // Runtime states [MAX_SLOTS, ...] (elastic Slot 0 permanent -> 4-slot lent on C > 1!)
  uint64_t conv_pool = 0; // [MAX_SLOTS, 24576, 3] FP16
  uint64_t S_pool    = 0; // [1 or MAX_SLOTS, 64, 128, 128] FP32
  uint64_t perm_S_slot0 = 0; // permanent Slot-0 S state (4.0 MiB/layer)
  // MTP checkpoint + replay buffers for Slot 0 (+ elastic multi-slot ckpt for C=2..4 self-spec!)
  uint64_t conv_ckpt = 0; // [24576, 3] FP16
  uint64_t S_ckpt    = 0; // [64, 128, 128] FP32
  uint64_t conv_ckpt_multi = 0; // [MAX_SLOTS, 24576, 3] FP16 (lent only on C>1!)
  uint64_t S_ckpt_multi    = 0; // [MAX_SLOTS, 64, 128, 128] FP32 (lent only on C>1!)
  uint64_t replay_qkv   = 0; // [16, 24576] FP32 (raw pre-conv!)
  uint64_t replay_decay = 0; // [16, 8192] FP32
  uint64_t replay_beta  = 0; // [16, 64] FP32
};

struct LayerVA {
  bool is_dsa = false;
  bool is_moe = false;
  int  kda_idx = -1;
  int  dsa_idx = -1;
  int  moe_idx = -1;
  HcSiteVA hc_attn, hc_ffn;
  uint64_t input_ln = 0, post_ln = 0;
  KdaWeightsVA kda;
  DsaWeightsVA dsa;
  // Dense MLP (l < 3) or Shared Expert (l >= 3)
  Exl3MatVA mlp_gate, mlp_up, mlp_down;
  uint64_t  router_w = 0, router_b = 0;
};

struct MtpVA {
  uint64_t enorm = 0, hnorm = 0, input_ln = 0, post_ln = 0, shared_norm = 0;
  Exl3MatVA eh_proj;
  DsaWeightsVA dsa;
  Exl3MatVA sh_gate, sh_up, sh_down;
  uint64_t router_w = 0, router_b = 0;
  uint64_t sc_pool = 0; // [288, 18432] FP16
  uint64_t tr_pool = 0; // [288, 9437184] bytes
};

// Frequency-gated SLRU for Mac mini M4 Metal RAM cold trellis slots (disjoint from B70!)
struct RamLruK3 {
  int n_slots = 0;
  size_t slot_stride = TR_SLOT_STRIDE;
  uint8_t *arena = nullptr;
  size_t arena_bytes = 0;
  std::vector<int> slot_key;
  std::vector<uint16_t> slot_hits;
  std::vector<uint32_t> slot_skew; // zero-copy 4 KiB-aligned read skew (0..4092, mult of 4)
  std::vector<int> prev, next;
  int head = -1, tail = -1;
  std::unordered_map<int, int> key_to_slot;

  inline uint8_t *slot_raw(int s)  const { return arena + (size_t)s * slot_stride; }
  inline uint8_t *slot_data(int s) const { return arena + (size_t)s * slot_stride + slot_skew[(size_t)s]; }
  inline bool has_free() const { return (int)key_to_slot.size() < n_slots; }

  void init(int slots, size_t stride = TR_SLOT_STRIDE) {
    n_slots = slots;
    slot_stride = stride;
    arena_bytes = (size_t)slots * slot_stride;
    arena = (uint8_t *)mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) {
      fprintf(stderr, "glm53: mmap %.2f GiB for RAM SLRU failed!\n", arena_bytes / (1024.0*1024.0*1024.0));
      exit(1);
    }
    size_t locked = 0;
    const size_t CH = 256ULL << 20;
    for (size_t off = 0; off < arena_bytes; off += CH) {
      size_t n = std::min(CH, arena_bytes - off);
      if (mlock(arena + off, n) == 0) locked += n;
      else break;
    }
    fprintf(stderr, "glm53: RAM SLRU %d slots (%.2f GiB, stride=%zu), mlocked %.2f GiB\n",
            slots, arena_bytes / (1024.0*1024.0*1024.0), slot_stride, locked / (1024.0*1024.0*1024.0));
    slot_key.assign(slots, -1);
    slot_hits.assign(slots, 0);
    slot_skew.assign(slots, 0);
    prev.assign(slots, -1);
    next.assign(slots, -1);
    for (int i = 0; i < slots; ++i) {
      prev[i] = i - 1;
      next[i] = (i + 1 < slots) ? (i + 1) : -1;
    }
    head = 0; tail = slots - 1;
    key_to_slot.reserve((size_t)slots * 2);
  }

  void touch(int s) {
    if (s == head) return;
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n;
    if (n >= 0) prev[n] = p;
    if (s == tail) tail = p;
    prev[s] = -1; next[s] = head;
    if (head >= 0) prev[head] = s;
    head = s;
    if (tail < 0) tail = s;
  }

  void move_to_probation(int s, int prob_depth) {
    if (n_slots <= 2) { touch(s); return; }
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n; else head = n;
    if (n >= 0) prev[n] = p; else tail = p;
    int cur = tail;
    int steps = std::min(prob_depth, n_slots - 2);
    for (int i = 0; i < steps && cur >= 0 && prev[cur] >= 0; ++i) cur = prev[cur];
    if (cur < 0) { prev[s] = next[s] = -1; head = tail = s; return; }
    int cp = prev[cur];
    prev[s] = cp; next[s] = cur; prev[cur] = s;
    if (cp >= 0) next[cp] = s; else head = s;
  }

  void move_to_tail(int s) {
    if (s == tail || n_slots <= 1) return;
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n; else head = n;
    if (n >= 0) prev[n] = p; else tail = p;
    prev[s] = tail; next[s] = -1;
    if (tail >= 0) next[tail] = s;
    tail = s;
    if (head < 0) head = s;
  }

  void evict_gid(int gid) {
    auto it = key_to_slot.find(gid);
    if (it == key_to_slot.end()) return;
    int s = it->second;
    key_to_slot.erase(it);
    slot_key[s] = -1;
    slot_hits[s] = 0;
    slot_skew[s] = 0;
    move_to_tail(s);
  }

  int lookup_or_evict(int gid, bool &hit, const std::vector<int> &protect_slots,
                      uint16_t init_hits = 0, int prob_depth = -1,
                      const float *exp_freq = nullptr, int *evicted_gid_out = nullptr) {
    if (evicted_gid_out) *evicted_gid_out = -1;
    auto it = key_to_slot.find(gid);
    if (it != key_to_slot.end()) {
      int s = it->second;
      if (slot_hits[s] < 255) slot_hits[s]++;
      touch(s);
      hit = true;
      return s;
    }
    hit = false;
    int best_s = -1;
    // Always allocate a genuine empty slot whenever has_free() (prevents wasted free slots
    // behind prob_depth and guarantees zero slot collisions during startup pre-warm!)
    if (has_free()) {
      for (int s = tail; s >= 0; s = prev[s]) {
        if (slot_key[s] < 0 && std::find(protect_slots.begin(), protect_slots.end(), s) == protect_slots.end()) {
          best_s = s;
          break;
        }
      }
    }
    if (best_s < 0) {
      float best_score = 1e30f;
      int s = tail, scanned = 0;
      while (s >= 0 && scanned < 64) {
        if (std::find(protect_slots.begin(), protect_slots.end(), s) == protect_slots.end()) {
          int sk = slot_key[s];
          if (sk < 0) { best_s = s; break; }
          float sc = exp_freq
              ? (exp_freq[sk] * (1.0f + 0.15f * (float)std::min<uint16_t>(slot_hits[s], 8)))
              : (float)slot_hits[s];
          if (sc < best_score) { best_score = sc; best_s = s; if (!exp_freq && slot_hits[s] == 0) break; }
          if (slot_hits[s] > 0) slot_hits[s]--;
          scanned++;
        }
        s = prev[s];
      }
    }
    if (best_s < 0) {
      best_s = tail;
      while (best_s >= 0 && std::find(protect_slots.begin(), protect_slots.end(), best_s) != protect_slots.end())
        best_s = prev[best_s];
      if (best_s < 0) best_s = tail;
    }
    if (slot_key[best_s] >= 0) {
      if (evicted_gid_out) *evicted_gid_out = slot_key[best_s];
      key_to_slot.erase(slot_key[best_s]);
    }
    slot_key[best_s] = gid;
    slot_hits[best_s] = init_hits;
    slot_skew[best_s] = 0;
    key_to_slot[gid] = best_s;
    if (prob_depth == 0) move_to_tail(best_s);
    else if (init_hits > 0) touch(best_s);
    else move_to_probation(best_s, prob_depth > 0 ? prob_depth : std::max(128, n_slots / 3));
    return best_s;
  }

  int contains(int gid) const {
    auto it = key_to_slot.find(gid);
    return (it != key_to_slot.end()) ? it->second : -1;
  }

  void destroy() {
    if (arena && arena != MAP_FAILED) {
      munlock(arena, arena_bytes);
      munmap(arena, arena_bytes);
      arena = nullptr;
    }
  }
};

struct Top32Pkt {
  int32_t ids[32];
  float   vals[32];
  float   lse;
};

typedef int (*g53_tok_cb)(int tok_id, void *user);

static inline uint64_t xorshift64s(uint64_t &s) {
  if (s == 0) s = 0x9e3779b97f4a7c15ULL;
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545F4914F6CDD1DULL;
}
static inline float rand_u01(uint64_t &s) {
  return (float)((xorshift64s(s) >> 40) * (1.0 / 16777216.0));
}

static inline int build_top32_dist(const Top32Pkt &pkt, float temperature, float top_p, int top_k,
                                   int ids_out[32], float probs_out[32]) {
  if (temperature <= 0.0f) {
    ids_out[0] = pkt.ids[0];
    probs_out[0] = 1.0f;
    return 1;
  }
  int kmax = (top_k > 0 && top_k < 32) ? top_k : 32;
  float inv_t = 1.0f / std::max(temperature, 1e-5f);
  float max_v = pkt.vals[0];
  float sum = 0.0f;
  for (int i = 0; i < kmax; ++i) {
    ids_out[i] = pkt.ids[i];
    float e = expf((pkt.vals[i] - max_v) * inv_t);
    probs_out[i] = e;
    sum += e;
  }
  float inv_s = 1.0f / std::max(sum, 1e-30f);
  for (int i = 0; i < kmax; ++i) probs_out[i] *= inv_s;
  int n = kmax;
  if (top_p > 0.0f && top_p < 1.0f) {
    float cdf = 0.0f;
    for (int i = 0; i < kmax; ++i) {
      cdf += probs_out[i];
      if (cdf >= top_p) { n = i + 1; break; }
    }
    if (n < 1) n = 1;
    float s2 = 0.0f;
    for (int i = 0; i < n; ++i) s2 += probs_out[i];
    float inv2 = 1.0f / std::max(s2, 1e-30f);
    for (int i = 0; i < n; ++i) probs_out[i] *= inv2;
  }
  return n;
}

static inline int sample_dist(const int *ids, const float *probs, int n, uint64_t &rng) {
  if (n <= 1) return ids[0];
  float u = rand_u01(rng);
  float c = 0.0f;
  for (int i = 0; i < n - 1; ++i) {
    c += probs[i];
    if (u < c) return ids[i];
  }
  return ids[n - 1];
}

static inline float lookup_prob(const int *ids, const float *probs, int n, int tok) {
  for (int i = 0; i < n; ++i) if (ids[i] == tok) return probs[i];
  return 0.0f;
}

struct Glm53Stats {
  uint64_t tokens_done = 0;
  uint64_t b70_hits = 0, ram_hits = 0, nvme_misses = 0;
  double   ms_total = 0.0, ms_b70_attn = 0.0, ms_b70_moe = 0.0, ms_metal = 0.0, ms_amx = 0.0, ms_nvme = 0.0, ms_lmhead = 0.0, ms_usb = 0.0;
  double   ms_metal_gpu = 0.0;
  uint64_t mtp_steps = 0, mtp_accepted = 0;
  double   ms_mtp_draft = 0.0, ms_mtp_verify = 0.0, ms_mtp_rollback = 0.0;
  uint64_t pf_hits = 0, b70_promos = 0;
  // Sprint 19: Full Aggregate Inter-Tier Memory Bandwidth & Tier Scheduler Telemetry!
  uint64_t bytes_t1_vram = 0;
  uint64_t bytes_t2_metal = 0;
  uint64_t bytes_t25_ubc = 0;
  uint64_t bytes_t3_nvme = 0;
  uint64_t bytes_usb_h2d = 0;
  uint64_t bytes_usb_d2h = 0;
  uint64_t ubc_hits = 0;
  uint64_t nvme_cold_reads = 0;
  uint64_t b70_demotions = 0;
  double   ms_ubc = 0.0;
  double   ms_t3_nvme = 0.0;
};

struct Glm53Engine {
  static constexpr int MAX_SLOTS   = 4;
  static constexpr int MAX_DEC_M   = 32;   // Sprint 24: Decode & Spec-Verify up to M=32 (C1 K<=31, C4 K<=7!)
  static constexpr int ORACLE_RING_MAX = 256; // Metal chunk 5 dedicated zero-pollution oracle prefetch ring!
  static constexpr int C_CHUNK     = 1024; // sub-chunk size inside Layer-Major prefill
  static constexpr int PF_SMALL_T  = 256;  // permanent non-evicting small prefill workspace (14.6 MiB -> +5 hot B70 experts!)
  static constexpr int PERM_KV_CTX = 16384; // permanent 11-DSA KV+KPool (104.5 MiB vs 836 MiB -> +81 hot B70 experts; grows elastically to 128K!)
  static constexpr int MLA_SLICE   = 128;  // micro-slice for DSA/MLA attention
  static constexpr int SEL_STRIDE  = 2064; // 2048 + 3 tail rounded to mult of 16!
  static constexpr int N_STAGE_B70  = 14;  // 2 x 7 ping-pong B70 staging slots [0..6] / [7..13] for BCS0 || CCS0!
  static constexpr int N_STAGE_BANK = 7;   // slots per ping-pong bank when BCS0 async copy engine is active
  static constexpr int NVME_RING_SLOTS = 64; // 64 x 9.0 MiB = 576 MiB 4-bank NVMe ring (4 x 16 -> ZERO Metal/AMX wait stall!)
  static constexpr int PF_DEC_RING_SLOTS = 16; // nvme_ring[0..15] for decode L+1 prefetch
  static constexpr int MTP_RING_OFF      = 16; // nvme_ring[16..47] (32 slots = 288 MiB ZERO extra RAM!) for Zero-VRAM-Tax MTP Metal LRU
  static constexpr int MTP_RING_SLOTS    = 32;
  static constexpr int B70_GRP_BATCH   = 16; // groups per B70 MoE MB=64 wave (16 x 64 = 1024 rows)

  B70Ctx *b70 = nullptr;
  Exl3MetalK3 *metal = nullptr;
  Exl3AmxK3Pf amx_pf;
  bool amx_inited = false;
  RamLruK3 lru;

  std::vector<int> pf_shard_fds;     // F_NOCACHE=1 for prefill & cold Tier-3 direct SSD reads
  std::vector<int> decode_shard_fds; // F_NOCACHE=0 for Tier-2.5 macOS UBC hits (15-19 GB/s!)
  std::vector<uint64_t> shard_sizes; // exact shard file sizes (bounds check for 4 KiB-aligned reads)
  int emb_fd = -1;                   // Dedicated F_NOCACHE=0 fd ONLY for embed_tokens!
  std::vector<std::string> shard_paths;
  std::unordered_map<std::string, TensorLoc> named;
  std::vector<ExpertDesc> experts;   // 12,096 main (+ 288 MTP = 12,384)
  std::vector<uint32_t> prior;       // 12,096 global expert indices

  // Permanent 425.2 MiB host/Metal scales pool for ALL 12,096 main experts!
  uint16_t *host_scales = nullptr;
  size_t host_scales_bytes = 0;

  // Double-buffered NVMe prefill ring (64 x TR_SLOT_STRIDE = 577 MiB, page-aligned mmap!)
  // During decode, reused as circular prefetch & zero-pollution scratch cache (Metal chunk 7!)
  uint8_t *nvme_ring = nullptr;
  size_t nvme_ring_bytes = 0;
  int pf_ring_gid[NVME_RING_SLOTS];
  uint32_t nvme_ring_skew[NVME_RING_SLOTS] = {};
  int pf_ring_head = 0;
  // Sprint 22+22B: Dedicated Zero-Pollution Precision-Stratified Oracle Prefetch Ring (Metal Chunk 5!)
  int oracle_ring_slots = 32;  // Sprint 29A: 32 x 9.016 MiB = 0.28 GiB (+ 16-slot BgNvmeFiller 0.14 GiB = same 0.42 GiB, 0 swap!)
  uint8_t *oracle_ring = nullptr;
  size_t oracle_ring_bytes = 0;
  std::vector<int> oracle_slot_gid;
  std::vector<int> oracle_slot_layer;
  std::vector<uint32_t> oracle_slot_skew;
  std::vector<uint8_t> oracle_slot_busy;
  std::vector<int> oracle_gid_to_slot;
  std::vector<int> oracle_q[2][42];       // [0] = High-Precision (L03 / k==0 / cnt>=2 -> 80..100%!), [1] = Speculative (cnt==1)
  size_t oracle_q_pos[2][42] = {};
  std::vector<uint8_t> oracle_seen_cnt;   // per-gid draft occurrence count (reset lazily via draft_pf_stamp!)
  std::vector<uint8_t> oracle_flags;      // bit0=queued_hi, bit1=launched
  struct OracleInflight { int gid; int osl; int r0; int r1; bool ubc; };
  std::vector<OracleInflight> oracle_inflight;
  bool oracle_wave_active = false;
  double oracle_wave_t0 = 0.0;
  bool oracle_plan_valid = false;
  int oracle_pf_wave_n = 4;    // max experts/wave overlapped behind Metal + B70 L+1 attn during verify!
  int oracle_pf_ahead  = 6;    // lookahead window (layers ml+1..ml+6) during verify!
  uint64_t oracle_issued_tot = 0, oracle_hit_tot = 0;
  int nvme_split = 1;          // Sprint 23: 1 for F_NOCACHE=1 cold SSD (zero APFS inode contention -> 2.08+ GB/s!)
  int ubc_split  = 4;          // Sprint 23: 4-way parallel memcpy split for cached Tier-2.5 UBC hits (16-25+ GB/s!)
  int spec_cooldown_lim = 0;   // Optional prose low-conf skip cooldown (GLM53_SPEC_COOLDOWN)
  // Dedicated persistent M4-Metal MTP Layer 45 expert LRU (bound to Metal chunk 6 -> NEVER wiped by prefill!)
  uint8_t *mtp_arena = nullptr;
  size_t mtp_arena_bytes = 0;
  int mtp_ram_slots = 96; // 96 x 9 MiB = 864 MiB (covers ~80-90% of MTP picks in ~2.5 ms/draft!)
  std::vector<int> mtp_ring_eid;
  std::vector<uint64_t> mtp_ring_age;
  uint64_t mtp_ring_tick = 0;
  std::vector<int> slot0_history; // prompt + generated token history for zero-VRAM N-gram prompt-lookup drafting!

  // Persistent multi-threaded NVMe pread pool (sorts by (fd, off) for sequential SSD throughput!)
  // Sprint 24: Per-request timing (exact Tier-2.5 UBC vs Tier-3 NVMe telemetry) + between-request cancel (0 discarded bytes!)
  struct NvmeReq { int fd; uint64_t off; void *dst; size_t len; int tag = -1; };
  struct NvmePool {
    int n_threads = 16;
    int active_thr = 16;
    std::vector<std::thread> workers;
    std::mutex call_mtx, mtx;
    std::condition_variable cv, done_cv;
    bool stop = false;
    bool async_active = false;
    bool cancellable_job = false;
    std::atomic<bool> idle{true};
    std::atomic<bool> cancel_req{false};
    std::atomic<bool> was_cancelled{false};
    uint64_t gen = 0;
    int done_cnt = 0;
    std::atomic<int> next_idx{0};
    std::vector<NvmeReq> cur_reqs;
    std::vector<uint8_t> req_done;
    std::vector<uint32_t> req_us;

    inline bool is_done() const { return idle.load(std::memory_order_acquire); }
    inline bool req_completed(int idx) const {
      return (idx >= 0 && (size_t)idx < req_done.size()) ? (req_done[(size_t)idx] != 0) : false;
    }

    // Classify completed tagged items into Tier-2.5 UBC (< 2.5 ms parallel wall / 9 MiB) vs Tier-3 NVMe (>= 2.5 ms) and split wall_ms!
    void account_wave_tiers(double wall_ms, int n_tags, Glm53Stats &st) const {
      if (n_tags <= 0 || cur_reqs.empty()) return;
      uint64_t tag_us_max[256] = {};
      uint8_t  tag_ok[256]     = {};
      uint8_t  tag_bad[256]    = {};
      int nt = std::min(n_tags, 256);
      for (size_t i = 0; i < cur_reqs.size(); ++i) {
        int t = cur_reqs[i].tag;
        if (t < 0 || t >= nt) continue;
        if (req_done[i]) {
          tag_ok[t] = 1;
          if ((uint64_t)req_us[i] > tag_us_max[t]) tag_us_max[t] = (uint64_t)req_us[i];
        } else {
          tag_bad[t] = 1;
        }
      }
      int u_cnt = 0, t_cnt = 0;
      uint64_t u_us = 0, t_us = 0;
      for (int t = 0; t < nt; ++t) {
        if (!tag_ok[t] || tag_bad[t]) continue;
        if (tag_us_max[t] < 2500ULL) { u_cnt++; u_us += std::max<uint64_t>(tag_us_max[t], 1ULL); }
        else                         { t_cnt++; t_us += std::max<uint64_t>(tag_us_max[t], 1ULL); }
      }
      uint64_t tot_us = u_us + t_us;
      if (tot_us == 0) return;
      if (u_cnt > 0) {
        st.ubc_hits      += (uint64_t)u_cnt;
        st.bytes_t25_ubc += (uint64_t)u_cnt * TR_SLOT_BYTES;
        st.ms_ubc        += wall_ms * ((double)u_us / (double)tot_us);
      }
      if (t_cnt > 0) {
        st.nvme_cold_reads += (uint64_t)t_cnt;
        st.bytes_t3_nvme   += (uint64_t)t_cnt * TR_SLOT_BYTES;
        st.ms_t3_nvme      += wall_ms * ((double)t_us / (double)tot_us);
      }
    }

    void init(int nt = 16) {
      n_threads = std::max(1, nt);
      active_thr = n_threads;
      stop = false; async_active = false; cancellable_job = false; gen = 0;
      for (int i = 0; i < n_threads; ++i) {
        workers.emplace_back([this, i]() {
          pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
          setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
          uint64_t seen = 0;
          for (;;) {
            int my_lim = 0;
            bool my_can = false;
            {
              std::unique_lock<std::mutex> lk(mtx);
              cv.wait(lk, [&]() { return gen != seen || stop; });
              if (stop) return;
              seen = gen;
              my_lim = active_thr;
              my_can = cancellable_job;
            }
            if (i < my_lim) {
              const int N = (int)cur_reqs.size();
              for (;;) {
                if (my_can && cancel_req.load(std::memory_order_relaxed)) {
                  was_cancelled.store(true, std::memory_order_relaxed);
                  break;
                }
                int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= N) break;
                const NvmeReq &r = cur_reqs[(size_t)idx];
                double tr0 = now_ms();
                read_file_exact(r.fd, r.dst, r.len, r.off);
                double dt_u = (now_ms() - tr0) * 1000.0;
                req_us[(size_t)idx] = (uint32_t)(dt_u > 0.0 ? dt_u : 1.0);
                req_done[(size_t)idx] = 1;
              }
            }
            {
              std::lock_guard<std::mutex> lk(mtx);
              done_cnt++;
              if (done_cnt == n_threads) {
                idle.store(true, std::memory_order_release);
                done_cv.notify_one();
              }
            }
          }
        });
      }
    }

    void start_async(std::vector<NvmeReq> &reqs, int max_thr = 0, bool cancellable = false, bool sort_reqs = true) {
      if (reqs.empty()) return;
      wait_async(); // Guarantee previous batch is 100% drained before swapping cur_reqs / resetting done_cnt!
      if (sort_reqs && reqs.size() > 1) {
        std::sort(reqs.begin(), reqs.end(), [](const NvmeReq &a, const NvmeReq &b) {
          return (a.fd != b.fd) ? (a.fd < b.fd) : (a.off < b.off);
        });
      }
      {
        std::lock_guard<std::mutex> lk(mtx);
        cur_reqs.swap(reqs);
        req_done.assign(cur_reqs.size(), 0);
        req_us.assign(cur_reqs.size(), 0);
        next_idx.store(0, std::memory_order_relaxed);
        cancel_req.store(false, std::memory_order_relaxed);
        was_cancelled.store(false, std::memory_order_relaxed);
        cancellable_job = cancellable;
        active_thr = (max_thr > 0 && max_thr < n_threads) ? max_thr : n_threads;
        done_cnt = 0;
        async_active = true;
        idle.store(false, std::memory_order_release);
        gen++;
      }
      cv.notify_all();
    }

    void wait_async() {
      std::unique_lock<std::mutex> lk(mtx);
      if (!async_active) return;
      done_cv.wait(lk, [&]() { return done_cnt == n_threads; });
      async_active = false;
    }

    bool cancel_and_wait() {
      cancel_req.store(true, std::memory_order_relaxed);
      wait_async();
      return was_cancelled.load(std::memory_order_relaxed);
    }

    void read_batch(std::vector<NvmeReq> &reqs) {
      if (reqs.empty()) return;
      if (reqs.size() == 1) {
        read_file_exact(reqs[0].fd, reqs[0].dst, reqs[0].len, reqs[0].off);
        return;
      }
      std::lock_guard<std::mutex> clk(call_mtx);
      start_async(reqs);
      wait_async();
    }

    void destroy() {
      wait_async();
      {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
      }
      cv.notify_all();
      for (auto &t : workers) if (t.joinable()) t.join();
      workers.clear();
    }
  } nvme_pool;

  // Sprint 29A: Non-blocking Background NVMe Filler (T3 SSD -> T2 RAM SLRU at 2.2 GB/s, ZERO decode stall!)
  // Strictly obeys moetier's golden rule: only the main engine thread marks an expert resident, and only after bytes land!
  struct BgNvmeFiller {
    static constexpr int BG_SLOTS = 24;
    uint8_t *stage = nullptr;
    size_t stage_bytes = 0;
    struct Landed { int slot; int gid; uint32_t skew; double ms; bool is_q2; };
    std::mutex mtx;
    std::condition_variable cv, idle_cv;
    std::vector<int> free_slots;
    std::vector<Landed> landed;
    std::vector<std::pair<float, int>> pending; // (priority exp_freq, gid)
    std::vector<uint8_t> in_flight;
    std::vector<std::thread> workers;
    const std::vector<ExpertDesc> *experts_p = nullptr;
    const std::vector<int> *pf_fds_p = nullptr;
    const std::vector<uint64_t> *shard_sz_p = nullptr;
    Exl3MetalK3 *metal_p = nullptr;
    bool quant_q2 = false;
    bool stop = false, paused = true;
    int active = 0;

    bool init(const std::vector<ExpertDesc> *exps, const std::vector<int> *fds, const std::vector<uint64_t> *szs,
              int n_thr = 3, Exl3MetalK3 *mtl = nullptr, bool q2_bg = false) {
      experts_p = exps; pf_fds_p = fds; shard_sz_p = szs; metal_p = mtl; quant_q2 = q2_bg;
      stage_bytes = (size_t)BG_SLOTS * TR_SLOT_STRIDE;
      stage = (uint8_t *)mmap(nullptr, stage_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (stage == MAP_FAILED) { stage = nullptr; return false; }
      free_slots.clear();
      for (int s = 0; s < BG_SLOTS; ++s) free_slots.push_back(s);
      in_flight.assign(N_MAIN_EXP, 0u);
      stop = false; paused = true; active = 0;
      for (int i = 0; i < n_thr; ++i) {
        workers.emplace_back([this]() {
          pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
          setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_UTILITY);
          for (;;) {
            int slot = -1, gid = -1;
            {
              std::unique_lock<std::mutex> lk(mtx);
              cv.wait(lk, [&]() { return stop || (!paused && !pending.empty() && !free_slots.empty()); });
              if (stop) return;
              // Pick highest-frequency queued expert so hottest misses land FIRST!
              size_t best_i = 0;
              for (size_t k = 1; k < pending.size(); ++k) {
                if (pending[k].first > pending[best_i].first) best_i = k;
              }
              gid = pending[best_i].second;
              pending[best_i] = pending.back();
              pending.pop_back();
              slot = free_slots.back();
              free_slots.pop_back();
              active++;
            }
            const ExpertDesc &ed = (*experts_p)[(size_t)gid];
            uint8_t *dst = stage + (size_t)slot * TR_SLOT_STRIDE;
            uint32_t sk = 0u;
            double tr0 = now_ms();
            if (ed.tr_contig && (ed.tr_off[0] & 3ULL) == 0ULL) {
              uint64_t aoff = ed.tr_off[0] & ~4095ULL;
              uint32_t ask  = (uint32_t)(ed.tr_off[0] - aoff);
              size_t   alen = (size_t)((ask + TR_SLOT_BYTES + 4095ULL) & ~4095ULL);
              if (alen <= TR_SLOT_STRIDE && aoff + (uint64_t)alen <= (*shard_sz_p)[ed.tr_sid[0]]) {
                sk = ask;
                read_file_exact((*pf_fds_p)[ed.tr_sid[0]], dst, alen, aoff);
              } else {
                read_file_exact((*pf_fds_p)[ed.tr_sid[0]], dst, TR_SLOT_BYTES, ed.tr_off[0]);
              }
            } else if (ed.tr_contig) {
              read_file_exact((*pf_fds_p)[ed.tr_sid[0]], dst, TR_SLOT_BYTES, ed.tr_off[0]);
            } else {
              for (int j = 0; j < 3; ++j)
                read_file_exact((*pf_fds_p)[ed.tr_sid[j]], dst + (size_t)j * TR_SLOT_BYTES / 3, TR_PROJ_BYTES, ed.tr_off[j]);
            }
            bool q2_done = false;
            if (quant_q2 && metal_p) {
              if (exl3m_quant_k3_to_q2_bg(metal_p, dst + sk, dst) == 0) {
                exl3m_quant_bg_wait(metal_p);
                sk = 0u;
                q2_done = true;
              }
            }
            double dt_ms = now_ms() - tr0;
            {
              std::lock_guard<std::mutex> lk(mtx);
              landed.push_back({slot, gid, sk, dt_ms, q2_done});
              active--;
              if (active == 0) idle_cv.notify_all();
            }
          }
        });
      }
      return true;
    }

    void enqueue(int gid, float pri) {
      if (!stage || gid < 0 || gid >= N_MAIN_EXP) return;
      std::lock_guard<std::mutex> lk(mtx);
      if (in_flight[(size_t)gid]) return;
      if (pending.size() >= 192ULL) {
        // Evict lowest-priority queued item if new expert is hotter!
        size_t lo = 0;
        for (size_t i = 1; i < pending.size(); ++i) if (pending[i].first < pending[lo].first) lo = i;
        if (pri <= pending[lo].first) return;
        in_flight[(size_t)pending[lo].second] = 0u;
        pending[lo] = {pri, gid};
        in_flight[(size_t)gid] = 1u;
      } else {
        pending.push_back({pri, gid});
        in_flight[(size_t)gid] = 1u;
      }
      if (!paused && !free_slots.empty()) cv.notify_one();
    }

    void resume() {
      if (!stage) return;
      std::lock_guard<std::mutex> lk(mtx);
      if (paused) { paused = false; cv.notify_all(); }
    }

    void pause_and_wait(bool clear_pending = true) {
      if (!stage) return;
      std::unique_lock<std::mutex> lk(mtx);
      paused = true;
      if (clear_pending) {
        for (auto &p : pending) in_flight[(size_t)p.second] = 0u;
        pending.clear();
      }
      idle_cv.wait(lk, [&]() { return active == 0; });
    }

    void destroy() {
      if (!stage) return;
      {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true; paused = true;
      }
      cv.notify_all();
      for (auto &t : workers) if (t.joinable()) t.join();
      workers.clear();
      munmap(stage, stage_bytes);
      stage = nullptr; stage_bytes = 0;
    }
  } bg_filler;
  bool step_promo_bcs_pending = false;
  struct PendingPromoCommit { int gid, b70_slot; };
  std::vector<PendingPromoCommit> step_promo_commits;

  // All 76 B70 kernels
  std::unordered_map<std::string, B70Kernel> K;
  B70Kernel *k_zero = nullptr, *k_copy = nullptr;
  B70Kernel *k_init_f32 = nullptr, *k_init_bf16 = nullptr;
  B70Kernel *k_x4_pack = nullptr, *k_x4_unpack = nullptr, *k_x4_unpack_idx = nullptr;
  B70Kernel *k_mhc_pre_part = nullptr, *k_mhc_pre_fin = nullptr, *k_mhc_post_f32 = nullptr, *k_mhc_cont_f32 = nullptr;
  B70Kernel *k_mhc_sink_f32 = nullptr, *k_mhc_coll_sq_f32 = nullptr, *k_mhc_norm_sc_f32 = nullptr;
  B70Kernel *k_mhc_bf2h = nullptr, *k_mhc_sink = nullptr, *k_mhc_sink_sqp = nullptr, *k_mhc_coll = nullptr, *k_mhc_post_bf = nullptr, *k_mhc_cont_bf = nullptr;
  B70Kernel *k_kda_conv_pf = nullptr, *k_kda_conv_m = nullptr, *k_kda_ngb = nullptr, *k_kda_cng_pf = nullptr, *k_kda_csave_pf = nullptr, *k_kda_dec = nullptr, *k_kda_onorm = nullptr;
  B70Kernel *k_kda_cng_pf_f16 = nullptr, *k_kda_csave_pf_f16 = nullptr;
  B70Kernel *k_kda_cng_pf_f16_fg = nullptr, *k_kda_cng_pf_f16_io16 = nullptr, *k_kda_onorm_f16 = nullptr;
  B70Kernel *k_rmsnorm = nullptr, *k_mla_kv = nullptr, *k_mla_kv_q8 = nullptr, *k_f32_red = nullptr;
  B70Kernel *k_idx_q = nullptr, *k_idx_kln = nullptr, *k_kp_comp = nullptr, *k_kp_tail = nullptr, *k_kp_upd = nullptr;
  B70Kernel *k_idx_top512 = nullptr, *k_idx_top512_u16 = nullptr, *k_mla_sm = nullptr, *k_mla_sm_f16 = nullptr;
  B70Kernel *k_swiglu_hadd = nullptr, *k_router = nullptr;
  B70Kernel *k_m1_had = nullptr, *k_m1_sw = nullptr, *k_m1_comb = nullptr;
  B70Kernel *k_grp_had = nullptr, *k_grp_sw = nullptr, *k_grp_dn = nullptr, *k_csr_acc = nullptr;
  B70Kernel *k_vnni_had = nullptr, *k_vnni_acc = nullptr;
  B70Kernel *k_vnni_gather = nullptr, *k_vnni_acc_dir = nullptr;
  B70Kernel *k_mtp_eh = nullptr, *k_add_rms = nullptr;
  B70Kernel *k_tk1 = nullptr, *k_tk2 = nullptr, *k_pack_a = nullptr;
  B70Kernel *k_mhc_post_pre = nullptr, *k_rt_b70_draft = nullptr, *k_pack_draft = nullptr;
  B70Kernel *k_grp_dft_mb4 = nullptr, *k_pack_batch_dft = nullptr, *k_rt_hyb_ren = nullptr;
  // ESIMD kernels
  B70Kernel *e_had = nullptr, *e_red = nullptr, *e_red16 = nullptr;
  B70Kernel *e_gemv[7] = {};
  B70Kernel *e_dpas4[7] = {}, *e_dpas8[7] = {}, *e_dpas32[7] = {}, *e_dpas64[7] = {}, *e_dpas32nt2[7] = {};
  B70Kernel *e_deq_vnni[7] = {}, *e_gemm_vnni = nullptr;
  B70Kernel *e_vnni_fold_n = nullptr, *e_vnni_fold_k = nullptr;
  B70Kernel *e_gemm_vnni_dir = nullptr, *e_gemm_vnni_dir16 = nullptr;
  B70Kernel *e_moe_gu1 = nullptr, *e_moe_dn1 = nullptr;
  B70Kernel *e_moe_gu4 = nullptr, *e_moe_dn4 = nullptr;
  B70Kernel *e_moe_gu16 = nullptr, *e_moe_dn16 = nullptr;
  B70Kernel *e_moe_gu64 = nullptr, *e_moe_dn64 = nullptr;
  // Sprint 30: Multi-Precision In-VRAM B70 Tier ESIMD Kernels (Q2 2.00 bpw & Q1 1.00 bpw)
  B70Kernel *e_quant_q2 = nullptr, *e_quant_q1 = nullptr;
  B70Kernel *e_moe_q2_gu1 = nullptr, *e_moe_q2_dn1 = nullptr;
  B70Kernel *e_moe_q2_gu4 = nullptr, *e_moe_q2_dn4 = nullptr;
  B70Kernel *e_moe_q1_gu1 = nullptr, *e_moe_q1_dn1 = nullptr;
  B70Kernel *e_moe_q1_gu4 = nullptr, *e_moe_q1_dn4 = nullptr;
  B70Kernel *e_f16_32 = nullptr, *e_f16_64 = nullptr, *e_f16_64_out16 = nullptr, *e_f16_gemv1 = nullptr, *e_mla_hd = nullptr;
  B70Kernel *e_kda_pf = nullptr, *e_kda_pf_f16 = nullptr, *e_kda_pf8 = nullptr, *e_kda_ch16_prep = nullptr, *e_kda_ch16_dpas = nullptr;
  B70Kernel *e_idx_sc = nullptr, *e_idx_sc32 = nullptr, *e_idx_sc32_u16 = nullptr;
  B70Kernel *e_mla_sc = nullptr, *e_mla_val = nullptr, *e_mla_sc_q8 = nullptr, *e_mla_sc_q8_f16 = nullptr, *e_mla_val_q8 = nullptr, *e_mla_val_q8_32 = nullptr;
  B70Kernel *e_mhc_pre = nullptr;

  // Model weights & runtime VAs
  TensorLoc emb_loc{};
  uint64_t final_norm_va = 0;
  Exl3MatVA lm_head;
  LayerVA layers[N_LAYERS];
  bool has_mtp = false;
  MtpVA mtp;

  // B70 Elastic Expert Pool:
  //   Slots [0 .. N_STAGE_B70 - 1]                 : permanent prefill cold staging slots (72 MiB)
  //   Slots [N_STAGE_B70 .. total_b70_slots - 1]   : elastic dynamic CLOCK decode cache (~2,280 slots!)
  //   During giant prefill (T > PF_SMALL_T), tail slots [b70_active_end .. total_b70_slots - 1]
  //   temporarily back pf_streams_bf16..pf_mhc_comb, and are reclaimed automatically during decode!
  int n_b70_experts   = 0;
  int total_b70_slots = 0;
  int b70_active_end  = 0;
  // Sprint 30: Multi-Precision In-VRAM B70 Tiers inside contiguous b70_tr_pool:
  //   [0 .. N_STAGE_B70)            : K=3 staging (9 MiB/slot)
  //   [N_STAGE_B70 .. b70_k3_end)   : T1A K=3  (9 MiB/slot, exact prefill + ultra-hot decode)
  //   [b70_k3_end  .. b70_q2_end)   : T1B Q2   (6 MiB/slot, Lloyd-Max 2.00 bpw, W_cos=0.944)
  //   [b70_q2_end  .. total_slots)  : T1C Q1   (3 MiB/slot, Sign 1.00 bpw, W_cos=0.809)
  int req_b70_k3      = -1; // env GLM53_B70_K3_EXPS (-1 = auto)
  int req_b70_q2      = 0;  // env GLM53_B70_Q2_EXPS (-1 = fill remaining VRAM with Q2; >0 = exact count)
  int req_b70_q1      = 0;  // env GLM53_B70_Q1_EXPS (-1 = fill remaining VRAM with Q1; >0 = exact count)
  int ram_q2_mode     = 0;  // Sprint 31A: env GLM53_RAM_Q2=1 -> store 6.00 MiB VNNI Q2 in M4 RAM SLRU (1,440 slots, 5x faster Metal!)
  int mtp_q2_mode     = 0;  // Sprint 31A: env GLM53_MTP_Q2=1 -> store 288 MTP experts in Q2 (1.69 GiB -> +864 MiB free B70 VRAM!)
  int hyb_placement   = 0;  // Sprint 31A: env GLM53_HYB_PLACEMENT=1 -> water-filling 11-DSA-RAM + 31-KDA-B70 placement!
  int hyb_dsa_b70     = 56; // Sprint 31A: env GLM53_HYB_DSA_B70 -> hot B70 experts per DSA layer before spilling to M4 RAM!
  int n_k3_experts    = 0;
  int n_q2_experts    = 0;
  int n_q1_experts    = 0;
  int b70_k3_end      = N_STAGE_B70;
  int b70_q2_end      = N_STAGE_B70;
  uint64_t b70_q2_off        = 0;
  uint64_t b70_q1_off        = 0;
  uint64_t b70_tr_pool_bytes = 0;
  uint64_t b70_q2_pool       = 0;
  uint64_t b70_q1_pool       = 0;
  uint64_t kv_lent_bytes     = 0;
  uint64_t kda_lent_bytes    = 0;
  int n_ram_slots     = 0;
  int max_ctx         = 131072;
  int pf_t_grp_max    = 98304;
  int mtp_k           = 4;
  uint64_t b70_sc_pool = 0;
  uint64_t b70_tr_pool = 0;
  std::vector<int> exp_b70_slot;   // [12096] -> B70 slot index or -1
  std::vector<int> b70_slot_gid;   // [total_b70_slots] -> global expert id or -1
  std::vector<uint8_t> b70_slot_ref; // [total_b70_slots] -> 2-bit CLOCK counter (0..3)
  int b70_core_end   = N_STAGE_B70;  // protected top-75% static-prior core (never evicted by dyn_promo!)
  int b70_clock_hand = N_STAGE_B70;
  int pf_lent_start  = -1;           // first lent tail slot during elastic T > 256 prefill (restored on release!)
  // Elastic 11-DSA KV (16K perm -> 128K lent) & Elastic 34-KDA S_pool (Slot 0 perm -> 4-slot lent on C>1)!
  int  perm_kv_ctx      = PERM_KV_CTX;
  int  kv_cap_ctx       = PERM_KV_CTX;
  int  kv_lent_needed   = 0;
  int  kda_lent_needed  = 0;
  bool kv_lent_active   = false;
  bool kda_multi_active = false;
  std::vector<std::pair<int, int>> pending_b70_restore; // (bsl, gid) queued for idle background restore
  size_t pending_b70_restore_pos = 0;
  struct PromoState {
    int gid = -1;
    int ram_slot = -1;
    int b70_slot = -1;
    size_t bytes_sent = 0;
  } promo;
  std::vector<uint8_t> promo_q2_vnni; // Sprint 34B: 6 MiB VNNI staging for T2 Column-Linear Q2 -> T1B B70 VNNI Q2!
  int   q2_adm_per_step = 8;          // Sprint 34B: dynamic T3/T2.5 -> T2 RAM Q2 working-set admissions per step!
  std::vector<uint64_t> router_tot_counts;
  std::vector<float> exp_freq;       // Decayed usage frequency score per expert [12,096] for dynamic tier scheduling!
  uint64_t freq_decay_toks = 0;
  float host_router_b[42][N_EXPERT] = {};
  struct PackedVramArena {
    B70Ctx *b70 = nullptr;
    struct Span { uint64_t va, vram, rem; };
    std::vector<Span> free_spans;
    uint64_t total_alloc = 0, total_used = 0;
    B70Buf alloc(uint64_t sz) {
      sz = (sz + 255ULL) & ~255ULL;
      // Best-fit across open 2 MiB slab tails -> ZERO discarded slack when large tensors arrive!
      int best = -1;
      for (int i = 0; i < (int)free_spans.size(); ++i) {
        if (free_spans[i].rem >= sz && (best < 0 || free_spans[i].rem < free_spans[best].rem))
          best = i;
      }
      if (best < 0) {
        constexpr uint64_t A = 2ULL << 20;
        uint64_t chunk = (std::max(sz, 4ULL << 20) + A - 1ULL) & ~(A - 1ULL);
        B70Buf b = b70_alloc(b70, chunk, 1, 1);
        if (!b.va) {
          fprintf(stderr, "glm53: PackedVramArena OOM (%llu bytes)!\n", (unsigned long long)chunk);
          exit(1);
        }
        best = (int)free_spans.size();
        free_spans.push_back({b.va, b.vram, b.size});
        total_alloc += b.size;
      }
      Span &sp = free_spans[best];
      B70Buf out{sp.va, sp.vram, sz};
      sp.va += sz; sp.vram += sz; sp.rem -= sz;
      if (sp.rem < 256ULL) free_spans.erase(free_spans.begin() + best);
      total_used += sz;
      return out;
    }
  } w_arena;

  // Decode & Prefill VRAM workspaces
  // Decode (M <= 8)
  uint64_t d_emb_in = 0;       // [C_CHUNK, 4096] BF16 (shared for decode & prefill!)
  uint64_t d_streams_f32 = 0;  // [8, 4, 4096] FP32
  uint64_t d_mhc_part = 0;     // [8, 64, 25] FP32
  uint64_t d_mhc_pre = 0;      // [C_CHUNK, 4] FP32
  uint64_t d_mhc_post = 0;     // [C_CHUNK, 4] FP32
  uint64_t d_mhc_comb = 0;     // [C_CHUNK, 16] FP32
  uint64_t d_mhc_sq = 0;       // [C_CHUNK] FP32
  uint64_t d_mhc_xf16 = 0;     // [C_CHUNK, 16384] FP16
  uint64_t d_mhc_mixp = 0;     // [8, C_CHUNK, 24] FP32
  uint64_t d_x_norm = 0;       // [C_CHUNK, 4096] FP16
  uint64_t d_y_tmp = 0;        // [C_CHUNK, 4096] FP32
  uint64_t d_y_shared = 0;     // [C_CHUNK, 4096] FP32
  uint64_t d_y_cold = 0;       // [8, 4096] FP32
  uint64_t d_xh_blk = 0;       // [C_CHUNK, 16384] FP16 (max K=16384)
  uint64_t d_part0 = 0;        // large split-K buffer: max(4 * C_CHUNK * 24576, 8 * 8 * 154880) floats -> 384 MiB?
                               // Keep compact! For C_CHUNK=1024, P=1 -> 1024*24576*4 = 96 MiB!
                               // For M<=8 lm_head P=8: 8*8*154880*4 = 38 MiB! -> 100 MiB covers EVERY projection!
  uint64_t d_part1 = 0;        // 50 MiB (for parallel up_proj of dense MLP FF=12288: 1024*12288*4 = 48 MiB!)
  uint64_t d_qkv_raw = 0;      // [C_CHUNK, 24576] FP32 (96 MiB)
  uint64_t d_qkv_conv = 0;     // [C_CHUNK, 24576] FP32 (96 MiB)
  uint64_t d_kda_fg = 0;       // [C_CHUNK, 8192] FP32 (32 MiB) -> f_raw / decay
  uint64_t d_kda_g = 0;        // [C_CHUNK, 8192] FP32 (32 MiB) -> g_raw
  uint64_t d_kda_ab = 0;       // [C_CHUNK, 128] FP32 -> f_a, g_a, b_raw, beta
  uint64_t d_kda_out = 0;      // [C_CHUNK, 8192] FP32 (32 MiB)
  uint64_t d_kda_of16 = 0;     // [C_CHUNK, 8192] FP16 (16 MiB)
  // DSA/MLA scratch (aliases KDA buffers where disjoint? No, separate clean buffers or explicit alias to save VRAM!)
  // Wait: KDA and DSA NEVER execute in the same layer -> alias d_qkv_raw / d_qkv_conv / d_kda_* cleanly!
  // Let's check sizes:
  //   d_qkv_raw  (96 MiB) -> aliases d_q_full_f16 (32 MiB) + d_q_abs (64 MiB)!
  //   d_qkv_conv (96 MiB) -> aliases d_o_lat (64 MiB) + d_o_heads_f16 (32 MiB)!
  //   d_kda_fg + d_kda_g + d_kda_out (96 MiB) -> aliases d_mla_scores (64 MiB) + d_mla_p (32 MiB)!
  //   Separate tiny DSA scratch (~20 MiB): d_q_lora_f32/f16, d_kv_raw, d_idx_q/k/g/w, d_idx_scores (16 MiB), d_sel_idx (1 MiB), d_nsel!
  uint64_t d_dsa_qlora_f32 = 0, d_dsa_qlora_f16 = 0, d_dsa_kv_raw = 0;
  uint64_t d_dsa_idx_q = 0, d_dsa_idx_k = 0, d_dsa_idx_g = 0, d_dsa_idx_w = 0;
  uint64_t d_dsa_idx_scores = 0, d_dsa_sel_idx = 0, d_dsa_nsel = 0, d_dsa_qpos = 0;
  // Router + MoE grouped scratch
  uint64_t d_rt_logits = 0, d_rt_top_id = 0, d_rt_top_w = 0, d_rt_next_id = 0, d_rt_next_w = 0;
  uint64_t d_moe_xh_gu = 0;  // [B70_GRP_BATCH, 2, 256, 64, 16] FP16 = 16 * 2 * 64 * 4096 * 2 = 16 MiB? Wait: 16*2*64*4096*2 = 16 MiB!
  uint64_t d_moe_part_gu = 0;// [B70_GRP_BATCH, 2, 1, 64, 2048] FP32 = 16 MiB (for decode M1/MB4 P=8: 32*2*8*4*2048*4 = 16 MiB!)
  uint64_t d_moe_xh_d = 0;   // [B70_GRP_BATCH, 128, 64, 16] FP16 = 4 MiB
  uint64_t d_moe_part_d = 0; // [B70_GRP_BATCH, 1, 64, 4096] FP32 = 16 MiB (for decode M1/MB4 P=4: 32*4*4*4096*4 = 8 MiB!)
  uint64_t d_moe_y_grp = 0;  // [B70_GRP_BATCH, 64, 4096] FP32 = 16 MiB
  uint64_t d_moe_meta = 0;   // 4 MiB VRAM buffer for large prefill CSR tables (act_tok, csr_off, csr_gt, grp_*)
  // LM head + MTP scratch
  uint64_t d_h_final_f16 = 0, d_h_final_f32 = 0; // [8, 4096]
  uint64_t d_logits = 0;     // [8, VOCAB] FP32 (4.73 MiB)
  uint64_t d_tk_s1_ids = 0, d_tk_s1_vals = 0, d_tk_s1_meta = 0;
  uint64_t d_tk_out_ids = 0, d_tk_out_vals = 0, d_tk_out_lse = 0;
  uint64_t d_b70_exp_slot = 0, d_dft_slots = 0, d_dft_ws = 0, d_dft_rt_log = 0, d_hyb_ren_ptrs = 0;
  bool     b70_exp_tbl_dirty = true;
  std::vector<uint32_t> draft_pf_stamp;
  uint32_t draft_pf_gen = 0;
  uint64_t d_mtp_prev_h = 0; // [8, 4096] FP32 (saved from Slot 0 main pass)
  uint64_t d_mtp_eh = 0;     // [8, 8192] FP16
  uint64_t d_mtp_res = 0;    // [8, 4096] FP32

  // Permanent small prefill workspace (T <= PF_SMALL_T = 2048, ~0.12 GiB -> zero B70 eviction on normal prompts!)
  uint64_t pf_small_streams_bf16 = 0, pf_small_x_norm = 0, pf_small_y_acc = 0, pf_small_q4 = 0;
  uint64_t pf_small_top_id = 0, pf_small_top_w = 0, pf_small_mhc_pre = 0, pf_small_mhc_post = 0, pf_small_mhc_comb = 0;

  // Active Layer-Major Prefill VRAM buffers (points to pf_small_* for T<=2048, or tail of elastic b70_tr_pool for T>2048!)
  uint64_t pf_streams_bf16 = 0; // [T_grp, 4, 4096] BF16
  uint64_t pf_x_norm = 0;       // [T_grp, 4096] FP16
  uint64_t pf_y_acc = 0;        // [T_grp, 4096] FP32
  uint64_t pf_q4 = 0;           // [T_grp, 2304] u8
  uint64_t pf_top_id = 0;       // [T_grp, 8] i32
  uint64_t pf_top_w = 0;        // [T_grp, 8] f32
  uint64_t pf_mhc_pre = 0;      // [T_grp, 4] f32
  uint64_t pf_mhc_post = 0;     // [T_grp, 4] f32
  uint64_t pf_mhc_comb = 0;     // [T_grp, 16] f32
  uint64_t pf_vnni_cache = 0;   // Sprint 13B: 256 MiB temporary per-layer Pre-VNNI FP16 cache (T>=16384)!

  // Per-slot state tracking
  struct SlotState {
    int pos = 0;
    int kv_base = 0;
    int mtp_pos = 0;
  } slots[MAX_SLOTS];
  int active_kv_stride = 131072; // max_ctx for C=1 Slot 0, max_ctx/4 for C>1!

  // Tuning knobs (env-configurable for rapid speed-climb sweeps!)
  int pf_b70_pct     = 75;    // max % of cold NVMe experts routed to B70 USB4 staging (BCS0 async ping-pong!)
  int pf_b70_min_t   = 4096;  // min T to enable analytic 3-engine balanced B70 USB4 cold staging
  int pf_amx_pct     = 30;    // Sprint 11D+18Q: 30% cold experts on 6-worker Apple M4 CPU BF16 SME (36% hurt wb70/endw +2.2s!)
  double pf_b70_ms_kt = 1.00; // Sprint 18I+J: direct-folded heavy VNNI (~1.00 ms/KT!)
  double pf_b70_usb_ms = 13.6; // calibrated true BCS0 H2D ms/expert (keeps M4 light -> peak libusb+NVMe!)
  double pf_m4_ms_kt  = 11.0; // Sprint 18J: calibrated M4 Metal+SME rate (avoids M4->libusb contention!)
  double pf_m4_ovh_ms = 1.5;  // per-expert M4 Metal/SME fixed overhead (tunable via GLM53_M4_OVH_MS)
  int pf_wave_b70_cap = 7;    // Sprint 18J: full ping-pong bank (7 slots) for flat layers like L3/L4!
  int pf_ram_b70_cap  = 7;    // Sprint 18J: single ping-pong bank (<=7) for ram_b70_e!
  int pf_penult_cap   = 1;    // Sprint 18J: scale penultimate wave B70 cap to partial final wave NVMe IO!
  int pf_io_sched     = 0;    // 0 = classic balanced B70/M4 + hard early_b70_cap (0 tail-wave B70!)
  int pf_idx_l2_mb    = 0;    // Sprint 18L2: 0 (full Xe2 occupancy; L2-cap regressed +0.88s!)
  int use_idx_u16     = 1;    // Sprint 18Q: 1 = monotonic uint16 FP16-order DSA indexer scores at MS=1024 (3.4-4.1x faster top512!)
  int use_mla_inplace = 1;    // Sprint 18L2: in-place FP16 MLA softmax (mla_p_f16 == mla_scores -> -2.22s attn!)
  int pf_mhc_p        = 32;   // Sprint 18A: split-K P for fused EsimdMhcBf16PreMixSq (32 -> 2048 thr, 100% B70 occ!)
  int pf_mhc_sub      = 1024; // L2-pinned mHC post+pre+coll sub-slice (env GLM53_MHC_SUB; 1024 default)
  int use_cpu_pack    = 1;    // Sprint 18G: 1 = 10-core M4 NEON pack_idx_to_q4 (eliminates 65ms AGXMetal wire stall!)
  int use_fused_mhc   = 1;    // Sprint 14C: 1 = fused EsimdMhcBf16PreMixSq (eliminates 550 GB d_mhc_xf16 VRAM roundtrip!)
  int esimd_vnni_lx   = 64;   // Sprint 18N: adaptive WG L1$ pinning for VNNI 32x32 GEMM (64>=8192, 32>=2048, 16<2048 -> 109 TF/s!)
  int esimd_kda_lx    = 16;   // Sprint 18O: lx=16 with .ca.ca + pipelined KdaDeltaPrefill4F16 (0.899ms, -0.27s!)
  int esimd_mla_lx    = 16;   // Sprint 18A/18N: workgroup L1$ pinning for MLA/F16Out16/mHC kernels!
  int b70_core_pct    = 75;   // Sprint 28A: Protected top-75% universal core (2,121 slots) + 707 dynamic adaptation slots!
  int q2_core_pct     = 15;   // Sprint 31C: Protected Q2 core % (15% -> 85% of B70 Q2 slots dynamically adapt to active domain!)
  int use_mla_val32   = 1;    // Sprint 14D: 1 = EsimdMlaValueQ8Dpas32x32 (2x less KV dequant/VNNI ALU + 1 scale/tok!)
  int use_mla_f16     = 0;    // Sprint 26E: 0 = rock-solid FP32 EsimdMlaScoreQ8Dpas64x16 (100% stable across 4K/6K/93.4K & best KL; opt-in via GLM53_MLA_F16=1)
  int use_kda_qkv_f16 = 1;    // Sprint 17B: 1 = FP16 d_qkv_raw on KDA prefill (-300 GB VRAM traffic!)
  int use_kda_fg_f16  = 1;    // Sprint 18F: 1 = FP16 f_b + g_b on KDA prefill (-200 GB VRAM traffic!)
  int use_kda_io_f16  = 1;    // Sprint 18F: 1 = FP16 Q/K/V/decay into EsimdKdaDeltaPrefill4F16 (-400 GB VRAM traffic, FP32 S!)
  int pf_mla_s        = 128;  // Sprint 18L2: 128 tok/slice -> full Xe2 latency-hiding occupancy for Q8 MLA!
  int pf_ram_b70     = 1;     // Sprint 11D: jointly stage heaviest RAM SLRU experts onto B70 via BCS0 during wave0 NVMe!
  int pf_overlap_d2h = 1;     // overlap pf_q4 D2H slices behind b70_attn chunks!
  int pf_bcs_d2h     = 1;     // Sprint 11A: 1 = hardware-concurrent BCS0 D2H (eliminates 5-way chunk splitting & 19K CCS0 PIPE_CONTROLs!)
  int pf_bcs_d2h_coal = 4;    // Sprint 18P: coalesce 4 chunks (9.0 MiB) per BCS0 D2H call (424 -> 470 MB/s!)
  int pf_bcs_d2h_lead = 4;    // Sprint 18P: keep 4 chunks (~26 ms) queued in CCS0 FIFO ahead of D2H (0 CCS0 starvation!)
  int pf_kda_fuse     = 1;    // 1 = optimal BCS0 D2H overlap granularity on KDA+MoE (fuse>=2 adds +24ms bcs_d2h!)
  int pf_dsa_fuse     = 1;    // 1 = optimal BCS0 D2H overlap granularity on DSA+MoE (fuse>=2 adds +29ms bcs_d2h!)
  int pf_overlap_h2d = 1;     // Sprint 11C: 1 = cross-layer BCS0-overlapped h2dq4 inside Layer L+1's b70_attn (saves ~7s!)
  int vnni_l2_mb     = 16;    // Sprint 11C: cap VNNI dequant N-slice to 16 MiB (<18 MiB B70 L2) when occupancy >= 2048 threads!
  int pf_use_x4      = 1;     // 0=never, 1=auto (T>=2048), 2=always xport4 over USB4
  int use_kda_pf8    = 0;     // 0 = fast proven 2.04 ms EsimdKdaDeltaPrefill4 (2D-LSC + dot4); EsimdKda8 hung!
  int use_kda_ch16   = 0;     // Sprint 15A: optional Chunk-16 WY/XMX KDA (exact 98.51% top1, +3.6s L2 S traffic; opt-in!)
  int use_dpas32nt2  = 0;     // 1 = EsimdDpasK{4,5}MB32NT2 (32x32 tile), 0 = MB64 (64x16 tile)
  int use_vnni_gemm  = 1;     // Sprint 10D: 1 = Two-Stage EXL3 Dequant -> Pre-VNNI FP16 + Pure XMX 32x32 GEMM (M>=128)!
  int use_vnni_direct = 1;    // Sprint 16: 1 = Fold suh*H128 + H128*svh one-shot into pf_vnni_cache -> direct 2D-LSC XMX GEMM (0 e_had, 0 e_red!)
  int use_moe_vnni   = 1;     // Sprint 11B: 1 = Two-Stage K3 Dequant ONCE + Pure XMX 32x32 GEMM for heavy B70 MoE experts!
  int use_moe_vnni_dir = 1;   // Sprint 18I: 1 = Direct-Folded Heavy VNNI MoE (fold suh/dsvh once -> 0 FWHT gather/accum!)
  int moe_vnni_min_r = 512;   // Min tokens R per B70 expert to switch from grouped MB64 to Two-Stage K3 VNNI (calibrated crossover ~564)!
  int use_shared_whole_t = 1; // Sprint 13A: 1 = Dequant Shared Expert ONCE -> Whole-T B=2048 VNNI on idle CCS0 || BCS0 ram_b70_e!
  int use_dense_pre_vnni = 1; // Sprint 13B: 1 = Dequant KDA/DSA EXL3 weights ONCE/layer into 256 MiB lent cache (eliminates 91x K=5 dequant!)
  int prof_attn      = 0;     // Sprint 13A: 1 = print 6-bucket attn breakdown on L0/L3/L4 for T>=16384 (GLM53_PROF_ATTN=1)
  bool prof_sub_active = false;
  double pa_kda_qkv = 0, pa_kda_fgb = 0, pa_kda_del = 0, pa_kda_op = 0;
  double pa_dsa_qkv = 0, pa_dsa_idx = 0, pa_dsa_mla = 0, pa_dsa_op = 0;
  // Pre-allocated O(1) CSR workspace for emit_b70_moe_grp_wave (ZERO heap allocs / ZERO unordered_map!)
  std::vector<uint32_t> csr_stamp;
  uint32_t csr_gen = 0;
  std::vector<int> csr_tok2k, csr_head, csr_cnt, csr_next, csr_gt_tmp, csr_act_tok, csr_off, csr_gt;
  int mtp_mode       = 6;     // Sprint 12B winner: bit1=raw_pre_final_norm, bit2=raw_pre_shared_norm (exact GLM-5 MTP!)
  int mtp_debug      = 0;     // print draft vs verify tokens for debugging
  int mtp_offload    = 0;     // Sprint 12E/F: 0 = B70-resident MTP (4.9 ms/call, 6.3x faster drafting!) + 880 RAM SLRU!
  int ngram_k        = 0;     // Sprint 26: 0 = prefer 100%-on-B70 self-spec + 128-slot free draft-time oracle prefetch!
  float ngram_mtp_conf = 0.20f; // Sprint 12C: min MTP prob to accept an N-gram token (0 = blind N-gram; >0 = MTP-verified N-gram!)
  int spec_scratch   = 1;     // Sprint 12C: 1 = load 1-off speculative row>=1 misses into nvme_ring[16..63] (chunk 7 -> 0 RamLruK3 eviction!)
  int ghost_admit    = 1;     // Sprint 14B: 1 = 2-hit W-TinyLFU ghost admission via chunk-7 scratch (+7.4-8.0% C=1, +4.3% C=4, 0 swap!)
  std::vector<uint8_t> ghost_hits;
  uint64_t ghost_decay_toks = 0;
  int split_miss_min = 8;     // Sprint 12H: exact sweet spot (full-QD on C=1 1..7 misses, 2/3:1/3 overlap on C=4 8..16 misses -> +20.9% C=4 & +13.2% C=1!)
  int promo_sync_fix = 1;     // Sprint 12F: 1 = overlap non-blocking BCS0 dyn_promo inside NVMe reads (0 ms exposed stall!)
  int dec_nvme_thr   = 4;     // Sprint 22: 4 threads = exact 2.32 GB/s peak F_NOCACHE=1 Apple Fabric SSD (nt=16 lost 3.5%!)
  int ubc_warm_n     = 400;   // Sprint 28A: Strictly-capped 400-slot Zero-Thrash Tier-2.5 UBC (3.52 GiB @ 20-31 GB/s, 0 swap!)
  int ubc_no_dup     = 1;     // Sprint 15B: 1 = route Tier-2.5 UBC hits 1-2 to chunk-7 scratch (zero RamLruK3 duplication!)
  int ubc_bypass_cold = 1;    // Sprint 25A: 1 = strict F_NOCACHE=1 for all non-Tier-2.5 cold experts (ZERO UBC LRU thrashing!)
  int align_nocache  = 1;     // Sprint 19: 1 = zero-copy 4 KiB-aligned F_NOCACHE=1 reads when bypassing UBC (+10.7% cold SSD speed!)
  float promo_hyst   = 1.35f; // Sprint 28A: balanced frequency hysteresis (fast multi-turn adaptation + zero 1-hit churn!)
  int mtp_ubc_warm   = 1;     // Sprint 12D: 1 = pre-warm all 288 MTP experts into clean macOS UBC at startup (~1.1 s -> 12x faster mtp_draft!)
  std::vector<uint8_t> exp_in_ubc_tier; // 1 ONLY for the <= ubc_warm_n experts currently admitted to Tier-2.5 UBC!
  std::vector<int>     ubc_ring;        // Bounded list (size <= ubc_warm_n) of Tier-2.5 UBC resident gids!
  int dyn_promo      = 1;     // dynamic exclusive CLOCK promotion from RAM SLRU -> B70 (protects top-75% universal prior!)
  int promo_min_hits = 4;     // Sprint 28A: >=4 weighted RAM SLRU hits before B70 promo (fast session convergence, +15% B70 hit!)
  int promo_init_ref = 3;     // Sprint 18K: initial CLOCK ref for newly promoted B70 slots (env GLM53_PROMO_REF, 0..3)
  int layer_prefetch = 1;     // Layer-Ahead Router Prefetch (L+1 router on L's x_norm -> async NVMe into nvme_ring!)
  int pf_ahead_max   = 1;     // surgical top-1 L+1 miss prefetch (proven +15.3% cold C=1 vs pf=2 on 2.23 GB/s SSD!)
  int pf_scale_m     = 0;     // keep surgical top-1 prefetch even at M>=3 (proven faster than pf=2 on 2.23 GB/s SSD!)
  float mtp_conf     = 0.85f; // Sprint 12C: NVMe-calibrated high-confidence adaptive MTP per-token prob threshold
  float mtp_cum_conf = 0.65f; // Sprint 12C: cumulative draft prob threshold
  float mtp_stoch_boost = 0.05f; // Sprint 15B: extra stochastic rejection threshold margin (prevents cold T=0.8 over-draft!)
  int use_rec_kda    = 1;     // pre-recorded static B70 batches for Dense/KDA/MTP ckpt!
  int use_rec_dsa    = 1;     // Sprint 37B: pre-recorded static B70 batches for all 11 DSA layers (pos<2048)!
  int decode_cache   = 1;     // Sprint 12H: 1 = F_NOCACHE=0 Tier-2.5 macOS UBC (33.1 GB/s clean UBC hits, 0 MiB swap!)
  int short_pf_cache_max = 0; // keep cold short prefill F_NOCACHE=1 -> prevents UBC pollution & keeps C4 TTFT ~23.6 s!
  int pf_defer_restore   = 1; // 1 = return token 0 immediately after giant prefill, restore tail B70 in idle slices!
  int pf_warm_ram_max    = 2048;  // Sprint 29B: seed top-4 hottest prompt domain experts/layer into RAM probation (0 extra SSD IO!)
  int pf_warm_per_layer  = 4;     // top-4/layer = <=168 slots into probation, never evicting proven hot experts!
  int promo_chunk_hi_mb  = 4; // hidden 4 MiB BCS0 dyn_promo chunk (~7 ms hidden behind NVMe misses; S10D cold A/B winner!)
  // Sprint 20+21+22 Decode Fast-Path & 100%-On-B70 Zero-USB Self-Speculative Decoding knobs (M_ver up to 16!)
  int kda_qkv_p          = 8; // M=1 KDA qkv_proj split-K (8 -> 3072 threads on B70, 13.1->7.8ms!)
  int self_spec_k        = 8;  // Sprint 27B: C=1 SSD-optimal self-spec horizon (0..31 for M_ver<=32!)
  int self_spec_mode     = 9;  // Sprint 27B: C=1 Adaptive-2 Hybrid MASK-8 (k<=1 T1+T2+Oracle MASK-8 + fused pack_rtl, k>=2 18ms B70 MASK-8!)
  float self_spec_conf   = 0.72f; // Sprint 27B: C=1 Per-token draft prob threshold across Cold/Warm/Code!
  float self_spec_cum    = 0.45f; // Sprint 27B: C=1 Cumulative drift-decayed draft prob threshold
  float self_spec_drift  = 0.92f; // Sprint 27B: Per-step drift decay factor (stops long low-acc tails!)
  float self_spec_k1_min = 0.80f; // Sprint 27B: C=1 Min k=0 prob to keep a K=1 (M=2) batch (avoids slow prose M=2!)
  // Sprint 28A: Dedicated C=2..4 Concurrent Self-Speculative knobs (zero-Metal B70 MASK-8 M2 -> 3.34+ tok/s C4!)
  int multi_spec_k       = 4;     // C=2..4 optimal horizon (keeps M_tot <= 20 -> high expert sharing, zero cold bloat!)
  int multi_spec_mode    = 2;     // 2 = 100%-on-B70 Zero-Metal MASK-8 (12.9s vs 21.7s Metal draft on C4 -> +19% faster!)
  float multi_spec_conf  = 0.78f; // C=2..4 per-token confidence gate
  float multi_spec_cum   = 0.58f; // C=2..4 cumulative drift-decayed confidence gate
  float multi_spec_k1_min = 0.88f;// C=2..4 K=1 guard
  // Sprint 29A: Zero-Stall Async-Fill Tiered Decode policy (Strata / moetier / qwen38-b70 nvme16 style!)
  //   0 = Exact top-8 stall on SSD miss (default until proven!)
  //   1 = B70 + M4 RAM MASK_DROP + async BgNvmeFiller (T3 -> T2 -> T1)
  //   2 = B70 + M4 RAM MASK_RENORM (cap = decode_renorm_cap) + async BgNvmeFiller
  //   3 = B70 + M4 RAM RESIDENT_TOP8 (MASK-8 over B70 u RAM) + async BgNvmeFiller
  //   4/5/6 = 4-Quarter Super-Recorded B70 RAW / RENORM / MASK-8 (M=1 ~18 ms/tok = 55 tok/s!) + async BgNvmeFiller
  int   decode_tier_policy = 0;
  float decode_renorm_cap  = 1.45f;
  int   decode_use_ubc     = 0;   // 0=off; 1=always use fast Tier-2.5 UBC hits; 2=use UBC hits only on starved rows!
  int   decode_min_res_k   = 0;   // 0 = pure zero-stall; >0 = stall ONLY if resident picks < min_res_k (middle KDA layers)
  int   decode_min_res_bnd = -1;  // Sprint 32B: -1=inherit min_res_k; 0..8=floor on sensitive boundary/DSA layers!
  float decode_min_res_w   = 0.0f;// Sprint 32B: weight-sum floor (out of 2.50) on middle KDA layers!
  float decode_min_res_wbnd = -1.0f; // Sprint 32B: <0=inherit min_res_w; weight-sum floor on boundary/DSA layers!
  int   bg_filler_mode     = -1;  // Sprint 32B: -1=auto (pause during min_res SSD reads!), 0=off, 1=always on!
  int   p2_skip_metal_k    = 0;   // Sprint 31E: in P2, drop RAM Metal picks for rows with >= p2_skip_metal_k B70 hits (0=off, 5/6=fast!)
  float p2_skip_metal_w    = 0.0f;// Sprint 33C: in P2, drop RAM Metal picks for rows with B70 weight sum >= p2_skip_metal_w (0=off, 1.35-1.65=fast!)
  int   zero_usb_z         = 0;   // Sprint 33A: env GLM53_ZERO_USB_Z=12..26 -> over-provisioned Z Zero-USB B70 + (42-Z) Hybrid layers!
  int      zero_usb_z_min_e   = 125; // Sprint 33C: min exact K=3 B70 experts per Zero-USB layer (125 -> 77-83% exact K=3, ZERO starvation!)
  int      minimax_all        = 0;   // Sprint 33C: env GLM53_MINIMAX_ALL=1 -> minimax equalize all 42 layers when zero_usb_z==0!
  int      adaptive_z_bias    = 0;   // Sprint 35B: env GLM53_ADAPTIVE_Z_BIAS=18 -> pre-concentrate top-K KDA layers in B70 WITHOUT static zero_usb_mask!
  int      sens_k3_min        = 0;   // Sprint 36C: env GLM53_SENS_K3_MIN=48 -> prioritize exact K=3 on 15 sensitive layers (ml<4 || is_dsa)!
  double   prof_met_sub       = 0.0, prof_met_b70b = 0.0, prof_met_wait = 0.0, prof_met_k3 = 0.0, prof_met_adm = 0.0;
  uint64_t prof_hyb_layers    = 0ULL, prof_rhb_hits = 0ULL;
  int   zero_usb_mode      = 1;   // Sprint 33A: live toggle (1=use zero_usb_mask, 0=force all-42 hybrid)
  int   z_b70_dm           = 1;   // Sprint 33A: Zero-USB layer B70 router mode (0=RAW, 1=RENORM 1.45x, 2=MASK8, 3=FLOOR6)
  int   decode_min_res_m0  = 0;   // Sprint 33A: 0=all M rows, 1=row 0 only (0 draft SSD!), 2=rows 0..1 full + rows 2+ 0.7x
  uint64_t zero_usb_mask   = 0ULL; // 42-bit mask of Zero-USB B70-only MoE layers (bit ml = layer 3+ml)
  float    adaptive_z_thresh = 0.0f; // Sprint 35A: Online Adaptive Zero-USB threshold (0=off, 0.64-0.82 -> locks warmed KDA layers!)
  float    adaptive_z_hyst   = 0.08f;
  float    layer_b70_ema[42] = {};
  int      layer_b70_steps[42] = {}; // Sprint 35C: Fast-converging initial mean (locks Adaptive-Z in ~0.5s after Token #1!)
  uint64_t adaptive_z_bias_mask = 0ULL; // Sprint 35C: Pre-biased KDA layers protected from cross-layer cannibalization!
  uint64_t adaptive_z_mask   = 0ULL; // Sprint 35A: Dynamically locked KDA layers (ml>=4 && !is_dsa) with live B70 hit >= adaptive_z_thresh!
  int      use_rec_hyb_b     = 1;    // Sprint 35A: Pre-recorded Batch B for low-renorm Hybrid layers (0.04ms doorbell vs 0.40ms USB!)
  int      moe_mb4_p         = 4;    // Sprint 37D: B70 routed MoE MB4 split-K (live A/B: P=4 fastest at 42.6ms/step, 179 GB/s!)
  int      sh_mb4_p          = 16;   // Sprint 37D: B70 shared MLP MB4 split-K (8 or 16)
  int   p3_fallback_ram    = 0;   // Sprint 29C: 0 = B70-only fallback in P3 (keep 100% true top-8 RAM hits, ZERO fallback experts to Metal!)
  int   use_par_mhc        = 1;   // Sprint 29D: 1 = 16x-parallel zero-SLM decode mHC finalize+collapse+norm (-8ms/step!)
  int self_spec_prefetch = 1;  // Overlapped M4 SSD oracle prefetch into dedicated Metal Chunk 5 ring!
  int self_spec_pf_batch = 32; // Sprint 24: Cancellable continuous draft drain (32 exps -> 100% SSD duty cycle, 0ms gap!)
  int oracle_verify_wave = 1;  // Sprint 26A: Max strict Queue-0 verify-time oracle prefetches/layer (0=draft-only, 1-2=zero-stall!)
  int oracle_hi_ml       = 4;  // Sprint 26A: Early layers (0..4) where k=0 single-hit draft routing is 95-100% exact!
  int s26_multi_wave     = 1;  // Sprint 26B: Immediate Overlap-1 ready oracle/pf + UBC-first 3-wave tail-hiding pipeline!

  // Lazily pre-recorded static B70 batches for Slot-0 decode (M = 1..32, save_replay = 0/1, prev_has_cold = 0/1, pf_mode = 0:none/1:next_pf/2:pack_rtl)
  B70Recorded rec_dense[MAX_DEC_M + 1][2] = {};
  B70Recorded rec_kda_a[N_LAYERS][MAX_DEC_M + 1][2][2][3] = {};
  B70Recorded rec_dsa_a[11][9][2][2][4] = {};                 // Sprint 37B: Pre-recorded DSA Batch A [di=0..10][M=1..8][sr][hc][bkt=256/512/1024/2048]!
  int         rec_dsa_kv_stride = 0;
  B70Recorded rec_mtp_m1[4] = {};                             // Sprint 37C: 1-USB-txn pre-recorded MTP Layer 45 [bkt=256/512/1024/2048]!
  int         rec_mtp_kv_stride = 0;
  B70Recorded rec_z_kda[N_LAYERS][9][2][2][4][3] = {};        // Sprint 33A+37C: Pre-recorded 1..3-layer chained Zero-USB KDA spans!
  B70Recorded rec_hyb_b[N_LAYERS][9] = {};                    // Sprint 35A: Pre-recorded Hybrid Batch B (shared + RAW B70 MoE!)
  B70Recorded rec_ckpt_save{};
  B70Recorded rec_ckpt_restore{};
  B70Recorded rec_ckpt_replay[MAX_DEC_M + 1] = {};
  B70Recorded rec_draft_kda_span[10][4] = {}; // 10 static 3-layer KDA MoE spans (L4..6 .. L40..42) x 4 draft modes
  B70Recorded rec_draft_tail[4] = {};         // L44 KDA MoE + LM head + Top32 + pack_draft_out_d2h (1,616 B!)
  B70Recorded rec_draft_q[4][4][4] = {};      // Sprint 25B: 4-quarter super-recorded ALL-45L draft [q=0..3][bucket=0..3][mode=0..3]!
  B70Recorded rec_draft_multi_dense[MAX_SLOTS + 1] = {};      // Sprint 26C: Pre-recorded C=2..4 Dense L0..2 draft!
  B70Recorded rec_draft_multi_kda[MAX_SLOTS + 1][10][4] = {}; // Sprint 26C: Pre-recorded C=2..4 10x 3L KDA MoE spans!
  B70Recorded rec_draft_multi_tail[MAX_SLOTS + 1][4] = {};    // Sprint 26C: Pre-recorded C=2..4 L44 + LM head + Top32!
  B70Recorded rec_p6_kda[9][2][10][4] = {};                   // Sprint 29C: Pre-recorded P6 M=1..8 [M][sr][di][dm] 3L KDA spans!
  B70Recorded rec_p6_tail[9][2][2][4] = {};                   // Sprint 29C: Pre-recorded P6 M=1..8 [M][sr][mtp][dm] L44+LM+pack!
  int         p6_promo_kb = 2048;                             // Sprint 35B: 2 MiB hidden BCS0 chunk (~3.6 ms -> 0.0ms wait behind 8ms MTP draft!)
  float       b70_hit_ema = 0.55f;                            // Sprint 31C: rolling EMA of B70 hit rate for P9 adaptive warmup -> cruise
  float       p9_thresh   = 0.78f;                            // Sprint 31C: B70 hit threshold to engage Zero-USB P5 cruise in P9
  bool        p9_cruising = false;
  uint64_t    rec_draft_multi_s_va = 0;

  Glm53Stats stats;

  // =========================================================================
  // Helpers: VRAM allocation & typed weight loading
  // =========================================================================
  B70Buf valloc(uint64_t sz, int large = 1) {
    sz = (sz + 255ULL) & ~255ULL;
    B70Buf b = b70_alloc(b70, sz, 1, large);
    if (!b.va) {
      fprintf(stderr, "glm53: b70_alloc(%llu bytes) FAILED!\n", (unsigned long long)sz);
      exit(1);
    }
    return b;
  }

  void read_named_raw(const std::string &name, std::vector<uint8_t> &out, uint32_t &dtype_out) {
    auto it = named.find(name);
    if (it == named.end()) {
      fprintf(stderr, "glm53: missing tensor '%s' in manifest!\n", name.c_str());
      exit(1);
    }
    const TensorLoc &tl = it->second;
    out.resize((size_t)tl.nbytes);
    read_file_exact(pf_shard_fds[tl.shard], out.data(), (size_t)tl.nbytes, tl.offset);
    dtype_out = tl.dtype;
  }

  B70Buf valloc_packed(uint64_t sz) {
    w_arena.b70 = b70;
    return w_arena.alloc(sz);
  }

  uint64_t upload_raw(const std::string &name, int large = 0) {
    (void)large;
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    B70Buf b = valloc_packed(raw.size());
    if (raw.size() >= 65536) {
      if (b70_h2d_fast(b70, b.va, raw.data(), raw.size()) != 0) { fprintf(stderr, "glm53: h2d failed %s\n", name.c_str()); exit(1); }
    } else {
      if (b70_vwrite(b70, b.vram, raw.data(), raw.size()) != 0) { fprintf(stderr, "glm53: vwrite failed %s\n", name.c_str()); exit(1); }
    }
    return b.va;
  }

  uint64_t upload_as_f16(const std::string &name, int large = 0) {
    (void)large;
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    std::vector<uint16_t> out;
    if (dt == 0) { // F16
      out.resize(raw.size() / 2);
      memcpy(out.data(), raw.data(), raw.size());
    } else if (dt == 1) { // BF16 -> F16
      size_t n = raw.size() / 2;
      out.resize(n);
      const uint16_t *src = (const uint16_t *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_fp16(bf16_to_f32(src[i]));
    } else if (dt == 2) { // F32 -> F16
      size_t n = raw.size() / 4;
      out.resize(n);
      const float *src = (const float *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_fp16(src[i]);
    } else {
      fprintf(stderr, "glm53: upload_as_f16 unsupported dtype %u for %s\n", dt, name.c_str());
      exit(1);
    }
    size_t nb = out.size() * 2;
    B70Buf b = valloc_packed(nb);
    if (nb >= 65536) b70_h2d_fast(b70, b.va, out.data(), nb);
    else             b70_vwrite(b70, b.vram, out.data(), nb);
    return b.va;
  }

  uint64_t upload_as_bf16(const std::string &name) {
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    std::vector<uint16_t> out;
    if (dt == 1) {
      out.resize(raw.size() / 2);
      memcpy(out.data(), raw.data(), raw.size());
    } else if (dt == 0) {
      size_t n = raw.size() / 2; out.resize(n);
      const uint16_t *src = (const uint16_t *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(fp16_to_f32(src[i]));
    } else if (dt == 2) {
      size_t n = raw.size() / 4; out.resize(n);
      const float *src = (const float *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(src[i]);
    } else {
      fprintf(stderr, "glm53: upload_as_bf16 bad dtype %u for %s\n", dt, name.c_str()); exit(1);
    }
    size_t nb = out.size() * 2;
    B70Buf b = valloc_packed(nb);
    if (nb >= 65536) b70_h2d_fast(b70, b.va, out.data(), nb);
    else             b70_vwrite(b70, b.vram, out.data(), nb);
    return b.va;
  }

  uint64_t upload_as_f32(const std::string &name, float *host_copy = nullptr, size_t host_n = 0) {
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    std::vector<float> out;
    if (dt == 2) {
      out.resize(raw.size() / 4);
      memcpy(out.data(), raw.data(), raw.size());
    } else if (dt == 1) {
      size_t n = raw.size() / 2; out.resize(n);
      const uint16_t *src = (const uint16_t *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    } else if (dt == 0) {
      size_t n = raw.size() / 2; out.resize(n);
      const uint16_t *src = (const uint16_t *)raw.data();
      for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
    } else {
      fprintf(stderr, "glm53: upload_as_f32 bad dtype %u for %s\n", dt, name.c_str()); exit(1);
    }
    if (host_copy && host_n > 0) memcpy(host_copy, out.data(), std::min(host_n, out.size()) * sizeof(float));
    size_t nb = out.size() * 4;
    B70Buf b = valloc_packed(nb);
    if (nb >= 65536) b70_h2d_fast(b70, b.va, out.data(), nb);
    else             b70_vwrite(b70, b.vram, out.data(), nb);
    return b.va;
  }

  Exl3MatVA load_exl3(const std::string &pfx, int K_dim, int N_dim, int bits) {
    Exl3MatVA m;
    m.K_dim = K_dim; m.N_dim = N_dim; m.bits = bits;
    m.trellis = upload_raw(pfx + ".trellis", 1);
    m.suh     = upload_raw(pfx + ".suh", 0);
    m.svh     = upload_raw(pfx + ".svh", 0);
    return m;
  }

  // Load kv_b_proj [32768, 512] -> split per head h=0..63 into W_uk_T[64, 512, 256] FP16 and W_uv[64, 256, 512] FP16!
  void load_kv_b_split(const std::string &name, uint64_t &uk_T_va, uint64_t &uv_va) {
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    std::vector<uint16_t> f16(32768ULL * 512ULL);
    if (dt == 0) {
      memcpy(f16.data(), raw.data(), f16.size() * 2);
    } else if (dt == 1) {
      const uint16_t *src = (const uint16_t *)raw.data();
      for (size_t i = 0; i < f16.size(); ++i) f16[i] = f32_to_fp16(bf16_to_f32(src[i]));
    } else {
      fprintf(stderr, "glm53: unexpected kv_b_proj dtype %u\n", dt); exit(1);
    }
    std::vector<uint16_t> uk_T(64ULL * 512ULL * 256ULL);
    std::vector<uint16_t> uv(64ULL * 256ULL * 512ULL);
    for (int h = 0; h < 64; ++h) {
      const uint16_t *hk = f16.data() + ((size_t)h * 512ULL + 0ULL) * 512ULL;   // [256, 512]
      const uint16_t *hv = f16.data() + ((size_t)h * 512ULL + 256ULL) * 512ULL; // [256, 512]
      uint16_t *dst_uk = uk_T.data() + (size_t)h * (512ULL * 256ULL);
      for (int r = 0; r < 256; ++r)
        for (int c = 0; c < 512; ++c)
          dst_uk[(size_t)c * 256ULL + (size_t)r] = hk[(size_t)r * 512ULL + (size_t)c];
      memcpy(uv.data() + (size_t)h * (256ULL * 512ULL), hv, 256ULL * 512ULL * 2ULL);
    }
    B70Buf b_uk = valloc_packed(uk_T.size() * 2);
    B70Buf b_uv = valloc_packed(uv.size() * 2);
    b70_h2d_fast(b70, b_uk.va, uk_T.data(), uk_T.size() * 2);
    b70_h2d_fast(b70, b_uv.va, uv.data(),   uv.size() * 2);
    uk_T_va = b_uk.va;
    uv_va   = b_uv.va;
  }

  void read_expert_trellis(int exp_idx, void *dst_9mib, bool use_decode_fd) const {
    const ExpertDesc &ed = experts[(size_t)exp_idx];
    const auto &fds = use_decode_fd ? decode_shard_fds : pf_shard_fds;
    if (ed.tr_contig) {
      read_file_exact(fds[ed.tr_sid[0]], dst_9mib, TR_SLOT_BYTES, ed.tr_off[0]);
    } else {
      uint8_t *p = (uint8_t *)dst_9mib;
      for (int j = 0; j < 3; ++j)
        read_file_exact(fds[ed.tr_sid[j]], p + (size_t)j * TR_PROJ_BYTES, TR_PROJ_BYTES, ed.tr_off[j]);
    }
  }

  void enqueue_expert_trellis_reqs(int exp_idx, void *dst_9mib, bool use_decode_fd, std::vector<NvmeReq> &reqs) const {
    const ExpertDesc &ed = experts[(size_t)exp_idx];
    const auto &fds = use_decode_fd ? decode_shard_fds : pf_shard_fds;
    if (ed.tr_contig) {
      reqs.push_back({fds[ed.tr_sid[0]], ed.tr_off[0], dst_9mib, TR_SLOT_BYTES});
    } else {
      uint8_t *p = (uint8_t *)dst_9mib;
      for (int j = 0; j < 3; ++j)
        reqs.push_back({fds[ed.tr_sid[j]], ed.tr_off[j], p + (size_t)j * TR_PROJ_BYTES, TR_PROJ_BYTES});
    }
  }

  // Sprint 25A: Strictly-capped frequency-gated Tier-2.5 macOS UBC admission (ZERO LRU thrashing, 0.00 MiB swap!)
  void ubc_admit(int gid) {
    if (ubc_warm_n <= 0 || gid < 0 || gid >= N_MAIN_EXP) return;
    if (exp_in_ubc_tier[(size_t)gid]) return;
    if (exp_b70_slot[(size_t)gid] >= 0 || lru.contains(gid) >= 0) return;
    if ((int)ubc_ring.size() < ubc_warm_n) {
      ubc_ring.push_back(gid);
      exp_in_ubc_tier[(size_t)gid] = 1;
      return;
    }
    int v_idx = -1;
    float v_freq = 1e30f;
    for (int i = 0; i < (int)ubc_ring.size(); ++i) {
      int eg = ubc_ring[(size_t)i];
      if (eg < 0 || eg >= N_MAIN_EXP || exp_b70_slot[(size_t)eg] >= 0 || lru.contains(eg) >= 0) {
        v_idx = i; v_freq = -1.0f; break;
      }
      if (exp_freq[(size_t)eg] < v_freq) { v_freq = exp_freq[(size_t)eg]; v_idx = i; }
    }
    if (v_idx >= 0 && (v_freq < 0.0f || exp_freq[(size_t)gid] > v_freq * 1.05f)) {
      int old_g = ubc_ring[(size_t)v_idx];
      if (old_g >= 0 && old_g < N_MAIN_EXP) exp_in_ubc_tier[(size_t)old_g] = 0;
      ubc_ring[(size_t)v_idx] = gid;
      exp_in_ubc_tier[(size_t)gid] = 1;
    }
  }

  // Zero-copy 4 KiB-aligned F_NOCACHE=1 + asymmetric split enqueue for decode slots of stride TR_SLOT_STRIDE (+16 KiB pad)!
  // Returns true if routed through cached UBC fd (Tier 2.5), false if direct F_NOCACHE=1 SSD (Tier 3)!
  bool enqueue_expert_trellis_decode(int exp_idx, uint8_t *slot_base, uint32_t &out_skew,
                                     std::vector<NvmeReq> &reqs, bool force_nocache = false, int req_tag = -1) const {
    const ExpertDesc &ed = experts[(size_t)exp_idx];
    bool use_ubc = (!force_nocache && decode_cache != 0 &&
                    (!ubc_bypass_cold || (exp_idx < N_MAIN_EXP && exp_in_ubc_tier[(size_t)exp_idx] != 0)));
    const auto &fds = use_ubc ? decode_shard_fds : pf_shard_fds;
    const int sp = use_ubc ? std::clamp(ubc_split, 1, 8) : std::clamp(nvme_split, 1, 9);
    if (ed.tr_contig) {
      if (!use_ubc && align_nocache && (ed.tr_off[0] & 3ULL) == 0ULL) {
        uint64_t aoff = ed.tr_off[0] & ~4095ULL;
        uint32_t sk   = (uint32_t)(ed.tr_off[0] - aoff);
        size_t   alen = (size_t)((sk + TR_SLOT_BYTES + 4095ULL) & ~4095ULL);
        if (alen <= TR_SLOT_STRIDE && aoff + (uint64_t)alen <= shard_sizes[ed.tr_sid[0]]) {
          out_skew = sk;
          if (sp <= 1) {
            reqs.push_back({fds[ed.tr_sid[0]], aoff, slot_base, alen, req_tag});
          } else {
            size_t ch = ((alen / (size_t)sp) + 4095ULL) & ~4095ULL;
            for (int s = 0; s < sp; ++s) {
              size_t o = (size_t)s * ch;
              if (o >= alen) break;
              size_t l = std::min(ch, alen - o);
              reqs.push_back({fds[ed.tr_sid[0]], aoff + (uint64_t)o, slot_base + o, l, req_tag});
            }
          }
          return false;
        }
      }
      out_skew = 0u;
      if (sp <= 1) {
        reqs.push_back({fds[ed.tr_sid[0]], ed.tr_off[0], slot_base, TR_SLOT_BYTES, req_tag});
      } else {
        size_t ch = ((TR_SLOT_BYTES / (size_t)sp) + 4095ULL) & ~4095ULL;
        for (int s = 0; s < sp; ++s) {
          size_t o = (size_t)s * ch;
          if (o >= TR_SLOT_BYTES) break;
          size_t l = std::min(ch, TR_SLOT_BYTES - o);
          reqs.push_back({fds[ed.tr_sid[0]], ed.tr_off[0] + (uint64_t)o, slot_base + o, l, req_tag});
        }
      }
      return use_ubc;
    } else {
      out_skew = 0u;
      for (int j = 0; j < 3; ++j)
        reqs.push_back({fds[ed.tr_sid[j]], ed.tr_off[j], slot_base + (size_t)j * TR_PROJ_BYTES, TR_PROJ_BYTES, req_tag});
      return use_ubc;
    }
  }

  void read_expert_scales(int exp_idx, uint16_t *dst_18432) const {
    const ExpertDesc &ed = experts[(size_t)exp_idx];
    uint8_t *p = (uint8_t *)dst_18432;
    for (int j = 0; j < 6; ++j)
      read_file_exact(pf_shard_fds[ed.sc_sid[j]], p + SC_PART_OFF[j], (size_t)SC_PART_BYTES[j], ed.sc_off[j]);
  }

  B70Kernel *need_k(const char *nm) {
    auto it = K.find(nm);
    if (it == K.end()) { fprintf(stderr, "glm53: missing kernel '%s' in manifest!\n", nm); exit(1); }
    return &it->second;
  }

  // =========================================================================
  // Initialization
  // =========================================================================
  bool init(const char *manifest_path, const char *libusb_path,
            int req_b70_experts, int req_ram_slots, int req_max_ctx)
  {
    double t0 = now_ms();
    max_ctx = (req_max_ctx > 0) ? ((req_max_ctx + 3) & ~3) : 131072;
    active_kv_stride = max_ctx;

    if (const char *s = getenv("GLM53_PF_TGRP"))      pf_t_grp_max   = std::clamp(atoi(s), 4096, max_ctx);
    else                                              pf_t_grp_max   = std::min(max_ctx, 98304);
    if (const char *s = getenv("GLM53_PF_B70_PCT"))   pf_b70_pct     = std::clamp(atoi(s), 0, 80);
    if (const char *s = getenv("GLM53_PF_B70_MIN_T")) pf_b70_min_t   = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_PF_AMX_PCT"))   pf_amx_pct     = std::clamp(atoi(s), 0, 80);
    if (const char *s = getenv("GLM53_B70_MS_KT"))    pf_b70_ms_kt   = std::max(0.2, atof(s));
    if (const char *s = getenv("GLM53_B70_USB_MS"))   pf_b70_usb_ms  = std::max(2.0, atof(s));
    if (const char *s = getenv("GLM53_M4_MS_KT"))     pf_m4_ms_kt    = std::max(1.0, atof(s));
    if (const char *s = getenv("GLM53_M4_OVH_MS"))    pf_m4_ovh_ms   = std::max(0.0, atof(s));
    if (const char *s = getenv("GLM53_WAVE_B70_CAP")) pf_wave_b70_cap = std::clamp(atoi(s), 0, N_STAGE_BANK);
    if (const char *s = getenv("GLM53_RAM_B70_CAP"))  pf_ram_b70_cap  = std::clamp(atoi(s), 0, N_STAGE_BANK);
    if (const char *s = getenv("GLM53_PENULT_CAP"))   pf_penult_cap   = atoi(s);
    if (const char *s = getenv("GLM53_IO_SCHED"))     pf_io_sched     = atoi(s);
    if (const char *s = getenv("GLM53_IDX_L2_MB"))    pf_idx_l2_mb    = std::clamp(atoi(s), 0, 64);
    if (const char *s = getenv("GLM53_IDX_U16"))      use_idx_u16     = atoi(s);
    if (const char *s = getenv("GLM53_MLA_INPLACE"))  use_mla_inplace = atoi(s);
    if (const char *s = getenv("GLM53_MHC_P"))        pf_mhc_p       = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_MHC_SUB"))      pf_mhc_sub     = std::clamp(atoi(s), 128, C_CHUNK);
    if (const char *s = getenv("GLM53_CPU_PACK"))     use_cpu_pack   = atoi(s);
    if (const char *s = getenv("GLM53_FUSED_MHC"))    use_fused_mhc  = atoi(s);
    if (const char *s = getenv("GLM53_VNNI_LX"))      esimd_vnni_lx  = std::clamp(atoi(s), 1, 64);
    if (const char *s = getenv("GLM53_KDA_LX"))       esimd_kda_lx   = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_MLA_LX"))       esimd_mla_lx   = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_B70_CORE_PCT")) b70_core_pct   = std::clamp(atoi(s), 0, 95);
    if (const char *s = getenv("GLM53_Q2_CORE_PCT"))  q2_core_pct    = std::clamp(atoi(s), 0, 95);
    if (const char *s = getenv("GLM53_MLA_VAL32"))    use_mla_val32  = atoi(s);
    if (const char *s = getenv("GLM53_MLA_F16"))      use_mla_f16    = atoi(s);
    if (const char *s = getenv("GLM53_KDA_QKV_F16"))  use_kda_qkv_f16 = atoi(s);
    if (const char *s = getenv("GLM53_KDA_FG_F16"))   use_kda_fg_f16  = atoi(s);
    if (const char *s = getenv("GLM53_KDA_IO_F16"))   use_kda_io_f16  = atoi(s);
    if (const char *s = getenv("GLM53_MLA_S"))        pf_mla_s       = std::clamp(atoi(s), 16, 128);
    if (const char *s = getenv("GLM53_PF_OVERLAP_D2H")) pf_overlap_d2h = atoi(s);
    if (const char *s = getenv("GLM53_BCS_D2H"))      pf_bcs_d2h     = atoi(s);
    if (const char *s = getenv("GLM53_D2H_COAL"))     pf_bcs_d2h_coal = std::max(1, atoi(s));
    if (const char *s = getenv("GLM53_D2H_LEAD"))     pf_bcs_d2h_lead = std::max(1, atoi(s));
    if (const char *s = getenv("GLM53_PF_KDA_FUSE"))  pf_kda_fuse     = std::clamp(atoi(s), 1, 4);
    if (const char *s = getenv("GLM53_PF_DSA_FUSE"))  pf_dsa_fuse     = std::clamp(atoi(s), 1, 4);
    if (const char *s = getenv("GLM53_PF_OV_H2D"))    pf_overlap_h2d = atoi(s);
    if (const char *s = getenv("GLM53_PF_RAM_B70"))   pf_ram_b70     = atoi(s);
    if (const char *s = getenv("GLM53_VNNI_L2_MB"))   vnni_l2_mb     = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_PF_X4"))        pf_use_x4      = atoi(s);
    if (const char *s = getenv("GLM53_KDA_PF8"))      use_kda_pf8    = atoi(s);
    if (const char *s = getenv("GLM53_KDA_CHUNK16"))  use_kda_ch16   = atoi(s);
    if (const char *s = getenv("GLM53_DPAS32NT2"))    use_dpas32nt2  = atoi(s);
    if (const char *s = getenv("GLM53_VNNI_GEMM"))    use_vnni_gemm  = atoi(s);
    if (const char *s = getenv("GLM53_VNNI_DIRECT"))  use_vnni_direct = atoi(s);
    if (const char *s = getenv("GLM53_MOE_VNNI"))     use_moe_vnni   = atoi(s);
    if (const char *s = getenv("GLM53_MOE_VNNI_DIR")) use_moe_vnni_dir = atoi(s);
    if (const char *s = getenv("GLM53_MOE_VNNI_MIN_R")) moe_vnni_min_r = std::max(32, atoi(s));
    if (const char *s = getenv("GLM53_SHARED_WHOLE_T")) use_shared_whole_t = atoi(s);
    if (const char *s = getenv("GLM53_DENSE_PRE_VNNI")) use_dense_pre_vnni = atoi(s);
    if (const char *s = getenv("GLM53_PROF_ATTN"))      prof_attn      = atoi(s);
    if (const char *s = getenv("GLM53_MTP_MODE"))      mtp_mode       = atoi(s);
    if (const char *s = getenv("GLM53_MTP_DEBUG"))     mtp_debug      = atoi(s);
    if (const char *s = getenv("GLM53_MTP_OFFLOAD"))   mtp_offload    = atoi(s);
    if (const char *s = getenv("GLM53_MTP_RAM_SLOTS")) mtp_ram_slots  = std::clamp(atoi(s), 16, 256);
    if (const char *s = getenv("GLM53_NGRAM_K"))       ngram_k        = std::clamp(atoi(s), 0, 15);
    if (const char *s = getenv("GLM53_NGRAM_MTP_CONF")) ngram_mtp_conf = (float)atof(s);
    if (const char *s = getenv("GLM53_SPEC_SCRATCH"))  spec_scratch   = atoi(s);
    if (const char *s = getenv("GLM53_GHOST_ADMIT"))   ghost_admit    = atoi(s);
    if (const char *s = getenv("GLM53_SPLIT_MISS_MIN")) split_miss_min = std::clamp(atoi(s), 2, 64);
    if (const char *s = getenv("GLM53_PROMO_FIX"))     promo_sync_fix = atoi(s);
    if (const char *s = getenv("GLM53_DEC_NVME_THR"))  dec_nvme_thr   = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_UBC_WARM_N"))    ubc_warm_n     = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_UBC_NO_DUP"))    ubc_no_dup     = atoi(s);
    if (const char *s = getenv("GLM53_UBC_BYPASS_COLD")) ubc_bypass_cold = atoi(s);
    if (const char *s = getenv("GLM53_ALIGN_NOCACHE")) align_nocache  = atoi(s);
    if (const char *s = getenv("GLM53_PROMO_HYST"))    promo_hyst     = std::max(1.0f, (float)atof(s));
    if (const char *s = getenv("GLM53_MTP_UBC_WARM"))  mtp_ubc_warm   = atoi(s);
    if (const char *s = getenv("GLM53_DYN_PROMO"))     dyn_promo      = atoi(s);
    if (const char *s = getenv("GLM53_PROMO_HITS"))     promo_min_hits = std::max(1, atoi(s));
    if (const char *s = getenv("GLM53_PROMO_REF"))      promo_init_ref = std::clamp(atoi(s), 0, 3);
    if (const char *s = getenv("GLM53_LAYER_PREFETCH")) layer_prefetch = atoi(s);
    if (const char *s = getenv("GLM53_PF_AHEAD_MAX"))   pf_ahead_max   = std::clamp(atoi(s), 0, 16);
    if (const char *s = getenv("GLM53_PF_SCALE_M"))     pf_scale_m     = atoi(s);
    if (const char *s = getenv("GLM53_MTP_CONF"))       mtp_conf       = (float)atof(s);
    if (const char *s = getenv("GLM53_MTP_CUM_CONF"))   mtp_cum_conf   = (float)atof(s);
    if (const char *s = getenv("GLM53_MTP_STOCH_BOOST")) mtp_stoch_boost = (float)atof(s);
    if (const char *s = getenv("GLM53_REC_KDA"))        use_rec_kda    = atoi(s);
    if (const char *s = getenv("GLM53_REC_DSA"))        use_rec_dsa    = atoi(s);
    if (const char *s = getenv("GLM53_DECODE_CACHE"))   decode_cache   = atoi(s);
    if (const char *s = getenv("GLM53_SHORT_PF_CACHE")) short_pf_cache_max = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_DEFER_RESTORE"))  pf_defer_restore   = atoi(s);
    if (const char *s = getenv("GLM53_PF_WARM_RAM"))    pf_warm_ram_max    = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_PF_WARM_PER_L"))  pf_warm_per_layer  = std::clamp(atoi(s), 0, 16);
    if (const char *s = getenv("GLM53_PROMO_CHUNK_MB")) promo_chunk_hi_mb  = std::clamp(atoi(s), 1, 9);
    if (const char *s = getenv("GLM53_KDA_QKV_P"))      kda_qkv_p          = std::clamp(atoi(s), 1, 16);
    if (const char *s = getenv("GLM53_SELF_SPEC_K"))    self_spec_k        = std::clamp(atoi(s), 0, MAX_DEC_M - 1);
    if (const char *s = getenv("GLM53_SELF_SPEC_MODE")) self_spec_mode     = std::clamp(atoi(s), 0, 9);
    if (const char *s = getenv("GLM53_SELF_SPEC_CONF")) self_spec_conf     = (float)atof(s);
    if (const char *s = getenv("GLM53_SELF_SPEC_CUM"))  self_spec_cum      = (float)atof(s);
    if (const char *s = getenv("GLM53_MULTI_SPEC_K"))   multi_spec_k       = std::clamp(atoi(s), 0, MAX_DEC_M - 1);
    if (const char *s = getenv("GLM53_MULTI_SPEC_MODE")) multi_spec_mode   = std::clamp(atoi(s), 0, 9);
    if (const char *s = getenv("GLM53_MULTI_SPEC_CONF")) multi_spec_conf   = (float)atof(s);
    if (const char *s = getenv("GLM53_MULTI_SPEC_CUM"))  multi_spec_cum    = (float)atof(s);
    if (const char *s = getenv("GLM53_MULTI_SPEC_K1"))   multi_spec_k1_min = (float)atof(s);
    if (const char *s = getenv("GLM53_DECODE_TIER_POLICY")) decode_tier_policy = std::clamp(atoi(s), 0, 9);
    if (const char *s = getenv("GLM53_P9_THRESH"))          p9_thresh          = std::clamp((float)atof(s), 0.50f, 0.96f);
    if (const char *s = getenv("GLM53_B70_K3_EXPS"))        req_b70_k3         = atoi(s);
    if (const char *s = getenv("GLM53_B70_Q2_EXPS"))        req_b70_q2         = atoi(s);
    if (const char *s = getenv("GLM53_B70_Q1_EXPS"))        req_b70_q1         = atoi(s);
    if (const char *s = getenv("GLM53_RAM_Q2"))             ram_q2_mode        = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_MTP_Q2"))             mtp_q2_mode        = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_HYB_PLACEMENT"))      hyb_placement      = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_HYB_DSA_B70"))        hyb_dsa_b70        = std::clamp(atoi(s), 16, 200);
    if (const char *s = getenv("GLM53_P6_PROMO_KB"))        p6_promo_kb        = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_P3_FALLBACK_RAM"))    p3_fallback_ram    = atoi(s);
    if (const char *s = getenv("GLM53_PAR_MHC"))            use_par_mhc        = atoi(s);
    if (decode_tier_policy > 0) {
      // Sprint 29C: In zero-stall modes (P1..P6), verify is cheap on B70/Metal -> default MTP/N-gram confidence gates to 0.0 unless explicitly overridden!
      if (!getenv("GLM53_MTP_CONF"))       mtp_conf       = 0.0f;
      if (!getenv("GLM53_MTP_CUM_CONF"))   mtp_cum_conf   = 0.0f;
      if (!getenv("GLM53_NGRAM_MTP_CONF")) ngram_mtp_conf = 0.0f;
    }
    if (const char *s = getenv("GLM53_DECODE_RENORM_CAP"))  decode_renorm_cap  = std::clamp((float)atof(s), 1.0f, 3.0f);
    if (const char *s = getenv("GLM53_DECODE_USE_UBC"))     decode_use_ubc     = std::clamp(atoi(s), 0, 2);
    if (const char *s = getenv("GLM53_DECODE_MIN_RES_K"))   decode_min_res_k   = std::clamp(atoi(s), 0, 8);
    if (const char *s = getenv("GLM53_DECODE_MIN_RES_BND")) decode_min_res_bnd = std::clamp(atoi(s), -1, 8);
    if (const char *s = getenv("GLM53_DECODE_MIN_RES_W"))   decode_min_res_w   = std::clamp((float)atof(s), 0.0f, 2.5f);
    if (const char *s = getenv("GLM53_DECODE_MIN_RES_WBND")) decode_min_res_wbnd = std::clamp((float)atof(s), -1.0f, 2.5f);
    if (const char *s = getenv("GLM53_BG_FILLER_MODE"))     bg_filler_mode     = std::clamp(atoi(s), -1, 1);
    if (const char *s = getenv("GLM53_P2_SKIP_METAL_K"))    p2_skip_metal_k    = std::clamp(atoi(s), 0, 8);
    if (const char *s = getenv("GLM53_P2_SKIP_METAL_W"))    p2_skip_metal_w    = std::clamp((float)atof(s), 0.0f, 2.5f);
    if (const char *s = getenv("GLM53_ZERO_USB_Z"))         zero_usb_z         = std::clamp(atoi(s), 0, 32);
    if (const char *s = getenv("GLM53_ZERO_USB_Z_MIN_E"))   zero_usb_z_min_e   = std::clamp(atoi(s), 0, 220);
    if (const char *s = getenv("GLM53_MINIMAX_ALL"))        minimax_all        = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_ADAPTIVE_Z_BIAS"))    adaptive_z_bias    = std::clamp(atoi(s), 0, 28);
    if (const char *s = getenv("GLM53_SENS_K3_MIN"))        sens_k3_min        = std::clamp(atoi(s), 0, 128);
    if (const char *s = getenv("GLM53_Q2_ADM_PER_STEP"))    q2_adm_per_step    = std::clamp(atoi(s), 0, 32);
    if (const char *s = getenv("GLM53_ADAPTIVE_Z_THRESH"))  adaptive_z_thresh  = std::clamp((float)atof(s), 0.0f, 0.98f);
    if (const char *s = getenv("GLM53_ADAPTIVE_Z_HYST"))    adaptive_z_hyst    = std::clamp((float)atof(s), 0.02f, 0.30f);
    if (const char *s = getenv("GLM53_REC_HYB_B"))          use_rec_hyb_b      = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_MOE_MB4_P"))          moe_mb4_p          = std::clamp(atoi(s), 1, 4);
    if (const char *s = getenv("GLM53_SH_MB4_P"))           sh_mb4_p           = std::clamp(atoi(s), 4, 16);
    for (int ml = 0; ml < 42; ++ml) { layer_b70_ema[ml] = 0.50f; layer_b70_steps[ml] = 0; }
    adaptive_z_mask = 0ULL;
    adaptive_z_bias_mask = 0ULL;
    if (const char *s = getenv("GLM53_ZERO_USB_MODE"))      zero_usb_mode      = atoi(s) ? 1 : 0;
    if (const char *s = getenv("GLM53_Z_B70_DM"))           z_b70_dm           = std::clamp(atoi(s), 0, 3);
    if (const char *s = getenv("GLM53_DECODE_MIN_RES_M0"))  decode_min_res_m0  = std::clamp(atoi(s), 0, 2);
    if (const char *s = getenv("GLM53_SELF_SPEC_PF"))   self_spec_prefetch = atoi(s);
    if (const char *s = getenv("GLM53_SELF_SPEC_PFB"))  self_spec_pf_batch = std::clamp(atoi(s), 1, 64);
    if (const char *s = getenv("GLM53_ORACLE_SLOTS"))   oracle_ring_slots  = std::clamp(atoi(s), 0, ORACLE_RING_MAX);
    if (const char *s = getenv("GLM53_ORACLE_WAVE"))    oracle_pf_wave_n   = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_ORACLE_AHEAD"))   oracle_pf_ahead    = std::clamp(atoi(s), 1, 42);
    if (const char *s = getenv("GLM53_NVME_SPLIT"))     nvme_split         = std::clamp(atoi(s), 1, 9);
    if (const char *s = getenv("GLM53_UBC_SPLIT"))      ubc_split          = std::clamp(atoi(s), 1, 8);
    if (const char *s = getenv("GLM53_SPEC_COOLDOWN"))  spec_cooldown_lim  = std::clamp(atoi(s), 0, 8);
    if (const char *s = getenv("GLM53_ORACLE_VER_WAVE")) oracle_verify_wave = std::clamp(atoi(s), 0, 16);
    if (const char *s = getenv("GLM53_ORACLE_HI_ML"))   oracle_hi_ml       = std::clamp(atoi(s), 0, 41);
    if (const char *s = getenv("GLM53_S26_MULTI_WAVE")) s26_multi_wave     = atoi(s);
    for (int i = 0; i < NVME_RING_SLOTS; ++i) pf_ring_gid[i] = -1;
    pf_ring_head = 0;
    mtp_ring_eid.assign((size_t)mtp_ram_slots, -1);
    mtp_ring_age.assign((size_t)mtp_ram_slots, 0);
    mtp_ring_tick = 0;

    // 1. Parse G53M binary manifest
    FILE *mf = fopen(manifest_path, "rb");
    if (!mf) { fprintf(stderr, "glm53: cannot open manifest %s\n", manifest_path); return false; }
    fseek(mf, 0, SEEK_END);
    size_t msz = (size_t)ftell(mf);
    fseek(mf, 0, SEEK_SET);
    std::vector<uint8_t> mbuf(msz);
    if (fread(mbuf.data(), 1, msz, mf) != msz) { fclose(mf); return false; }
    fclose(mf);

    size_t p = 0;
    auto rd = [&](void *dst, size_t n) { memcpy(dst, mbuf.data() + p, n); p += n; };
    char magic[4]; uint32_t ver, n_shards, n_named, n_exp, n_kerns, mtp_flag;
    rd(magic, 4); rd(&ver, 4); rd(&n_shards, 4); rd(&n_named, 4); rd(&n_exp, 4); rd(&n_kerns, 4); rd(&mtp_flag, 4);
    if (memcmp(magic, "G53M", 4) != 0 || ver != 1) { fprintf(stderr, "glm53: bad manifest header!\n"); return false; }
    // Default to NO_MTP on NVMe-bound Mac mini: reclaims 3.05 GiB B70 VRAM (+351 hot experts -> 2,564!),
    // beating MTP across cold (+52%), warmed (+15%), lab.py, C++ code (+38%), and C=2/C=4 concurrency!
    // Opt-in to MTP via GLM53_USE_MTP=1 (or disable explicitly via GLM53_NO_MTP=1).
    has_mtp = false;
    if (const char *s = getenv("GLM53_USE_MTP")) { if (atoi(s) != 0) has_mtp = (mtp_flag != 0); }
    if (const char *s = getenv("GLM53_NO_MTP"))  { if (atoi(s) != 0) has_mtp = false; }

    shard_paths.resize(n_shards);
    pf_shard_fds.resize(n_shards, -1);
    decode_shard_fds.resize(n_shards, -1);
    shard_sizes.resize(n_shards, 0);
    for (uint32_t i = 0; i < n_shards; ++i) {
      uint32_t sl; rd(&sl, 4);
      shard_paths[i].assign((const char *)(mbuf.data() + p), sl); p += sl;
      int fd_pf = open(shard_paths[i].c_str(), O_RDONLY);
      int fd_dc = open(shard_paths[i].c_str(), O_RDONLY);
      if (fd_pf < 0 || fd_dc < 0) { fprintf(stderr, "glm53: cannot open %s\n", shard_paths[i].c_str()); return false; }
      fcntl(fd_pf, F_NOCACHE, 1);
      fcntl(fd_dc, F_NOCACHE, decode_cache ? 0 : 1); // 0 = Tier-2.5 macOS unified page cache; 1 = direct bypass!
      struct stat st{};
      if (fstat(fd_pf, &st) == 0) shard_sizes[i] = (uint64_t)st.st_size;
      pf_shard_fds[i] = fd_pf;
      decode_shard_fds[i] = fd_dc;
    }

    named.reserve(n_named * 2);
    for (uint32_t i = 0; i < n_named; ++i) {
      uint32_t nl, sid, dt; uint64_t off, nb;
      rd(&nl, 4); rd(&sid, 4); rd(&dt, 4); rd(&off, 8); rd(&nb, 8);
      std::string nm((const char *)(mbuf.data() + p), nl); p += nl;
      named[nm] = {sid, dt, off, nb};
    }

    experts.resize(n_exp);
    for (uint32_t i = 0; i < n_exp; ++i) {
      ExpertDesc &e = experts[i];
      rd(e.sc_sid, 24); rd(e.sc_off, 48); rd(e.tr_sid, 12); rd(e.tr_off, 24); rd(&e.tr_contig, 4);
    }

    prior.resize(N_MAIN_EXP);
    rd(prior.data(), N_MAIN_EXP * 4);

    uint32_t const_len; rd(&const_len, 4);
    std::vector<uint8_t> const_bytes(const_len);
    if (const_len) rd(const_bytes.data(), const_len);

    // 2. Open Intel Arc Pro B70 over Chestnut USB4
    int do_reset_gt = getenv("GLM53_RESET_GT") ? atoi(getenv("GLM53_RESET_GT")) : 0;
    b70 = b70_open(libusb_path, do_reset_gt);
    if (!b70) { fprintf(stderr, "glm53: b70_open failed!\n"); return false; }

    uint64_t const_va = 0;
    if (const_len) {
      B70Buf cb = valloc(const_len, 0);
      b70_vwrite(b70, cb.vram, const_bytes.data(), const_len);
      const_va = cb.va;
    }

    // 3. Register all 75 B70 kernels
    for (uint32_t i = 0; i < n_kerns; ++i) {
      uint32_t kl; rd(&kl, 4);
      std::string kn((const char *)(mbuf.data() + p), kl); p += kl;
      uint32_t simd, insz, skip, lch, ctsz, np, isalen;
      rd(&simd, 4); rd(&insz, 4); rd(&skip, 4); rd(&lch, 4); rd(&ctsz, 4); rd(&np, 4); rd(&isalen, 4);
      B70Kernel bk{};
      snprintf(bk.name, sizeof(bk.name), "%s", kn.c_str());
      bk.const_va = const_va;
      bk.simd = simd; bk.inline_size = insz; bk.skip = skip;
      bk.local_channels = lch; bk.ct_size = ctsz; bk.n_payload = (int)np;
      for (uint32_t j = 0; j < np; ++j) {
        int32_t at, ai; uint32_t off, sz, soff;
        rd(&at, 4); rd(&ai, 4); rd(&off, 4); rd(&sz, 4); rd(&soff, 4);
        if (j < 32) bk.payload[j] = {at, ai, off, sz, soff};
      }
      if (b70_register_kernel(b70, &bk, mbuf.data() + p, isalen) != 0) {
        fprintf(stderr, "glm53: failed registering kernel %s\n", kn.c_str()); return false;
      }
      p += isalen;
      K[kn] = bk;
    }

    k_zero = need_k("zero_u4"); k_copy = need_k("copy_u4");
    b70_set_copy_kernel(b70, k_copy);
    k_init_f32 = need_k("init_streams_bf16_to_f32"); k_init_bf16 = need_k("init_streams_bf16_to_bf16");
    k_x4_pack = need_k("xport4_pack_f16_to_q4"); k_x4_unpack = need_k("xport4_unpack_add_f32"); k_x4_unpack_idx = need_k("xport4_unpack_add_f32_idx");
    k_mhc_pre_part = need_k("mhc_pre_partials_f32"); k_mhc_pre_fin = need_k("mhc_pre_finalize_norm_f32");
    k_mhc_sink_f32 = need_k("mhc_pre_sinkhorn_f32"); k_mhc_coll_sq_f32 = need_k("mhc_coll_sq_f32");
    k_mhc_norm_sc_f32 = need_k("mhc_norm_scale_f32");
    k_mhc_post_f32 = need_k("mhc_post_apply_f32"); k_mhc_cont_f32 = need_k("mhc_contract_norm_f32");
    k_mhc_bf2h = need_k("mhc_bf16_to_f16_sq"); k_mhc_sink = need_k("mhc_sinkhorn_from_mix");
    k_mhc_sink_sqp = need_k("mhc_sinkhorn_from_mix_sqp");
    k_mhc_coll = need_k("mhc_collapse_norm_bf16"); k_mhc_post_bf = need_k("mhc_post_apply_bf16");
    k_mhc_cont_bf = need_k("mhc_contract_norm_bf16");
    k_kda_conv_pf = need_k("kda_conv_silu_pf"); k_kda_conv_m = need_k("kda_conv_silu_multi");
    k_kda_ngb = need_k("kda_norm_gate_beta"); k_kda_cng_pf = need_k("kda_conv_norm_gate_pf");
    k_kda_csave_pf = need_k("kda_conv_save_state_pf"); k_kda_dec = need_k("kda_delta_decode_multi");
    k_kda_cng_pf_f16 = need_k("kda_conv_norm_gate_pf_f16"); k_kda_csave_pf_f16 = need_k("kda_conv_save_state_pf_f16");
    k_kda_cng_pf_f16_fg = need_k("kda_conv_norm_gate_pf_f16_fg");
    k_kda_cng_pf_f16_io16 = need_k("kda_conv_norm_gate_pf_f16_io16");
    k_kda_onorm = need_k("kda_o_norm_sigmoid");
    k_kda_onorm_f16 = need_k("kda_o_norm_sigmoid_f16");
    k_rmsnorm = need_k("rmsnorm_f32_to_f16_batch"); k_mla_kv = need_k("mla_kv_norm_store");
    k_mla_kv_q8 = need_k("mla_kv_norm_store_q8"); k_f32_red = need_k("f32_reduce_splitk");
    k_idx_q = need_k("dsa_idx_q_fwht"); k_idx_kln = need_k("dsa_idx_k_layernorm");
    k_kp_comp = need_k("dsa_kpool_compress_pf"); k_kp_tail = need_k("dsa_kpool_save_tail_pf");
    k_kp_upd = need_k("dsa_kpool_update_multi");
    k_idx_top512 = need_k("dsa_idx_select_top512_expand");
    k_idx_top512_u16 = need_k("dsa_idx_select_top512_expand_u16");
    k_mla_sm = need_k("mla_softmax_sparse");
    k_mla_sm_f16 = need_k("mla_softmax_sparse_f16");
    k_swiglu_hadd = need_k("swiglu_clamp_hadd_batch"); k_router = need_k("router_sigmoid_bias_top8");
    k_m1_had = need_k("moe_k3_had_gu_m1"); k_m1_sw = need_k("moe_k3_swiglu_hadd_m1"); k_m1_comb = need_k("moe_k3_combine_m1");
    k_grp_had = need_k("moe_k3_had_gu_grp"); k_grp_sw = need_k("moe_k3_swiglu_hadd_grp");
    k_grp_dn = need_k("moe_k3_down_fwht_grp"); k_csr_acc = need_k("moe_csr_accum");
    k_vnni_had = need_k("moe_vnni_had_gather"); k_vnni_acc = need_k("moe_vnni_down_accum");
    k_vnni_gather = need_k("moe_vnni_gather_f16"); k_vnni_acc_dir = need_k("moe_vnni_down_accum_direct");
    k_mtp_eh = need_k("mtp_eh_norm_cat"); k_add_rms = need_k("add_rmsnorm_f32_to_f16");
    k_tk1 = need_k("topk32_stage1_batch"); k_tk2 = need_k("topk32_stage2_batch");
    k_pack_a = need_k("pack_batch_a_d2h");
    k_mhc_post_pre = need_k("mhc_post_and_pre_partials_f32");
    k_rt_b70_draft = need_k("router_b70_draft_top8");
    k_pack_draft   = need_k("pack_draft_out_d2h");
    k_grp_dft_mb4  = need_k("group_b70_draft_slots_mb4");
    k_pack_batch_dft = need_k("pack_batch_draft_out_d2h");
    k_rt_hyb_ren     = need_k("router_b70_hyb_renorm");

    e_had = need_k("EsimdHadInBatch"); e_red = need_k("EsimdReduceFwhtBatch"); e_red16 = need_k("EsimdReduceFwhtF16Batch");
    e_gemv[3] = need_k("EsimdGemvK3"); e_gemv[4] = need_k("EsimdGemvK4");
    e_gemv[5] = need_k("EsimdGemvK5"); e_gemv[6] = need_k("EsimdGemvK6");
    e_dpas4[3] = need_k("EsimdDpasK3MB4"); e_dpas8[3] = need_k("EsimdDpasK3MB8");
    e_dpas4[4] = need_k("EsimdDpasK4MB4"); e_dpas8[4] = need_k("EsimdDpasK4MB8"); e_dpas64[4] = need_k("EsimdDpasK4MB64");
    e_dpas32nt2[4] = need_k("EsimdDpasK4MB32NT2");
    e_dpas4[5] = need_k("EsimdDpasK5MB4"); e_dpas8[5] = need_k("EsimdDpasK5MB8");
    e_dpas32[5] = need_k("EsimdDpasK5MB32"); e_dpas64[5] = need_k("EsimdDpasK5MB64");
    e_dpas32nt2[5] = need_k("EsimdDpasK5MB32NT2");
    e_dpas4[6] = need_k("EsimdDpasK6MB4"); e_dpas8[6] = need_k("EsimdDpasK6MB8");
    e_deq_vnni[3] = need_k("EsimdDequantK3Vnni");
    e_deq_vnni[4] = need_k("EsimdDequantK4Vnni");
    e_deq_vnni[5] = need_k("EsimdDequantK5Vnni");
    e_gemm_vnni   = need_k("EsimdGemmVnni32x32");
    e_vnni_fold_n     = need_k("EsimdVnniFoldN");
    e_vnni_fold_k     = need_k("EsimdVnniFoldK");
    e_gemm_vnni_dir   = need_k("EsimdGemmVnniDirect32x32");
    e_gemm_vnni_dir16 = need_k("EsimdGemmVnniDirect32x32F16");
    e_moe_gu1 = need_k("EsimdMoeK3GuM1"); e_moe_dn1 = need_k("EsimdMoeK3DownM1");
    e_moe_gu4 = need_k("EsimdMoeK3GuMB4"); e_moe_dn4 = need_k("EsimdMoeK3DownMB4");
    e_moe_gu16 = need_k("EsimdMoeK3GuGrp16"); e_moe_dn16 = need_k("EsimdMoeK3DownGrp16");
    e_moe_gu64 = need_k("EsimdMoeK3GuGrp64"); e_moe_dn64 = need_k("EsimdMoeK3DownGrp64");
    e_quant_q2   = need_k("EsimdQuantK3ToQ2"); e_quant_q1   = need_k("EsimdQuantK3ToQ1");
    e_moe_q2_gu1 = need_k("EsimdMoeQ2GuM1");   e_moe_q2_dn1 = need_k("EsimdMoeQ2DownM1");
    e_moe_q2_gu4 = need_k("EsimdMoeQ2GuMB4");  e_moe_q2_dn4 = need_k("EsimdMoeQ2DownMB4");
    e_moe_q1_gu1 = need_k("EsimdMoeQ1GuM1");   e_moe_q1_dn1 = need_k("EsimdMoeQ1DownM1");
    e_moe_q1_gu4 = need_k("EsimdMoeQ1GuMB4");  e_moe_q1_dn4 = need_k("EsimdMoeQ1DownMB4");
    e_f16_32 = need_k("EsimdF16Gemm2D32x32"); e_f16_64 = need_k("EsimdF16Gemm2D64x16");
    e_f16_64_out16 = need_k("EsimdF16Gemm2D64x16OutF16");
    e_f16_gemv1 = need_k("EsimdF16GemvM1"); e_mla_hd = need_k("EsimdMlaHeadGemm32x32");
    e_kda_pf = need_k("EsimdKdaDeltaPrefill4"); e_kda_pf_f16 = need_k("EsimdKdaDeltaPrefill4F16"); e_kda_pf8 = need_k("EsimdKdaDeltaPrefill8");
    e_kda_ch16_prep = need_k("EsimdKdaChunk16Prep"); e_kda_ch16_dpas = need_k("EsimdKdaChunk16Dpas");
    e_idx_sc = need_k("EsimdDsaIdxScoreDpas16x16"); e_idx_sc32 = need_k("EsimdDsaIdxScoreDpas32x16");
    e_idx_sc32_u16 = need_k("EsimdDsaIdxScoreDpas32x16U16");
    e_mla_sc = need_k("EsimdMlaScoreDpas64x16"); e_mla_val = need_k("EsimdMlaValueDpas64x16");
    e_mla_sc_q8 = need_k("EsimdMlaScoreQ8Dpas64x16"); e_mla_sc_q8_f16 = need_k("EsimdMlaScoreQ8Dpas64x16F16");
    e_mla_val_q8 = need_k("EsimdMlaValueQ8Dpas16x64");
    e_mla_val_q8_32 = need_k("EsimdMlaValueQ8Dpas32x32");
    e_mhc_pre = need_k("EsimdMhcBf16PreMixSq");

    // 4. Upload all fixed weights for Layers 0..44 + LM Head
    fprintf(stderr, "glm53: loading fixed weights for 45 layers + lm_head onto B70...\n");
    emb_loc = named["embed_tokens"];
    emb_fd = open(shard_paths[emb_loc.shard].c_str(), O_RDONLY);
    if (emb_fd < 0) { fprintf(stderr, "glm53: cannot open emb shard %s\n", shard_paths[emb_loc.shard].c_str()); return false; }
    fcntl(emb_fd, F_NOCACHE, 0); // Keep embed_tokens hot in macOS UBC page cache!
    final_norm_va = upload_as_bf16("final_norm");
    lm_head = load_exl3("lm_head", H_DIM, VOCAB, 6);

    int kda_c = 0, dsa_c = 0, moe_c = 0;
    perm_kv_ctx = std::min(max_ctx, PERM_KV_CTX);
    kv_cap_ctx  = perm_kv_ctx;
    kv_lent_active = false;
    kda_multi_active = false;
    for (int l = 0; l < N_LAYERS; ++l) {
      LayerVA &L = layers[l];
      std::string lp = "L" + std::to_string(l) + ".";
      L.is_dsa = (l % 4 == 3);
      L.is_moe = (l >= N_DENSE_L);
      L.hc_attn.base   = upload_as_f32(lp + "hc_attn.base");
      L.hc_attn.fn_f16 = upload_as_f16(lp + "hc_attn.fn");
      L.hc_attn.scale  = upload_as_f32(lp + "hc_attn.scale");
      L.hc_ffn.base    = upload_as_f32(lp + "hc_ffn.base");
      L.hc_ffn.fn_f16  = upload_as_f16(lp + "hc_ffn.fn");
      L.hc_ffn.scale   = upload_as_f32(lp + "hc_ffn.scale");
      L.input_ln       = upload_as_bf16(lp + "input_ln");
      L.post_ln        = upload_as_bf16(lp + "post_ln");

      if (!L.is_dsa) {
        L.kda_idx = kda_c++;
        L.kda.qkv_proj = load_exl3(lp + "kda.qkv_proj", H_DIM, 24576, 5);
        L.kda.o_proj   = load_exl3(lp + "kda.o_proj",   8192,  H_DIM, 5);
        L.kda.f_a      = upload_as_f16(lp + "kda.f_a_proj");
        L.kda.f_b      = upload_as_f16(lp + "kda.f_b_proj");
        L.kda.g_a      = upload_as_f16(lp + "kda.g_a_proj");
        L.kda.g_b      = upload_as_f16(lp + "kda.g_b_proj");
        L.kda.b_proj   = upload_as_f16(lp + "kda.b_proj");
        L.kda.conv1d   = upload_as_bf16(lp + "kda.conv1d");
        L.kda.A_log    = upload_as_f32(lp + "kda.A_log");
        L.kda.dt_bias  = upload_as_f32(lp + "kda.dt_bias");
        L.kda.o_norm   = upload_as_bf16(lp + "kda.o_norm");
        // Elastic KDA S_pool: Slot 0 permanent (136 MiB), Slots 0..3 lent on C>1 (+45 hot B70 experts for C1!)
        L.kda.conv_pool    = valloc_packed((uint64_t)MAX_SLOTS * 24576ULL * 3ULL * 2ULL).va;
        L.kda.perm_S_slot0 = valloc_packed(64ULL * 16384ULL * 4ULL).va;
        L.kda.S_pool       = L.kda.perm_S_slot0;
        // Unconditional Slot-0 checkpoint & replay buffers (175.7 MiB -> unlocks 100% exact lossless N-gram + B70 self-spec!)
        L.kda.conv_ckpt    = valloc_packed(24576ULL * 3ULL * 2ULL).va;
        L.kda.S_ckpt       = valloc_packed(64ULL * 16384ULL * 4ULL).va;
        L.kda.replay_qkv   = valloc_packed((uint64_t)MAX_DEC_M * 24576ULL * 4ULL).va;
        L.kda.replay_decay = valloc_packed((uint64_t)MAX_DEC_M * 8192ULL * 4ULL).va;
        L.kda.replay_beta  = valloc_packed((uint64_t)MAX_DEC_M * 64ULL * 4ULL).va;
      } else {
        L.dsa_idx = dsa_c++;
        L.dsa.q_a          = load_exl3(lp + "dsa.q_a_proj",  H_DIM, 1536,  5);
        L.dsa.q_b          = load_exl3(lp + "dsa.q_b_proj",  1536,  16384, 5);
        L.dsa.kv_a         = load_exl3(lp + "dsa.kv_a_proj", H_DIM, 512,   5);
        L.dsa.o_proj       = load_exl3(lp + "dsa.o_proj",    16384, H_DIM, 5);
        L.dsa.wq_b         = load_exl3(lp + "dsa.wq_b",      1536,  4096,  5);
        L.dsa.q_a_ln       = upload_as_bf16(lp + "dsa.q_a_ln");
        L.dsa.kv_a_ln      = upload_as_bf16(lp + "dsa.kv_a_ln");
        load_kv_b_split(lp + "dsa.kv_b_proj", L.dsa.W_uk_T, L.dsa.W_uv);
        L.dsa.wk           = upload_as_f16(lp + "dsa.wk");
        L.dsa.weights_proj = upload_as_f16(lp + "dsa.weights_proj");
        L.dsa.k_norm_w     = upload_as_f16(lp + "dsa.k_norm_w");
        L.dsa.k_norm_b     = upload_as_f16(lp + "dsa.k_norm_b");
        L.dsa.kpool_ape    = upload_as_f32(lp + "dsa.kpool_ape");
        L.dsa.kpool_gate   = upload_as_f16(lp + "dsa.kpool_gate");
        // Elastic DSA KV+KPool: perm_kv_ctx=16K permanent (104.5 MiB), grows to full 128K on demand (+81 hot B70 experts!)
        L.dsa.perm_kv_cache = valloc_packed((uint64_t)perm_kv_ctx * 512ULL).va;
        L.dsa.perm_kv_sc    = valloc_packed((uint64_t)perm_kv_ctx * 16ULL * 2ULL).va;
        L.dsa.perm_k_pool   = valloc_packed((uint64_t)(perm_kv_ctx / 4) * 128ULL * 2ULL).va;
        L.dsa.kv_cache      = L.dsa.perm_kv_cache;
        L.dsa.kv_sc         = L.dsa.perm_kv_sc;
        L.dsa.k_pool        = L.dsa.perm_k_pool;
        L.dsa.tail_k       = valloc_packed((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL).va;
        L.dsa.tail_g       = valloc_packed((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL).va;
        L.dsa.tail_k_ckpt  = valloc_packed(4ULL * 128ULL * 4ULL).va;
        L.dsa.tail_g_ckpt  = valloc_packed(4ULL * 128ULL * 4ULL).va;
        L.dsa.replay_idx_k = valloc_packed((uint64_t)MAX_DEC_M * 128ULL * 4ULL).va;
        L.dsa.replay_idx_g = valloc_packed((uint64_t)MAX_DEC_M * 128ULL * 4ULL).va;
      }

      if (!L.is_moe) {
        L.mlp_gate = load_exl3(lp + "mlp.gate_proj", H_DIM, FF_DENSE, 4);
        L.mlp_up   = load_exl3(lp + "mlp.up_proj",   H_DIM, FF_DENSE, 4);
        L.mlp_down = load_exl3(lp + "mlp.down_proj", FF_DENSE, H_DIM, 4);
      } else {
        L.moe_idx  = moe_c++;
        L.router_w = upload_as_f16(lp + "router_w");
        L.router_b = upload_as_f32(lp + "router_b", host_router_b[L.moe_idx], N_EXPERT);
        L.mlp_gate = load_exl3(lp + "shared.gate_proj", H_DIM, FF_MOE, 5);
        L.mlp_up   = load_exl3(lp + "shared.up_proj",   H_DIM, FF_MOE, 5);
        L.mlp_down = load_exl3(lp + "shared.down_proj", FF_MOE, H_DIM, 5);
      }
    }

    // 5. Upload MTP Layer 45 dense weights onto B70 VRAM (and optionally 288 MTP experts if !mtp_offload!)
    if (has_mtp) {
      fprintf(stderr, "glm53: loading MTP Layer 45 dense onto B70 (%s)...\n",
              mtp_offload ? "Zero-VRAM-Tax M4 Metal MoE offload!" : "all 288 MTP experts in B70 VRAM");
      mtp.enorm       = upload_as_bf16("mtp.enorm");
      mtp.hnorm       = upload_as_bf16("mtp.hnorm");
      mtp.input_ln    = upload_as_bf16("mtp.input_ln");
      mtp.post_ln     = upload_as_bf16("mtp.post_ln");
      mtp.shared_norm = upload_as_bf16("mtp.shared_norm");
      mtp.eh_proj     = load_exl3("mtp.eh_proj", 8192, H_DIM, 3);
      mtp.dsa.q_a     = load_exl3("mtp.dsa.q_a_proj",  H_DIM, 1536,  5);
      mtp.dsa.q_b     = load_exl3("mtp.dsa.q_b_proj",  1536,  16384, 5);
      mtp.dsa.kv_a    = load_exl3("mtp.dsa.kv_a_proj", H_DIM, 512,   5);
      mtp.dsa.o_proj  = load_exl3("mtp.dsa.o_proj",    16384, H_DIM, 5);
      mtp.dsa.wq_b    = load_exl3("mtp.dsa.wq_b",      1536,  4096,  5);
      mtp.dsa.q_a_ln  = upload_as_bf16("mtp.dsa.q_a_ln");
      mtp.dsa.kv_a_ln = upload_as_bf16("mtp.dsa.kv_a_ln");
      load_kv_b_split("mtp.dsa.kv_b_proj", mtp.dsa.W_uk_T, mtp.dsa.W_uv);
      mtp.dsa.wk           = upload_as_f16("mtp.dsa.wk");
      mtp.dsa.weights_proj = upload_as_f16("mtp.dsa.weights_proj");
      mtp.dsa.k_norm_w     = upload_as_f16("mtp.dsa.k_norm_w");
      mtp.dsa.k_norm_b     = upload_as_f16("mtp.dsa.k_norm_b");
      mtp.dsa.kpool_ape    = upload_as_f32("mtp.dsa.kpool_ape");
      mtp.dsa.kpool_gate   = upload_as_f16("mtp.dsa.kpool_gate");
      mtp.dsa.kv_cache     = valloc((uint64_t)max_ctx * 512ULL, 1).va;
      mtp.dsa.kv_sc        = valloc((uint64_t)max_ctx * 16ULL * 2ULL, 1).va;
      mtp.dsa.k_pool       = valloc((uint64_t)(max_ctx / 4) * 128ULL * 2ULL, 1).va;
      mtp.dsa.tail_k       = valloc((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL, 0).va;
      mtp.dsa.tail_g       = valloc((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL, 0).va;
      mtp.dsa.tail_k_ckpt  = valloc(4ULL * 128ULL * 4ULL, 0).va;
      mtp.dsa.tail_g_ckpt  = valloc(4ULL * 128ULL * 4ULL, 0).va;
      mtp.router_w         = upload_as_f16("mtp.router_w");
      mtp.router_b         = upload_as_f32("mtp.router_b");
      mtp.sh_gate          = load_exl3("mtp.shared.gate_proj", H_DIM, FF_MOE, 5);
      mtp.sh_up            = load_exl3("mtp.shared.up_proj",   H_DIM, FF_MOE, 5);
      mtp.sh_down          = load_exl3("mtp.shared.down_proj", FF_MOE, H_DIM, 5);

      if (!mtp_offload) {
        mtp.sc_pool = valloc((uint64_t)N_EXPERT * SC_BYTES_PER_EXP, 1).va;
        mtp.tr_pool = valloc((uint64_t)N_EXPERT * (mtp_q2_mode ? Q2_SLOT_BYTES : TR_SLOT_BYTES), 1).va;
        if (!mtp_q2_mode) {
          std::vector<uint16_t> mtp_sc(N_EXPERT * 18432ULL);
          std::vector<uint8_t>  tr_tmp(TR_SLOT_BYTES);
          for (int e = 0; e < N_EXPERT; ++e) {
            read_expert_scales(N_MAIN_EXP + e, mtp_sc.data() + (size_t)e * 18432ULL);
            read_expert_trellis(N_MAIN_EXP + e, tr_tmp.data(), false);
            b70_h2d_fast(b70, mtp.tr_pool + (uint64_t)e * TR_SLOT_BYTES, tr_tmp.data(), TR_SLOT_BYTES);
          }
          b70_h2d_fast(b70, mtp.sc_pool, mtp_sc.data(), mtp_sc.size() * 2);
        }
      }
    }

    // 6. Allocate B70 Decode + Sub-Chunk + Layer-Major Prefill Workspaces (packed into 2M slabs -> zero 2M alignment holes!)
    uint64_t vram_after_weights = 0;
    { int d0, e0, m0; uint64_t vu0, vus0; b70_info(b70, &d0, &e0, &m0, &vu0, &vus0); vram_after_weights = vu0; }
    d_emb_in       = valloc_packed((uint64_t)C_CHUNK * H_DIM * 2ULL).va;
    d_streams_f32  = valloc_packed((uint64_t)MAX_DEC_M * HC_DIM * 4ULL).va;
    d_mhc_part     = valloc_packed((uint64_t)MAX_DEC_M * 128ULL * 25ULL * 4ULL).va;
    d_mhc_pre      = valloc_packed((uint64_t)C_CHUNK * 4ULL * 4ULL).va;
    d_mhc_post     = valloc_packed((uint64_t)C_CHUNK * 4ULL * 4ULL).va;
    d_mhc_comb     = valloc_packed((uint64_t)C_CHUNK * 16ULL * 4ULL).va;
    d_mhc_sq       = valloc_packed((uint64_t)C_CHUNK * 4ULL).va;
    d_mhc_mixp     = valloc_packed(8ULL * C_CHUNK * 24ULL * 4ULL).va;
    d_x_norm       = valloc_packed((uint64_t)C_CHUNK * H_DIM * 2ULL).va;
    d_y_tmp        = valloc_packed((uint64_t)C_CHUNK * H_DIM * 4ULL).va;
    d_y_shared     = valloc_packed((uint64_t)C_CHUNK * H_DIM * 4ULL).va;
    d_y_cold       = valloc_packed((uint64_t)MAX_DEC_M * H_DIM * 4ULL).va;
    d_xh_blk       = valloc_packed((uint64_t)C_CHUNK * 16384ULL * 2ULL).va;
    d_part0        = valloc_packed(100ULL << 20).va;
    d_qkv_raw      = valloc_packed((uint64_t)C_CHUNK * 24576ULL * 4ULL).va;
    d_qkv_conv     = valloc_packed((uint64_t)C_CHUNK * 24576ULL * 4ULL).va;
    d_part1        = d_qkv_conv;
    d_mhc_xf16     = d_qkv_raw;
    d_kda_fg       = valloc_packed((uint64_t)C_CHUNK * 8192ULL * 4ULL * 2ULL).va;
    d_kda_g        = d_kda_fg + (uint64_t)C_CHUNK * 8192ULL * 4ULL;
    d_kda_ab       = valloc_packed((uint64_t)C_CHUNK * 128ULL * 4ULL * 4ULL).va;
    d_kda_out      = valloc_packed((uint64_t)C_CHUNK * 8192ULL * 4ULL).va;
    d_kda_of16     = valloc_packed((uint64_t)C_CHUNK * 8192ULL * 2ULL).va;

    d_dsa_qlora_f32  = valloc_packed((uint64_t)C_CHUNK * 1536ULL * 4ULL).va;
    d_dsa_qlora_f16  = valloc_packed((uint64_t)C_CHUNK * 1536ULL * 2ULL).va;
    d_dsa_kv_raw     = valloc_packed((uint64_t)C_CHUNK * 512ULL * 4ULL).va;
    d_dsa_idx_q      = valloc_packed((uint64_t)C_CHUNK * 4096ULL * 2ULL).va;
    d_dsa_idx_k      = valloc_packed((uint64_t)C_CHUNK * 128ULL * 4ULL).va;
    d_dsa_idx_g      = valloc_packed((uint64_t)C_CHUNK * 128ULL * 4ULL).va;
    d_dsa_idx_w      = valloc_packed((uint64_t)C_CHUNK * 32ULL * 4ULL).va;
    d_dsa_idx_scores = d_kda_out;
    d_dsa_sel_idx    = d_kda_of16;
    d_dsa_nsel       = valloc_packed((uint64_t)C_CHUNK * 4ULL).va;
    d_dsa_qpos       = valloc_packed(512ULL * 4ULL).va;

    d_rt_logits   = valloc_packed((uint64_t)C_CHUNK * N_EXPERT * 4ULL).va;
    d_rt_top_id   = valloc_packed((uint64_t)C_CHUNK * TOPK * 4ULL).va;
    d_rt_top_w    = valloc_packed((uint64_t)C_CHUNK * TOPK * 4ULL).va;
    d_rt_next_id  = valloc_packed((uint64_t)C_CHUNK * TOPK * 4ULL).va;
    d_rt_next_w   = valloc_packed((uint64_t)C_CHUNK * TOPK * 4ULL).va;
    {
      uint64_t ma = d_qkv_raw;
      uint64_t s_xh_gu   = (uint64_t)B70_GRP_BATCH * 2ULL * 64ULL * H_DIM * 2ULL;
      uint64_t s_part_gu = (uint64_t)std::max<size_t>(B70_GRP_BATCH * 2ULL * 64ULL * FF_MOE * 4ULL,
                                                      32ULL * 2ULL * 8ULL * 4ULL * FF_MOE * 4ULL);
      uint64_t s_xh_d    = (uint64_t)B70_GRP_BATCH * 64ULL * FF_MOE * 2ULL;
      uint64_t s_part_d  = (uint64_t)B70_GRP_BATCH * 64ULL * H_DIM * 4ULL;
      uint64_t s_y_grp   = (uint64_t)B70_GRP_BATCH * 64ULL * H_DIM * 4ULL;
      d_moe_xh_gu   = ma; ma += s_xh_gu;
      d_moe_part_gu = ma; ma += s_part_gu;
      d_moe_xh_d    = ma; ma += s_xh_d;
      d_moe_part_d  = ma; ma += s_part_d;
      d_moe_y_grp   = ma;
    }
    d_moe_meta    = valloc_packed(4ULL << 20).va;

    d_h_final_f16 = valloc_packed((uint64_t)MAX_DEC_M * H_DIM * 2ULL).va;
    d_h_final_f32 = valloc_packed((uint64_t)MAX_DEC_M * H_DIM * 4ULL).va;
    d_logits      = valloc_packed((uint64_t)MAX_DEC_M * VOCAB * 4ULL).va;
    d_tk_s1_ids   = valloc_packed((uint64_t)MAX_DEC_M * 64ULL * 32ULL * 4ULL).va;
    d_tk_s1_vals  = valloc_packed((uint64_t)MAX_DEC_M * 64ULL * 32ULL * 4ULL).va;
    d_tk_s1_meta  = valloc_packed((uint64_t)MAX_DEC_M * 64ULL * 2ULL * 4ULL).va;
    d_tk_out_ids   = valloc_packed((uint64_t)MAX_DEC_M * 32ULL * 4ULL).va;
    d_tk_out_vals  = valloc_packed((uint64_t)MAX_DEC_M * 32ULL * 4ULL).va;
    d_tk_out_lse   = valloc_packed((uint64_t)MAX_DEC_M * 4ULL).va;
    d_b70_exp_slot = valloc_packed((uint64_t)N_MAIN_EXP * 4ULL).va;
    d_dft_slots    = valloc_packed((uint64_t)MAX_DEC_M * 64ULL).va;
    d_dft_ws       = valloc_packed((uint64_t)MAX_DEC_M * 64ULL).va;
    d_dft_rt_log   = valloc_packed((uint64_t)MAX_DEC_M * 42ULL * TOPK * 4ULL).va;
    {
      B70Buf hp = valloc_packed(42ULL * 64ULL);
      d_hyb_ren_ptrs = hp.va;
      uint64_t ptbl[42 * 8] = {};
      for (int ml = 0; ml < 42; ++ml) {
        ptbl[ml * 8 + 0] = d_rt_top_id;
        ptbl[ml * 8 + 1] = d_rt_top_w;
        ptbl[ml * 8 + 2] = d_b70_exp_slot + (uint64_t)ml * (uint64_t)N_EXPERT * 4ULL;
        ptbl[ml * 8 + 3] = d_dft_slots;
        ptbl[ml * 8 + 4] = d_dft_ws;
      }
      b70_vwrite(b70, hp.vram, ptbl, sizeof(ptbl));
    }
    b70_exp_tbl_dirty = true;
    draft_pf_stamp.assign(N_MAIN_EXP, 0u);
    draft_pf_gen = 0u;
    d_mtp_prev_h  = valloc_packed((uint64_t)MAX_DEC_M * H_DIM * 4ULL).va;
    d_mtp_eh      = valloc_packed((uint64_t)MAX_DEC_M * 8192ULL * 2ULL).va;
    d_mtp_res     = valloc_packed((uint64_t)MAX_DEC_M * H_DIM * 4ULL).va;

    pf_small_streams_bf16 = valloc_packed((uint64_t)PF_SMALL_T * HC_DIM * 2ULL).va;
    pf_small_x_norm       = valloc_packed((uint64_t)PF_SMALL_T * H_DIM * 2ULL).va;
    pf_small_y_acc        = valloc_packed((uint64_t)PF_SMALL_T * H_DIM * 4ULL).va;
    pf_small_q4           = valloc_packed((uint64_t)PF_SMALL_T * XPORT4_BYTES).va;
    pf_small_top_id       = valloc_packed((uint64_t)PF_SMALL_T * TOPK * 4ULL).va;
    pf_small_top_w        = valloc_packed((uint64_t)PF_SMALL_T * TOPK * 4ULL).va;
    pf_small_mhc_pre      = valloc_packed((uint64_t)PF_SMALL_T * 4ULL * 4ULL).va;
    pf_small_mhc_post     = valloc_packed((uint64_t)PF_SMALL_T * 4ULL * 4ULL).va;
    pf_small_mhc_comb     = valloc_packed((uint64_t)PF_SMALL_T * 16ULL * 4ULL).va;
    fprintf(stderr, "glm53: PackedVramArena used=%.1f MiB / alloc=%.1f MiB (weights+states=%.1f MiB)\n",
            w_arena.total_used / (1024.0 * 1024.0), w_arena.total_alloc / (1024.0 * 1024.0),
            vram_after_weights / (1024.0 * 1024.0));

    pf_streams_bf16 = pf_small_streams_bf16;
    pf_x_norm       = pf_small_x_norm;
    pf_y_acc        = pf_small_y_acc;
    pf_q4           = pf_small_q4;
    pf_top_id       = pf_small_top_id;
    pf_top_w        = pf_small_top_w;
    pf_mhc_pre      = pf_small_mhc_pre;
    pf_mhc_post     = pf_small_mhc_post;
    pf_mhc_comb     = pf_small_mhc_comb;

    // 7. Fill ALL remaining B70 VRAM with Elastic Multi-Precision Expert Cache (T1A K=3 + T1B Q2 + T1C Q1, +14 staging!)
    int dss, eus, maxt; uint64_t v_used, v_usable;
    b70_info(b70, &dss, &eus, &maxt, &v_used, &v_usable);
    uint64_t reserve = 96ULL << 20;
    uint64_t free_vram = (v_usable > v_used + reserve) ? (v_usable - v_used - reserve) : 0;
    uint64_t stage_bytes = (uint64_t)N_STAGE_B70 * EXP_TOTAL_BYTES;
    uint64_t rem_vram = (free_vram > stage_bytes) ? (free_vram - stage_bytes) : 0;
    bool tiered_req = (req_b70_q2 != 0 || req_b70_q1 != 0 || req_b70_k3 >= 0);
    if (!tiered_req) {
      int max_fit = (int)(rem_vram / EXP_TOTAL_BYTES);
      n_k3_experts = (req_b70_experts > 0) ? std::min(req_b70_experts, max_fit) : std::min(max_fit, N_MAIN_EXP);
      n_q2_experts = 0;
      n_q1_experts = 0;
    } else {
      int max_k3 = (int)(rem_vram / EXP_TOTAL_BYTES);
      n_k3_experts = (req_b70_k3 >= 0) ? std::min(req_b70_k3, max_k3) : std::min(max_k3, N_MAIN_EXP);
      rem_vram -= (uint64_t)n_k3_experts * EXP_TOTAL_BYTES;
      int max_q2 = std::min((int)(rem_vram / Q2_TOTAL_BYTES), N_MAIN_EXP - n_k3_experts);
      if (req_b70_q2 < 0) n_q2_experts = max_q2;
      else                n_q2_experts = std::min(req_b70_q2, max_q2);
      rem_vram -= (uint64_t)n_q2_experts * Q2_TOTAL_BYTES;
      int max_q1 = std::min((int)(rem_vram / Q1_TOTAL_BYTES), N_MAIN_EXP - n_k3_experts - n_q2_experts);
      if (req_b70_q1 < 0) n_q1_experts = max_q1;
      else                n_q1_experts = std::min(req_b70_q1, max_q1);
    }
    n_b70_experts   = n_k3_experts + n_q2_experts + n_q1_experts;
    b70_k3_end      = N_STAGE_B70 + n_k3_experts;
    b70_q2_end      = b70_k3_end  + n_q2_experts;
    total_b70_slots = b70_q2_end  + n_q1_experts;
    b70_active_end  = total_b70_slots;
    b70_q2_off      = (uint64_t)b70_k3_end * TR_SLOT_BYTES;
    b70_q1_off      = b70_q2_off + (uint64_t)n_q2_experts * Q2_SLOT_BYTES;
    b70_tr_pool_bytes = b70_q1_off + (uint64_t)n_q1_experts * Q1_SLOT_BYTES;
    {
      auto al256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
      auto al4k  = [](uint64_t x) { return (x + 4095ULL) & ~4095ULL; };
      uint64_t kv_per_l = al256((uint64_t)max_ctx * 512ULL)
                        + al256((uint64_t)max_ctx * 16ULL * 2ULL)
                        + al256((uint64_t)(max_ctx / 4) * 128ULL * 2ULL);
      kv_lent_bytes   = (max_ctx > perm_kv_ctx) ? al4k(N_DSA_L * kv_per_l) : 0ULL;
      kv_lent_needed  = (int)((kv_lent_bytes + TR_SLOT_BYTES - 1ULL) / TR_SLOT_BYTES);
      uint64_t kda_tot = (uint64_t)N_KDA_L * (uint64_t)MAX_SLOTS * (2ULL * (64ULL * 16384ULL * 4ULL) + al256(24576ULL * 3ULL * 2ULL))
                       + (uint64_t)N_DSA_L * (uint64_t)MAX_SLOTS * 2ULL * al256(4ULL * 128ULL * 4ULL);
      kda_lent_bytes  = al4k(kda_tot);
      kda_lent_needed = (int)((kda_lent_bytes + TR_SLOT_BYTES - 1ULL) / TR_SLOT_BYTES);
    }
    uint64_t pool_tot_b = (uint64_t)total_b70_slots * SC_BYTES_PER_EXP + b70_tr_pool_bytes;
    fprintf(stderr, "glm53: B70 VRAM used=%.2f/%.2f GiB -> tiered pool: %d K3 (%.2fG) + %d Q2 (%.2fG) + %d Q1 (%.2fG) = %d exps + %d stage (%.2f GiB; kv=%.0fM, kda=%.0fM)\n",
            v_used / (1024.0*1024.0*1024.0), v_usable / (1024.0*1024.0*1024.0),
            n_k3_experts, n_k3_experts * (double)TR_SLOT_BYTES / (1024.0*1024.0*1024.0),
            n_q2_experts, n_q2_experts * (double)Q2_SLOT_BYTES / (1024.0*1024.0*1024.0),
            n_q1_experts, n_q1_experts * (double)Q1_SLOT_BYTES / (1024.0*1024.0*1024.0),
            n_b70_experts, N_STAGE_B70, pool_tot_b / (1024.0*1024.0*1024.0),
            kv_lent_bytes / (1024.0*1024.0), kda_lent_bytes / (1024.0*1024.0));

    b70_sc_pool = valloc((uint64_t)total_b70_slots * SC_BYTES_PER_EXP, 1).va;
    b70_tr_pool = valloc(b70_tr_pool_bytes, 1).va;
    b70_q2_pool = b70_tr_pool + b70_q2_off;
    b70_q1_pool = b70_tr_pool + b70_q1_off;

    // 8. Load ALL main (+ MTP when present!) expert scales into permanent host/Metal buffer (page-aligned mmap!)
    int nvme_thr = 16;
    if (const char *s = getenv("GLM53_NVME_THREADS")) nvme_thr = std::clamp(atoi(s), 1, 32);
    nvme_pool.init(nvme_thr);
    const int n_sc_exp = (int)experts.size();
    host_scales_bytes = ((size_t)n_sc_exp * SC_BYTES_PER_EXP + 16383ULL) & ~16383ULL;
    host_scales = (uint16_t *)mmap(nullptr, host_scales_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (host_scales == MAP_FAILED) { fprintf(stderr, "glm53: mmap host_scales failed!\n"); return false; }
    {
      double ts0 = now_ms();
      std::vector<NvmeReq> sreqs;
      sreqs.reserve((size_t)n_sc_exp * 6);
      for (int gid = 0; gid < n_sc_exp; ++gid) {
        const ExpertDesc &ed = experts[(size_t)gid];
        uint8_t *dst = (uint8_t *)host_scales + (size_t)gid * SC_BYTES_PER_EXP;
        for (int j = 0; j < 6; ++j)
          sreqs.push_back({pf_shard_fds[ed.sc_sid[j]], ed.sc_off[j], dst + SC_PART_OFF[j], (size_t)SC_PART_BYTES[j]});
      }
      nvme_pool.read_batch(sreqs);
      fprintf(stderr, "glm53: loaded all %d expert scales (%.1f MiB) in %.0f ms (nvme_thr=%d)\n",
              n_sc_exp, host_scales_bytes / (1024.0 * 1024.0), now_ms() - ts0, nvme_thr);
    }

    // 9. Populate B70 elastic hot slots [N_STAGE_B70 .. total_b70_slots - 1] (and optional MTP-Q2 via staging!)
    // Compute planned RAM slot count early so water-filling placement (GLM53_HYB_PLACEMENT=1) partitions B70 & RAM disjointly!
    n_ram_slots = (req_ram_slots > 0) ? req_ram_slots : (ram_q2_mode ? 1440 : 960);
    if (oracle_ring_slots > 0) {
      int ram_cap = ram_q2_mode ? 1536 : 1280;
      if (n_ram_slots > ram_cap) n_ram_slots = ram_cap;
    }
    std::vector<int> b70_order, ram_order, ubc_order;
    b70_order.reserve((size_t)n_b70_experts);
    ram_order.reserve((size_t)n_ram_slots);
    zero_usb_mask = 0ULL;
    if (zero_usb_z > 0 || minimax_all || adaptive_z_bias > 0) {
      // Sprint 33A+33C+35B: Over-Provisioned Zero-USB / Adaptive-Bias KDA + Minimax Asymmetric Layer-Tier Placement!
      // When adaptive_z_bias > 0 (and zero_usb_z == 0): pre-concentrate top KDA layers (ml>=4 && !is_dsa) in B70
      // while leaving zero_usb_mask=0ULL so EVERY layer starts 100% Hybrid and locks into Adaptive Zero-USB only when live hit >= thresh!
      std::vector<int> l_prior[42];
      std::vector<float> l_cdf[42];
      float l_conc[42] = {};
      for (int ml = 0; ml < 42; ++ml) l_prior[ml].reserve(N_EXPERT);
      std::vector<float> g_w(N_MAIN_EXP, 0.0f);
      for (int r = 0; r < N_MAIN_EXP; ++r) {
        int gid = (int)prior[(size_t)r];
        if (gid < 0 || gid >= N_MAIN_EXP) continue;
        float w = powf(((float)r + 64.0f) / 64.0f, -0.58f);
        g_w[(size_t)gid] = w;
        l_prior[gid / N_EXPERT].push_back(gid);
      }
      for (int ml = 0; ml < 42; ++ml) {
        float tot = 0.0f;
        for (int gid : l_prior[ml]) tot += g_w[(size_t)gid];
        if (tot < 1e-9f) tot = 1.0f;
        l_cdf[ml].resize(l_prior[ml].size() + 1, 0.0f);
        for (size_t i = 0; i < l_prior[ml].size(); ++i) l_cdf[ml][i + 1] = l_cdf[ml][i] + g_w[(size_t)l_prior[ml][i]] / tot;
        size_t k120 = std::min<size_t>(120, l_prior[ml].size());
        l_conc[ml] = l_cdf[ml][k120];
      }
      int Z = 0;
      std::vector<int> z_mls, h_mls;
      if (zero_usb_z > 0) {
        std::vector<int> by_conc(42);
        for (int ml = 0; ml < 42; ++ml) by_conc[(size_t)ml] = ml;
        std::sort(by_conc.begin(), by_conc.end(), [&](int a, int b) { return l_conc[a] > l_conc[b]; });
        Z = std::clamp(zero_usb_z, 1, 32);
        z_mls.assign(by_conc.begin(), by_conc.begin() + Z);
        h_mls.assign(by_conc.begin() + Z, by_conc.end());
        for (int ml : z_mls) zero_usb_mask |= (1ULL << ml);
      } else if (adaptive_z_bias > 0) {
        std::vector<int> kda_elig;
        for (int ml = 0; ml < 42; ++ml) {
          if (ml >= 4 && !layers[N_DENSE_L + ml].is_dsa) kda_elig.push_back(ml);
          else h_mls.push_back(ml);
        }
        std::sort(kda_elig.begin(), kda_elig.end(), [&](int a, int b) { return l_conc[a] > l_conc[b]; });
        Z = std::min(adaptive_z_bias, (int)kda_elig.size());
        for (int i = 0; i < (int)kda_elig.size(); ++i) {
          if (i < Z) z_mls.push_back(kda_elig[(size_t)i]);
          else       h_mls.push_back(kda_elig[(size_t)i]);
        }
        // IMPORTANT: Leave zero_usb_mask = 0ULL! Adaptive Zero-USB locks z_mls cleanly once live hit >= thresh!
        for (int ml : z_mls) adaptive_z_bias_mask |= (1ULL << ml);
      } else {
        for (int ml = 0; ml < 42; ++ml) h_mls.push_back(ml);
      }
      const float cos_ram = ram_q2_mode ? 0.84f : 1.00f;
      const int ubc_b = (decode_cache && ubc_warm_n > 0) ? ubc_warm_n : 0;

      auto alloc_group = [&](const std::vector<int> &mls, int b_k3, int b_q2,
                             std::vector<int> &out_k3, std::vector<int> &out_q2,
                             float &min_rho, float &avg_h) {
        out_k3.assign(42, 0); out_q2.assign(42, 0);
        if (mls.empty()) { min_rho = 1.0f; avg_h = 1.0f; return; }
        auto get_rho = [&](int ml) -> float {
          int nk = out_k3[(size_t)ml], nq = out_q2[(size_t)ml];
          float hk = l_cdf[ml][(size_t)nk];
          float hq = l_cdf[ml][(size_t)(nk + nq)] - hk;
          float h  = hk + hq;
          if (h <= 1e-9f) return 0.0f;
          float cb = (hk + hq * cos_ram) / h;
          return sqrtf(h) * cb;
        };
        for (int s = 0; s < b_k3; ++s) {
          int best_ml = -1; float best_r = 1e9f;
          for (int ml : mls) {
            if (out_k3[(size_t)ml] >= (int)l_prior[ml].size()) continue;
            float r = get_rho(ml);
            if (r < best_r) { best_r = r; best_ml = ml; }
          }
          if (best_ml < 0) break;
          out_k3[(size_t)best_ml]++;
        }
        for (int s = 0; s < b_q2; ++s) {
          int best_ml = -1; float best_r = 1e9f;
          for (int ml : mls) {
            if (out_k3[(size_t)ml] + out_q2[(size_t)ml] >= (int)l_prior[ml].size()) continue;
            float r = get_rho(ml);
            if (r < best_r) { best_r = r; best_ml = ml; }
          }
          if (best_ml < 0) break;
          out_q2[(size_t)best_ml]++;
        }
        min_rho = 1e9f; avg_h = 0.0f;
        for (int ml : mls) {
          float r = get_rho(ml);
          if (r < min_rho) min_rho = r;
          avg_h += l_cdf[ml][(size_t)(out_k3[(size_t)ml] + out_q2[(size_t)ml])];
        }
        avg_h /= (float)mls.size();
      };

      int best_bz = 0; float best_om = -1.0f; float best_zh = 0.0f, best_hh = 0.0f;
      std::vector<int> best_zk3, best_zq2, best_hk3, best_hq2;
      int z_ram_per_l = 0, z_ubc_per_l = 0;
      if (Z == 0) {
        best_zk3.assign(42, 0); best_zq2.assign(42, 0);
        if (ram_q2_mode) alloc_group(h_mls, n_b70_experts + ubc_b, n_ram_slots, best_hk3, best_hq2, best_om, best_hh);
        else             alloc_group(h_mls, n_b70_experts + n_ram_slots + ubc_b, 0, best_hk3, best_hq2, best_om, best_hh);
        best_zh = 1.0f;
      } else if (zero_usb_z == 0 && adaptive_z_bias > 0) {
        // Sprint 35C: Goldilocks Gentle Adaptive-Z Bias — NEVER starve ml=0..3/DSA below ~60 B70/L,
        // AND give every z_mls layer 18 RAM Q2 + 8 UBC K3 so pre-lock & CODE/REAS have ZERO raw SSD spikes!
        int z_e = (zero_usb_z_min_e > 0) ? zero_usb_z_min_e : 86;
        int min_h_b70 = (int)h_mls.size() * 58;
        int max_bz = std::max(0, n_b70_experts - min_h_b70);
        best_bz = std::min(max_bz, Z * z_e);
        int bh = n_b70_experts - best_bz;
        z_ram_per_l = (ram_q2_mode && n_ram_slots >= Z * 18) ? 18 : 0;
        z_ubc_per_l = (ubc_b >= Z * 8) ? 8 : 0;
        int h_ram_b = n_ram_slots - Z * z_ram_per_l;
        int h_ubc_b = ubc_b - Z * z_ubc_per_l;
        float rz = 0.0f, rh = 0.0f;
        alloc_group(z_mls, best_bz, 0, best_zk3, best_zq2, rz, best_zh);
        if (ram_q2_mode) alloc_group(h_mls, bh + h_ubc_b, h_ram_b, best_hk3, best_hq2, rh, best_hh);
        else             alloc_group(h_mls, bh + h_ram_b + h_ubc_b, 0, best_hk3, best_hq2, rh, best_hh);
        best_om = std::min(rz, rh);
      } else if (zero_usb_z_min_e > 0) {
        int max_bz = std::max(0, n_b70_experts - (int)h_mls.size() * 16);
        best_bz = std::min(max_bz, Z * zero_usb_z_min_e);
        int bh = n_b70_experts - best_bz;
        float rz = 0.0f, rh = 0.0f;
        alloc_group(z_mls, best_bz, 0, best_zk3, best_zq2, rz, best_zh);
        if (ram_q2_mode) alloc_group(h_mls, bh + ubc_b, n_ram_slots, best_hk3, best_hq2, rh, best_hh);
        else             alloc_group(h_mls, bh + n_ram_slots + ubc_b, 0, best_hk3, best_hq2, rh, best_hh);
        best_om = std::min(rz, rh);
      } else {
        int min_bh = std::min(n_b70_experts / 4, (int)h_mls.size() * 8);
        for (int bz = 0; bz <= n_b70_experts - min_bh; bz += 16) {
          int bh = n_b70_experts - bz;
          std::vector<int> zk3, zq2, hk3, hq2;
          float rz = 0.0f, hz = 0.0f, rh = 0.0f, hh = 0.0f;
          alloc_group(z_mls, bz, 0, zk3, zq2, rz, hz);
          if (ram_q2_mode) alloc_group(h_mls, bh + ubc_b, n_ram_slots, hk3, hq2, rh, hh);
          else             alloc_group(h_mls, bh + n_ram_slots + ubc_b, 0, hk3, hq2, rh, hh);
          float om = std::min(rz, rh);
          if (om > best_om) {
            best_om = om; best_bz = bz; best_zh = hz; best_hh = hh;
            best_zk3 = std::move(zk3); best_zq2 = std::move(zq2);
            best_hk3 = std::move(hk3); best_hq2 = std::move(hq2);
          }
        }
      }
      // Split H-layer exact K=3 budget into B70 (bh hottest) vs UBC (ubc_b) vs RAM (n_ram_slots)!
      int bh_tot = n_b70_experts - best_bz;
      std::vector<int> h_b70_n(42, 0), h_ram_n(42, 0), h_ubc_n(42, 0);
      {
        int rem_bh = bh_tot;
        while (rem_bh > 0) {
          bool prog = false;
          for (int ml : h_mls) {
            if (rem_bh <= 0) break;
            if (h_b70_n[(size_t)ml] < best_hk3[(size_t)ml]) { h_b70_n[(size_t)ml]++; rem_bh--; prog = true; }
          }
          if (!prog) break;
        }
        if (ram_q2_mode) {
          // Put hottest bh_tot in B70 K3, next n_ram_slots in M4 RAM Q2, next ubc_b in Tier-2.5 UBC K3!
          for (int ml : h_mls) {
            h_ram_n[(size_t)ml] = best_hq2[(size_t)ml];
            h_ubc_n[(size_t)ml] = std::max(0, best_hk3[(size_t)ml] - h_b70_n[(size_t)ml]);
          }
        } else {
          // Pure exact K=3: hottest bh_tot in B70, next n_ram_slots in RAM SLRU, next ubc_b in UBC!
          int rem_ram = n_ram_slots;
          while (rem_ram > 0) {
            bool prog = false;
            for (int ml : h_mls) {
              if (rem_ram <= 0) break;
              int avail = best_hk3[(size_t)ml] - h_b70_n[(size_t)ml] - h_ram_n[(size_t)ml];
              if (avail > 0) { h_ram_n[(size_t)ml]++; rem_ram--; prog = true; }
            }
            if (!prog) break;
          }
          for (int ml : h_mls) {
            h_ubc_n[(size_t)ml] = std::max(0, best_hk3[(size_t)ml] - h_b70_n[(size_t)ml] - h_ram_n[(size_t)ml]);
          }
        }
      }
      // Sprint 34A: Per-layer balanced K=3 vs B70-Q2 split!
      // Guarantees every layer (incl. sensitive early ml=0..3 & DSA!) gets its hottest ~floor(n_k3/42) experts in exact K=3,
      // while remaining B70 slots use T1B B70-Q2 (6 MiB/exp, 1.5x more experts/GiB, 456 GB/s)!
      int b70_cnt[42] = {};
      for (int ml : z_mls) b70_cnt[ml] = best_zk3[(size_t)ml];
      for (int ml : h_mls) b70_cnt[ml] = h_b70_n[(size_t)ml];
      int k3_cnt[42] = {};
      if (n_q2_experts > 0 || n_q1_experts > 0) {
        int rem_k3 = n_k3_experts;
        // Sprint 36C: Sensitive-layer exact K=3 priority (ml<4 || is_dsa get sens_k3_min FIRST -> higher quality + more KDA B70-Q2!)
        if (sens_k3_min > 0) {
          for (int step = 0; step < sens_k3_min && rem_k3 > 0; ++step) {
            bool prog = false;
            for (int ml = 0; ml < 42 && rem_k3 > 0; ++ml) {
              if (ml < 4 || layers[N_DENSE_L + ml].is_dsa) {
                if (k3_cnt[ml] < b70_cnt[ml]) { k3_cnt[ml]++; rem_k3--; prog = true; }
              }
            }
            if (!prog) break;
          }
          while (rem_k3 > 0) {
            bool prog = false;
            for (int ml = 4; ml < 42 && rem_k3 > 0; ++ml) {
              if (!layers[N_DENSE_L + ml].is_dsa && k3_cnt[ml] < b70_cnt[ml]) { k3_cnt[ml]++; rem_k3--; prog = true; }
            }
            if (!prog) break;
          }
        }
        while (rem_k3 > 0) {
          bool prog = false;
          for (int ml = 0; ml < 42 && rem_k3 > 0; ++ml) {
            if (k3_cnt[ml] < b70_cnt[ml]) { k3_cnt[ml]++; rem_k3--; prog = true; }
          }
          if (!prog) break;
        }
      } else {
        for (int ml = 0; ml < 42; ++ml) k3_cnt[ml] = b70_cnt[ml];
      }
      std::vector<std::pair<int, int>> b70_k3_ranked, b70_q2_ranked; // (global_rank, gid)
      std::vector<int> g_rank(N_MAIN_EXP, N_MAIN_EXP);
      for (int r = 0; r < N_MAIN_EXP; ++r) g_rank[(size_t)prior[(size_t)r]] = r;
      for (int ml : z_mls) {
        int nb = b70_cnt[ml];
        for (int i = 0; i < nb && i < (int)l_prior[ml].size(); ++i) {
          int gid = l_prior[ml][(size_t)i];
          if (i < k3_cnt[ml]) b70_k3_ranked.push_back({g_rank[(size_t)gid], gid});
          else                b70_q2_ranked.push_back({g_rank[(size_t)gid], gid});
        }
        for (int i = nb; i < nb + z_ram_per_l && i < (int)l_prior[ml].size(); ++i) ram_order.push_back(l_prior[ml][(size_t)i]);
        for (int i = nb + z_ram_per_l; i < nb + z_ram_per_l + z_ubc_per_l && i < (int)l_prior[ml].size(); ++i) ubc_order.push_back(l_prior[ml][(size_t)i]);
      }
      for (int ml : h_mls) {
        int nb = h_b70_n[(size_t)ml], nr = h_ram_n[(size_t)ml], nu = h_ubc_n[(size_t)ml];
        for (int i = 0; i < nb && i < (int)l_prior[ml].size(); ++i) {
          int gid = l_prior[ml][(size_t)i];
          if (i < k3_cnt[ml]) b70_k3_ranked.push_back({g_rank[(size_t)gid], gid});
          else                b70_q2_ranked.push_back({g_rank[(size_t)gid], gid});
        }
        for (int i = nb; i < nb + nr && i < (int)l_prior[ml].size(); ++i) ram_order.push_back(l_prior[ml][(size_t)i]);
        for (int i = nb + nr; i < nb + nr + nu && i < (int)l_prior[ml].size(); ++i) ubc_order.push_back(l_prior[ml][(size_t)i]);
      }
      std::sort(b70_k3_ranked.begin(), b70_k3_ranked.end());
      std::sort(b70_q2_ranked.begin(), b70_q2_ranked.end());
      for (const auto &pr : b70_k3_ranked) if ((int)b70_order.size() < n_b70_experts) b70_order.push_back(pr.second);
      for (const auto &pr : b70_q2_ranked) if ((int)b70_order.size() < n_b70_experts) b70_order.push_back(pr.second);
      std::sort(ram_order.begin(), ram_order.end(), [&](int a, int b) { return g_rank[(size_t)a] < g_rank[(size_t)b]; });
      std::sort(ubc_order.begin(), ubc_order.end(), [&](int a, int b) { return g_rank[(size_t)a] < g_rank[(size_t)b]; });
      fprintf(stderr, "glm53: Sprint 34A Tiered Minimax Placement (Z=%d ZeroUSB / H=%d Hyb, mask=0x%011llx): B70=%d/%d (%zu K3 + %zu Q2) + RAM=%zu + UBC=%zu (min_rho=%.4f, Z_h=%.1f%%, H_h=%.1f%%)\n",
              Z, 42 - Z, (unsigned long long)zero_usb_mask, best_bz, bh_tot,
              b70_k3_ranked.size(), b70_q2_ranked.size(), ram_order.size(), ubc_order.size(),
              best_om, best_zh * 100.0f, best_hh * 100.0f);
    } else if (hyb_placement) {
      int dsa_b70_cnt[42] = {};
      for (int r = 0; r < N_MAIN_EXP; ++r) {
        int gid = (int)prior[(size_t)r];
        int ml  = gid / N_EXPERT;
        bool is_dsa = ((ml & 3) == 0);
        if (is_dsa) {
          if (dsa_b70_cnt[ml] < hyb_dsa_b70 && (int)b70_order.size() < n_b70_experts) {
            b70_order.push_back(gid); dsa_b70_cnt[ml]++;
          } else if ((int)ram_order.size() < n_ram_slots) {
            ram_order.push_back(gid);
          } else if ((int)b70_order.size() < n_b70_experts) {
            b70_order.push_back(gid);
          }
        } else {
          if ((int)b70_order.size() < n_b70_experts) b70_order.push_back(gid);
          else if ((int)ram_order.size() < n_ram_slots) ram_order.push_back(gid);
        }
      }
      fprintf(stderr, "glm53: Sprint 31A water-filling placement -> %zu B70 (dsa_cap=%d/L) + %zu RAM (11 DSA-dedicated, ZERO dup!)\n",
              b70_order.size(), hyb_dsa_b70, ram_order.size());
    } else {
      for (int r = 0; r < n_b70_experts && r < N_MAIN_EXP; ++r) b70_order.push_back((int)prior[(size_t)r]);
      for (int r = n_b70_experts; r < N_MAIN_EXP && (int)ram_order.size() < n_ram_slots; ++r) ram_order.push_back((int)prior[(size_t)r]);
    }

    if (has_mtp && !mtp_offload && mtp_q2_mode) {
      double tmq0 = now_ms();
      std::vector<uint8_t> mwave((size_t)N_STAGE_B70 * TR_SLOT_BYTES);
      for (int e0 = 0; e0 < N_EXPERT; e0 += N_STAGE_B70) {
        int wn = std::min(N_STAGE_B70, N_EXPERT - e0);
        std::vector<NvmeReq> mreqs; mreqs.reserve((size_t)wn * 3);
        for (int j = 0; j < wn; ++j) {
          enqueue_expert_trellis_reqs(N_MAIN_EXP + e0 + j, mwave.data() + (size_t)j * TR_SLOT_BYTES, false, mreqs);
        }
        nvme_pool.read_batch(mreqs);
        if (b70_has_bcs(b70)) {
          b70_bcs_h2d_nowait(b70, b70_tr_pool, mwave.data(), (size_t)wn * TR_SLOT_BYTES, 0, 1, nullptr);
          b70_bcs_wait(b70, 15.0);
        } else {
          b70_h2d_fast(b70, b70_tr_pool, mwave.data(), (size_t)wn * TR_SLOT_BYTES);
        }
        quantize_stage_to_va(0, mtp.tr_pool + (uint64_t)e0 * Q2_SLOT_BYTES, wn, false);
      }
      b70_h2d_fast(b70, mtp.sc_pool, host_scales + (size_t)N_MAIN_EXP * 18432ULL, (size_t)N_EXPERT * SC_BYTES_PER_EXP);
      fprintf(stderr, "glm53: quantized & uploaded 288 MTP-Q2 experts (1.69 GiB, +864 MiB VRAM saved!) in %.1f s\n",
              (now_ms() - tmq0) / 1000.0);
    }

    exp_b70_slot.assign(N_MAIN_EXP, -1);
    b70_slot_gid.assign(total_b70_slots, -1);
    b70_slot_ref.assign(total_b70_slots, 0);
    b70_core_end   = N_STAGE_B70 + (n_b70_experts * b70_core_pct) / 100; // Protect top universal prior core from dyn_promo!
    b70_clock_hand = std::max(promo_zone_lo(), promo_zone_end() - 1);
    router_tot_counts.assign(N_MAIN_EXP, 0);
    exp_freq.assign(N_MAIN_EXP, 0.25f);
    for (int r = 0; r < N_MAIN_EXP; ++r) {
      int g = (int)prior[(size_t)r];
      if (g >= 0 && g < N_MAIN_EXP) exp_freq[(size_t)g] = 16.0f * powf(((float)r + 64.0f) / 64.0f, -0.45f);
    }
    freq_decay_toks = 0;
    ghost_hits.assign(N_MAIN_EXP, 0);
    ghost_decay_toks = 0;
    {
      double th0 = now_ms();
      // Double-buffered NVMe || USB4 H2D startup upload (hides ~9 s of SSD read behind USB4!)
      std::vector<uint16_t> b70_sc_host((size_t)n_b70_experts * 18432ULL);
      constexpr int W_B = 16;
      std::vector<uint8_t> wave_buf[2];
      wave_buf[0].resize((size_t)W_B * TR_SLOT_BYTES);
      wave_buf[1].resize((size_t)W_B * TR_SLOT_BYTES);
      if (n_b70_experts > 0) {
        // Upload in tier-aligned waves: K=3 directly into b70_tr_pool (W<=16), Q2/Q1 via staging [0..13] + on-GPU quantize!
        std::vector<std::pair<int, int>> waves; // (i0, wn)
        auto push_tier_waves = [&](int start_i, int count, int max_w) {
          for (int p = 0; p < count; p += max_w) waves.push_back({start_i + p, std::min(max_w, count - p)});
        };
        push_tier_waves(0, n_k3_experts, W_B);
        push_tier_waves(n_k3_experts, n_q2_experts, N_STAGE_B70);
        push_tier_waves(n_k3_experts + n_q2_experts, n_q1_experts, N_STAGE_B70);

        auto prep_wave_n = [&](int i0, int wn, int buf_idx, std::vector<NvmeReq> &reqs) {
          reqs.clear();
          reqs.reserve((size_t)wn * 3);
          for (int j = 0; j < wn; ++j) {
            int gid = b70_order[(size_t)(i0 + j)];
            int bsl = N_STAGE_B70 + i0 + j;
            exp_b70_slot[(size_t)gid] = bsl;
            b70_slot_gid[(size_t)bsl] = gid;
            int rank = i0 + j;
            uint8_t init_ref = (rank < (n_b70_experts * 35) / 100) ? 3u
                             : (rank < (n_b70_experts * 70) / 100) ? 2u : 1u;
            b70_slot_ref[(size_t)bsl] = init_ref;
            memcpy(b70_sc_host.data() + (size_t)(i0 + j) * 18432ULL,
                   host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
            enqueue_expert_trellis_reqs(gid, wave_buf[buf_idx].data() + (size_t)j * TR_SLOT_BYTES, false, reqs);
          }
        };
        std::vector<NvmeReq> reqs;
        if (!waves.empty()) {
          prep_wave_n(waves[0].first, waves[0].second, 0, reqs);
          nvme_pool.read_batch(reqs);
        }
        for (size_t w = 0; w < waves.size(); ++w) {
          int cur = (int)(w & 1), nxt = cur ^ 1;
          int i0 = waves[w].first, wn = waves[w].second;
          int bsl0 = N_STAGE_B70 + i0;
          bool is_k3 = (bsl0 < b70_k3_end);
          bool is_q1 = (bsl0 >= b70_q2_end);
          bool has_nxt = (w + 1 < waves.size());
          if (has_nxt) {
            prep_wave_n(waves[w + 1].first, waves[w + 1].second, nxt, reqs);
            nvme_pool.start_async(reqs);
          }
          uint64_t h2d_dst = is_k3 ? (b70_tr_pool + (uint64_t)bsl0 * TR_SLOT_BYTES) : b70_tr_pool;
          if (b70_has_bcs(b70)) {
            if (b70_bcs_h2d_nowait(b70, h2d_dst, wave_buf[cur].data(), (size_t)wn * TR_SLOT_BYTES, 0, 1, nullptr) != 0) {
              if (has_nxt) nvme_pool.wait_async();
              fprintf(stderr, "glm53: b70_bcs_h2d_nowait failed at wave %zu (i0=%d)!\n", w, i0);
              return false;
            }
            if (!is_k3) {
              if (b70_bcs_wait(b70, 15.0) != 0) {
                if (has_nxt) nvme_pool.wait_async();
                fprintf(stderr, "glm53: b70_bcs_wait failed at quant wave %zu!\n", w);
                return false;
              }
              quantize_stage_to_slots(0, bsl0, wn, is_q1);
            }
          } else {
            for (int j = 0; j < wn; ++j) {
              uint64_t dst_j = h2d_dst + (uint64_t)j * TR_SLOT_BYTES;
              if (!is_k3 && j + 1 == wn) {
                b70_h2d_fast(b70, dst_j, wave_buf[cur].data() + (size_t)j * TR_SLOT_BYTES, TR_SLOT_BYTES);
              } else {
                b70_h2d_fast_nowait(b70, dst_j, wave_buf[cur].data() + (size_t)j * TR_SLOT_BYTES, TR_SLOT_BYTES);
              }
            }
            if (!is_k3) quantize_stage_to_slots(0, bsl0, wn, is_q1);
          }
          if (has_nxt) nvme_pool.wait_async();
        }
        if (b70_has_bcs(b70)) {
          if (b70_bcs_h2d_nowait(b70, b70_sc_pool + (uint64_t)N_STAGE_B70 * SC_BYTES_PER_EXP,
                                 b70_sc_host.data(), b70_sc_host.size() * 2, 0, 1, nullptr) != 0 ||
              b70_bcs_wait(b70, 15.0) != 0) {
            fprintf(stderr, "glm53: b70_bcs_h2d_nowait failed uploading scales!\n");
            return false;
          }
        } else {
          b70_h2d_fast(b70, b70_sc_pool + (uint64_t)N_STAGE_B70 * SC_BYTES_PER_EXP,
                       b70_sc_host.data(), b70_sc_host.size() * 2);
        }
      }
      fprintf(stderr, "glm53: uploaded %d tiered hot experts (%d K3 + %d Q2 + %d Q1, %.2f GiB VRAM) to B70 in %.1f s (bcs_seq=%u)\n",
              n_b70_experts, n_k3_experts, n_q2_experts, n_q1_experts,
              (b70_tr_pool_bytes - (uint64_t)N_STAGE_B70 * TR_SLOT_BYTES) / (1024.0*1024.0*1024.0),
              (now_ms() - th0) / 1000.0, b70_bcs_seq(b70));
    }

    // 10. Allocate Mac mini RAM SLRU (K=3 9 MiB or Q2 6 MiB!) + Metal + Oracle Ring (Chunk 5!) + NVMe Ring (Chunk 7!)
    size_t ram_stride = ram_q2_mode ? Q2_SLOT_BYTES : TR_SLOT_STRIDE;
    lru.init(n_ram_slots, ram_stride);
    metal = exl3m_k3_create(host_scales, host_scales_bytes, lru.arena, lru.arena_bytes, ram_stride, 64, MAX_DEC_M);
    if (!metal) { fprintf(stderr, "glm53: exl3m_k3_create failed!\n"); return false; }

    oracle_gid_to_slot.assign(N_MAIN_EXP, -1);
    oracle_seen_cnt.assign(N_MAIN_EXP, 0u);
    oracle_flags.assign(N_MAIN_EXP, 0u);
    // Sprint 32B+32C: Free unused 288 MiB oracle_ring when MTP Layer-45 is active OR Q2 RAM > 1280 slots!
    if ((has_mtp && !getenv("GLM53_ORACLE_SLOTS")) || (ram_q2_mode && n_ram_slots > 1280)) oracle_ring_slots = 0;
    if (oracle_ring_slots > 0) {
      oracle_ring_bytes = (size_t)oracle_ring_slots * TR_SLOT_STRIDE;
      oracle_ring = (uint8_t *)mmap(nullptr, oracle_ring_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (oracle_ring == MAP_FAILED) { fprintf(stderr, "glm53: mmap oracle_ring failed!\n"); return false; }
      if (exl3m_k3_bind_chunk(metal, 5, oracle_ring, oracle_ring_bytes) != 0) return false;
      oracle_slot_gid.assign((size_t)oracle_ring_slots, -1);
      oracle_slot_layer.assign((size_t)oracle_ring_slots, -1);
      oracle_slot_skew.assign((size_t)oracle_ring_slots, 0u);
      oracle_slot_busy.assign((size_t)oracle_ring_slots, 0u);
      fprintf(stderr, "glm53: dedicated zero-pollution oracle prefetch ring %d slots (%.2f GiB, Metal chunk 5)\n",
              oracle_ring_slots, oracle_ring_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (!bg_filler.init(&experts, &pf_shard_fds, &shard_sizes, 3, metal, ram_q2_mode != 0)) {
      fprintf(stderr, "glm53: bg_filler.init failed!\n"); return false;
    }

    nvme_ring_bytes = (size_t)NVME_RING_SLOTS * TR_SLOT_STRIDE;
    nvme_ring = (uint8_t *)mmap(nullptr, nvme_ring_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (nvme_ring == MAP_FAILED) { fprintf(stderr, "glm53: mmap nvme_ring failed!\n"); return false; }
    if (exl3m_k3_register_extra(metal, nvme_ring, nvme_ring_bytes) != 0) return false;
    if (exl3m_k3_bind_chunk(metal, 7, nvme_ring, nvme_ring_bytes) != 0) return false;
    if (has_mtp && mtp_offload) {
      mtp_arena_bytes = (size_t)mtp_ram_slots * TR_SLOT_STRIDE;
      mtp_arena = (uint8_t *)mmap(nullptr, mtp_arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (mtp_arena == MAP_FAILED) { fprintf(stderr, "glm53: mmap mtp_arena failed!\n"); return false; }
      if (exl3m_k3_bind_chunk(metal, 6, mtp_arena, mtp_arena_bytes) != 0) return false;
      fprintf(stderr, "glm53: persistent MTP Metal LRU %d slots (%.2f GiB, chunk 6)\n",
              mtp_ram_slots, mtp_arena_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // Pre-warm RAM SLRU in REVERSE priority order (hottest RAM experts end up at MRU head!)
    {
      double tw0 = now_ms();
      int warm_n = (int)ram_order.size();
      std::vector<int> dummy_prot;
      if (!ram_q2_mode) {
        std::vector<NvmeReq> wreqs;
        wreqs.reserve((size_t)warm_n * 3);
        for (int k = warm_n - 1; k >= 0; --k) {
          int gid = ram_order[(size_t)k];
          bool hit = false;
          int sl = lru.lookup_or_evict(gid, hit, dummy_prot, 1);
          enqueue_expert_trellis_reqs(gid, lru.slot_raw(sl), false, wreqs);
        }
        nvme_pool.read_batch(wreqs);
      } else {
        // Sprint 31A: Stream K=3 from NVMe into 16K-aligned nvme_ring (16 exps/wave) -> quantize on M4 GPU -> RAM Q2 SLRU!
        constexpr int QW = 16;
        for (int k0 = warm_n - 1; k0 >= 0; k0 -= QW) {
          int wn = std::min(QW, k0 + 1);
          std::vector<NvmeReq> wreqs;
          wreqs.reserve((size_t)wn * 3);
          int sls[QW];
          for (int j = 0; j < wn; ++j) {
            int gid = ram_order[(size_t)(k0 - j)];
            bool hit = false;
            sls[j] = lru.lookup_or_evict(gid, hit, dummy_prot, 1);
            enqueue_expert_trellis_reqs(gid, nvme_ring + (size_t)j * TR_SLOT_BYTES, false, wreqs);
          }
          nvme_pool.read_batch(wreqs);
          // Quantize wave into contiguous nvme_ring tail (offset 16*9MiB = 144MiB -> well inside 64*9MiB=576MiB!) or directly per slot!
          uint8_t *q2_tmp = nvme_ring + (size_t)QW * TR_SLOT_BYTES;
          if (exl3m_quant_k3_to_q2(metal, nvme_ring, q2_tmp, wn) != 0) {
            fprintf(stderr, "glm53: exl3m_quant_k3_to_q2 failed during RAM pre-warm!\n");
            return false;
          }
          for (int j = 0; j < wn; ++j) {
            memcpy(lru.slot_raw(sls[j]), q2_tmp + (size_t)j * Q2_SLOT_BYTES, Q2_SLOT_BYTES);
            lru.slot_skew[(size_t)sls[j]] = 0u;
          }
        }
      }
      fprintf(stderr, "glm53: pre-warmed %d/%d RAM %s SLRU slots (%.2f GiB) in %.1f s (%s)\n",
              (int)lru.key_to_slot.size(), warm_n, ram_q2_mode ? "Q2" : "K3",
              warm_n * (double)(ram_q2_mode ? Q2_SLOT_BYTES : TR_SLOT_BYTES) / (1024.0*1024.0*1024.0),
              (now_ms() - tw0) / 1000.0, exl3m_k3_device_name(metal));
      // Sprint 25A: Bounded Tier-2.5 macOS UBC pre-warm (non-duplicated clean file-backed RAM, strictly <= ubc_warm_n!)
      exp_in_ubc_tier.assign(N_MAIN_EXP, 0);
      ubc_ring.clear();
      ubc_ring.reserve((size_t)std::max(0, ubc_warm_n));
      if (decode_cache && has_mtp && mtp_offload && mtp_ubc_warm) {
        double tm0 = now_ms();
        for (int i0 = 0; i0 < N_EXPERT; i0 += NVME_RING_SLOTS) {
          int wn = std::min(NVME_RING_SLOTS, N_EXPERT - i0);
          std::vector<NvmeReq> mreqs;
          mreqs.reserve((size_t)wn * 3);
          for (int j = 0; j < wn; ++j) {
            enqueue_expert_trellis_reqs(N_MAIN_EXP + i0 + j, nvme_ring + (size_t)j * TR_SLOT_BYTES, true, mreqs);
          }
          nvme_pool.read_batch(mreqs);
        }
        fprintf(stderr, "glm53: pre-warmed 288 MTP experts (2.53 GiB) into UBC in %.1f s\n", (now_ms() - tm0) / 1000.0);
      }
      if (decode_cache && ubc_warm_n > 0) {
        double tu0 = now_ms();
        std::vector<int> u_list;
        if (!ubc_order.empty()) {
          u_list = ubc_order;
          if ((int)u_list.size() > ubc_warm_n) u_list.resize((size_t)ubc_warm_n);
        } else {
          int u_start = n_b70_experts + warm_n;
          int u_cnt0 = std::min(ubc_warm_n, std::max(0, N_MAIN_EXP - u_start));
          u_list.reserve((size_t)u_cnt0);
          for (int k = 0; k < u_cnt0; ++k) u_list.push_back((int)prior[(size_t)(u_start + k)]);
        }
        int u_cnt = (int)u_list.size();
        // Reverse priority order so hottest Tier-2.5 experts sit at MRU head of macOS UBC!
        for (int i0 = u_cnt; i0 > 0; i0 -= NVME_RING_SLOTS) {
          int lo = std::max(0, i0 - NVME_RING_SLOTS);
          int wn = i0 - lo;
          std::vector<NvmeReq> ureqs;
          ureqs.reserve((size_t)wn * 3);
          for (int j = 0; j < wn; ++j) {
            int gid = u_list[(size_t)(i0 - 1 - j)];
            exp_in_ubc_tier[(size_t)gid] = 2; // Sprint 32C: 2 = verified warm in macOS UBC page cache!
            ubc_ring.push_back(gid);
            enqueue_expert_trellis_reqs(gid, nvme_ring + (size_t)j * TR_SLOT_BYTES, true, ureqs);
          }
          nvme_pool.read_batch(ureqs);
        }
        fprintf(stderr, "glm53: pre-warmed %d Tier-2.5 UBC experts (%.2f GiB) in %.1f s\n",
                u_cnt, u_cnt * (double)TR_SLOT_BYTES / (1024.0*1024.0*1024.0), (now_ms() - tu0) / 1000.0);
      }
    }

    int amx_w = 8;
    if (const char *s = getenv("GLM53_AMX_WORKERS")) amx_w = atoi(s);
    amx_pf.init(amx_w);
    amx_inited = true;

    for (int s = 0; s < MAX_SLOTS; ++s) { slots[s].pos = 0; slots[s].kv_base = 0; slots[s].mtp_pos = 0; }
    reset_slot(0, 0);

    b70_info(b70, &dss, &eus, &maxt, &v_used, &v_usable);
    fprintf(stderr, "glm53: READY in %.1f s! B70=%.2f/%.2f GiB (%d hot + %s), RAM=%d SLRU, T_grp=%d, max_ctx=%d\n",
            (now_ms() - t0) / 1000.0, v_used / (1024.0*1024.0*1024.0), v_usable / (1024.0*1024.0*1024.0),
            n_b70_experts, has_mtp ? (mtp_offload ? "MTP-M4" : "288 MTP-B70") : "0 MTP", n_ram_slots, pf_t_grp_max, max_ctx);
    return true;
  }

  // =========================================================================
  // Sprint 30: Multi-Precision Tier Geometry, On-GPU Quantize & Parallel Dispatch
  // =========================================================================
  inline uint64_t slot_byte_off(int s) const {
    if (s <= b70_k3_end) return (uint64_t)s * TR_SLOT_BYTES;
    if (s <= b70_q2_end) return b70_q2_off + (uint64_t)(s - b70_k3_end) * Q2_SLOT_BYTES;
    return b70_q1_off + (uint64_t)(s - b70_q2_end) * Q1_SLOT_BYTES;
  }
  inline size_t slot_weight_bytes(int s) const {
    if (s < b70_k3_end) return TR_SLOT_BYTES;
    if (s < b70_q2_end) return Q2_SLOT_BYTES;
    return Q1_SLOT_BYTES;
  }
  inline size_t slot_total_bytes(int s) const { return slot_weight_bytes(s) + SC_BYTES_PER_EXP; }
  inline int slot_for_byte_limit(uint64_t byte_end) const {
    if (byte_end >= b70_tr_pool_bytes) return total_b70_slots;
    if (byte_end >= b70_q1_off) return b70_q2_end + (int)((byte_end - b70_q1_off) / Q1_SLOT_BYTES);
    if (byte_end >= b70_q2_off) return b70_k3_end + (int)((byte_end - b70_q2_off) / Q2_SLOT_BYTES);
    return (int)(byte_end / TR_SLOT_BYTES);
  }
  inline uint64_t session_byte_end() const {
    uint64_t e = b70_tr_pool_bytes;
    if (kv_lent_active)   e -= kv_lent_bytes;
    if (kda_multi_active) e -= kda_lent_bytes;
    return e;
  }
  inline int session_end() const { return slot_for_byte_limit(session_byte_end()); }
  inline int promo_zone_end() const {
    if (n_q2_experts > 0) return std::min(b70_q2_end, b70_active_end);
    return b70_active_end;
  }
  inline int promo_zone_lo() const {
    int pe = promo_zone_end();
    if (n_q2_experts > 0) {
      int q2_core = b70_k3_end + (n_q2_experts * q2_core_pct) / 100;
      return std::min(q2_core, pe);
    }
    return std::min(b70_core_end, pe);
  }

  void quantize_stage_to_va(int stage_s0, uint64_t dst_va, int n_exps, bool is_q1) {
    if (n_exps <= 0) return;
    uint64_t src_va = b70_tr_pool + (uint64_t)stage_s0 * TR_SLOT_BYTES;
    int n_tiles = n_exps * 98304;
    uint64_t a[3] = {src_va, dst_va, (uint64_t)n_tiles};
    b70_batch_begin(b70);
    b70_batch_dispatch(b70, is_q1 ? e_quant_q1 : e_quant_q2, (uint32_t)((n_tiles + 3) / 4), 1, 1, 1, 1, 1, a, 3, 1);
    b70_batch_submit(b70, 15.0);
  }

  void quantize_stage_to_slots(int stage_s0, int dst_slot0, int n_exps, bool is_q1) {
    uint64_t dst_va = is_q1
        ? (b70_q1_pool + (uint64_t)(dst_slot0 - b70_q2_end) * Q1_SLOT_BYTES)
        : (b70_q2_pool + (uint64_t)(dst_slot0 - b70_k3_end) * Q2_SLOT_BYTES);
    quantize_stage_to_va(stage_s0, dst_va, n_exps, is_q1);
  }

  void emit_b70_moe_m1_tiered(bool is_down, uint64_t xh_va, uint64_t slot_va, uint64_t part_va,
                              int n_grps, int P, int flush_end) {
    bool has_q2 = (n_q2_experts > 0);
    bool has_q1 = (n_q1_experts > 0);
    uint32_t gx = is_down ? (uint32_t)(64 * n_grps * P) : (uint32_t)(32 * 2 * n_grps * P);
    if (n_k3_experts > 0 || (!has_q2 && !has_q1)) {
      uint64_t a[7] = {xh_va, b70_tr_pool, slot_va, part_va, (uint64_t)n_grps, (uint64_t)P, (uint64_t)b70_k3_end};
      b70_batch_dispatch(b70, is_down ? e_moe_dn1 : e_moe_gu1, gx, 1, 1, 1, 1, 1, a, 7,
                         (has_q2 || has_q1) ? 0 : flush_end);
    }
    if (has_q2) {
      uint64_t a[8] = {xh_va, b70_q2_pool, slot_va, part_va, (uint64_t)n_grps, (uint64_t)P,
                       (uint64_t)b70_k3_end, (uint64_t)b70_q2_end};
      b70_batch_dispatch(b70, is_down ? e_moe_q2_dn1 : e_moe_q2_gu1, gx, 1, 1, 1, 1, 1, a, 8,
                         has_q1 ? 0 : flush_end);
    }
    if (has_q1) {
      uint64_t a[8] = {xh_va, b70_q1_pool, slot_va, part_va, (uint64_t)n_grps, (uint64_t)P,
                       (uint64_t)b70_q2_end, (uint64_t)total_b70_slots};
      b70_batch_dispatch(b70, is_down ? e_moe_q1_dn1 : e_moe_q1_gu1, gx, 1, 1, 1, 1, 1, a, 8, flush_end);
    }
  }

  void emit_b70_moe_mb4_tiered(bool is_down, uint64_t xh_va, uint64_t slot_va, uint64_t cnt_va, uint64_t part_va,
                               int n_grps, int P, int flush_end,
                               bool run_k3 = true, bool run_q2 = true, bool run_q1 = true, bool force_k3_stage = false) {
    bool do_k3 = run_k3 && (force_k3_stage || n_k3_experts > 0 || (n_q2_experts == 0 && n_q1_experts == 0));
    bool do_q2 = run_q2 && (n_q2_experts > 0);
    bool do_q1 = run_q1 && (n_q1_experts > 0);
    uint32_t gx = is_down ? (uint32_t)(128 * n_grps * P) : (uint32_t)(64 * 2 * n_grps * P);
    if (do_k3) {
      uint64_t a[8] = {xh_va, b70_tr_pool, slot_va, cnt_va, part_va, (uint64_t)n_grps, (uint64_t)P, (uint64_t)b70_k3_end};
      b70_batch_dispatch(b70, is_down ? e_moe_dn4 : e_moe_gu4, gx, 1, 1, 1, 1, 1, a, 8,
                         (do_q2 || do_q1) ? 0 : flush_end);
    }
    if (do_q2) {
      uint64_t a[9] = {xh_va, b70_q2_pool, slot_va, cnt_va, part_va, (uint64_t)n_grps, (uint64_t)P,
                       (uint64_t)b70_k3_end, (uint64_t)b70_q2_end};
      b70_batch_dispatch(b70, is_down ? e_moe_q2_dn4 : e_moe_q2_gu4, gx, 1, 1, 1, 1, 1, a, 9,
                         do_q1 ? 0 : flush_end);
    }
    if (do_q1) {
      uint64_t a[9] = {xh_va, b70_q1_pool, slot_va, cnt_va, part_va, (uint64_t)n_grps, (uint64_t)P,
                       (uint64_t)b70_q2_end, (uint64_t)total_b70_slots};
      b70_batch_dispatch(b70, is_down ? e_moe_q1_dn4 : e_moe_q1_gu4, gx, 1, 1, 1, 1, 1, a, 9, flush_end);
    }
  }

  void advance_promo_transfer(size_t budget, bool allow_nowait_bcs, bool wait_on_finish,
                              bool &out_bcs_pending, bool evict_ram_now, int *out_evict_ram_gid) {
    if (promo.gid < 0) return;
    bool is_k3_dst = (promo.b70_slot < b70_k3_end);
    bool is_q2_dst = (!is_k3_dst && promo.b70_slot < b70_q2_end);
    bool is_q1_dst = (promo.b70_slot >= b70_q2_end);
    // Sprint 31A+34B: Direct 6.00 MiB T2 Column-Linear Q2 -> T1B B70 VNNI Q2 promotion (~0.10ms convert + BCS0 DMA)!
    if (ram_q2_mode) {
      if (!is_q2_dst) { promo = {-1, -1, -1, 0}; return; }
      if (promo.bytes_sent == 0) {
        if (promo_q2_vnni.size() < Q2_SLOT_BYTES) promo_q2_vnni.resize(Q2_SLOT_BYTES);
        if (exl3m_q2_collin_to_vnni(metal, lru.slot_raw(promo.ram_slot), promo_q2_vnni.data()) != 0) {
          promo = {-1, -1, -1, 0}; return;
        }
      }
      uint64_t dst_base = b70_q2_pool + (uint64_t)(promo.b70_slot - b70_k3_end) * Q2_SLOT_BYTES;
      size_t chunk = std::min(Q2_SLOT_BYTES - promo.bytes_sent, budget);
      const uint8_t *src_p = promo_q2_vnni.data() + promo.bytes_sent;
      if (b70_has_bcs(b70)) {
        b70_bcs_h2d_nowait(b70, dst_base + promo.bytes_sent, src_p, chunk, 0u, 1, nullptr);
        if (allow_nowait_bcs) out_bcs_pending = true;
        else                  b70_bcs_wait(b70, 15.0);
      } else {
        b70_h2d_fast(b70, dst_base + promo.bytes_sent, src_p, chunk);
      }
      stats.bytes_usb_h2d += chunk;
      promo.bytes_sent += chunk;
      if (promo.bytes_sent >= Q2_SLOT_BYTES) {
        if (!wait_on_finish && allow_nowait_bcs && b70_has_bcs(b70)) {
          // Sprint 34C: Race-free deferred commit! Never publish b70_slot or evict RAM until finish_step_promo_bcs() waits for BCS0!
          step_promo_commits.push_back({promo.gid, promo.b70_slot});
          promo = {-1, -1, -1, 0};
          return;
        }
        if (wait_on_finish && b70_has_bcs(b70)) { b70_bcs_wait(b70, 15.0); out_bcs_pending = false; }
        exp_b70_slot[(size_t)promo.gid]      = promo.b70_slot;
        b70_slot_gid[(size_t)promo.b70_slot] = promo.gid;
        b70_slot_ref[(size_t)promo.b70_slot] = (uint8_t)promo_init_ref;
        b70_exp_tbl_dirty = true;
        if (evict_ram_now) lru.evict_gid(promo.gid);
        if (out_evict_ram_gid) *out_evict_ram_gid = promo.gid;
        promo = {-1, -1, -1, 0};
        stats.b70_promos++;
      }
      return;
    }
    uint64_t dst_base = is_k3_dst
        ? (b70_tr_pool + (uint64_t)promo.b70_slot * TR_SLOT_BYTES)
        : (b70_tr_pool + (uint64_t)(N_STAGE_B70 - 1) * TR_SLOT_BYTES);
    size_t chunk = std::min(TR_SLOT_BYTES - promo.bytes_sent, budget);
    const uint8_t *src_p = lru.slot_data(promo.ram_slot) + promo.bytes_sent;
    if (b70_has_bcs(b70)) {
      b70_bcs_h2d_nowait(b70, dst_base + promo.bytes_sent, src_p, chunk, 0u, 1, nullptr);
      if (allow_nowait_bcs) out_bcs_pending = true;
      else                  b70_bcs_wait(b70, 15.0);
    } else {
      b70_h2d_fast(b70, dst_base + promo.bytes_sent, src_p, chunk);
    }
    stats.bytes_usb_h2d += chunk;
    promo.bytes_sent += chunk;
    if (promo.bytes_sent >= TR_SLOT_BYTES) {
      if (!is_k3_dst) {
        if (b70_has_bcs(b70)) { b70_bcs_wait(b70, 15.0); out_bcs_pending = false; }
        quantize_stage_to_slots(N_STAGE_B70 - 1, promo.b70_slot, 1, is_q1_dst);
      } else if (wait_on_finish && b70_has_bcs(b70)) {
        b70_bcs_wait(b70, 15.0);
        out_bcs_pending = false;
      }
      exp_b70_slot[(size_t)promo.gid]      = promo.b70_slot;
      b70_slot_gid[(size_t)promo.b70_slot] = promo.gid;
      b70_slot_ref[(size_t)promo.b70_slot] = (uint8_t)promo_init_ref;
      b70_exp_tbl_dirty = true;
      if (evict_ram_now) lru.evict_gid(promo.gid);
      if (out_evict_ram_gid) *out_evict_ram_gid = promo.gid;
      promo = {-1, -1, -1, 0};
      stats.b70_promos++;
    }
  }

  // =========================================================================
  // Elastic 11-DSA KV (16K perm -> 128K) & 34-KDA S_pool (Slot 0 -> 4 slots)
  // Stack from top of b70_tr_pool (byte-exact!): [pf_lent] | [kda_lent (C>1)] | [kv_lent (>16K or C>1)]
  // =========================================================================
  void finish_step_promo_bcs() {
    if (step_promo_bcs_pending) {
      b70_bcs_wait(b70, 15.0);
      step_promo_bcs_pending = false;
    }
    if (!step_promo_commits.empty()) {
      for (const auto &c : step_promo_commits) {
        int prev_g = b70_slot_gid[(size_t)c.b70_slot];
        if (prev_g >= 0 && prev_g != c.gid && exp_b70_slot[(size_t)prev_g] == c.b70_slot) {
          exp_b70_slot[(size_t)prev_g] = -1;
        }
        exp_b70_slot[(size_t)c.gid]      = c.b70_slot;
        b70_slot_gid[(size_t)c.b70_slot] = c.gid;
        b70_slot_ref[(size_t)c.b70_slot] = (uint8_t)promo_init_ref;
        lru.evict_gid(c.gid);
        stats.b70_promos++;
      }
      step_promo_commits.clear();
      b70_exp_tbl_dirty = true;
    }
  }

  void evict_b70_tail(int new_end) {
    finish_step_promo_bcs();
    if (new_end < N_STAGE_B70) new_end = N_STAGE_B70;
    for (int s = new_end; s < total_b70_slots; ++s) {
      int g = b70_slot_gid[(size_t)s];
      if (g >= 0) {
        exp_b70_slot[(size_t)g] = -1;
        b70_slot_gid[(size_t)s] = -1;
        b70_slot_ref[(size_t)s] = 0;
        b70_exp_tbl_dirty = true;
      }
    }
    if (promo.gid >= 0 && promo.b70_slot >= new_end) {
      promo.gid = -1; promo.ram_slot = -1; promo.b70_slot = -1; promo.bytes_sent = 0;
    }
    pending_b70_restore.clear();
    pending_b70_restore_pos = 0;
    if (b70_active_end > new_end) b70_active_end = new_end;
    int plo = promo_zone_lo(), phi = promo_zone_end();
    if (b70_clock_hand < plo || b70_clock_hand >= phi) {
      b70_clock_hand = std::max(plo, phi - 1);
    }
  }

  void ensure_kv_cap(int need_ctx) {
    if (need_ctx <= kv_cap_ctx || kv_lent_bytes == 0) return;
    if (kv_lent_bytes + (uint64_t)N_STAGE_B70 * TR_SLOT_BYTES > b70_tr_pool_bytes) {
      fprintf(stderr, "glm53: elastic KV OOM!\n"); exit(1);
    }
    uint64_t kv_off = b70_tr_pool_bytes - kv_lent_bytes;
    int kv_start = slot_for_byte_limit(kv_off);
    if (kv_start < N_STAGE_B70) { fprintf(stderr, "glm53: elastic KV OOM!\n"); exit(1); }
    evict_b70_tail(kv_start);
    auto al256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    uint64_t base = b70_tr_pool + kv_off;
    int live_pos = slots[0].pos;
    if (live_pos > 0) b70_batch_begin(b70);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) continue;
      DsaWeightsVA &D = layers[l].dsa;
      uint64_t n_kv = base; base += al256((uint64_t)max_ctx * 512ULL);
      uint64_t n_sc = base; base += al256((uint64_t)max_ctx * 16ULL * 2ULL);
      uint64_t n_kp = base; base += al256((uint64_t)(max_ctx / 4) * 128ULL * 2ULL);
      if (live_pos > 0) {
        int cp = std::min(live_pos, kv_cap_ctx);
        uint64_t n1 = ((uint64_t)cp * 512ULL) / 16ULL;
        uint64_t n2 = ((uint64_t)cp * 32ULL) / 16ULL;
        uint64_t n3 = ((uint64_t)((cp + 3) / 4) * 256ULL) / 16ULL;
        uint64_t a1[3] = {D.kv_cache, n_kv, n1};
        uint64_t a2[3] = {D.kv_sc,    n_sc, n2};
        uint64_t a3[3] = {D.k_pool,   n_kp, n3};
        if (n1) b70_batch_dispatch(b70, k_copy, (uint32_t)((n1 + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        if (n2) b70_batch_dispatch(b70, k_copy, (uint32_t)((n2 + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
        if (n3) b70_batch_dispatch(b70, k_copy, (uint32_t)((n3 + 15) / 16), 1, 1, 16, 1, 1, a3, 3, 0);
      }
      D.kv_cache = n_kv; D.kv_sc = n_sc; D.k_pool = n_kp;
    }
    if (live_pos > 0) b70_batch_submit(b70, 10.0);
    kv_lent_active = true;
    kv_cap_ctx = max_ctx;
    fprintf(stderr, "glm53: elastic KV expanded %d -> %d ctx (lent %.0f MiB / %d tail slots; %d active hot, live_copy=%d)\n",
            perm_kv_ctx, kv_cap_ctx, kv_lent_bytes / (1024.0*1024.0), total_b70_slots - kv_start, b70_active_end - N_STAGE_B70, live_pos);
  }

  void ensure_kda_multi_slots() {
    if (kda_multi_active) return;
    ensure_kv_cap(max_ctx);
    if (kv_lent_bytes + kda_lent_bytes + (uint64_t)N_STAGE_B70 * TR_SLOT_BYTES > b70_tr_pool_bytes) {
      fprintf(stderr, "glm53: elastic KDA OOM!\n"); exit(1);
    }
    uint64_t kda_off = b70_tr_pool_bytes - kv_lent_bytes - kda_lent_bytes;
    int kda_start = slot_for_byte_limit(kda_off);
    if (kda_start < N_STAGE_B70) { fprintf(stderr, "glm53: elastic KDA OOM!\n"); exit(1); }
    evict_b70_tail(kda_start);
    uint64_t base = b70_tr_pool + kda_off;
    const uint64_t s_slot_b = 64ULL * 16384ULL * 4ULL;
    const uint64_t s_all_b  = (uint64_t)MAX_SLOTS * s_slot_b;
    const uint64_t c_all_b  = (uint64_t)MAX_SLOTS * ((24576ULL * 3ULL * 2ULL + 255ULL) & ~255ULL);
    const uint64_t t_all_b  = (uint64_t)MAX_SLOTS * ((4ULL * 128ULL * 4ULL + 255ULL) & ~255ULL);
    bool copy_s0 = (slots[0].pos > 0);
    if (copy_s0) b70_batch_begin(b70);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (layers[l].is_dsa) {
        layers[l].dsa.tail_k_ckpt_multi = base; base += t_all_b;
        layers[l].dsa.tail_g_ckpt_multi = base; base += t_all_b;
        continue;
      }
      uint64_t n_sp = base; base += s_all_b;
      layers[l].kda.S_ckpt_multi    = base; base += s_all_b;
      layers[l].kda.conv_ckpt_multi = base; base += c_all_b;
      if (copy_s0) {
        uint64_t ns = s_slot_b / 16ULL;
        uint64_t ac[3] = {layers[l].kda.perm_S_slot0, n_sp, ns};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 0);
      }
      layers[l].kda.S_pool = n_sp;
    }
    if (copy_s0) b70_batch_submit(b70, 10.0);
    kda_multi_active = true;
    fprintf(stderr, "glm53: elastic KDA+ckpt expanded 1 -> %d slots (lent %d tail B70 slots; %d active hot, copy_s0=%d)\n",
            MAX_SLOTS, kda_lent_needed, b70_active_end - N_STAGE_B70, copy_s0 ? 1 : 0);
  }

  void queue_restore_tail(int from_slot, int to_slot) {
    if (from_slot < N_STAGE_B70) from_slot = N_STAGE_B70;
    if (to_slot > total_b70_slots) to_slot = total_b70_slots;
    if (from_slot >= to_slot || !nvme_ring || prior.empty()) return;
    std::vector<std::pair<int, int>> todo;
    todo.reserve((size_t)(to_slot - from_slot));
    int p_cursor = 0;
    for (int s = from_slot; s < to_slot; ++s) {
      if (b70_slot_gid[(size_t)s] >= 0) continue;
      while (p_cursor < N_MAIN_EXP && exp_b70_slot[(size_t)prior[(size_t)p_cursor]] >= 0) p_cursor++;
      if (p_cursor >= N_MAIN_EXP) break;
      int gid = (int)prior[(size_t)p_cursor++];
      todo.push_back({s, gid});
    }
    if (!todo.empty()) {
      pending_b70_restore = std::move(todo);
      pending_b70_restore_pos = 0;
    }
  }

  void release_session_lends(int need_ctx, bool need_multi) {
    int old_end = session_end();
    bool changed = false;
    if (!need_multi && kda_multi_active) {
      for (int l = 0; l < N_LAYERS; ++l) {
        if (!layers[l].is_dsa) {
          layers[l].kda.S_pool = layers[l].kda.perm_S_slot0;
          layers[l].kda.S_ckpt_multi = 0;
          layers[l].kda.conv_ckpt_multi = 0;
        } else {
          layers[l].dsa.tail_k_ckpt_multi = 0;
          layers[l].dsa.tail_g_ckpt_multi = 0;
        }
      }
      kda_multi_active = false;
      changed = true;
    }
    if (!need_multi && need_ctx <= perm_kv_ctx && kv_lent_active) {
      for (int l = 0; l < N_LAYERS; ++l) {
        if (layers[l].is_dsa) {
          layers[l].dsa.kv_cache = layers[l].dsa.perm_kv_cache;
          layers[l].dsa.kv_sc    = layers[l].dsa.perm_kv_sc;
          layers[l].dsa.k_pool   = layers[l].dsa.perm_k_pool;
        }
      }
      kv_lent_active = false;
      kv_cap_ctx = perm_kv_ctx;
      changed = true;
    }
    if (changed && pf_lent_start < 0) {
      int new_end = session_end();
      b70_active_end = new_end;
      queue_restore_tail(old_end, new_end);
      fprintf(stderr, "glm53: released session lends -> %d B70 slots active (%zu queued for idle restore)\n",
              b70_active_end - N_STAGE_B70, pending_b70_restore.size());
    }
  }

  // =========================================================================
  // Slot Reset (zeroes KDA conv/S & DSA tails for slot `slot`)
  // =========================================================================
  void reset_slot(int slot, int kv_base) {
    if (slot < 0 || slot >= MAX_SLOTS) return;
    if (slot > 0 || kv_base > 0) ensure_kda_multi_slots();
    slots[slot].pos = 0;
    slots[slot].kv_base = kv_base;
    slots[slot].mtp_pos = 0;

    b70_batch_begin(b70);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) {
        uint64_t conv_va = layers[l].kda.conv_pool + (uint64_t)slot * (24576ULL * 3ULL * 2ULL);
        uint64_t s_va    = layers[l].kda.S_pool    + (uint64_t)slot * (64ULL * 16384ULL * 4ULL);
        uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
        uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
        uint64_t a1[2] = {conv_va, nc};
        uint64_t a2[2] = {s_va, ns};
        b70_batch_dispatch(b70, k_zero, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 2, 0);
        b70_batch_dispatch(b70, k_zero, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 2, 0);
      } else {
        uint64_t tk = layers[l].dsa.tail_k + (uint64_t)slot * (4ULL * 128ULL * 4ULL);
        uint64_t tg = layers[l].dsa.tail_g + (uint64_t)slot * (4ULL * 128ULL * 4ULL);
        uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
        uint64_t a1[2] = {tk, nt}, a2[2] = {tg, nt};
        b70_batch_dispatch(b70, k_zero, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 2, 0);
        b70_batch_dispatch(b70, k_zero, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 2, 0);
      }
    }
    if (has_mtp && slot == 0) {
      uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
      uint64_t a1[2] = {mtp.dsa.tail_k, nt}, a2[2] = {mtp.dsa.tail_g, nt};
      b70_batch_dispatch(b70, k_zero, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 2, 0);
      b70_batch_dispatch(b70, k_zero, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 2, 0);
    }
    b70_batch_submit(b70, 5.0);
  }

  // =========================================================================
  // Core B70 Dispatch Building Blocks (used inside an open b70_batch_begin!)
  // =========================================================================
  inline void esimd_dispatch(const B70Kernel *k, uint32_t total_thr, int max_lx,
                             const uint64_t *args, int n_args, int flush_after) {
    uint32_t lx = 1u;
    if (max_lx > 1) {
      for (uint32_t cand : {64u, 32u, 16u, 8u, 4u}) {
        if ((int)cand <= max_lx && (total_thr % cand) == 0u) { lx = cand; break; }
      }
    }
    b70_batch_dispatch(b70, k, total_thr / lx, 1, 1, lx, 1, 1, args, n_args, flush_after);
  }

  inline int vnni_opt_lx(uint32_t gx) const {
    if (esimd_vnni_lx <= 1) return 1;
    if (gx >= 8192u) return std::min(esimd_vnni_lx, 64);
    if (gx >= 2048u) return std::min(esimd_vnni_lx, 32);
    return std::min(esimd_vnni_lx, 16);
  }

  void emit_exl3(uint64_t x_f16, const Exl3MatVA &W, uint64_t y_out, bool y_is_f16,
                 int M, uint64_t part_va = 0, int force_P = 0,
                 uint64_t w_vnni_va = 0, uint64_t w_vnni_bytes = 0,
                 uint64_t predeq_va = 0, int flush_after = 1)
  {
    if (part_va == 0) part_va = d_part0;
    const int K = W.K_dim, N = W.N_dim, b = W.bits;
    if (M == 1) {
      int P = force_P ? force_P : ((N <= 512) ? 64 : ((N <= 8192) ? 32 : 8));
      if (N == VOCAB) P = 4;
      uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ah, 6, 1);
      uint64_t ag[6] = {d_xh_blk, W.trellis, part_va, (uint64_t)K, (uint64_t)N, (uint64_t)P};
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((N / 64) * P), 1, 1, 1, 1, 1, ag, 6, 1);
      uint64_t ar[6] = {part_va, W.svh, y_out, 1ULL, (uint64_t)N, (uint64_t)P};
      b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(N / 128), 1, 1, 1, 1, 1, ar, 6, flush_after);
      return;
    }

    // Sprint 16 + 18A: One-shot Folded Plain Pre-VNNI -> Direct 2D-LSC XMX 32x32 GEMM (L1$-pinned WG!)
    const bool can_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir && e_gemm_vnni_dir16);
    if (predeq_va != 0 && use_vnni_gemm && can_dir && M >= 2 && force_P == 0 && ((K & 127) == 0) && ((N & 127) == 0)) {
      uint64_t agd[6] = {x_f16, predeq_va, y_out, (uint64_t)M, (uint64_t)K, (uint64_t)N};
      uint32_t gx = (uint32_t)((N / 32) * ((M + 31) / 32));
      esimd_dispatch(y_is_f16 ? e_gemm_vnni_dir16 : e_gemm_vnni_dir, gx, vnni_opt_lx(gx), agd, 6, flush_after);
      return;
    }

    // Sprint 13B: One-shot Per-Layer Pre-VNNI FP16 cache -> ZERO per-chunk trellis dequantization + SW_N=8 L2 reuse!
    if (predeq_va != 0 && use_vnni_gemm && M >= 128 && force_P == 0 && e_gemm_vnni && ((N / 16) & 1) == 0) {
      int tot_nt = N / 16;
      int Mp = ((M + 31) / 32) * 32;
      uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
      uint64_t agm[9] = {d_xh_blk, predeq_va, part_va, (uint64_t)M, (uint64_t)K, (uint64_t)N,
                         (uint64_t)Mp, 0ULL, (uint64_t)tot_nt};
      uint32_t gx = (uint32_t)((tot_nt / 2) * (Mp / 32));
      esimd_dispatch(e_gemm_vnni, gx, vnni_opt_lx(gx), agm, 9, 1);
      uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N, 1ULL};
      b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(M * (N / 128)), 1, 1, 1, 1, 1, ar, 6, 1);
      return;
    }

    // Sprint 10D: Two-Stage Dequant -> Pre-VNNI FP16 + Pure XMX 32x32 GEMM (M>=128, N>=2048 -> 100% occupancy!)
    if (use_vnni_gemm && M >= 128 && N >= 2048 && w_vnni_va != 0 && force_P == 0 &&
        (b == 3 || b == 4 || b == 5) && e_deq_vnni[b] && e_gemm_vnni && ((N / 16) & 1) == 0) {
      int max_nt = (int)((w_vnni_bytes / ((uint64_t)K * 2ULL)) / 16ULL) & ~1;
      if (vnni_l2_mb > 0) {
        int l2_nt = (int)((((uint64_t)vnni_l2_mb << 20) / ((uint64_t)K * 2ULL)) / 16ULL) & ~1;
        // Only cap to L2 size when slice still hits 100% B70 occupancy (>=128 tiles = 64 N-strips x 32 M-blocks = 2048 thr)!
        if (l2_nt >= 128 && l2_nt < max_nt) max_nt = l2_nt;
      }
      int tot_nt = N / 16;
      if (max_nt >= 2) {
        // Balance passes evenly (e.g. DSA o_proj 256 tiles -> 128+128 instead of 192+64 for 100% occupancy!)
        int n_passes = (tot_nt + max_nt - 1) / max_nt;
        int step_nt = (((tot_nt + n_passes - 1) / n_passes) + 1) & ~1;
        if (step_nt > max_nt) step_nt = max_nt;
        int Mp = ((M + 31) / 32) * 32;
        uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
        int tk_blks = ((K / 16) + 3) / 4;
        for (int n0 = 0; n0 < tot_nt; n0 += step_nt) {
          int nt_sl = std::min(step_nt, tot_nt - n0);
          uint64_t adq[6] = {W.trellis, w_vnni_va, (uint64_t)K, (uint64_t)N, (uint64_t)n0, (uint64_t)nt_sl};
          b70_batch_dispatch(b70, e_deq_vnni[b], (uint32_t)(nt_sl * tk_blks), 1, 1, 1, 1, 1, adq, 6, 1);
          uint64_t agm[9] = {d_xh_blk, w_vnni_va, part_va, (uint64_t)M, (uint64_t)K, (uint64_t)N,
                             (uint64_t)Mp, (uint64_t)n0, (uint64_t)nt_sl};
          b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((nt_sl / 2) * (Mp / 32)), 1, 1, 1, 1, 1, agm, 9, 1);
        }
        uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N, 1ULL};
        b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(M * (N / 128)), 1, 1, 1, 1, 1, ar, 6, 1);
        return;
      }
    }

    // Choose best DPAS tile (MB, NT) for (M, b)
    int MB = 8, NT = 2;
    B70Kernel *dk = e_dpas8[b];
    if (M <= 4) {
      MB = 4; NT = 2; dk = e_dpas4[b];
    } else if (M <= MAX_DEC_M) {
      MB = 8; NT = 2; dk = e_dpas8[b];
    } else if (b == 4 || b == 5) {
      if (b == 5 && M <= 32) { MB = 32; NT = 1; dk = e_dpas32[5]; }
      else if (use_dpas32nt2 && ((N / 16) & 1) == 0 && e_dpas32nt2[b]) { MB = 32; NT = 2; dk = e_dpas32nt2[b]; }
      else                   { MB = 64; NT = 1; dk = e_dpas64[b]; }
    } else {
      MB = 8; NT = 2; dk = e_dpas8[b];
    }
    int Mp = ((M + MB - 1) / MB) * MB;
    int P = force_P ? force_P : (
        (M <= 4)
          ? ((N <= 512) ? 32 : ((N <= 8192) ? 16 : 8))
          : ((M <= MAX_DEC_M)
              ? ((N <= 8192) ? 8 : 4)
              : 1));
    if (M <= MAX_DEC_M && N == VOCAB) P = (M <= 4) ? 4 : 2;

    uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
    b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
    uint64_t ag[8] = {d_xh_blk, W.trellis, part_va, (uint64_t)M, (uint64_t)K, (uint64_t)N, (uint64_t)P, (uint64_t)Mp};
    uint32_t gx = (uint32_t)(((N / 16) / NT) * (Mp / MB) * P);
    b70_batch_dispatch(b70, dk, gx, 1, 1, 1, 1, 1, ag, 8, 1);
    uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N, (uint64_t)P};
    b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(M * (N / 128)), 1, 1, 1, 1, 1, ar, 6, flush_after);
  }

  // Fused Gate+Up -> Clamped SwiGLU(10.0) -> Down (works for BOTH Dense MLP FF=12288 and Shared Expert FF=2048!)
  void emit_exl3_swiglu_mlp(uint64_t x_f16, const Exl3MatVA &Wg, const Exl3MatVA &Wu, const Exl3MatVA &Wd,
                            uint64_t y_out_f32, int M,
                            uint64_t w_vnni_va = 0, uint64_t w_vnni_bytes = 0,
                            uint64_t pv_g = 0, uint64_t pv_u = 0, uint64_t pv_d = 0)
  {
    const int K = Wg.K_dim, FF = Wg.N_dim, b = Wg.bits;
    if (M >= 32 && pv_g && pv_u && pv_d && use_vnni_gemm && e_gemm_vnni) {
      // Sprint 14C + 16: Zero-dequant pre-cached VNNI path (L0..L2 Dense MLP dequanted & folded ONCE per layer!)
      int Mp = ((M + 31) / 32) * 32;
      const bool can_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir);
      if (can_dir) {
        // Gate & Up folded on K-side (suh*H128): ZERO e_had, parallel Gate || Up straight from x_f16!
        uint64_t agg[6] = {x_f16, pv_g, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF};
        uint64_t agu[6] = {x_f16, pv_u, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF};
        uint32_t g_gu = (uint32_t)((FF / 32) * ((M + 31) / 32));
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agg, 6, 0);
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agu, 6, 1);

        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                            (uint64_t)M, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);

        // Down folded on N-side (H128*svh): writes DIRECTLY to y_out_f32 -> ZERO e_red!
        uint64_t agd[9] = {d_xh_blk, pv_d, y_out_f32, (uint64_t)M, (uint64_t)FF, (uint64_t)K,
                           (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
        uint32_t g_dn = (uint32_t)((K / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, g_dn, vnni_opt_lx(g_dn), agd, 9, 1);
        return;
      }
      uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 1);
      uint64_t agg[9] = {d_xh_blk, pv_g, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF,
                         (uint64_t)Mp, 0ULL, (uint64_t)(FF / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agg, 9, 1);

      uint64_t ahu[6] = {x_f16, Wu.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
      uint64_t agu[9] = {d_xh_blk, pv_u, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF,
                         (uint64_t)Mp, 0ULL, (uint64_t)(FF / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agu, 9, 1);

      uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                          (uint64_t)M, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);

      uint64_t agd[9] = {d_xh_blk, pv_d, d_part0, (uint64_t)M, (uint64_t)FF, (uint64_t)K,
                         (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((K / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agd, 9, 1);
      uint64_t ard[6] = {d_part0, Wd.svh, y_out_f32, (uint64_t)M, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_red, (uint32_t)(M * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);
      return;
    }
    if (M == 1) {
      int Pgu = (FF <= 2048) ? 32 : 8;
      int Pd  = 32;
      uint64_t xh_up = d_xh_blk + (1ULL << 20);
      // Sprint 20: Parallel Gate || Up (2 fewer GPU barriers per MLP = -90 barriers/tok!)
      uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      uint64_t ahu[6] = {x_f16, Wu.suh, xh_up,    1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahg, 6, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahu, 6, 1);
      uint64_t agg[6] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu};
      uint64_t agu[6] = {xh_up,    Wu.trellis, d_part1, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu};
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu), 1, 1, 1, 1, 1, agg, 6, 0);
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu), 1, 1, 1, 1, 1, agu, 6, 1);
      // Fused SwiGLU(limit=10) + Down Hadamard -> linear d_xh_blk[FF]
      uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                          1ULL, (uint64_t)FF, (uint64_t)Pgu, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(FF / 128), 1, 1, 16, 1, 1, asw, 11, 1);
      // Down
      uint64_t agd[6] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd};
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((K / 64) * Pd), 1, 1, 1, 1, 1, agd, 6, 1);
      uint64_t ard[6] = {d_part0, Wd.svh, y_out_f32, 1ULL, (uint64_t)K, (uint64_t)Pd};
      b70_batch_dispatch(b70, e_red, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ard, 6, 1);
      return;
    }

    if (use_vnni_gemm && M >= 128 && w_vnni_va != 0 && (b == 3 || b == 4 || b == 5) && e_deq_vnni[b] && e_gemm_vnni) {
      int max_nt_gu = (int)((w_vnni_bytes / ((uint64_t)K * 2ULL)) / 16ULL) & ~1;
      int max_nt_dn = (int)((w_vnni_bytes / ((uint64_t)FF * 2ULL)) / 16ULL) & ~1;
      if (max_nt_gu >= 2 && max_nt_dn >= 2) {
        int Mp = ((M + 31) / 32) * 32;
        auto run_vnni = [&](const Exl3MatVA &Wm, uint64_t out_part, int kdim, int ndim, int max_nt) {
          int tot_nt = ndim / 16;
          int tk_blks = ((kdim / 16) + 3) / 4;
          for (int n0 = 0; n0 < tot_nt; n0 += max_nt) {
            int nt_sl = std::min(max_nt, tot_nt - n0);
            uint64_t adq[6] = {Wm.trellis, w_vnni_va, (uint64_t)kdim, (uint64_t)ndim, (uint64_t)n0, (uint64_t)nt_sl};
            b70_batch_dispatch(b70, e_deq_vnni[b], (uint32_t)(nt_sl * tk_blks), 1, 1, 1, 1, 1, adq, 6, 1);
            uint64_t agm[9] = {d_xh_blk, w_vnni_va, out_part, (uint64_t)M, (uint64_t)kdim, (uint64_t)ndim,
                               (uint64_t)Mp, (uint64_t)n0, (uint64_t)nt_sl};
            b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((nt_sl / 2) * (Mp / 32)), 1, 1, 1, 1, 1, agm, 9, 1);
          }
        };
        uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 1);
        run_vnni(Wg, d_part0, K, FF, max_nt_gu);

        uint64_t ahu[6] = {x_f16, Wu.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
        run_vnni(Wu, d_part1, K, FF, max_nt_gu);

        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                            (uint64_t)M, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(M * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);

        run_vnni(Wd, d_part0, FF, K, max_nt_dn);
        uint64_t ard[6] = {d_part0, Wd.svh, y_out_f32, (uint64_t)M, (uint64_t)K, 1ULL};
        b70_batch_dispatch(b70, e_red, (uint32_t)(M * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);
        return;
      }
    }

    int MB = (M <= 4) ? 4 : ((M <= MAX_DEC_M) ? 8 : ((b == 5 && M <= 32) ? 32 : 64));
    int NT = (MB <= 8) ? 2 : 1;
    B70Kernel *dk = (MB == 4) ? e_dpas4[b] : ((MB == 8) ? e_dpas8[b] : ((MB == 32) ? e_dpas32[b] : e_dpas64[b]));
    if (MB == 64 && use_dpas32nt2 && (b == 4 || b == 5) && e_dpas32nt2[b]) {
      MB = 32; NT = 2; dk = e_dpas32nt2[b];
    }
    int Mp = ((M + MB - 1) / MB) * MB;
    int Pgu = (M <= 4) ? ((FF <= 2048) ? 16 : 4) : ((M <= MAX_DEC_M) ? ((FF <= 2048) ? 8 : 2) : 1);
    int Pd  = (M <= 4) ? 16 : ((M <= MAX_DEC_M) ? 8 : 1);

    if (M <= MAX_DEC_M) {
      uint64_t xh_up = d_xh_blk + (1ULL << 20);
      uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      uint64_t ahu[6] = {x_f16, Wu.suh, xh_up,    (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
      uint64_t agg[8] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
      uint64_t agu[8] = {xh_up,    Wu.trellis, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agg, 8, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agu, 8, 1);
    } else {
      uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 1);
      uint64_t agg[8] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agg, 8, 1);

      uint64_t ahu[6] = {x_f16, Wu.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
      uint64_t agu[8] = {d_xh_blk, Wu.trellis, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agu, 8, 1);
    }

    // Blocked SwiGLU + Down Hadamard -> d_xh_blk[FF/16, Mp, 16]
    uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                        (uint64_t)M, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp, 1ULL};
    b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(M * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);

    uint64_t agd[8] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)M, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd, (uint64_t)Mp};
    b70_batch_dispatch(b70, dk, (uint32_t)(((K / 16) / NT) * (Mp / MB) * Pd), 1, 1, 1, 1, 1, agd, 8, 1);
    uint64_t ard[6] = {d_part0, Wd.svh, y_out_f32, (uint64_t)M, (uint64_t)K, (uint64_t)Pd};
    b70_batch_dispatch(b70, e_red, (uint32_t)(M * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);
  }

  void emit_f16_gemm(uint64_t W_va, uint64_t X_va, uint64_t Y_va,
                     int M, int K, int N, int x_is_f32 = 0, int act_mode = 0, float scale = 1.0f,
                     int P = 1, int flush_after = 1, uint64_t splitk_tmp = 0)
  {
    if (M == 1 && act_mode == 0 && P == 1 && (K & 31) == 0) {
      if (N <= 512 && K >= 1024) {
        int Ps = (N <= 128) ? 32 : 16;
        uint64_t pv = splitk_tmp ? splitk_tmp : d_part0;
        uint64_t args[8] = {W_va, X_va, pv, (uint64_t)K, (uint64_t)N, (uint64_t)x_is_f32, f32_u64(1.0f), (uint64_t)Ps};
        uint32_t gx = (uint32_t)(((N + 7) / 8) * Ps);
        b70_batch_dispatch(b70, e_f16_gemv1, gx, 1, 1, 1, 1, 1, args, 8, 1);
        uint64_t ar[6] = {pv, Y_va, 1ULL, (uint64_t)N, (uint64_t)Ps, f32_u64(scale)};
        b70_batch_dispatch(b70, k_f32_red, (uint32_t)((N + 15) / 16), 1, 1, 16, 1, 1, ar, 6, flush_after);
        return;
      }
      uint64_t args[8] = {W_va, X_va, Y_va, (uint64_t)K, (uint64_t)N, (uint64_t)x_is_f32, f32_u64(scale), 1ULL};
      uint32_t gx = (uint32_t)((N + 7) / 8);
      b70_batch_dispatch(b70, e_f16_gemv1, gx, 1, 1, 1, 1, 1, args, 8, flush_after);
      return;
    }
    if (M >= 2 && M <= MAX_DEC_M && act_mode == 0 && P == 1 && N <= 512 && K >= 1024 && (K & 31) == 0) {
      int Ps = 16;
      uint64_t pv = splitk_tmp ? splitk_tmp : d_part0;
      uint64_t args[10] = {W_va, X_va, pv, (uint64_t)M, (uint64_t)K, (uint64_t)N,
                           (uint64_t)x_is_f32, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
      uint32_t gx = (uint32_t)(((N + 31) / 32) * ((M + 31) / 32) * Ps);
      b70_batch_dispatch(b70, e_f16_32, gx, 1, 1, 1, 1, 1, args, 10, 1);
      uint64_t ar[6] = {pv, Y_va, (uint64_t)M, (uint64_t)N, (uint64_t)Ps, f32_u64(scale)};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)(((M * N) + 15) / 16), 1, 1, 16, 1, 1, ar, 6, flush_after);
      return;
    }
    if (!x_is_f32 && M >= 32) {
      uint64_t args[9] = {W_va, X_va, Y_va, (uint64_t)M, (uint64_t)K, (uint64_t)N,
                          (uint64_t)act_mode, f32_u64(scale), (uint64_t)P};
      uint32_t gx = (uint32_t)(((N + 15) / 16) * ((M + 63) / 64) * P);
      b70_batch_dispatch(b70, e_f16_64, gx, 1, 1, 1, 1, 1, args, 9, flush_after);
    } else {
      uint64_t args[10] = {W_va, X_va, Y_va, (uint64_t)M, (uint64_t)K, (uint64_t)N,
                           (uint64_t)x_is_f32, (uint64_t)act_mode, f32_u64(scale), (uint64_t)P};
      uint32_t gx = (uint32_t)(((N + 31) / 32) * ((M + 31) / 32) * P);
      b70_batch_dispatch(b70, e_f16_32, gx, 1, 1, 1, 1, 1, args, 10, flush_after);
    }
  }

  // True-parallel Router x2 (L || L+1): overlaps BOTH GEMVs + BOTH reductions + BOTH top-8 kernels
  // with only 2 GPU barriers instead of 4 (saves ~1.6 ms/tok across 42 layers!)
  void emit_router_pair(const LayerVA &L, const LayerVA &Ln, uint64_t x_norm_va, int M) {
    uint64_t rl1 = d_rt_logits + 65536ULL;
    if (M == 1) {
      int Ps = 32;
      uint64_t p0 = d_part0, p1 = d_part0 + 262144ULL;
      uint64_t a0[8] = {L.router_w,  x_norm_va, p0, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
      uint64_t a1[8] = {Ln.router_w, x_norm_va, p1, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
      uint32_t gx = (uint32_t)(((N_EXPERT + 7) / 8) * Ps);
      b70_batch_dispatch(b70, e_f16_gemv1, gx, 1, 1, 1, 1, 1, a0, 8, 0);
      b70_batch_dispatch(b70, e_f16_gemv1, gx, 1, 1, 1, 1, 1, a1, 8, 1);
      uint64_t r0[6] = {p0, d_rt_logits, 1ULL, (uint64_t)N_EXPERT, (uint64_t)Ps, f32_u64(1.0f)};
      uint64_t r1[6] = {p1, rl1,         1ULL, (uint64_t)N_EXPERT, (uint64_t)Ps, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, r0, 6, 0);
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, r1, 6, 1);
    } else if (M <= MAX_DEC_M) {
      int Ps = 16;
      uint64_t p0 = d_part0, p1 = d_part0 + (1ULL << 20);
      uint64_t a0[10] = {L.router_w,  x_norm_va, p0, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
      uint64_t a1[10] = {Ln.router_w, x_norm_va, p1, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
      uint32_t gx = (uint32_t)(((N_EXPERT + 31) / 32) * ((M + 31) / 32) * Ps);
      b70_batch_dispatch(b70, e_f16_32, gx, 1, 1, 1, 1, 1, a0, 10, 0);
      b70_batch_dispatch(b70, e_f16_32, gx, 1, 1, 1, 1, 1, a1, 10, 1);
      uint64_t r0[6] = {p0, d_rt_logits, (uint64_t)M, (uint64_t)N_EXPERT, (uint64_t)Ps, f32_u64(1.0f)};
      uint64_t r1[6] = {p1, rl1,         (uint64_t)M, (uint64_t)N_EXPERT, (uint64_t)Ps, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, r0, 6, 0);
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, r1, 6, 1);
    } else {
      emit_f16_gemm(L.router_w,  x_norm_va, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1, 0);
      emit_f16_gemm(Ln.router_w, x_norm_va, rl1,         M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1, 1);
    }
    uint64_t art[5]  = {d_rt_logits, L.router_b,  d_rt_top_id,  d_rt_top_w,  (uint64_t)M};
    uint64_t artn[5] = {rl1,         Ln.router_b, d_rt_next_id, d_rt_next_w, (uint64_t)M};
    b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, art,  5, 0);
    b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, artn, 5, 1);
  }

  // Sprint 29D: 16x-Parallel Zero-SLM Decode mHC Finalize + Collapse + RMSNorm (100% bit-exact, -8 ms/step!)
  void emit_mhc_pre_fin(const HcSiteVA &hc, uint64_t norm_w, int M) {
    if (use_par_mhc && k_mhc_sink_f32 && k_mhc_coll_sq_f32 && k_mhc_norm_sc_f32) {
      uint64_t a1[7] = {d_mhc_part, hc.base, hc.scale, d_mhc_pre, d_mhc_post, d_mhc_comb, (uint64_t)M};
      b70_batch_dispatch(b70, k_mhc_sink_f32, (uint32_t)M, 1, 1, 16, 1, 1, a1, 7, 1);
      uint64_t a2[5] = {d_streams_f32, d_mhc_pre, d_x_norm, d_mhc_part, (uint64_t)M};
      b70_batch_dispatch(b70, k_mhc_coll_sq_f32, 16, (uint32_t)M, 1, 16, 1, 1, a2, 5, 1);
      uint64_t a3[4] = {d_mhc_part, norm_w, d_x_norm, (uint64_t)M};
      b70_batch_dispatch(b70, k_mhc_norm_sc_f32, 16, (uint32_t)M, 1, 16, 1, 1, a3, 4, 1);
    } else {
      uint64_t a2[9] = {d_streams_f32, d_mhc_part, hc.base, hc.scale, norm_w,
                        d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
      b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
    }
  }

  void emit_mhc_pre_bf16(const HcSiteVA &hc, uint64_t norm_w,
                         uint64_t dst_pre, uint64_t dst_post, uint64_t dst_comb, uint64_t dst_xn,
                         int c0, int C)
  {
    if (use_fused_mhc && e_mhc_pre) {
      int P = pf_mhc_p;
      uint64_t mix_va = d_mhc_xf16;
      uint64_t sqp_va = d_mhc_xf16 + (4ULL << 20); // 4 MiB offset covers P up to 32 (3.0 MiB mix_va)!
      uint64_t af[7] = {pf_streams_bf16, hc.fn_f16, mix_va, sqp_va,
                        (uint64_t)c0, (uint64_t)C, (uint64_t)P};
      uint32_t gx = (uint32_t)(((C + 15) / 16) * P);
      esimd_dispatch(e_mhc_pre, gx, esimd_mla_lx, af, 7, 1);
      if (k_mhc_sink_sqp) {
        // Sprint 18A: Fused Sinkhorn + sq_part reduction (eliminates k_f32_red + 8,190 PIPE_CONTROLs!)
        uint64_t a2[9] = {mix_va, sqp_va, hc.base, hc.scale,
                          dst_pre, dst_post, dst_comb, (uint64_t)C, (uint64_t)P};
        b70_batch_dispatch(b70, k_mhc_sink_sqp, (uint32_t)C, 1, 1, 16, 1, 1, a2, 9, 1);
      } else {
        uint64_t ars[6] = {sqp_va, d_mhc_sq, (uint64_t)C, 1ULL, (uint64_t)P, f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_f32_red, (uint32_t)((C + 15) / 16), 1, 1, 16, 1, 1, ars, 6, 1);
        uint64_t a2[9] = {mix_va, d_mhc_sq, hc.base, hc.scale,
                          dst_pre, dst_post, dst_comb, (uint64_t)C, (uint64_t)P};
        b70_batch_dispatch(b70, k_mhc_sink, (uint32_t)C, 1, 1, 16, 1, 1, a2, 9, 1);
      }
    } else {
      int P = std::min(pf_mhc_p, 8);
      uint64_t a1[5] = {pf_streams_bf16, d_mhc_xf16, d_mhc_sq, (uint64_t)c0, (uint64_t)C};
      b70_batch_dispatch(b70, k_mhc_bf2h, (uint32_t)C, 1, 1, 16, 1, 1, a1, 5, 1);
      emit_f16_gemm(hc.fn_f16, d_mhc_xf16, d_mhc_mixp, C, HC_DIM, 24, 0, 0, 1.0f, P);
      uint64_t a2[9] = {d_mhc_mixp, d_mhc_sq, hc.base, hc.scale,
                        dst_pre, dst_post, dst_comb, (uint64_t)C, (uint64_t)P};
      b70_batch_dispatch(b70, k_mhc_sink, (uint32_t)C, 1, 1, 16, 1, 1, a2, 9, 1);
    }
    uint64_t a3[6] = {pf_streams_bf16, dst_pre, norm_w, dst_xn, (uint64_t)c0, (uint64_t)C};
    b70_batch_dispatch(b70, k_mhc_coll, (uint32_t)C, 1, 1, 16, 1, 1, a3, 6, 1);
  }

  // KDA Attention Sublayer (works for BOTH prefill C tokens on 1 slot AND multi-slot/spec decode M <= 8!)
  // Optional on_split(ud) splits prefill KDA into 3 fat batches (qkv_proj 6.4ms | fgb+conv+ngb 4.1ms | delta+o_proj 5.8ms)
  // so overlapped pf_q4 D2H runs with ZERO GPU bubbles!
  void emit_kda_attn(const LayerVA &L, uint64_t x_norm_f16, uint64_t y_out_f32,
                     int M, bool is_prefill, int pf_slot, uint64_t slot_ids_va, bool save_replay,
                     int (*on_split)(void *) = nullptr, void *split_ud = nullptr,
                     uint64_t pv_qkv = 0, uint64_t pv_op = 0)
  {
    const KdaWeightsVA &Kda = L.kda;
    double tp0 = prof_sub_active ? now_ms() : 0.0;
    const bool qkv_f16 = (is_prefill && !save_replay && use_kda_qkv_f16 && k_kda_cng_pf_f16 && k_kda_csave_pf_f16 &&
                          pv_qkv != 0 && use_vnni_direct && e_gemm_vnni_dir16 && M >= 2);
    const bool par_kda_qkv = (qkv_f16 && M > MAX_DEC_M && !prof_sub_active && on_split == nullptr);
    const bool par_kda_dec = (!is_prefill && M <= MAX_DEC_M && !prof_sub_active && on_split == nullptr);
    emit_exl3(x_norm_f16, Kda.qkv_proj, d_qkv_raw, qkv_f16, M, 0,
              (par_kda_dec && M == 1) ? kda_qkv_p : 0, d_qkv_conv, 96ULL << 20, pv_qkv,
              (par_kda_qkv || par_kda_dec) ? 0 : 1);
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_kda_qkv += now_ms() - tp0; tp0 = now_ms(); b70_batch_begin(b70); }
    if (on_split && on_split(split_ud) != 0) return;
    uint64_t fa_va = d_kda_ab;
    uint64_t ga_va = d_kda_ab + (uint64_t)C_CHUNK * 128ULL * 4ULL;
    uint64_t br_va = d_kda_ab + (uint64_t)C_CHUNK * 256ULL * 4ULL;
    uint64_t bt_va = d_kda_ab + (uint64_t)C_CHUNK * 384ULL * 4ULL;

    // Issue independent f_a || g_a || b_proj concurrently (and overlapped with qkv_proj e_red on decode!)
    const bool fg_f16 = (is_prefill && !save_replay && qkv_f16 && M > MAX_DEC_M && use_kda_fg_f16 &&
                         k_kda_cng_pf_f16_fg && k_kda_onorm_f16);
    const bool io_f16 = (fg_f16 && use_kda_io_f16 && !use_kda_ch16 && !use_kda_pf8 &&
                         k_kda_cng_pf_f16_io16 && e_kda_pf_f16);
    const uint64_t f_raw_va = fg_f16 ? (d_kda_g + (16ULL << 20)) : d_kda_fg;
    bool did_dec_conv = false;
    if (M <= MAX_DEC_M) {
      int Ps = (M == 1) ? 32 : 16;
      uint64_t p0 = d_part0 + (16ULL << 20), p1 = d_part0 + (18ULL << 20), p2 = d_part0 + (20ULL << 20);
      if (M == 1) {
        uint64_t a0[8] = {Kda.f_a,    x_norm_f16, p0, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
        uint64_t a1[8] = {Kda.g_a,    x_norm_f16, p1, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
        uint64_t a2[8] = {Kda.b_proj, x_norm_f16, p2, (uint64_t)H_DIM, 64ULL,  0ULL, f32_u64(1.0f), (uint64_t)Ps};
        b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(16 * Ps), 1, 1, 1, 1, 1, a0, 8, 0);
        b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(16 * Ps), 1, 1, 1, 1, 1, a1, 8, 0);
        b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(8  * Ps), 1, 1, 1, 1, 1, a2, 8, 1);
      } else {
        uint64_t a0[10] = {Kda.f_a,    x_norm_f16, p0, (uint64_t)M, (uint64_t)H_DIM, 128ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
        uint64_t a1[10] = {Kda.g_a,    x_norm_f16, p1, (uint64_t)M, (uint64_t)H_DIM, 128ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
        uint64_t a2[10] = {Kda.b_proj, x_norm_f16, p2, (uint64_t)M, (uint64_t)H_DIM, 64ULL,  0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
        b70_batch_dispatch(b70, e_f16_32, (uint32_t)(4 * Ps), 1, 1, 1, 1, 1, a0, 10, 0);
        b70_batch_dispatch(b70, e_f16_32, (uint32_t)(4 * Ps), 1, 1, 1, 1, 1, a1, 10, 0);
        b70_batch_dispatch(b70, e_f16_32, (uint32_t)(2 * Ps), 1, 1, 1, 1, 1, a2, 10, 1);
      }
      uint64_t r0[6] = {p0, fa_va, (uint64_t)M, 128ULL, (uint64_t)Ps, f32_u64(1.0f)};
      uint64_t r1[6] = {p1, ga_va, (uint64_t)M, 128ULL, (uint64_t)Ps, f32_u64(1.0f)};
      uint64_t r2[6] = {p2, br_va, (uint64_t)M, 64ULL,  (uint64_t)Ps, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 128 + 15) / 16), 1, 1, 16, 1, 1, r0, 6, 0);
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 128 + 15) / 16), 1, 1, 16, 1, 1, r1, 6, 0);
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 64  + 15) / 16), 1, 1, 16, 1, 1, r2, 6, 1);
      if (par_kda_dec) {
        // Sprint 20: Overlap f_b || g_b || replay_qkv || k_kda_conv_m into ONE single barrier!
        emit_f16_gemm(Kda.f_b, fa_va, d_kda_fg, M, 128, 8192, 1, 0, 1.0f, 1, 0);
        emit_f16_gemm(Kda.g_b, ga_va, d_kda_g,  M, 128, 8192, 1, 0, 1.0f, 1, 0);
        if (save_replay && Kda.replay_qkv) {
          uint64_t nq = ((uint64_t)M * 24576ULL * 4ULL) / 16ULL;
          uint64_t acp[3] = {d_qkv_raw, Kda.replay_qkv, nq};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nq + 15) / 16), 1, 1, 16, 1, 1, acp, 3, 0);
        }
        uint64_t ac[6] = {d_qkv_raw, Kda.conv1d, Kda.conv_pool, slot_ids_va, d_qkv_conv, (uint64_t)M};
        b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
        did_dec_conv = true;
      } else {
        emit_f16_gemm(Kda.f_b, fa_va, d_kda_fg, M, 128, 8192, 1, 0, 1.0f, 1, 0);
        emit_f16_gemm(Kda.g_b, ga_va, d_kda_g,  M, 128, 8192, 1, 0, 1.0f, 1, 1);
      }
    } else {
      // Sprint 10C + 18F + 18N: Output f_a/g_a AND f_b/g_b directly as FP16 with lx=16 L1$ pinning (3.05x faster f_a/g_a!)
      uint64_t afa[6] = {Kda.f_a, x_norm_f16, fa_va, (uint64_t)M, (uint64_t)H_DIM, 128ULL};
      uint64_t aga[6] = {Kda.g_a, x_norm_f16, ga_va, (uint64_t)M, (uint64_t)H_DIM, 128ULL};
      uint32_t g_fg = (uint32_t)((128 / 16) * ((M + 63) / 64));
      esimd_dispatch(e_f16_64_out16, g_fg, esimd_mla_lx, afa, 6, 0);
      esimd_dispatch(e_f16_64_out16, g_fg, esimd_mla_lx, aga, 6, 0);
      emit_f16_gemm(Kda.b_proj, x_norm_f16, br_va,    M, H_DIM, 64,   0, 0, 1.0f, 1, 1);
      if (fg_f16) {
        uint64_t afb[6] = {Kda.f_b, fa_va, f_raw_va, (uint64_t)M, 128ULL, 8192ULL};
        uint64_t agb[6] = {Kda.g_b, ga_va, d_kda_g,  (uint64_t)M, 128ULL, 8192ULL};
        uint32_t g_fb = (uint32_t)((8192 / 16) * ((M + 63) / 64));
        esimd_dispatch(e_f16_64_out16, g_fb, esimd_mla_lx, afb, 6, 0);
        esimd_dispatch(e_f16_64_out16, g_fb, esimd_mla_lx, agb, 6, 1);
      } else {
        emit_f16_gemm(Kda.f_b,    fa_va,      d_kda_fg, M, 128,   8192, 0, 0, 1.0f, 1, 0);
        emit_f16_gemm(Kda.g_b,    ga_va,      d_kda_g,  M, 128,   8192, 0, 0, 1.0f, 1, 1);
      }
    }

    if (!did_dec_conv && save_replay && Kda.replay_qkv) {
      uint64_t nq = ((uint64_t)M * 24576ULL * 4ULL) / 16ULL;
      uint64_t ac[3] = {d_qkv_raw, Kda.replay_qkv, nq};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nq + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 0);
    }

    if (is_prefill) {
      // Sprint 10C + 17B + 18F: Fused parallel conv1d + SiLU + Q/K L2-norm + SAFE_GATE decay + beta
      uint64_t cs_va = Kda.conv_pool + (uint64_t)pf_slot * (24576ULL * 3ULL * 2ULL);
      uint64_t acng[11] = {d_qkv_raw, Kda.conv1d, cs_va, f_raw_va, br_va, Kda.A_log, Kda.dt_bias,
                           d_qkv_conv, d_kda_fg, bt_va, (uint64_t)M};
      uint32_t g_cng = (uint32_t)(((M + 7) / 8) * 64);
      B70Kernel *kcng = io_f16 ? k_kda_cng_pf_f16_io16 : (fg_f16 ? k_kda_cng_pf_f16_fg : (qkv_f16 ? k_kda_cng_pf_f16 : k_kda_cng_pf));
      b70_batch_dispatch(b70, kcng, g_cng, 1, 1, 16, 1, 1, acng, 11, 1);
      uint64_t asv[3] = {d_qkv_raw, cs_va, (uint64_t)M};
      b70_batch_dispatch(b70, qkv_f16 ? k_kda_csave_pf_f16 : k_kda_csave_pf, 24576 / 16, 1, 1, 16, 1, 1, asv, 3, 0);
    } else {
      if (!did_dec_conv) {
        uint64_t ac[6] = {d_qkv_raw, Kda.conv1d, Kda.conv_pool, slot_ids_va, d_qkv_conv, (uint64_t)M};
        b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
      }
      uint64_t an[8] = {d_qkv_conv, d_kda_fg, br_va, Kda.A_log, Kda.dt_bias, d_kda_fg, bt_va, (uint64_t)M};
      b70_batch_dispatch(b70, k_kda_ngb, (uint32_t)(M * 64), 1, 1, 16, 1, 1, an, 8, 1);
    }
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_kda_fgb += now_ms() - tp0; tp0 = now_ms(); b70_batch_begin(b70); }
    if (on_split && on_split(split_ud) != 0) return;

    if (save_replay && Kda.replay_decay) {
      uint64_t nd = ((uint64_t)M * 8192ULL * 4ULL) / 16ULL;
      uint64_t nb = ((uint64_t)M * 64ULL * 4ULL) / 16ULL;
      uint64_t a1[3] = {d_kda_fg, Kda.replay_decay, nd};
      uint64_t a2[3] = {bt_va,    Kda.replay_beta,  nb};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nd + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nb + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
    }

    if (is_prefill || pf_slot >= 0) {
      uint64_t s_va = Kda.S_pool + (uint64_t)pf_slot * (64ULL * 16384ULL * 4ULL);
      if (is_prefill && use_kda_ch16 && M >= 32 && e_kda_ch16_prep && e_kda_ch16_dpas) {
        int n_ch = (M + 15) / 16;
        uint64_t k_dec_va  = d_qkv_raw + (0ULL  << 20);
        uint64_t q_dec_va  = d_qkv_raw + (16ULL << 20);
        uint64_t k_updt_va = d_qkv_raw + (32ULL << 20);
        uint64_t g_end_va  = d_qkv_raw + (48ULL << 20);
        uint64_t l_kk_va   = d_qkv_raw + (50ULL << 20);
        uint64_t a_qk_va   = d_qkv_raw + (54ULL << 20);
        uint64_t ap[11] = {d_qkv_conv, d_kda_fg, bt_va, k_dec_va, q_dec_va, k_updt_va,
                           g_end_va, l_kk_va, a_qk_va, (uint64_t)M, (uint64_t)n_ch};
        b70_batch_dispatch(b70, e_kda_ch16_prep, (uint32_t)(64 * n_ch), 1, 1, 1, 1, 1, ap, 11, 1);
        uint64_t ad[12] = {d_qkv_conv, bt_va, k_dec_va, q_dec_va, k_updt_va, g_end_va,
                           l_kk_va, a_qk_va, s_va, d_kda_out, (uint64_t)M, (uint64_t)n_ch};
        b70_batch_dispatch(b70, e_kda_ch16_dpas, 64 * 8, 1, 1, 1, 1, 1, ad, 12, 1);
      } else {
        uint64_t ad[6] = {d_qkv_conv, d_kda_fg, bt_va, s_va, d_kda_out, (uint64_t)M};
        if (is_prefill && use_kda_pf8) b70_batch_dispatch(b70, e_kda_pf8, 64 * 16, 1, 1, 1, 1, 1, ad, 6, 1);
        else if (is_prefill)           esimd_dispatch(io_f16 ? e_kda_pf_f16 : e_kda_pf, 64 * 32, esimd_kda_lx, ad, 6, 1);
        else                           b70_batch_dispatch(b70, e_kda_pf,  64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
      }
    } else {
      uint64_t ad[7] = {d_qkv_conv, d_kda_fg, bt_va, Kda.S_pool, slot_ids_va, d_kda_out, (uint64_t)M};
      b70_batch_dispatch(b70, k_kda_dec, 64 * 8, 1, 1, 16, 1, 1, ad, 7, 1);
    }

    uint64_t ao[5] = {d_kda_out, d_kda_g, Kda.o_norm, d_kda_of16, (uint64_t)M};
    b70_batch_dispatch(b70, fg_f16 ? k_kda_onorm_f16 : k_kda_onorm, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ao, 5, 1);
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_kda_del += now_ms() - tp0; tp0 = now_ms(); b70_batch_begin(b70); }
    emit_exl3(d_kda_of16, Kda.o_proj, y_out_f32, false, M, 0, 0, d_qkv_raw, 96ULL << 20, pv_op);
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_kda_op += now_ms() - tp0; b70_batch_begin(b70); }
  }

  // DSA/MLA Attention Sublayer (works for Layers 3,7..43 AND MTP Layer 45; prefill + decode + multi-slot!)
  void emit_dsa_attn(const DsaWeightsVA &D, uint64_t x_norm_f16, uint64_t y_out_f32,
                     int M, bool is_prefill, int pf_slot, int pf_pos_start, int pf_kv_base,
                     const int *slot_ids_h, const int *pos_ids_h, const int *kv_bases_h,
                     uint64_t slot_ids_va, uint64_t pos_ids_va,
                     int (*on_split)(void *) = nullptr, void *split_ud = nullptr,
                     bool save_replay = false, uint64_t pv_base = 0,
                     uint64_t override_ns_va = 0, int override_max_sel = 0)
  {
    uint64_t pv_qa  = pv_base ? (pv_base + (0ULL  << 20)) : 0ULL;
    uint64_t pv_qb  = pv_base ? (pv_base + (12ULL << 20)) : 0ULL;
    uint64_t pv_kva = pv_base ? (pv_base + (60ULL << 20)) : 0ULL;
    uint64_t pv_wqb = pv_base ? (pv_base + (64ULL << 20)) : 0ULL;
    uint64_t pv_op  = pv_base ? (pv_base + (76ULL << 20)) : 0ULL;
    // Alias KDA + split-K buffers cleanly (KDA and DSA never run simultaneously; d_part0/1 are unused in step 5!)
    uint64_t q_full_f16  = d_qkv_raw;                          // [M, 64, 256] FP16 (32 MiB max)
    uint64_t q_abs_f16   = d_qkv_raw  + (32ULL << 20);         // [M, 64, 512] FP16 (64 MiB max)
    uint64_t o_lat_f16   = d_qkv_conv;                         // [M, 64, 512] FP16 (64 MiB max)
    uint64_t o_heads_f16 = d_qkv_conv + (64ULL << 20);         // [M, 64, 256] FP16 (32 MiB max)
    // d_part0 (100 MiB) holds up to 128 * 64 * 2064 * 4 = 64.5 MiB; d_kda_fg (64 MiB) holds mla_p_f16!
    const int MLA_S      = pf_mla_s;
    uint64_t mla_scores  = d_part0;
    uint64_t mla_p_f16   = d_kda_fg;

    // 1..4. DSA Q/KV/Indexer setup:
    // Sprint 18L: On pre-VNNI prefill (M >= 32, pv_base != 0), collapse 13 serial barriers into 4 parallel stages!
    double tdp0 = prof_sub_active ? now_ms() : 0.0;
    bool need_sparse = false;
    if (is_prefill) {
      need_sparse = (((pf_pos_start + M) >> 2) > 512);
    } else if (override_ns_va != 0 && override_max_sel > 0) {
      need_sparse = false;
    } else {
      for (int m = 0; m < M; ++m) if (((pos_ids_h[m] + 1) >> 2) > 512) need_sparse = true;
    }
    const bool par_dsa = (is_prefill && pv_base != 0 && use_vnni_gemm && use_vnni_direct &&
                          e_gemm_vnni_dir && e_gemm_vnni_dir16 && M >= 32);
    if (par_dsa) {
      // Stage 1: q_a || kv_a || wk || kpool_gate || weights_proj (all read x_norm_f16 -> 1 barrier!)
      emit_exl3(x_norm_f16, D.q_a,  d_dsa_qlora_f32, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_qa,  0);
      emit_exl3(x_norm_f16, D.kv_a, d_dsa_kv_raw,    false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_kva, 0);
      emit_f16_gemm(D.wk,         x_norm_f16, d_dsa_idx_k, M, H_DIM, 128, 0, 0, 1.0f, 1, 0, d_part0);
      emit_f16_gemm(D.kpool_gate, x_norm_f16, d_dsa_idx_g, M, H_DIM, 128, 0, 0, 1.0f, 1, need_sparse ? 0 : 1, d_part0 + 262144ULL);
      if (need_sparse) {
        emit_f16_gemm(D.weights_proj, x_norm_f16, d_dsa_idx_w, M, H_DIM, 32, 0, 0, 0.015625f, 1, 1);
      }
      // Stage 2: rmsnorm(q_a) || mla_kv_q8(kv_a) || k_idx_kln(wk) -> 1 barrier!
      {
        uint64_t an[6] = {d_dsa_qlora_f32, D.q_a_ln, d_dsa_qlora_f16, (uint64_t)M, 1536ULL, f32_u64(1e-5f)};
        b70_batch_dispatch(b70, k_rmsnorm, (uint32_t)M, 1, 1, 16, 1, 1, an, 6, 0);
        std::vector<int> s_zero((size_t)M, 0), p_seq((size_t)M);
        for (int m = 0; m < M; ++m) p_seq[(size_t)m] = pf_pos_start + m;
        uint64_t s_va = b70_batch_reserve_ind(b70, s_zero.data(), (size_t)M * 4);
        uint64_t p_va = b70_batch_reserve_ind(b70, p_seq.data(),  (size_t)M * 4);
        uint64_t kv_dst = D.kv_cache + (uint64_t)pf_kv_base * 512ULL;
        uint64_t sc_dst = D.kv_sc    + (uint64_t)pf_kv_base * 16ULL * 2ULL;
        uint64_t akv[8] = {d_dsa_kv_raw, D.kv_a_ln, kv_dst, sc_dst, s_va, p_va, (uint64_t)M, (uint64_t)max_ctx};
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)M, 1, 1, 16, 1, 1, akv, 8, 0);
        uint64_t akl[5] = {d_dsa_idx_k, D.k_norm_w, D.k_norm_b, d_dsa_idx_k, (uint64_t)M};
        b70_batch_dispatch(b70, k_idx_kln, (uint32_t)M, 1, 1, 16, 1, 1, akl, 5, 1);
      }
      // Stage 3: q_b || wq_b || k_kp_comp -> 1 barrier! (k_kp_comp MUST finish before k_kp_tail!)
      uint64_t tk_va = D.tail_k + (uint64_t)pf_slot * (4ULL * 128ULL * 4ULL);
      uint64_t tg_va = D.tail_g + (uint64_t)pf_slot * (4ULL * 128ULL * 4ULL);
      uint64_t kp_va = D.k_pool + (uint64_t)(pf_kv_base / 4) * 128ULL * 2ULL;
      int p0 = pf_pos_start >> 2, p1 = (pf_pos_start + M) >> 2;
      bool has_comp = (p1 > p0);
      emit_exl3(d_dsa_qlora_f16, D.q_b, q_full_f16, true, M, 0, 0, d_kda_fg, 64ULL << 20, pv_qb,
                (need_sparse || has_comp) ? 0 : 1);
      if (need_sparse) {
        emit_exl3(d_dsa_qlora_f16, D.wq_b, d_y_tmp, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_wqb,
                  has_comp ? 0 : 1);
      }
      if (has_comp) {
        uint64_t acp[8] = {d_dsa_idx_k, d_dsa_idx_g, tk_va, tg_va, D.kpool_ape, kp_va,
                           (uint64_t)pf_pos_start, (uint64_t)M};
        b70_batch_dispatch(b70, k_kp_comp, (uint32_t)(p1 - p0), 1, 1, 16, 1, 1, acp, 8, 1);
      }
      // Stage 4: e_mla_hd(Q_abs at lx=1, 0.330ms vs 0.344ms @ lx=16!) || k_idx_q || k_kp_tail -> 1 barrier!
      {
        uint64_t ah[6] = {D.W_uk_T, q_full_f16, q_abs_f16, (uint64_t)M, 256ULL, 512ULL};
        uint32_t gx = (uint32_t)(64 * (512 / 32) * ((M + 31) / 32));
        b70_batch_dispatch(b70, e_mla_hd, gx, 1, 1, 1, 1, 1, ah, 6, 0);
        if (need_sparse) {
          uint64_t aiq[3] = {d_y_tmp, d_dsa_idx_q, (uint64_t)M};
          b70_batch_dispatch(b70, k_idx_q, (uint32_t)(M * 32), 1, 1, 16, 1, 1, aiq, 3, 0);
        }
        uint64_t ast[6] = {d_dsa_idx_k, d_dsa_idx_g, tk_va, tg_va, (uint64_t)pf_pos_start, (uint64_t)M};
        b70_batch_dispatch(b70, k_kp_tail, 128 / 16, 1, 1, 16, 1, 1, ast, 6, 1);
      }
    } else if (!is_prefill && M <= MAX_DEC_M && pv_base == 0) {
      // Sprint 20+22: Parallel 4-stage Decode DSA (M = 1..16, collapses 21 serial barriers into 8!)
      const int MB = (M == 1) ? 1 : ((M <= 4) ? 4 : 8);
      const int Mp = (M == 1) ? 1 : (((M + MB - 1) / MB) * MB);
      const int nm_blk = (M == 1) ? 1 : (Mp / MB);
      const int Ps = (M == 1) ? 32 : 16;
      const int P_qa  = (M == 1) ? 32 : ((M <= 4) ? 16 : 8);
      const int P_kva = (M == 1) ? 64 : ((M <= 4) ? 32 : 16);
      const int P_qb  = (M == 1) ? 8  : ((M <= 4) ? 4  : 2);
      const int P_wqb = (M == 1) ? 16 : ((M <= 4) ? 8  : 4);
      uint64_t xh0 = d_xh_blk, xh1 = d_xh_blk + (1ULL << 20);
      uint64_t p_qa = d_part0, p_kva = d_part0 + (4ULL << 20);
      uint64_t p_wk = d_part0 + (8ULL << 20), p_kg = d_part0 + (9ULL << 20), p_wp = d_part0 + (10ULL << 20);

      // Stage 1a: e_had(q_a) || e_had(kv_a) || e_f16(wk) || e_f16(kpool_gate) || e_f16(weights_proj) -> 1 barrier!
      {
        uint64_t ah0[6] = {x_norm_f16, D.q_a.suh,  xh0, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)Mp};
        uint64_t ah1[6] = {x_norm_f16, D.kv_a.suh, xh1, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (H_DIM / 128)), 1, 1, 1, 1, 1, ah0, 6, 0);
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (H_DIM / 128)), 1, 1, 1, 1, 1, ah1, 6, 0);
        if (M == 1) {
          uint64_t a0[8] = {D.wk,           x_norm_f16, p_wk, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
          uint64_t a1[8] = {D.kpool_gate,   x_norm_f16, p_kg, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
          b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(16 * Ps), 1, 1, 1, 1, 1, a0, 8, 0);
          b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(16 * Ps), 1, 1, 1, 1, 1, a1, 8, need_sparse ? 0 : 1);
          if (need_sparse) {
            uint64_t a2[8] = {D.weights_proj, x_norm_f16, p_wp, (uint64_t)H_DIM, 32ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
            b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(4 * Ps), 1, 1, 1, 1, 1, a2, 8, 1);
          }
        } else {
          uint64_t a0[10] = {D.wk,           x_norm_f16, p_wk, (uint64_t)M, (uint64_t)H_DIM, 128ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
          uint64_t a1[10] = {D.kpool_gate,   x_norm_f16, p_kg, (uint64_t)M, (uint64_t)H_DIM, 128ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
          b70_batch_dispatch(b70, e_f16_32, (uint32_t)(4 * Ps), 1, 1, 1, 1, 1, a0, 10, 0);
          b70_batch_dispatch(b70, e_f16_32, (uint32_t)(4 * Ps), 1, 1, 1, 1, 1, a1, 10, need_sparse ? 0 : 1);
          if (need_sparse) {
            uint64_t a2[10] = {D.weights_proj, x_norm_f16, p_wp, (uint64_t)M, (uint64_t)H_DIM, 32ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps};
            b70_batch_dispatch(b70, e_f16_32, (uint32_t)(1 * Ps), 1, 1, 1, 1, 1, a2, 10, 1);
          }
        }
      }
      // Stage 1b: gemv/dpas(q_a) || gemv/dpas(kv_a) || red(wk) || red(kpool_gate) || red(weights_proj) -> 1 barrier!
      {
        if (M == 1) {
          uint64_t g0[6] = {xh0, D.q_a.trellis,  p_qa,  (uint64_t)H_DIM, 1536ULL, (uint64_t)P_qa};
          uint64_t g1[6] = {xh1, D.kv_a.trellis, p_kva, (uint64_t)H_DIM, 512ULL,  (uint64_t)P_kva};
          b70_batch_dispatch(b70, e_gemv[D.q_a.bits],  (uint32_t)((1536 / 64) * P_qa),  1, 1, 1, 1, 1, g0, 6, 0);
          b70_batch_dispatch(b70, e_gemv[D.kv_a.bits], (uint32_t)((512  / 64) * P_kva), 1, 1, 1, 1, 1, g1, 6, 0);
        } else {
          B70Kernel *dk_q  = (MB == 4) ? e_dpas4[D.q_a.bits]  : e_dpas8[D.q_a.bits];
          B70Kernel *dk_kv = (MB == 4) ? e_dpas4[D.kv_a.bits] : e_dpas8[D.kv_a.bits];
          uint64_t g0[8] = {xh0, D.q_a.trellis,  p_qa,  (uint64_t)M, (uint64_t)H_DIM, 1536ULL, (uint64_t)P_qa,  (uint64_t)Mp};
          uint64_t g1[8] = {xh1, D.kv_a.trellis, p_kva, (uint64_t)M, (uint64_t)H_DIM, 512ULL,  (uint64_t)P_kva, (uint64_t)Mp};
          b70_batch_dispatch(b70, dk_q,  (uint32_t)((1536 / 32) * nm_blk * P_qa),  1, 1, 1, 1, 1, g0, 8, 0);
          b70_batch_dispatch(b70, dk_kv, (uint32_t)((512  / 32) * nm_blk * P_kva), 1, 1, 1, 1, 1, g1, 8, 0);
        }
        uint64_t r0[6] = {p_wk, d_dsa_idx_k, (uint64_t)M, 128ULL, (uint64_t)Ps, f32_u64(1.0f)};
        uint64_t r1[6] = {p_kg, d_dsa_idx_g, (uint64_t)M, 128ULL, (uint64_t)Ps, f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 128 + 15) / 16), 1, 1, 16, 1, 1, r0, 6, 0);
        b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 128 + 15) / 16), 1, 1, 16, 1, 1, r1, 6, need_sparse ? 0 : 1);
        if (need_sparse) {
          uint64_t r2[6] = {p_wp, d_dsa_idx_w, (uint64_t)M, 32ULL, (uint64_t)Ps, f32_u64(0.015625f)};
          b70_batch_dispatch(b70, k_f32_red, (uint32_t)((M * 32 + 15) / 16), 1, 1, 16, 1, 1, r2, 6, 1);
        }
      }
      // Stage 1c: e_red(q_a) || e_red(kv_a) || k_idx_kln(wk) -> 1 barrier!
      {
        uint64_t rq[6]  = {p_qa,  D.q_a.svh,  d_dsa_qlora_f32, (uint64_t)M, 1536ULL, (uint64_t)P_qa};
        uint64_t rkv[6] = {p_kva, D.kv_a.svh, d_dsa_kv_raw,    (uint64_t)M, 512ULL,  (uint64_t)P_kva};
        uint64_t akl[5] = {d_dsa_idx_k, D.k_norm_w, D.k_norm_b, d_dsa_idx_k, (uint64_t)M};
        b70_batch_dispatch(b70, e_red,     (uint32_t)(M * (1536 / 128)), 1, 1, 1,  1, 1, rq,  6, 0);
        b70_batch_dispatch(b70, e_red,     (uint32_t)(M * (512  / 128)), 1, 1, 1,  1, 1, rkv, 6, 0);
        b70_batch_dispatch(b70, k_idx_kln, (uint32_t)M,                  1, 1, 16, 1, 1, akl, 5, 1);
      }
      // Stage 2: k_rmsnorm(q_a) || k_mla_kv_q8(kv_a) || save_replay || k_kp_upd -> 1 barrier!
      {
        uint64_t an[6]  = {d_dsa_qlora_f32, D.q_a_ln, d_dsa_qlora_f16, (uint64_t)M, 1536ULL, f32_u64(1e-5f)};
        uint64_t akv[8] = {d_dsa_kv_raw, D.kv_a_ln, D.kv_cache, D.kv_sc, slot_ids_va, pos_ids_va, (uint64_t)M, (uint64_t)active_kv_stride};
        b70_batch_dispatch(b70, k_rmsnorm,   (uint32_t)M, 1, 1, 16, 1, 1, an,  6, 0);
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)M, 1, 1, 16, 1, 1, akv, 8, 0);
        if (save_replay && D.replay_idx_k) {
          uint64_t nk = ((uint64_t)M * 128ULL * 4ULL) / 16ULL;
          uint64_t a1[3] = {d_dsa_idx_k, D.replay_idx_k, nk};
          uint64_t a2[3] = {d_dsa_idx_g, D.replay_idx_g, nk};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nk + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nk + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
        }
        uint64_t aup[10] = {d_dsa_idx_k, d_dsa_idx_g, D.tail_k, D.tail_g, D.kpool_ape, D.k_pool,
                            slot_ids_va, pos_ids_va, (uint64_t)M, (uint64_t)(active_kv_stride / 4)};
        b70_batch_dispatch(b70, k_kp_upd, 1, 1, 1, 16, 1, 1, aup, 10, 1);
      }
      // Stage 3: q_b || (need_sparse ? wq_b) -> 3 barriers instead of 6!
      {
        uint64_t p_qb = d_part0, p_wqb = d_part0 + (8ULL << 20);
        uint64_t ah0[6] = {d_dsa_qlora_f16, D.q_b.suh, xh0, (uint64_t)M, 1536ULL, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (1536 / 128)), 1, 1, 1, 1, 1, ah0, 6, need_sparse ? 0 : 1);
        if (need_sparse) {
          uint64_t ah1[6] = {d_dsa_qlora_f16, D.wq_b.suh, xh1, (uint64_t)M, 1536ULL, (uint64_t)Mp};
          b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (1536 / 128)), 1, 1, 1, 1, 1, ah1, 6, 1);
        }
        if (M == 1) {
          uint64_t g0[6] = {xh0, D.q_b.trellis, p_qb, 1536ULL, 16384ULL, (uint64_t)P_qb};
          b70_batch_dispatch(b70, e_gemv[D.q_b.bits], (uint32_t)((16384 / 64) * P_qb), 1, 1, 1, 1, 1, g0, 6, need_sparse ? 0 : 1);
          if (need_sparse) {
            uint64_t g1[6] = {xh1, D.wq_b.trellis, p_wqb, 1536ULL, 4096ULL, (uint64_t)P_wqb};
            b70_batch_dispatch(b70, e_gemv[D.wq_b.bits], (uint32_t)((4096 / 64) * P_wqb), 1, 1, 1, 1, 1, g1, 6, 1);
          }
        } else {
          B70Kernel *dk_qb  = (MB == 4) ? e_dpas4[D.q_b.bits]  : e_dpas8[D.q_b.bits];
          uint64_t g0[8] = {xh0, D.q_b.trellis, p_qb, (uint64_t)M, 1536ULL, 16384ULL, (uint64_t)P_qb, (uint64_t)Mp};
          b70_batch_dispatch(b70, dk_qb, (uint32_t)((16384 / 32) * nm_blk * P_qb), 1, 1, 1, 1, 1, g0, 8, need_sparse ? 0 : 1);
          if (need_sparse) {
            B70Kernel *dk_wqb = (MB == 4) ? e_dpas4[D.wq_b.bits] : e_dpas8[D.wq_b.bits];
            uint64_t g1[8] = {xh1, D.wq_b.trellis, p_wqb, (uint64_t)M, 1536ULL, 4096ULL, (uint64_t)P_wqb, (uint64_t)Mp};
            b70_batch_dispatch(b70, dk_wqb, (uint32_t)((4096 / 32) * nm_blk * P_wqb), 1, 1, 1, 1, 1, g1, 8, 1);
          }
        }
        uint64_t r0[6] = {p_qb, D.q_b.svh, q_full_f16, (uint64_t)M, 16384ULL, (uint64_t)P_qb};
        b70_batch_dispatch(b70, e_red16, (uint32_t)(M * (16384 / 128)), 1, 1, 1, 1, 1, r0, 6, need_sparse ? 0 : 1);
        if (need_sparse) {
          uint64_t r1[6] = {p_wqb, D.wq_b.svh, d_y_tmp, (uint64_t)M, 4096ULL, (uint64_t)P_wqb};
          b70_batch_dispatch(b70, e_red, (uint32_t)(M * (4096 / 128)), 1, 1, 1, 1, 1, r1, 6, 1);
        }
      }
      // Stage 4: e_mla_hd(Q_abs) || (need_sparse ? k_idx_q) -> 1 barrier!
      {
        uint64_t ah[6] = {D.W_uk_T, q_full_f16, q_abs_f16, (uint64_t)M, 256ULL, 512ULL};
        uint32_t gx = (uint32_t)(64 * (512 / 32) * ((M + 31) / 32));
        b70_batch_dispatch(b70, e_mla_hd, gx, 1, 1, 1, 1, 1, ah, 6, need_sparse ? 0 : 1);
        if (need_sparse) {
          uint64_t aiq[3] = {d_y_tmp, d_dsa_idx_q, (uint64_t)M};
          b70_batch_dispatch(b70, k_idx_q, (uint32_t)(M * 32), 1, 1, 16, 1, 1, aiq, 3, 1);
        }
      }
    } else {
      emit_exl3(x_norm_f16, D.q_a, d_dsa_qlora_f32, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_qa);
      {
        uint64_t an[6] = {d_dsa_qlora_f32, D.q_a_ln, d_dsa_qlora_f16, (uint64_t)M, 1536ULL, f32_u64(1e-5f)};
        b70_batch_dispatch(b70, k_rmsnorm, (uint32_t)M, 1, 1, 16, 1, 1, an, 6, 1);
      }
      emit_exl3(d_dsa_qlora_f16, D.q_b, q_full_f16, true, M, 0, 0, d_kda_fg, 64ULL << 20, pv_qb);
      {
        uint64_t ah[6] = {D.W_uk_T, q_full_f16, q_abs_f16, (uint64_t)M, 256ULL, 512ULL};
        uint32_t gx = (uint32_t)(64 * (512 / 32) * ((M + 31) / 32));
        b70_batch_dispatch(b70, e_mla_hd, gx, 1, 1, 1, 1, 1, ah, 6, 1);
      }

      // 2. KV_a -> RMSNorm -> store Group-32 Q8_0 into kv_cache + kv_sc
      emit_exl3(x_norm_f16, D.kv_a, d_dsa_kv_raw, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_kva);
      if (is_prefill) {
        std::vector<int> s_zero((size_t)M, 0), p_seq((size_t)M);
        for (int m = 0; m < M; ++m) p_seq[(size_t)m] = pf_pos_start + m;
        uint64_t s_va = b70_batch_reserve_ind(b70, s_zero.data(), (size_t)M * 4);
        uint64_t p_va = b70_batch_reserve_ind(b70, p_seq.data(),  (size_t)M * 4);
        uint64_t kv_dst = D.kv_cache + (uint64_t)pf_kv_base * 512ULL;
        uint64_t sc_dst = D.kv_sc    + (uint64_t)pf_kv_base * 16ULL * 2ULL;
        uint64_t akv[8] = {d_dsa_kv_raw, D.kv_a_ln, kv_dst, sc_dst, s_va, p_va, (uint64_t)M, (uint64_t)max_ctx};
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)M, 1, 1, 16, 1, 1, akv, 8, 1);
      } else {
        uint64_t akv[8] = {d_dsa_kv_raw, D.kv_a_ln, D.kv_cache, D.kv_sc, slot_ids_va, pos_ids_va, (uint64_t)M, (uint64_t)active_kv_stride};
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)M, 1, 1, 16, 1, 1, akv, 8, 1);
      }

      // 3. DSA Indexer K + KPool update (ALWAYS updated so crossing pos=2048 is seamless!)
      emit_f16_gemm(D.wk, x_norm_f16, d_dsa_idx_k, M, H_DIM, 128, 0, 0, 1.0f, 1, 0, d_part0);
      emit_f16_gemm(D.kpool_gate, x_norm_f16, d_dsa_idx_g, M, H_DIM, 128, 0, 0, 1.0f, 1, 1, d_part0 + 262144ULL);
      {
        uint64_t akl[5] = {d_dsa_idx_k, D.k_norm_w, D.k_norm_b, d_dsa_idx_k, (uint64_t)M};
        b70_batch_dispatch(b70, k_idx_kln, (uint32_t)M, 1, 1, 16, 1, 1, akl, 5, 1);
      }

      if (is_prefill) {
        uint64_t tk_va = D.tail_k + (uint64_t)pf_slot * (4ULL * 128ULL * 4ULL);
        uint64_t tg_va = D.tail_g + (uint64_t)pf_slot * (4ULL * 128ULL * 4ULL);
        uint64_t kp_va = D.k_pool + (uint64_t)(pf_kv_base / 4) * 128ULL * 2ULL;
        int p0 = pf_pos_start >> 2, p1 = (pf_pos_start + M) >> 2;
        if (p1 > p0) {
          uint64_t acp[8] = {d_dsa_idx_k, d_dsa_idx_g, tk_va, tg_va, D.kpool_ape, kp_va,
                             (uint64_t)pf_pos_start, (uint64_t)M};
          b70_batch_dispatch(b70, k_kp_comp, (uint32_t)(p1 - p0), 1, 1, 16, 1, 1, acp, 8, 1);
        }
        uint64_t ast[6] = {d_dsa_idx_k, d_dsa_idx_g, tk_va, tg_va, (uint64_t)pf_pos_start, (uint64_t)M};
        b70_batch_dispatch(b70, k_kp_tail, 128 / 16, 1, 1, 16, 1, 1, ast, 6, 1);
      } else {
        if (save_replay && D.replay_idx_k) {
          uint64_t nk = ((uint64_t)M * 128ULL * 4ULL) / 16ULL;
          uint64_t a1[3] = {d_dsa_idx_k, D.replay_idx_k, nk};
          uint64_t a2[3] = {d_dsa_idx_g, D.replay_idx_g, nk};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nk + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nk + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
        }
        uint64_t aup[10] = {d_dsa_idx_k, d_dsa_idx_g, D.tail_k, D.tail_g, D.kpool_ape, D.k_pool,
                            slot_ids_va, pos_ids_va, (uint64_t)M, (uint64_t)(active_kv_stride / 4)};
        b70_batch_dispatch(b70, k_kp_upd, 1, 1, 1, 16, 1, 1, aup, 10, 1);
      }

      if (need_sparse) {
        // wq_b [1536 -> 4096] -> dsa_idx_q_fwht -> d_dsa_idx_q [M, 32, 128] FP16
        emit_exl3(d_dsa_qlora_f16, D.wq_b, d_y_tmp, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_wqb);
        uint64_t aiq[3] = {d_y_tmp, d_dsa_idx_q, (uint64_t)M};
        b70_batch_dispatch(b70, k_idx_q, (uint32_t)(M * 32), 1, 1, 16, 1, 1, aiq, 3, 1);
        // weights_proj [32, 4096] * (32^-0.5 * 128^-0.5 = 1/64 = 0.015625f)
        emit_f16_gemm(D.weights_proj, x_norm_f16, d_dsa_idx_w, M, H_DIM, 32, 0, 0, 0.015625f, 1);
      }
    }
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_qkv += now_ms() - tdp0; tdp0 = now_ms(); b70_batch_begin(b70); }
    if (is_prefill && on_split && on_split(split_ud) != 0) return;

    // 5. MLA Attention (Absorbed Flash-MLA XMX DPAS Q8_0, 64 heads!)
    if (is_prefill) {
      uint64_t kv_base_va = D.kv_cache + (uint64_t)pf_kv_base * 512ULL;
      uint64_t sc_base_va = D.kv_sc    + (uint64_t)pf_kv_base * 16ULL * 2ULL;
      uint64_t kp_base_va = D.k_pool   + (uint64_t)(pf_kv_base / 4) * 128ULL * 2ULL;
      // Sprint 18Q: Monotonic u16 FP16-order indexer scores -> full MS=1024 chunk fits in 64 MiB d_kda_fg up to 128K!
      const bool idx_u16 = (use_idx_u16 && e_idx_sc32_u16 && k_idx_top512_u16);
      int idx_step = idx_u16 ? C_CHUNK : 512;
      if (pf_idx_l2_mb > 0) {
        int est_pools = (pf_pos_start + M) >> 2;
        if (est_pools > 512) {
          int est_stride = (est_pools + 15) & ~15;
          int bpe = idx_u16 ? 2 : 4;
          int cap = (int)(((uint64_t)pf_idx_l2_mb << 20) / ((uint64_t)est_stride * (uint64_t)bpe)) & ~31;
          idx_step = std::clamp(cap, 128, idx_u16 ? C_CHUNK : 512);
        }
      }
      for (int g0 = 0; g0 < M; g0 += idx_step) {
        int gs = std::min(idx_step, M - g0);
        int g_max_pos = pf_pos_start + g0 + gs - 1;
        int g_max_pools = (g_max_pos + 1) >> 2;
        bool grp_sparse = (g_max_pools > 512);
        if (grp_sparse) {
          int sc_stride = (g_max_pools + 15) & ~15;
          std::vector<int> qpos_g(gs);
          for (int i = 0; i < gs; ++i) qpos_g[i] = pf_pos_start + g0 + i;
          uint64_t qpg_va = b70_batch_reserve_ind(b70, qpos_g.data(), (size_t)gs * 4);
          uint64_t ais[8] = {d_dsa_idx_q, d_dsa_idx_w, kp_base_va, d_kda_fg,
                             (uint64_t)gs, (uint64_t)g0, (uint64_t)g_max_pools, (uint64_t)sc_stride};
          if (gs >= 32) {
            uint32_t gx = (uint32_t)(((g_max_pools + 15) / 16) * ((gs + 31) / 32));
            esimd_dispatch(idx_u16 ? e_idx_sc32_u16 : e_idx_sc32, gx, esimd_mla_lx, ais, 8, 1);
            uint64_t atop[7] = {d_kda_fg, qpg_va, d_dsa_sel_idx, d_dsa_nsel,
                                (uint64_t)gs, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
            b70_batch_dispatch(b70, idx_u16 ? k_idx_top512_u16 : k_idx_top512, (uint32_t)gs, 1, 1, 16, 1, 1, atop, 7, 1);
          } else {
            uint32_t gx = (uint32_t)(((g_max_pools + 15) / 16) * ((gs + 15) / 16));
            b70_batch_dispatch(b70, e_idx_sc, gx, 1, 1, 1, 1, 1, ais, 8, 1);
            uint64_t atop[7] = {d_kda_fg, qpg_va, d_dsa_sel_idx, d_dsa_nsel,
                                (uint64_t)gs, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
            b70_batch_dispatch(b70, k_idx_top512, (uint32_t)gs, 1, 1, 16, 1, 1, atop, 7, 1);
          }
        }
        if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_idx += now_ms() - tdp0; tdp0 = now_ms(); b70_batch_begin(b70); }
        for (int sub = 0; sub < gs; sub += MLA_S) {
          int m0 = g0 + sub;
          int ms = std::min(MLA_S, gs - sub);
          int max_pos = pf_pos_start + m0 + ms - 1;
          uint64_t ns_va = d_dsa_nsel + (uint64_t)sub * 4ULL;
          uint64_t sel_va = d_dsa_sel_idx + (uint64_t)sub * (uint64_t)SEL_STRIDE * 4ULL;
          if (!grp_sparse) {
            std::vector<int> nsel(ms);
            for (int i = 0; i < ms; ++i) nsel[i] = pf_pos_start + m0 + i + 1;
            ns_va = b70_batch_reserve_ind(b70, nsel.data(), (size_t)ms * 4);
          }
          int max_sel = grp_sparse ? SEL_STRIDE : (max_pos + 1);
          uint64_t q_sl = q_abs_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
          uint64_t o_sl = o_lat_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
          int is_dense = grp_sparse ? 0 : 1;
          // Sprint 17B + 18L: FP16 pre-scaled scores + in-place softmax (16.9 MiB < 18 MiB B70 L2 at S=64 -> -1.36 TB VRAM!)
          const bool mla_h = (grp_sparse && use_mla_f16 && e_mla_sc_q8_f16 && k_mla_sm_f16);
          uint64_t p_va = (mla_h && use_mla_inplace) ? mla_scores : mla_p_f16;
          uint64_t ams[11] = {q_sl, kv_base_va, sc_base_va, sel_va, ns_va, mla_scores,
                              (uint64_t)ms, (uint64_t)max_sel, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
          esimd_dispatch(mla_h ? e_mla_sc_q8_f16 : e_mla_sc_q8, (uint32_t)(((max_sel + 15) / 16) * ms), esimd_mla_lx, ams, 11, 1);
          uint64_t asm_[5] = {mla_scores, ns_va, p_va, (uint64_t)ms, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, mla_h ? k_mla_sm_f16 : k_mla_sm, (uint32_t)(ms * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
          uint64_t amv[10] = {p_va, kv_base_va, sc_base_va, sel_va, ns_va, o_sl,
                              (uint64_t)ms, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
          esimd_dispatch((use_mla_val32 && e_mla_val_q8_32) ? e_mla_val_q8_32 : e_mla_val_q8,
                         (uint32_t)(32 * ms), (esimd_mla_lx > 1) ? 32 : 1, amv, 10, 1);
        }
        if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_mla += now_ms() - tdp0; tdp0 = now_ms(); b70_batch_begin(b70); }
        if (g0 == 0 && on_split && on_split(split_ud) != 0) return;
      }
    } else if (M >= 1 && M <= 8 && override_ns_va != 0 && override_max_sel > 0) {
      // Sprint 25B+37B: Pre-recorded static M=1..8 Slot-0 dense DSA path (reads live nsel[0..M-1] from override_ns_va!)
      uint64_t ams[11] = {q_abs_f16, D.kv_cache, D.kv_sc, d_dsa_sel_idx, override_ns_va, mla_scores,
                          (uint64_t)M, (uint64_t)override_max_sel, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, 1ULL};
      b70_batch_dispatch(b70, e_mla_sc_q8, (uint32_t)(((override_max_sel + 15) / 16) * M), 1, 1, 1, 1, 1, ams, 11, 1);
      uint64_t asm_[5] = {mla_scores, override_ns_va, mla_p_f16, (uint64_t)M, (uint64_t)SEL_STRIDE};
      b70_batch_dispatch(b70, k_mla_sm, (uint32_t)(M * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
      uint64_t amv[10] = {mla_p_f16, D.kv_cache, D.kv_sc, d_dsa_sel_idx, override_ns_va, o_lat_f16,
                          (uint64_t)M, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, 1ULL};
      b70_batch_dispatch(b70, (use_mla_val32 && e_mla_val_q8_32) ? e_mla_val_q8_32 : e_mla_val_q8,
                         (uint32_t)(32 * M), 1, 1, 1, 1, 1, amv, 10, 1);
    } else {
      // Decode / multi-slot / MTP verify (M <= 8): handle per-row kv_base cleanly!
      int m0 = 0;
      while (m0 < M) {
        int kb = kv_bases_h[m0];
        int m1 = m0 + 1;
        while (m1 < M && kv_bases_h[m1] == kb) ++m1;
        int ms = m1 - m0;
        int max_pos = 0;
        int qpos[MAX_DEC_M], nsel[MAX_DEC_M];
        for (int i = 0; i < ms; ++i) {
          qpos[i] = pos_ids_h[m0 + i];
          nsel[i] = qpos[i] + 1;
          if (qpos[i] > max_pos) max_pos = qpos[i];
        }
        int max_pools = (max_pos + 1) >> 2;
        bool slice_sparse = (max_pools > 512);
        uint64_t kv_base_va = D.kv_cache + (uint64_t)kb * 512ULL;
        uint64_t sc_base_va = D.kv_sc    + (uint64_t)kb * 16ULL * 2ULL;
        uint64_t kp_base_va = D.k_pool   + (uint64_t)(kb / 4) * 128ULL * 2ULL;
        uint64_t qp_va = b70_batch_reserve_ind(b70, qpos, (size_t)ms * 4);
        uint64_t ns_va = slice_sparse ? d_dsa_nsel : b70_batch_reserve_ind(b70, nsel, (size_t)ms * 4);
        int max_sel = slice_sparse ? SEL_STRIDE : (max_pos + 1);
        if (slice_sparse) {
          int sc_stride = (max_pools + 15) & ~15;
          uint64_t ais[8] = {d_dsa_idx_q, d_dsa_idx_w, kp_base_va, d_dsa_idx_scores,
                             (uint64_t)ms, (uint64_t)m0, (uint64_t)max_pools, (uint64_t)sc_stride};
          b70_batch_dispatch(b70, e_idx_sc, (uint32_t)(((max_pools + 15) / 16) * ((ms + 15) / 16)), 1, 1, 1, 1, 1, ais, 8, 1);
          uint64_t atop[7] = {d_dsa_idx_scores, qp_va, d_dsa_sel_idx, d_dsa_nsel,
                              (uint64_t)ms, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_idx_top512, (uint32_t)ms, 1, 1, 16, 1, 1, atop, 7, 1);
        }
        uint64_t q_sl = q_abs_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
        uint64_t o_sl = o_lat_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
        int is_dense = slice_sparse ? 0 : 1;
        // Use exact FP32 MLA scores on short dense prefills (T <= 2048 -> best KL 0.00341 at 0.0ms cost!),
        // and FP16 pre-scaled scores on giant sparse prefills (T > 2048 -> saves 807 GB VRAM traffic!).
        const bool mla_h = false;
        uint64_t ams[11] = {q_sl, kv_base_va, sc_base_va, d_dsa_sel_idx, ns_va, mla_scores,
                            (uint64_t)ms, (uint64_t)max_sel, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
        b70_batch_dispatch(b70, mla_h ? e_mla_sc_q8_f16 : e_mla_sc_q8, (uint32_t)(((max_sel + 15) / 16) * ms), 1, 1, 1, 1, 1, ams, 11, 1);
        uint64_t asm_[5] = {mla_scores, ns_va, mla_p_f16, (uint64_t)ms, (uint64_t)SEL_STRIDE};
        b70_batch_dispatch(b70, mla_h ? k_mla_sm_f16 : k_mla_sm, (uint32_t)(ms * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
        uint64_t amv[10] = {mla_p_f16, kv_base_va, sc_base_va, d_dsa_sel_idx, ns_va, o_sl,
                            (uint64_t)ms, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
        b70_batch_dispatch(b70, (use_mla_val32 && e_mla_val_q8_32) ? e_mla_val_q8_32 : e_mla_val_q8,
                           (uint32_t)(32 * ms), 1, 1, 1, 1, 1, amv, 10, 1);
        m0 = m1;
      }
    }

    // 6. Unabsorb O_heads = O_lat @ W_uv^T -> O_proj (d_qkv_raw 96 MiB is free after step 5!)
    {
      uint64_t ao[6] = {D.W_uv, o_lat_f16, o_heads_f16, (uint64_t)M, 512ULL, 256ULL};
      uint32_t gx = (uint32_t)(64 * (256 / 32) * ((M + 31) / 32));
      esimd_dispatch(e_mla_hd, gx, esimd_mla_lx, ao, 6, 1);
    }
    emit_exl3(o_heads_f16, D.o_proj, y_out_f32, false, M, 0, 0, d_qkv_raw, 96ULL << 20, pv_op);
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_op += now_ms() - tdp0; b70_batch_begin(b70); }
  }

  // Emit B70 grouped MoE K=3 wave (MB in {4, 16, 64}) and CSR-accumulate (+=) into y_out_acc!
  void emit_b70_moe_grp_wave(
      uint64_t x_in_f16, uint64_t y_out_acc, uint64_t sc_pool, uint64_t tr_pool,
      int MB, int n_grps,
      const int *grp_slot, const int *grp_cnt, const int *grp_rows, const float *grp_ws)
  {
    if (n_grps <= 0) return;
    int Pgu = (MB == 4) ? 4 : ((MB == 16 && n_grps <= 8) ? 2 : 1);
    int Pd  = (MB == 4) ? 4 : ((MB == 16 && n_grps <= 8) ? 2 : 1);
    // Sprint 10C: O(1) flat pre-allocated CSR map over active tokens (ZERO heap allocs / ZERO unordered_map!)
    if ((int)csr_stamp.size() < max_ctx) {
      csr_stamp.assign((size_t)max_ctx, 0u);
      csr_tok2k.assign((size_t)max_ctx, 0);
      csr_gen = 0;
    }
    if (++csr_gen == 0u) {
      std::fill(csr_stamp.begin(), csr_stamp.end(), 0u);
      csr_gen = 1u;
    }
    csr_act_tok.clear(); csr_head.clear(); csr_cnt.clear(); csr_next.clear(); csr_gt_tmp.clear();
    for (int g = 0; g < n_grps; ++g) {
      for (int t = 0; t < grp_cnt[g]; ++t) {
        int r = grp_rows[g * MB + t];
        int k;
        if (csr_stamp[(size_t)r] != csr_gen) {
          csr_stamp[(size_t)r] = csr_gen;
          k = (int)csr_act_tok.size();
          csr_tok2k[(size_t)r] = k;
          csr_act_tok.push_back(r);
          csr_head.push_back(-1);
          csr_cnt.push_back(0);
        } else {
          k = csr_tok2k[(size_t)r];
        }
        int idx = (int)csr_gt_tmp.size();
        csr_gt_tmp.push_back(g * MB + t);
        csr_next.push_back(csr_head[(size_t)k]);
        csr_head[(size_t)k] = idx;
        csr_cnt[(size_t)k]++;
      }
    }
    int n_act = (int)csr_act_tok.size();
    csr_off.resize((size_t)n_act + 1);
    int tot_gt = 0;
    for (int k = 0; k < n_act; ++k) {
      csr_off[(size_t)k] = tot_gt;
      tot_gt += csr_cnt[(size_t)k];
    }
    csr_off[(size_t)n_act] = tot_gt;
    csr_gt.resize((size_t)std::max(1, tot_gt));
    for (int k = 0; k < n_act; ++k) {
      int pos = csr_off[(size_t)k + 1];
      for (int p = csr_head[(size_t)k]; p >= 0; p = csr_next[(size_t)p]) {
        csr_gt[(size_t)(--pos)] = csr_gt_tmp[(size_t)p];
      }
    }
    const auto &act_tok = csr_act_tok;

    // Pack metadata (use reserve_ind when <= 48 KiB, else d_moe_meta!)
    size_t sz_sl = (size_t)n_grps * 4;
    size_t sz_cn = (size_t)n_grps * 4;
    size_t sz_rw = (size_t)n_grps * MB * 4;
    size_t sz_ws = (size_t)n_grps * MB * 4;
    size_t sz_at = (size_t)n_act * 4;
    size_t sz_co = ((size_t)n_act + 1) * 4;
    size_t sz_cg = std::max<size_t>(4, csr_gt.size() * 4);
    auto al64 = [](size_t x) { return (x + 63ULL) & ~63ULL; };
    size_t tot_meta = al64(sz_sl) + al64(sz_cn) + al64(sz_rw) + al64(sz_ws) + al64(sz_at) + al64(sz_co) + al64(sz_cg);

    uint64_t va_sl, va_cn, va_rw, va_ws, va_at, va_co, va_cg;
    if (tot_meta <= 49152) {
      va_sl = b70_batch_reserve_ind(b70, grp_slot, sz_sl);
      va_cn = b70_batch_reserve_ind(b70, grp_cnt,  sz_cn);
      va_rw = b70_batch_reserve_ind(b70, grp_rows, sz_rw);
      va_ws = b70_batch_reserve_ind(b70, grp_ws,   sz_ws);
      va_at = b70_batch_reserve_ind(b70, act_tok.data(), sz_at);
      va_co = b70_batch_reserve_ind(b70, csr_off.data(), sz_co);
      va_cg = b70_batch_reserve_ind(b70, csr_gt.data(),  sz_cg);
    } else {
      // Should only happen if a huge wave; stage via host pack into d_moe_meta before batch!
      // Note: Caller handles large waves by capping B70_GRP_BATCH <= 16 (tot_meta <= ~24 KiB!), so reserve_ind ALWAYS fits!
      fprintf(stderr, "glm53: moe wave meta %zu > 48 KiB!\n", tot_meta);
      exit(1);
    }

    uint64_t ahad[8] = {x_in_f16, sc_pool, va_sl, va_cn, va_rw, d_moe_xh_gu, (uint64_t)n_grps, (uint64_t)MB};
    b70_batch_dispatch(b70, k_grp_had, (uint32_t)(n_grps * 2 * 32), 1, 1, 16, 1, 1, ahad, 8, 1);

    B70Kernel *k_gu = (MB == 4) ? e_moe_gu4 : ((MB == 16) ? e_moe_gu16 : e_moe_gu64);
    B70Kernel *k_dn = (MB == 4) ? e_moe_dn4 : ((MB == 16) ? e_moe_dn16 : e_moe_dn64);
    uint32_t gu_strips = (MB <= 16) ? 64u : 128u; // MB=4/16 use NT=2 (2048/32=64); MB=64 uses NT=1 (2048/16=128)
    uint32_t dn_strips = (MB <= 16) ? 128u : 256u; // MB=4/16 use NT=2 (4096/32=128); MB=64 uses NT=1 (4096/16=256)

    bool tiered_mb4 = (MB == 4 && tr_pool == b70_tr_pool && (n_q2_experts > 0 || n_q1_experts > 0));
    bool has_k3 = true, has_q2 = false, has_q1 = false;
    if (tiered_mb4) {
      has_k3 = false;
      for (int g = 0; g < n_grps; ++g) {
        int s = grp_slot[g];
        if (s < 0) continue;
        if (s < b70_k3_end) has_k3 = true;
        else if (s < b70_q2_end) has_q2 = true;
        else has_q1 = true;
      }
    }

    if (tiered_mb4) {
      emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, va_sl, va_cn, d_moe_part_gu, n_grps, Pgu, 1, has_k3, has_q2, has_q1, has_k3);
    } else if (MB == 4) {
      uint64_t agu[8] = {d_moe_xh_gu, tr_pool, va_sl, va_cn, d_moe_part_gu, (uint64_t)n_grps, (uint64_t)Pgu, 1000000ULL};
      b70_batch_dispatch(b70, k_gu, (uint32_t)(gu_strips * 2u * (uint32_t)n_grps * (uint32_t)Pgu), 1, 1, 1, 1, 1, agu, 8, 1);
    } else {
      uint64_t agu[7] = {d_moe_xh_gu, tr_pool, va_sl, va_cn, d_moe_part_gu, (uint64_t)n_grps, (uint64_t)Pgu};
      b70_batch_dispatch(b70, k_gu, (uint32_t)(gu_strips * 2u * (uint32_t)n_grps * (uint32_t)Pgu), 1, 1, 1, 1, 1, agu, 7, 1);
    }

    uint64_t asw[8] = {d_moe_part_gu, sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)n_grps, (uint64_t)Pgu, (uint64_t)MB};
    b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(n_grps * 16), 1, 1, 16, 1, 1, asw, 8, 1);

    if (tiered_mb4) {
      emit_b70_moe_mb4_tiered(true, d_moe_xh_d, va_sl, va_cn, d_moe_part_d, n_grps, Pd, 1, has_k3, has_q2, has_q1, has_k3);
    } else if (MB == 4) {
      uint64_t adn[8] = {d_moe_xh_d, tr_pool, va_sl, va_cn, d_moe_part_d, (uint64_t)n_grps, (uint64_t)Pd, 1000000ULL};
      b70_batch_dispatch(b70, k_dn, (uint32_t)(dn_strips * (uint32_t)n_grps * (uint32_t)Pd), 1, 1, 1, 1, 1, adn, 8, 1);
    } else {
      uint64_t adn[7] = {d_moe_xh_d, tr_pool, va_sl, va_cn, d_moe_part_d, (uint64_t)n_grps, (uint64_t)Pd};
      b70_batch_dispatch(b70, k_dn, (uint32_t)(dn_strips * (uint32_t)n_grps * (uint32_t)Pd), 1, 1, 1, 1, 1, adn, 7, 1);
    }

    uint64_t afw[9] = {d_moe_part_d, sc_pool, va_sl, va_cn, va_ws, d_moe_y_grp, (uint64_t)n_grps, (uint64_t)Pd, (uint64_t)MB};
    b70_batch_dispatch(b70, k_grp_dn, (uint32_t)(n_grps * 32), 1, 1, 16, 1, 1, afw, 9, 1);

    uint64_t acsr[6] = {d_moe_y_grp, va_at, va_co, va_cg, y_out_acc, (uint64_t)n_act};
    b70_batch_dispatch(b70, k_csr_acc, (uint32_t)(n_act * 256), 1, 1, 16, 1, 1, acsr, 6, 1);
  }

  // Sprint 11B: Heavy B70 MoE Expert Two-Stage K=3 VNNI (Dequant ONCE -> Pure XMX 32x32 GEMM -> Direct Scatter-Add!)
  // Eliminates 40x..235x redundant K=3 trellis unpacks on heavy prefill experts AND skips y_grp + CSR entirely!
  int emit_b70_moe_heavy_vnni(
      uint64_t x_in_f16, uint64_t y_out_acc, uint64_t sc_pool, uint64_t tr_pool,
      int bsl, const std::vector<std::pair<uint32_t, float>> &prs,
      bool async_mode, uint32_t &wait_bcs_seq, bool &batch_open, int &in_bytes)
  {
    const int R = (int)prs.size();
    if (R <= 0) return 0;
    constexpr int B_MAX = 2048;
    constexpr int BATCH_BYTE_BUDGET = 195000; // safely << SRAM_HALF (262,144 B) -> NEVER falls back to slow b70_vwrite!
    const uint64_t W_g_va = d_qkv_raw;
    const uint64_t W_u_va = d_qkv_raw + (16ULL << 20);
    const uint64_t W_d_va = d_qkv_raw + (32ULL << 20);
    const uint64_t xh_g_va = d_xh_blk;
    const uint64_t xh_u_va = d_kda_fg;
    const uint64_t xh_d_va = d_kda_fg + (16ULL << 20);
    const uint64_t tr_base = tr_pool + (uint64_t)bsl * TR_SLOT_BYTES;
    const uint64_t sc_base = sc_pool + (uint64_t)bsl * SC_BYTES_PER_EXP;
    const uint64_t tr_d = tr_base + 0ULL;
    const uint64_t tr_g = tr_base + 3145728ULL;
    const uint64_t tr_u = tr_base + 6291456ULL;
    const uint64_t dsuh = sc_base + 0ULL;
    const uint64_t dsvh = sc_base + 2048ULL * 2ULL;
    const uint64_t gsuh = sc_base + 6144ULL * 2ULL;
    const uint64_t gsvh = sc_base + 10240ULL * 2ULL;
    const uint64_t usuh = sc_base + 12288ULL * 2ULL;
    const uint64_t usvh = sc_base + 16384ULL * 2ULL;
    const bool can_dir = (use_moe_vnni_dir && e_vnni_fold_k && e_vnni_fold_n &&
                          e_gemm_vnni_dir && k_vnni_gather && k_vnni_acc_dir);

    auto ensure_open = [&]() {
      if (!batch_open) {
        b70_batch_begin(b70);
        if (wait_bcs_seq != 0u) { b70_batch_wait_bcs(b70, wait_bcs_seq); wait_bcs_seq = 0u; }
        batch_open = true;
      }
    };
    auto flush_now = [&]() -> int {
      if (!batch_open) return 0;
      batch_open = false;
      in_bytes = 0;
      if (async_mode) return (b70_batch_submit_async(b70) == 0) ? 0 : -1;
      return (b70_batch_submit(b70, 60.0) >= 0) ? 0 : -1;
    };

    // 1. Dequant gate, up, down ONCE into L2-hot VNNI FP16 (+ Sprint 18I parallel K/N Hadamard+scale fold!)
    const int est_hdr = 4096;
    const int est_c0  = (((std::min(B_MAX, R) * 4 + 63) & ~63) * 2) + 4608;
    if (batch_open && (in_bytes + est_hdr + est_c0 > BATCH_BYTE_BUDGET)) {
      if (flush_now() != 0) return -1;
    }
    ensure_open();
    {
      uint64_t adg[6] = {tr_g, W_g_va, (uint64_t)H_DIM, (uint64_t)FF_MOE, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((FF_MOE / 16) * (H_DIM / 64)), 1, 1, 1, 1, 1, adg, 6, 0);
      uint64_t adu[6] = {tr_u, W_u_va, (uint64_t)H_DIM, (uint64_t)FF_MOE, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((FF_MOE / 16) * (H_DIM / 64)), 1, 1, 1, 1, 1, adu, 6, 0);
      uint64_t add[6] = {tr_d, W_d_va, (uint64_t)FF_MOE, (uint64_t)H_DIM, 0ULL, (uint64_t)(H_DIM / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((H_DIM / 16) * (FF_MOE / 64)), 1, 1, 1, 1, 1, add, 6, 1);
      if (can_dir) {
        uint64_t fg[4] = {W_g_va, gsuh, (uint64_t)H_DIM,  (uint64_t)FF_MOE};
        uint64_t fu[4] = {W_u_va, usuh, (uint64_t)H_DIM,  (uint64_t)FF_MOE};
        uint64_t fd[4] = {W_d_va, dsvh, (uint64_t)FF_MOE, (uint64_t)H_DIM};
        b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((FF_MOE / 16) * (H_DIM / 128)), 1, 1, 1, 1, 1, fg, 4, 0);
        b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((FF_MOE / 16) * (H_DIM / 128)), 1, 1, 1, 1, 1, fu, 4, 0);
        b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((H_DIM / 128) * (FF_MOE / 16)), 1, 1, 1, 1, 1, fd, 4, 1);
      }
      in_bytes += est_hdr;
    }

    // 2. Process all R tokens in B_MAX=2048 chunks reusing the 3 dequanted matrices!
    int rows_buf[B_MAX];
    float ws_buf[B_MAX];
    for (int off = 0; off < R; off += B_MAX) {
      int B = std::min(B_MAX, R - off);
      int Mp = ((B + 31) / 32) * 32;
      int est_c = (((B * 4 + 63) & ~63) * 2) + 4608;
      if (batch_open && (in_bytes + est_c > BATCH_BYTE_BUDGET)) {
        if (flush_now() != 0) return -1;
      }
      for (int i = 0; i < B; ++i) {
        rows_buf[i] = (int)prs[(size_t)(off + i)].first;
        ws_buf[i]   = prs[(size_t)(off + i)].second;
      }
      ensure_open();
      uint64_t va_rw = b70_batch_reserve_ind(b70, rows_buf, (size_t)B * 4ULL);
      uint64_t va_ws = b70_batch_reserve_ind(b70, ws_buf,   (size_t)B * 4ULL);
      if (can_dir) {
        // Pure coalesced uint4 gather -> contiguous xh_g_va[B, 4096] FP16 (ZERO FWHT, 16 MiB instead of 32 MiB!)
        uint64_t agat[4] = {x_in_f16, va_rw, xh_g_va, (uint64_t)B};
        b70_batch_dispatch(b70, k_vnni_gather, (uint32_t)(B * 16), 1, 1, 16, 1, 1, agat, 4, 1);
        // Direct 2D-LSC XMX 32x32 Gate & Up GEMM (dispatched back-to-back, zero dep!)
        uint64_t agg[6] = {xh_g_va, W_g_va, d_part0, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE};
        uint64_t agu[6] = {xh_g_va, W_u_va, d_part1, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE};
        uint32_t g_gu = (uint32_t)((FF_MOE / 32) * ((B + 31) / 32));
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agg, 6, 0);
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agu, 6, 1);
        // Clamped SwiGLU(10.0) + Down Hadamard -> xh_d_va[128, Mp, 16] (grid uses Mp so tail rows zero-padded!)
        uint64_t asw[11] = {d_part0, d_part1, gsvh, usvh, dsuh, xh_d_va,
                            (uint64_t)B, (uint64_t)FF_MOE, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF_MOE / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
        // Pure XMX 32x32 Down GEMM (N-folded W_d -> plain FP32 d_part0[B, 4096]!)
        uint64_t agd[9] = {xh_d_va, W_d_va, d_part0, (uint64_t)B, (uint64_t)FF_MOE, (uint64_t)H_DIM,
                           (uint64_t)Mp, 0ULL, (uint64_t)(H_DIM / 16)};
        uint32_t g_dn = (uint32_t)((H_DIM / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, g_dn, vnni_opt_lx(g_dn), agd, 9, 1);
        // Direct FP32 Weighted Scatter-Add (+= y_out_acc[rows[m]], ZERO FWHT, ZERO dsvh reads!)
        uint64_t aac[5] = {d_part0, va_rw, va_ws, y_out_acc, (uint64_t)B};
        b70_batch_dispatch(b70, k_vnni_acc_dir, (uint32_t)(B * 32), 1, 1, 16, 1, 1, aac, 5, 1);
      } else {
        // Gather + Dual Hadamard (Gate & Up)
        uint64_t ah[8] = {x_in_f16, sc_pool, va_rw, xh_g_va, xh_u_va, (uint64_t)bsl, (uint64_t)B, (uint64_t)Mp};
        b70_batch_dispatch(b70, k_vnni_had, (uint32_t)(Mp * 32), 1, 1, 16, 1, 1, ah, 8, 1);
        // Pure XMX 32x32 Gate & Up GEMM (dispatched back-to-back, zero dep between gate & up!)
        uint64_t agg[9] = {xh_g_va, W_g_va, d_part0, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE,
                           (uint64_t)Mp, 0ULL, (uint64_t)(FF_MOE / 16)};
        uint32_t g_gu = (uint32_t)((FF_MOE / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, g_gu, vnni_opt_lx(g_gu), agg, 9, 0);
        uint64_t agu[9] = {xh_u_va, W_u_va, d_part1, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE,
                           (uint64_t)Mp, 0ULL, (uint64_t)(FF_MOE / 16)};
        esimd_dispatch(e_gemm_vnni, g_gu, vnni_opt_lx(g_gu), agu, 9, 1);
        // Clamped SwiGLU(10.0) + Down Hadamard -> xh_d_va[128, Mp, 16] (grid uses Mp so tail rows zero-padded!)
        uint64_t asw[11] = {d_part0, d_part1, gsvh, usvh, dsuh, xh_d_va,
                            (uint64_t)B, (uint64_t)FF_MOE, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF_MOE / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
        // Pure XMX 32x32 Down GEMM -> d_part0[B, 4096]
        uint64_t agd[9] = {xh_d_va, W_d_va, d_part0, (uint64_t)B, (uint64_t)FF_MOE, (uint64_t)H_DIM,
                           (uint64_t)Mp, 0ULL, (uint64_t)(H_DIM / 16)};
        uint32_t g_dn = (uint32_t)((H_DIM / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, g_dn, vnni_opt_lx(g_dn), agd, 9, 1);
        // FWHT128 + dsvh + Direct Weighted Scatter-Add (+= y_out_acc[rows[m]])!
        uint64_t aac[7] = {d_part0, sc_pool, va_rw, va_ws, y_out_acc, (uint64_t)bsl, (uint64_t)B};
        b70_batch_dispatch(b70, k_vnni_acc, (uint32_t)(B * 32), 1, 1, 16, 1, 1, aac, 7, 1);
      }
      in_bytes += est_c;
    }
    return 0;
  }

  // Sprint 13A: Whole-T One-Shot Pre-VNNI Shared Expert (Dequant ONCE -> B_MAX=2048 XMX 32x32 GEMM!)
  // Eliminates 91x redundant K=5 trellis dequantization (185 GB across 42 layers) AND runs asynchronously
  // on idle B70 CCS0 IN PARALLEL with BCS0 ram_b70_e H2D + wave0 NVMe + M4 Metal/SME!
  int emit_shared_whole_t(const LayerVA &L, uint64_t x_all_f16, uint64_t y_all_f32, int T) {
    const Exl3MatVA &Wg = L.mlp_gate, &Wu = L.mlp_up, &Wd = L.mlp_down;
    const int K = Wg.K_dim, FF = Wg.N_dim;
    const uint64_t W_g_va = d_qkv_raw;
    const uint64_t W_u_va = d_qkv_raw + (16ULL << 20);
    const uint64_t W_d_va = d_qkv_raw + (32ULL << 20);
    const uint64_t xh_g_va = d_xh_blk;
    const uint64_t xh_u_va = d_xh_blk + (16ULL << 20);
    constexpr int B_MAX = 2048;

    bool batch_open = false;
    int in_chunks = 0;
    auto ensure_open = [&]() {
      if (!batch_open) { b70_batch_begin(b70); batch_open = true; }
    };
    auto flush_async = [&]() -> int {
      if (!batch_open) return 0;
      batch_open = false;
      in_chunks = 0;
      return (b70_batch_submit_async(b70) == 0) ? 0 : -1;
    };

    // 1. Dequant gate (16 MiB), up (16 MiB), down (16 MiB) ONCE into d_qkv_raw (48 <= 96 MiB)!
    const bool can_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir);
    ensure_open();
    {
      int tk_gu = ((K / 16) + 3) / 4;
      int tk_dn = ((FF / 16) + 3) / 4;
      uint64_t adg[6] = {Wg.trellis, W_g_va, (uint64_t)K, (uint64_t)FF, 0ULL, (uint64_t)(FF / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[Wg.bits], (uint32_t)((FF / 16) * tk_gu), 1, 1, 1, 1, 1, adg, 6, 0);
      uint64_t adu[6] = {Wu.trellis, W_u_va, (uint64_t)K, (uint64_t)FF, 0ULL, (uint64_t)(FF / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[Wu.bits], (uint32_t)((FF / 16) * tk_gu), 1, 1, 1, 1, 1, adu, 6, 0);
      uint64_t add[6] = {Wd.trellis, W_d_va, (uint64_t)FF, (uint64_t)K, 0ULL, (uint64_t)(K / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[Wd.bits], (uint32_t)((K / 16) * tk_dn), 1, 1, 1, 1, 1, add, 6, 1);
      if (can_dir) {
        // Fold K-side (suh) on Gate & Up, N-side (svh) on Down in parallel (1 barrier)!
        uint64_t fg[4] = {W_g_va, Wg.suh, (uint64_t)K,  (uint64_t)FF};
        uint64_t fu[4] = {W_u_va, Wu.suh, (uint64_t)K,  (uint64_t)FF};
        uint64_t fd[4] = {W_d_va, Wd.svh, (uint64_t)FF, (uint64_t)K};
        b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((FF / 16) * (K / 128)), 1, 1, 1, 1, 1, fg, 4, 0);
        b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((FF / 16) * (K / 128)), 1, 1, 1, 1, 1, fu, 4, 0);
        b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((K / 128) * (FF / 16)), 1, 1, 1, 1, 1, fd, 4, 1);
      }
    }

    // 2. Sweep all T tokens in B_MAX=2048 chunks reusing the 3 pre-VNNI matrices (12 chunks/batch -> ~4 async batches!)
    for (int off = 0; off < T; off += B_MAX) {
      int B = std::min(B_MAX, T - off);
      int Mp = ((B + 31) / 32) * 32;
      uint64_t x_c  = x_all_f16 + (uint64_t)off * (uint64_t)K * 2ULL;
      uint64_t ya_c = y_all_f32 + (uint64_t)off * (uint64_t)K * 4ULL;
      ensure_open();
      if (can_dir) {
        uint64_t agg[6] = {x_c, W_g_va, d_part0, (uint64_t)B, (uint64_t)K, (uint64_t)FF};
        uint64_t agu[6] = {x_c, W_u_va, d_part1, (uint64_t)B, (uint64_t)K, (uint64_t)FF};
        uint32_t g_gu = (uint32_t)((FF / 32) * ((B + 31) / 32));
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agg, 6, 0);
        esimd_dispatch(e_gemm_vnni_dir, g_gu, vnni_opt_lx(g_gu), agu, 6, 1);
        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, xh_g_va,
                            (uint64_t)B, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
        uint64_t agd[9] = {xh_g_va, W_d_va, ya_c, (uint64_t)B, (uint64_t)FF, (uint64_t)K,
                           (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
        uint32_t g_dn = (uint32_t)((K / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, g_dn, vnni_opt_lx(g_dn), agd, 9, 1);
      } else {
        // Parallel Gate & Up input Hadamard into disjoint 16 MiB halves of d_xh_blk (32 MiB)!
        uint64_t ahg[6] = {x_c, Wg.suh, xh_g_va, (uint64_t)B, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 0);
        uint64_t ahu[6] = {x_c, Wu.suh, xh_u_va, (uint64_t)B, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
        // Parallel Gate & Up Pure XMX 32x32 GEMM!
        uint64_t agg[9] = {xh_g_va, W_g_va, d_part0, (uint64_t)B, (uint64_t)K, (uint64_t)FF,
                           (uint64_t)Mp, 0ULL, (uint64_t)(FF / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agg, 9, 0);
        uint64_t agu[9] = {xh_u_va, W_u_va, d_part1, (uint64_t)B, (uint64_t)K, (uint64_t)FF,
                           (uint64_t)Mp, 0ULL, (uint64_t)(FF / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agu, 9, 1);
        // Clamped SwiGLU(10.0) + Down Hadamard -> xh_g_va (zero-pads B..Mp-1!)
        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, xh_g_va,
                            (uint64_t)B, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
        // Down Pure XMX 32x32 GEMM -> d_part0 -> FWHT128 + svh -> pf_y_acc!
        uint64_t agd[9] = {xh_g_va, W_d_va, d_part0, (uint64_t)B, (uint64_t)FF, (uint64_t)K,
                           (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((K / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agd, 9, 1);
        uint64_t ard[6] = {d_part0, Wd.svh, ya_c, (uint64_t)B, (uint64_t)K, 1ULL};
        b70_batch_dispatch(b70, e_red, (uint32_t)(B * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);
      }

      if (++in_chunks >= 12) { if (flush_async() != 0) return -1; }
    }
    return flush_async();
  }
  //   T <= PF_SMALL_T (2048): uses permanent 0.12 GiB small workspace -> ZERO B70 expert eviction!
  //   T >  PF_SMALL_T       : temporarily lends tail slots of b70_tr_pool -> reclaimed automatically during decode!
  void setup_pf_workspace(int T) {
    // Reap any in-flight decode promotion targeting staging slot before prefill uses staging [0..13]!
    if (step_promo_bcs_pending) { b70_bcs_wait(b70, 15.0); step_promo_bcs_pending = false; }
    if (promo.gid >= 0 && promo.b70_slot >= b70_k3_end) {
      promo = {-1, -1, -1, 0};
    }
    const int s_end = session_end();
    if (T <= PF_SMALL_T) {
      pf_streams_bf16 = pf_small_streams_bf16;
      pf_x_norm       = pf_small_x_norm;
      pf_y_acc        = pf_small_y_acc;
      pf_q4           = pf_small_q4;
      pf_top_id       = pf_small_top_id;
      pf_top_w        = pf_small_top_w;
      pf_mhc_pre      = pf_small_mhc_pre;
      pf_mhc_post     = pf_small_mhc_post;
      pf_mhc_comb     = pf_small_mhc_comb;
      pf_vnni_cache   = 0;
      b70_active_end  = s_end;
      pf_lent_start   = -1;
      return;
    }
    auto al256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    uint64_t s0 = al256((uint64_t)T * HC_DIM * 2ULL);
    uint64_t s1 = al256((uint64_t)T * H_DIM * 2ULL);
    uint64_t s2 = al256((uint64_t)T * H_DIM * 4ULL);
    uint64_t s3 = al256((uint64_t)T * XPORT4_BYTES);
    uint64_t s4 = al256((uint64_t)T * TOPK * 4ULL);
    uint64_t s5 = al256((uint64_t)T * TOPK * 4ULL);
    uint64_t s6 = al256((uint64_t)T * 4ULL * 4ULL);
    uint64_t s7 = al256((uint64_t)T * 4ULL * 4ULL);
    uint64_t s8 = al256((uint64_t)T * 16ULL * 4ULL);
    uint64_t s9 = (use_dense_pre_vnni && use_vnni_gemm && T >= 16384 && e_deq_vnni[5] && e_gemm_vnni) ? (288ULL << 20) : 0ULL;
    uint64_t tot = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + 4095ULL) & ~4095ULL;
    uint64_t s_byte_end = session_byte_end();
    uint64_t stage_bytes = (uint64_t)N_STAGE_B70 * TR_SLOT_BYTES;
    if (tot + stage_bytes > s_byte_end) {
      fprintf(stderr, "glm53: elastic prefill T=%d needs %.2f GiB > %.2f GiB avail!\n",
              T, tot / (1024.0*1024.0*1024.0), (s_byte_end - stage_bytes) / (1024.0*1024.0*1024.0));
      exit(1);
    }
    uint64_t lend_off = s_byte_end - tot;
    int lend_start = slot_for_byte_limit(lend_off);
    for (int s = lend_start; s < s_end; ++s) {
      int g = b70_slot_gid[(size_t)s];
      if (g >= 0) {
        exp_b70_slot[(size_t)g] = -1;
        b70_slot_gid[(size_t)s] = -1;
        b70_slot_ref[(size_t)s] = 0;
        b70_exp_tbl_dirty = true;
      }
    }
    if (promo.gid >= 0 && promo.b70_slot >= lend_start) {
      promo.gid = -1; promo.ram_slot = -1; promo.b70_slot = -1; promo.bytes_sent = 0;
    }
    pending_b70_restore.clear();
    pending_b70_restore_pos = 0;
    b70_active_end = lend_start;
    pf_lent_start  = lend_start;
    int plo = promo_zone_lo(), phi = promo_zone_end();
    if (b70_clock_hand < plo || b70_clock_hand >= phi) {
      b70_clock_hand = std::max(plo, phi - 1);
    }

    uint64_t base = b70_tr_pool + lend_off;
    pf_streams_bf16 = base; base += s0;
    pf_x_norm       = base; base += s1;
    pf_y_acc        = base; base += s2;
    pf_q4           = base; base += s3;
    pf_top_id       = base; base += s4;
    pf_top_w        = base; base += s5;
    pf_mhc_pre      = base; base += s6;
    pf_mhc_post     = base; base += s7;
    pf_mhc_comb     = base; base += s8;
    pf_vnni_cache   = (s9 > 0) ? base : 0ULL;
    fprintf(stderr, "glm53: elastic prefill T=%d lent %.2f GiB (%d tail B70 slots), keeping %d hot B70 experts%s\n",
            T, tot / (1024.0*1024.0*1024.0), s_end - lend_start, b70_active_end - N_STAGE_B70,
            pf_vnni_cache ? " (+288M pre-VNNI)" : "");
  }

  int pending_b70_restore_count() const {
    return (pending_b70_restore_pos < pending_b70_restore.size())
        ? (int)(pending_b70_restore.size() - pending_b70_restore_pos) : 0;
  }

  // Restore up to `max_exps` lent tail B70 experts (reuses nvme_ring with 0 extra RAM!).
  // Safe to call in small idle slices (e.g. max_exps=16 -> ~0.35 s) between user requests!
  int restore_b70_step(int max_exps) {
    if (pending_b70_restore_pos >= pending_b70_restore.size() || !nvme_ring) {
      pending_b70_restore.clear();
      pending_b70_restore_pos = 0;
      return 0;
    }
    double tr0 = now_ms();
    std::vector<std::pair<int, int>> batch;
    batch.reserve((size_t)std::max(1, max_exps));
    while (pending_b70_restore_pos < pending_b70_restore.size() && (int)batch.size() < max_exps) {
      auto pr = pending_b70_restore[pending_b70_restore_pos++];
      int bsl = pr.first, gid = pr.second;
      if (bsl < N_STAGE_B70 || bsl >= b70_active_end) continue;
      if (b70_slot_gid[(size_t)bsl] >= 0 || exp_b70_slot[(size_t)gid] >= 0) continue;
      batch.push_back(pr);
    }
    if (!batch.empty()) {
      for (int i = 0; i < NVME_RING_SLOTS; ++i) pf_ring_gid[i] = -1;
      constexpr int HALF = NVME_RING_SLOTS / 2;
      std::vector<uint16_t> sc_buf(batch.size() * 18432ULL);
      auto prep_restore_wave = [&](size_t i0, int half_idx, std::vector<NvmeReq> &reqs) {
        size_t wn = std::min<size_t>(HALF, batch.size() - i0);
        reqs.clear();
        reqs.reserve(wn * 3);
        for (size_t j = 0; j < wn; ++j) {
          int bsl = batch[i0 + j].first;
          int gid = batch[i0 + j].second;
          exp_b70_slot[(size_t)gid] = bsl;
          b70_slot_gid[(size_t)bsl] = gid;
          b70_slot_ref[(size_t)bsl] = 3;
          b70_exp_tbl_dirty = true;
          memcpy(sc_buf.data() + (i0 + j) * 18432ULL, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
          uint8_t *dst = nvme_ring + (size_t)(half_idx * HALF + (int)j) * TR_SLOT_BYTES;
          int rsl = lru.contains(gid);
          if (rsl >= 0) {
            memcpy(dst, lru.slot_data(rsl), TR_SLOT_BYTES);
            lru.evict_gid(gid);
          } else {
            enqueue_expert_trellis_reqs(gid, dst, false, reqs);
          }
        }
      };
      std::vector<NvmeReq> reqs;
      prep_restore_wave(0, 0, reqs);
      if (!reqs.empty()) nvme_pool.read_batch(reqs);
      for (size_t i0 = 0, w = 0; i0 < batch.size(); i0 += HALF, ++w) {
        int cur = (int)(w & 1), nxt = cur ^ 1;
        size_t wn = std::min<size_t>(HALF, batch.size() - i0);
        bool has_nxt = (i0 + HALF < batch.size());
        bool nxt_io = false;
        if (has_nxt) {
          prep_restore_wave(i0 + HALF, nxt, reqs);
          if (!reqs.empty()) { nvme_pool.start_async(reqs); nxt_io = true; }
        }
        auto slot_tier = [&](int s) { return (s < b70_k3_end) ? 0 : ((s < b70_q2_end) ? 1 : 2); };
        size_t j = 0;
        while (j < wn) {
          int bsl0 = batch[i0 + j].first;
          int t0 = slot_tier(bsl0);
          size_t max_run = (t0 == 0) ? wn : (size_t)N_STAGE_B70;
          size_t j1 = j + 1;
          while (j1 < wn && (j1 - j) < max_run &&
                 batch[i0 + j1].first == batch[i0 + j1 - 1].first + 1 &&
                 slot_tier(batch[i0 + j1].first) == t0) ++j1;
          size_t run_n = j1 - j;
          uint64_t h2d_dst = (t0 == 0) ? (b70_tr_pool + (uint64_t)bsl0 * TR_SLOT_BYTES) : b70_tr_pool;
          uint8_t *src_ptr = nvme_ring + (size_t)(cur * HALF + (int)j) * TR_SLOT_BYTES;
          if (b70_has_bcs(b70)) {
            b70_bcs_h2d_nowait(b70, h2d_dst, src_ptr, run_n * TR_SLOT_BYTES, 0, 1, nullptr);
            if (t0 != 0) {
              b70_bcs_wait(b70, 15.0);
              quantize_stage_to_slots(0, bsl0, (int)run_n, t0 == 2);
            }
          } else {
            for (size_t k = 0; k < run_n; ++k) {
              if (t0 != 0 && k + 1 == run_n)
                b70_h2d_fast(b70, h2d_dst + (uint64_t)k * TR_SLOT_BYTES, src_ptr + k * TR_SLOT_BYTES, TR_SLOT_BYTES);
              else
                b70_h2d_fast_nowait(b70, h2d_dst + (uint64_t)k * TR_SLOT_BYTES, src_ptr + k * TR_SLOT_BYTES, TR_SLOT_BYTES);
            }
            if (t0 != 0) quantize_stage_to_slots(0, bsl0, (int)run_n, t0 == 2);
          }
          j = j1;
        }
        if (nxt_io) nvme_pool.wait_async();
      }
      if (b70_has_bcs(b70)) {
        size_t j = 0;
        while (j < batch.size()) {
          size_t j1 = j + 1;
          while (j1 < batch.size() && batch[j1].first == batch[j1 - 1].first + 1) ++j1;
          int bsl0 = batch[j].first;
          b70_bcs_h2d_nowait(b70, b70_sc_pool + (uint64_t)bsl0 * SC_BYTES_PER_EXP,
                             sc_buf.data() + j * 18432ULL, (j1 - j) * SC_BYTES_PER_EXP, 0, 0, nullptr);
          j = j1;
        }
        b70_bcs_wait(b70, 15.0);
      } else {
        for (size_t j = 0; j < batch.size(); ++j) {
          int bsl = batch[j].first;
          if (j + 1 == batch.size()) {
            b70_h2d_fast(b70, b70_sc_pool + (uint64_t)bsl * SC_BYTES_PER_EXP,
                         sc_buf.data() + j * 18432ULL, SC_BYTES_PER_EXP);
          } else {
            b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)bsl * SC_BYTES_PER_EXP,
                                sc_buf.data() + j * 18432ULL, SC_BYTES_PER_EXP);
          }
        }
      }
      if (pending_b70_restore_pos >= pending_b70_restore.size()) {
        fprintf(stderr, "glm53: restored lent tail B70 experts (last slice %zu in %.2f s; B70 back at %d hot)\n",
                batch.size(), (now_ms() - tr0) / 1000.0, n_b70_experts);
      }
    }
    if (pending_b70_restore_pos >= pending_b70_restore.size()) {
      pending_b70_restore.clear();
      pending_b70_restore_pos = 0;
    }
    return pending_b70_restore_count();
  }

  void release_pf_workspace(bool defer_restore = false) {
    if (b70) b70_set_force_bcs_stage(b70, 0);
    pf_streams_bf16 = pf_small_streams_bf16;
    pf_x_norm       = pf_small_x_norm;
    pf_y_acc        = pf_small_y_acc;
    pf_q4           = pf_small_q4;
    pf_top_id       = pf_small_top_id;
    pf_top_w        = pf_small_top_w;
    pf_mhc_pre      = pf_small_mhc_pre;
    pf_mhc_post     = pf_small_mhc_post;
    pf_mhc_comb     = pf_small_mhc_comb;
    const int s_end = session_end();
    b70_active_end  = s_end;

    int ls = pf_lent_start;
    pf_lent_start = -1;
    if (ls >= N_STAGE_B70 && ls < s_end && nvme_ring && !prior.empty()) {
      std::vector<std::pair<int, int>> todo; // (bsl, gid)
      todo.reserve((size_t)(s_end - ls));
      int p_cursor = ls - N_STAGE_B70;
      for (int s = ls; s < s_end; ++s) {
        if (b70_slot_gid[(size_t)s] >= 0) continue;
        while (p_cursor < N_MAIN_EXP && exp_b70_slot[(size_t)prior[(size_t)p_cursor]] >= 0) p_cursor++;
        if (p_cursor >= N_MAIN_EXP) break;
        int gid = (int)prior[(size_t)p_cursor++];
        todo.push_back({s, gid});
      }
      if (!todo.empty()) {
        pending_b70_restore = std::move(todo);
        pending_b70_restore_pos = 0;
        if (defer_restore) {
          fprintf(stderr, "glm53: deferred restore of %zu lent tail B70 experts to idle background\n",
                  pending_b70_restore.size());
        } else {
          double tr0 = now_ms();
          size_t n_tot = pending_b70_restore.size();
          restore_b70_step((int)n_tot);
          fprintf(stderr, "glm53: sync restored %zu lent tail B70 experts in %.1f s\n",
                  n_tot, (now_ms() - tr0) / 1000.0);
        }
      }
    }
  }

  // =========================================================================
  // Sprint 22+24: Zero-Pollution Continuous Cancellable Oracle Prefetch Ring (Metal Chunk 5!)
  // =========================================================================
  void oracle_reap_wave(bool wait_blocking, bool cancel_rest = false) {
    if (!oracle_wave_active) return;
    if (!wait_blocking && !cancel_rest && !nvme_pool.is_done()) return;
    if (cancel_rest) nvme_pool.cancel_and_wait();
    else             nvme_pool.wait_async();
    double dt_ms = now_ms() - oracle_wave_t0;
    nvme_pool.account_wave_tiers(dt_ms, (int)oracle_inflight.size(), stats);
    for (const auto &it : oracle_inflight) {
      bool ok = (it.r1 > it.r0);
      for (int r = it.r0; r < it.r1; ++r) {
        if (!nvme_pool.req_completed(r)) { ok = false; break; }
      }
      if (ok) {
        oracle_slot_busy[(size_t)it.osl] = 0u;
        oracle_gid_to_slot[(size_t)it.gid] = it.osl;
      } else {
        // Cancelled before starting (0 discarded SSD bytes!): free slot & re-enable for later layers!
        oracle_slot_busy[(size_t)it.osl]  = 0u;
        oracle_slot_gid[(size_t)it.osl]   = -1;
        oracle_slot_layer[(size_t)it.osl] = -1;
        oracle_slot_skew[(size_t)it.osl]  = 0u;
        if (it.gid >= 0 && it.gid < N_MAIN_EXP && draft_pf_stamp[(size_t)it.gid] == draft_pf_gen) {
          oracle_flags[(size_t)it.gid] &= (uint8_t)~2u;
        }
        if (oracle_issued_tot > 0) oracle_issued_tot--;
      }
    }
    oracle_inflight.clear();
    oracle_wave_active = false;
  }

  void oracle_free_before_layer(int min_ml) {
    if (!oracle_ring) return;
    for (int s = 0; s < oracle_ring_slots; ++s) {
      if (oracle_slot_busy[(size_t)s]) continue;
      int g = oracle_slot_gid[(size_t)s];
      if (g >= 0 && oracle_slot_layer[(size_t)s] < min_ml) {
        if (oracle_gid_to_slot[(size_t)g] == s) oracle_gid_to_slot[(size_t)g] = -1;
        oracle_slot_gid[(size_t)s] = -1;
        oracle_slot_layer[(size_t)s] = -1;
        oracle_slot_skew[(size_t)s] = 0u;
      }
    }
  }

  void oracle_reset_plan() {
    oracle_reap_wave(true);
    for (int p = 0; p < 2; ++p) {
      for (int ml = 0; ml < 42; ++ml) {
        oracle_q[p][ml].clear();
        oracle_q_pos[p][ml] = 0;
      }
    }
    if (oracle_ring) {
      for (int s = 0; s < oracle_ring_slots; ++s) {
        int g = oracle_slot_gid[(size_t)s];
        if (g >= 0) oracle_gid_to_slot[(size_t)g] = -1;
        oracle_slot_gid[(size_t)s] = -1;
        oracle_slot_layer[(size_t)s] = -1;
        oracle_slot_skew[(size_t)s] = 0u;
        oracle_slot_busy[(size_t)s] = 0u;
      }
    }
    if (++draft_pf_gen == 0u) {
      std::fill(draft_pf_stamp.begin(), draft_pf_stamp.end(), 0u);
      draft_pf_gen = 1u;
    }
    oracle_plan_valid = (oracle_ring != nullptr && oracle_ring_slots > 0 && self_spec_prefetch != 0);
  }

  void oracle_push_layer_rt(int k_step, int ml, const int32_t *rt_8) {
    if (!oracle_plan_valid || ml < 0 || ml >= 42) return;
    int base_g = ml * N_EXPERT;
    for (int j = 0; j < TOPK; ++j) {
      int e = rt_8[j];
      if (e < 0 || e >= N_EXPERT) continue;
      int gid = base_g + e;
      if (exp_b70_slot[(size_t)gid] >= 0 || lru.contains(gid) >= 0) continue;
      // Sprint 26A: Skip fast Tier-2.5 UBC experts (0.35 ms) so all 128 oracle_ring slots hold slow Tier-3 SSD experts (4.4 ms -> 12.5x value!)
      if (decode_cache && ubc_bypass_cold && exp_in_ubc_tier[(size_t)gid]) continue;
      if (draft_pf_stamp[(size_t)gid] != draft_pf_gen) {
        draft_pf_stamp[(size_t)gid] = draft_pf_gen;
        oracle_seen_cnt[(size_t)gid] = 1u;
        oracle_flags[(size_t)gid] = 0u;
        // Sprint 26A: Only early layers (ml <= oracle_hi_ml) of k=0 have 95-100% single-hit precision; deeper k=0 goes to Queue 1!
        bool hi_pri = (k_step == 0 && ml <= oracle_hi_ml);
        if (hi_pri) {
          oracle_flags[(size_t)gid] |= 1u;
          oracle_q[0][ml].push_back(gid);
        } else {
          oracle_q[1][ml].push_back(gid);
        }
      } else {
        if (oracle_seen_cnt[(size_t)gid] < 255u) oracle_seen_cnt[(size_t)gid]++;
        // Promote multi-hit (cnt>=2 -> 85-95% precision across ALL layers!) into high-priority Queue 0!
        if (oracle_seen_cnt[(size_t)gid] >= 2u && !(oracle_flags[(size_t)gid] & 3u)) {
          oracle_flags[(size_t)gid] |= 1u;
          oracle_q[0][ml].push_back(gid);
        }
      }
    }
  }

  void oracle_push_draft_rt(int k_step, const int32_t *rt_log) {
    if (!oracle_plan_valid) return;
    for (int ml = 0; ml < 42; ++ml) {
      oracle_push_layer_rt(k_step, ml, rt_log + ml * TOPK);
    }
  }

  int oracle_launch_wave(int min_ml, int max_ml, int wave_lim, bool allow_lo_pri = false, bool cancellable = true) {
    if (!oracle_plan_valid || !oracle_ring || wave_lim <= 0) return 0;
    if (oracle_wave_active) {
      if (!nvme_pool.is_done()) return 0;
      oracle_reap_wave(false, false);
    }
    oracle_free_before_layer(min_ml);
    int hi_ml = std::min(41, max_ml);
    if (min_ml > hi_ml) return 0;

    // Collect free slots in oracle_ring first so we never over-pop oracle_q!
    std::vector<int> free_slots;
    free_slots.reserve((size_t)wave_lim);
    for (int s = 0; s < oracle_ring_slots && (int)free_slots.size() < wave_lim; ++s) {
      if (!oracle_slot_busy[(size_t)s] && oracle_slot_gid[(size_t)s] < 0) free_slots.push_back(s);
    }
    if (free_slots.empty()) return 0;

    std::vector<int> batch_gids;
    batch_gids.reserve(free_slots.size());
    int max_p = allow_lo_pri ? 1 : 0;
    for (int pri = 0; pri <= max_p && batch_gids.size() < free_slots.size(); ++pri) {
      for (int ml = min_ml; ml <= hi_ml && batch_gids.size() < free_slots.size(); ++ml) {
        auto &q = oracle_q[pri][ml];
        // Scan full per-layer queue (<= ~16 entries) so previously-cancelled unstarted experts retry cleanly!
        for (size_t qi = 0; qi < q.size() && batch_gids.size() < free_slots.size(); ++qi) {
          int g = q[qi];
          if (g < 0 || g >= N_MAIN_EXP) continue;
          if (draft_pf_stamp[(size_t)g] == draft_pf_gen && (oracle_flags[(size_t)g] & 2u)) continue;
          if (exp_b70_slot[(size_t)g] >= 0 || lru.contains(g) >= 0 || oracle_gid_to_slot[(size_t)g] >= 0) continue;
          oracle_flags[(size_t)g] |= 2u;
          batch_gids.push_back(g);
        }
      }
    }
    if (batch_gids.empty()) return 0;

    // Keep layer-ascending order for cancellable verify waves (so earliest needed layers finish first!),
    // or shard/offset order for long draft-time waves (maximal SSD sequential throughput!).
    if (!cancellable || (int)batch_gids.size() >= 12) {
      std::sort(batch_gids.begin(), batch_gids.end(), [&](int a, int b) {
        const ExpertDesc &ea = experts[(size_t)a], &eb = experts[(size_t)b];
        return (ea.tr_sid[0] != eb.tr_sid[0]) ? (ea.tr_sid[0] < eb.tr_sid[0]) : (ea.tr_off[0] < eb.tr_off[0]);
      });
    }
    std::vector<NvmeReq> pf_reqs;
    pf_reqs.reserve(batch_gids.size() * (size_t)std::max(3, ubc_split));
    oracle_inflight.clear();
    int ubc_cnt = 0;
    for (size_t i = 0; i < batch_gids.size(); ++i) {
      int g = batch_gids[i];
      int osl = free_slots[i];
      oracle_slot_gid[(size_t)osl] = g;
      oracle_slot_layer[(size_t)osl] = g / N_EXPERT;
      oracle_slot_busy[(size_t)osl] = 1u;
      int r0 = (int)pf_reqs.size();
      bool ubc = enqueue_expert_trellis_decode(g, oracle_ring + (size_t)osl * TR_SLOT_STRIDE,
                                               oracle_slot_skew[(size_t)osl], pf_reqs, false, (int)i);
      int r1 = (int)pf_reqs.size();
      if (ubc) ubc_cnt++;
      oracle_inflight.push_back({g, osl, r0, r1, ubc});
    }
    if (!pf_reqs.empty()) {
      oracle_issued_tot += batch_gids.size();
      oracle_wave_t0 = now_ms();
      int nt = (ubc_cnt > 0) ? std::max(dec_nvme_thr, 8) : dec_nvme_thr;
      nvme_pool.start_async(pf_reqs, nt, cancellable, false);
      oracle_wave_active = true;
      return (int)batch_gids.size();
    }
    return 0;
  }

  // =========================================================================
  // Decode / Multi-Slot / Spec-Verify Forward Pass (M = 1..16 tokens!)
  // =========================================================================
  int step_batch(int M, const int *slot_ids, const int *pos_ids, const int *kv_bases,
                 const int *token_ids, bool compute_logits,
                 Top32Pkt *top32_out, float *logits_out,
                 bool save_replay = false, bool save_h_for_mtp = false,
                 int draft_tier_mode = 0, int32_t *probe_rt_out = nullptr, int draft_k_step = 0)
  {
    if (M < 1 || M > MAX_DEC_M) return -1;
    double t_all = now_ms();
    {
      int max_req_pos = 0;
      bool need_multi = false;
      for (int m = 0; m < M; ++m) {
        if (slot_ids[m] != 0 || kv_bases[m] != 0) need_multi = true;
        max_req_pos = std::max(max_req_pos, kv_bases[m] + pos_ids[m] + 1);
      }
      if (need_multi) ensure_kda_multi_slots();
      else            ensure_kv_cap(max_req_pos);
    }
    finish_step_promo_bcs();
    // Sprint 31C: P9 Adaptive Self-Healing Hybrid -> Zero-USB B70 Cruise!
    const int eff_top_pol = (decode_tier_policy == 9) ? (p9_cruising ? 5 : 2) : decode_tier_policy;
    const int eff_min_res = (decode_tier_policy == 9) ? (p9_cruising ? 0 : (decode_min_res_k > 0 ? decode_min_res_k : 5)) : decode_min_res_k;
    const bool crit_min_res_on = (eff_top_pol == 1 || eff_top_pol == 2) &&
        (eff_min_res > 0 || decode_min_res_bnd > 0 || decode_min_res_w > 0.0f || decode_min_res_wbnd > 0.0f);
    const bool bg_filler_want = (bg_filler_mode == 1) || (bg_filler_mode < 0 && !crit_min_res_on);
    // Sprint 29A+31C+32B: Auto-pause bg_filler when critical-path min_res SSD reads are active (restores 1.39 -> 2.30 GB/s!)
    if (draft_tier_mode == 0 && decode_tier_policy > 0 && bg_filler_want &&
        (decode_tier_policy < 4 || decode_tier_policy == 9 || p6_promo_kb > 0)) {
      bg_filler.resume();
      std::vector<BgNvmeFiller::Landed> got;
      {
        std::lock_guard<std::mutex> lk(bg_filler.mtx);
        if (bg_filler.landed.size() > 8) {
          got.assign(bg_filler.landed.begin(), bg_filler.landed.begin() + 8);
          bg_filler.landed.erase(bg_filler.landed.begin(), bg_filler.landed.begin() + 8);
        } else {
          got.swap(bg_filler.landed);
        }
      }
      if (!got.empty()) {
        std::vector<int> prot_bg;
        if (promo.gid >= 0 && promo.ram_slot >= 0) prot_bg.push_back(promo.ram_slot);
        uint16_t init_h_bg = (b70_hit_ema < 0.80f) ? 1 : 0;
        for (const auto &it : got) {
          if (exp_b70_slot[(size_t)it.gid] < 0 && lru.contains(it.gid) < 0) {
            bool hit = false;
            int ev_gid = -1;
            int sl = lru.lookup_or_evict(it.gid, hit, prot_bg, init_h_bg, 0, exp_freq.data(), &ev_gid);
            const uint8_t *src_bg = bg_filler.stage + (size_t)it.slot * TR_SLOT_STRIDE + it.skew;
            if (ram_q2_mode) {
              if (it.is_q2) memcpy(lru.slot_raw(sl), src_bg, Q2_SLOT_BYTES);
              else          exl3m_quant_k3_to_q2_bg(metal, src_bg, lru.slot_raw(sl));
            } else {
              memcpy(lru.slot_raw(sl), src_bg, TR_SLOT_BYTES);
            }
            lru.slot_skew[(size_t)sl] = 0u;
            prot_bg.push_back(sl);
            if (ev_gid >= 0 && ev_gid < N_MAIN_EXP && exp_freq[(size_t)ev_gid] >= 1.2f) ubc_admit(ev_gid);
            stats.nvme_cold_reads++;
            stats.bytes_t3_nvme += TR_SLOT_BYTES;
            stats.ms_t3_nvme    += it.ms;
          }
        }
        {
          std::lock_guard<std::mutex> lk(bg_filler.mtx);
          for (const auto &it : got) {
            bg_filler.in_flight[(size_t)it.gid] = 0u;
            bg_filler.free_slots.push_back(it.slot);
          }
        }
        bg_filler.cv.notify_all();
      }
    } else if (draft_tier_mode == 0 && !bg_filler_want) {
      bg_filler.pause_and_wait(false);
    }

    // Sprint 29C+31A+31C: Ultra-Fast Zero-USB B70 Batched Path (4=RAW, 5=RENORM, 6=MASK-8, 7=FLOOR-6, 8=P8 11-DSA Hybrid, 9=P9 Cruise!)
    // Supports M = 1..8 (MTP K=1..3 + N-gram K=1..7 + C2..C4 multi-slot!) with save_replay + save_h_for_mtp!
    if (draft_tier_mode == 0 && eff_top_pol >= 4 && M <= 8 && compute_logits && top32_out && !logits_out) {
      int32_t rt_log[8 * 42 * TOPK];
      bool hyb_dsa = (eff_top_pol == 8);
      int b70_dm = hyb_dsa ? 1 : std::clamp(eff_top_pol - 4, 0, 3);
      double t_b70 = now_ms();
      if (step_b70_only_batch(M, slot_ids, pos_ids, kv_bases, token_ids, b70_dm,
                              save_replay, save_h_for_mtp, top32_out, rt_log, hyb_dsa) != 0) return -1;
      stats.ms_b70_moe += now_ms() - t_b70;
      uint64_t step_b70_h = 0, step_tot_p = 0;
      const int bg_gh_thr = (b70_hit_ema < 0.80f) ? 1 : 2;
      for (int ml = 0; ml < 42; ++ml) {
        int bg = ml * N_EXPERT;
        uint8_t ts_p6[N_EXPERT] = {};
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < TOPK; ++k) {
            int e = rt_log[(m * 42 + ml) * TOPK + k];
            if (e < 0 || e >= N_EXPERT) continue;
            int gid = bg + e;
            bool first_s = (ts_p6[e] == 0);
            if (ts_p6[e] < 255) ts_p6[e]++;
            router_tot_counts[(size_t)gid]++;
            step_tot_p++;
            int bsl = exp_b70_slot[(size_t)gid];
            if (bsl >= 0) {
              if (first_s && b70_slot_ref[(size_t)bsl] < 3) b70_slot_ref[(size_t)bsl]++;
              stats.b70_hits++;
              step_b70_h++;
            } else {
              int rsl = lru.contains(gid);
              if (rsl >= 0) {
                if (lru.slot_hits[(size_t)rsl] < 65535) lru.slot_hits[(size_t)rsl]++;
                stats.ram_hits++;
              } else {
                stats.nvme_misses++;
                if (ghost_hits[(size_t)gid] < 255) ghost_hits[(size_t)gid]++;
                bool is_dsa_ml = ((ml & 3) == 0);
                if (p6_promo_kb > 0 && (ghost_hits[(size_t)gid] >= bg_gh_thr || lru.has_free() || ml < 8)) {
                  float prio = exp_freq[(size_t)gid] + (hyb_dsa && is_dsa_ml ? 5.0f : (ml < 8 ? 3.0f : 0.0f));
                  bg_filler.enqueue(gid, prio);
                }
              }
            }
          }
        }
        for (int e = 0; e < N_EXPERT; ++e) if (ts_p6[e] > 0) exp_freq[(size_t)(bg + e)] += std::min(2.2f, sqrtf((float)ts_p6[e]));
      }
      if (step_tot_p > 0) {
        float sh = (float)step_b70_h / (float)step_tot_p;
        b70_hit_ema = 0.75f * b70_hit_ema + 0.25f * sh;
        if (!p9_cruising && b70_hit_ema >= p9_thresh) p9_cruising = true;
        else if (p9_cruising && b70_hit_ema < p9_thresh - 0.04f) p9_cruising = false;
      }
      stats.tokens_done += (uint64_t)M;
      freq_decay_toks += (uint64_t)M;
      if (freq_decay_toks >= 64ULL) { freq_decay_toks = 0; for (float &f : exp_freq) f *= 0.97f; }
      // Sprint 31C+: Adaptive-throttled zero-race async BCS0 promotion (fast warmup, <=2 MiB/step cruise!)
      if (dyn_promo && p6_promo_kb > 0 && n_b70_experts > 0 && b70_has_bcs(b70)) {
        int plo = promo_zone_lo(), phi = promo_zone_end();
        bool cold_adapt = (b70_hit_ema < p9_thresh);
        size_t cruise_cap = (size_t)std::min(p6_promo_kb, 1024) << 10;
        size_t rem_b = cold_adapt ? ((size_t)std::min(p6_promo_kb, 2048) << 10) : cruise_cap;
        const int eff_mh = std::max(2, promo_min_hits);
        const float eff_hy = std::max(1.25f, promo_hyst);
        int max_iters = 1;
        for (int pit = 0; pit < max_iters && rem_b > 0; ++pit) {
          if (promo.gid < 0 && phi > plo) {
            int best_gid = -1, best_rsl = -1; float best_f = -1.0f;
            for (int s = 0; s < lru.n_slots; ++s) {
              int g = lru.slot_key[(size_t)s];
              if (g < 0 || exp_b70_slot[(size_t)g] >= 0) continue;
              bool in_pend = false;
              for (const auto &c : step_promo_commits) if (c.gid == g) { in_pend = true; break; }
              if (in_pend) continue;
              if ((int)lru.slot_hits[(size_t)s] >= eff_mh && exp_freq[(size_t)g] > best_f) {
                best_f = exp_freq[(size_t)g]; best_gid = g; best_rsl = s;
              }
            }
            if (best_gid >= 0) {
              int span = phi - plo;
              if (b70_clock_hand < plo || b70_clock_hand >= phi) b70_clock_hand = phi - 1;
              int cand_s = -1; float cand_f = 1e30f;
              for (int stp = 0; stp < std::min(span, 32); ++stp) {
                int s = b70_clock_hand;
                b70_clock_hand = (s > plo) ? (s - 1) : (phi - 1);
                bool in_pend = false;
                for (const auto &c : step_promo_commits) if (c.b70_slot == s) { in_pend = true; break; }
                if (in_pend) continue;
                int og = b70_slot_gid[(size_t)s];
                if (og < 0) { cand_s = s; cand_f = -1.0f; break; }
                float vf = exp_freq[(size_t)og] * (1.0f + 0.10f * (float)b70_slot_ref[(size_t)s]);
                if (vf < cand_f) { cand_f = vf; cand_s = s; }
                if (b70_slot_ref[(size_t)s] > 0) b70_slot_ref[(size_t)s]--;
              }
              if (cand_s >= 0 && (cand_f < 0.0f || best_f > cand_f * eff_hy)) {
                int old_gid = b70_slot_gid[(size_t)cand_s];
                if (old_gid >= 0) {
                  exp_b70_slot[(size_t)old_gid] = -1; b70_slot_gid[(size_t)cand_s] = -1;
                  b70_exp_tbl_dirty = true; ubc_admit(old_gid); stats.b70_demotions++;
                }
                b70_slot_ref[(size_t)cand_s] = 0;
                // Sprint 37E: Upload scales via CCS0 k_copy (100% L3-coherent, never stale in B70 18 MiB L2/L3!)
                b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)cand_s * SC_BYTES_PER_EXP,
                                    host_scales + (size_t)best_gid * 18432ULL, SC_BYTES_PER_EXP);
                stats.bytes_usb_h2d += SC_BYTES_PER_EXP;
                promo = {best_gid, best_rsl, cand_s, 0};
              }
            }
          }
          if (promo.gid < 0) break;
          if (ram_q2_mode) {
            bool is_q2_dst = (promo.b70_slot >= b70_k3_end && promo.b70_slot < b70_q2_end);
            if (!is_q2_dst) { promo = {-1, -1, -1, 0}; break; }
            if (promo.bytes_sent == 0) {
              if (promo_q2_vnni.size() < Q2_SLOT_BYTES) promo_q2_vnni.resize(Q2_SLOT_BYTES);
              if (exl3m_q2_collin_to_vnni(metal, lru.slot_raw(promo.ram_slot), promo_q2_vnni.data()) != 0) {
                promo = {-1, -1, -1, 0}; break;
              }
            }
            uint64_t dst_base = b70_q2_pool + (uint64_t)(promo.b70_slot - b70_k3_end) * Q2_SLOT_BYTES;
            size_t chunk = std::min(Q2_SLOT_BYTES - promo.bytes_sent, rem_b);
            const uint8_t *src_p = promo_q2_vnni.data() + promo.bytes_sent;
            b70_bcs_h2d_nowait(b70, dst_base + promo.bytes_sent, src_p, chunk, 0u, 1, nullptr);
            step_promo_bcs_pending = true;
            stats.bytes_usb_h2d += chunk;
            promo.bytes_sent += chunk;
            rem_b -= chunk;
            if (promo.bytes_sent >= Q2_SLOT_BYTES) {
              step_promo_commits.push_back({promo.gid, promo.b70_slot});
              promo = {-1, -1, -1, 0};
            }
          } else if (promo.b70_slot < b70_k3_end) {
            uint64_t dst_base = b70_tr_pool + (uint64_t)promo.b70_slot * TR_SLOT_BYTES;
            size_t chunk = std::min(TR_SLOT_BYTES - promo.bytes_sent, rem_b);
            const uint8_t *src_p = lru.slot_data(promo.ram_slot) + promo.bytes_sent;
            b70_bcs_h2d_nowait(b70, dst_base + promo.bytes_sent, src_p, chunk, 0u, 1, nullptr);
            step_promo_bcs_pending = true;
            stats.bytes_usb_h2d += chunk;
            promo.bytes_sent += chunk;
            rem_b -= chunk;
            if (promo.bytes_sent >= TR_SLOT_BYTES) {
              step_promo_commits.push_back({promo.gid, promo.b70_slot});
              promo = {-1, -1, -1, 0};
            }
          } else {
            advance_promo_transfer(rem_b, true, false, step_promo_bcs_pending, true, nullptr);
            break;
          }
        }
      }
      stats.ms_total += now_ms() - t_all;
      return 0;
    }

    stats.bytes_t1_vram += FIXED_STEP_BYTES;

    // 1. Read M token embeddings [M, 4096] BF16 from cached emb_fd -> H2D nowait to d_emb_in -> init 4 streams FP32
    std::vector<uint16_t> emb_host((size_t)M * H_DIM);
    for (int m = 0; m < M; ++m) {
      int tid = std::clamp(token_ids[m], 0, VOCAB - 1);
      read_file_exact(emb_fd, emb_host.data() + (size_t)m * H_DIM,
                      H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    }
    b70_h2d_fast_nowait(b70, d_emb_in, emb_host.data(), emb_host.size() * 2);
    stats.bytes_usb_h2d += emb_host.size() * 2;

    // Check if all M rows target Slot 0 & perm_S_slot0 -> unlocks Pre-Recorded static Dense, KDA & DSA VRAM batches!
    bool all_slot0 = (M <= MAX_DEC_M) && !kda_multi_active;
    for (int m = 0; m < M; ++m) if (slot_ids[m] != 0) all_slot0 = false;
    const int sr_i = save_replay ? 1 : 0;
    int max_pos_s = 0;
    bool all_kv0 = true;
    for (int m = 0; m < M; ++m) {
      if (pos_ids[m] > max_pos_s) max_pos_s = pos_ids[m];
      if (kv_bases[m] != 0) all_kv0 = false;
    }
    const bool can_rec_dsa = (all_slot0 && use_rec_kda && use_rec_dsa && M >= 1 && M <= 8 && all_kv0 && max_pos_s < 2048);
    if (can_rec_dsa) {
      if (rec_dsa_kv_stride != active_kv_stride) {
        memset(rec_dsa_a, 0, sizeof(rec_dsa_a));
        rec_dsa_kv_stride = active_kv_stride;
      }
      int32_t qp_ns[32] = {};
      for (int m = 0; m < M; ++m) { qp_ns[m] = pos_ids[m]; qp_ns[16 + m] = pos_ids[m] + 1; }
      b70_h2d_fast_nowait(b70, d_dsa_qpos, qp_ns, 128ULL);
      stats.bytes_usb_h2d += 128ULL;
    }

    // 2. Layers 0..2 (Dense: 100% resident on B70 -> pre-recorded static batch on Slot 0!)
    bool batch_open = false;
    uint64_t sl_va = 0, ps_va = 0;
    if (all_slot0 && use_rec_kda) {
      B70Recorded &rd = rec_dense[M][sr_i];
      if (!rd.bb_va) {
        int s0[MAX_DEC_M] = {};
        b70_batch_begin_record(b70);
        uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)M};
        b70_batch_dispatch(b70, k_init_f32, (uint32_t)(M * 256), 1, 1, 16, 1, 1, ai, 3, 1);
        uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
        for (int l = 0; l < N_DENSE_L; ++l) {
          const LayerVA &L = layers[l];
          if (l == 0) {
            uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
            b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
          emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
          uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
        }
        rd = b70_batch_end_record(b70, 0);
      }
      if (b70_submit_recorded_async(b70, &rd) != 0) { oracle_reap_wave(true); oracle_plan_valid = false; return -1; }
    } else {
      b70_batch_begin(b70);
      batch_open = true;
      {
        uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)M};
        b70_batch_dispatch(b70, k_init_f32, (uint32_t)(M * 256), 1, 1, 16, 1, 1, ai, 3, 1);
      }
      sl_va = b70_batch_reserve_ind(b70, slot_ids, (size_t)M * 4);
      ps_va = b70_batch_reserve_ind(b70, pos_ids,  (size_t)M * 4);
      for (int l = 0; l < N_DENSE_L; ++l) {
        const LayerVA &L = layers[l];
        {
          if (l == 0) {
            uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
            b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
        }
        emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, (M == 1) ? slot_ids[0] : -1, sl_va, save_replay);
        {
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
        }
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
        {
          uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
        }
      }
    }

    // 3. Layers 3..44 (MoE: 4-way overlap B70 || Metal || 16-thr NVMe || Surgical Prefetch || Hidden CLOCK Promo!)
    const int eff_dec_pol = (draft_tier_mode == 0 && eff_top_pol > 0)
                            ? ((eff_top_pol >= 4) ? (eff_top_pol - 3) : eff_top_pol)
                            : 0;
    const uint64_t step_b70_h0 = stats.b70_hits;
    const uint64_t step_ram_h0 = stats.ram_hits;
    const uint64_t step_nvm_m0 = stats.nvme_misses;
    const bool   pack_rtl        = (draft_tier_mode == 3 || draft_tier_mode == 6 || eff_dec_pol == 3);
    const size_t base_pack_bytes = (size_t)M * 8288ULL; // [top_id(M*32) | top_w(M*32) | next_id(M*32) | x_norm(M*8192)]
    const size_t rtl_pack_bytes  = pack_rtl ? ((size_t)M * N_EXPERT * sizeof(float)) : 0ULL;
    const size_t pack_bytes      = base_pack_bytes + rtl_pack_bytes;
    std::vector<uint8_t>  pack_buf(pack_bytes);
    std::vector<uint16_t> x_host((size_t)M * H_DIM);
    std::vector<int32_t>  top_id_h((size_t)M * TOPK);
    std::vector<float>    top_w_h((size_t)M * TOPK);
    std::vector<int32_t>  next_id_h((size_t)M * TOPK);
    std::vector<float>    y_cold_h((size_t)M * H_DIM);
    std::vector<uint16_t> y_cold_f16((size_t)M * H_DIM);
    std::vector<float>    y_miss_h((size_t)M * H_DIM);
    std::vector<int>      pf_gids;
    int  pf_in_ring[16] = {};
    int  pf_in_n = 0;
    int  pf_in_ubc = 0;
    double pf_t0 = 0.0;
    bool pf_running = false;
    bool need_prev_post = false;
    bool prev_has_cold = false;
    size_t pending_sram_h2d_bytes = 0; // Sprint 36C: Fused y_cold SRAM H2D into next rec_kda_a submit!
    int step_promo_layers_done = 0;
    int step_q2_adm = 0;
    const uint64_t z_src = (adaptive_z_thresh > 0.0f) ? (zero_usb_mask | adaptive_z_mask) : zero_usb_mask;
    const uint64_t eff_z_mask = (draft_tier_mode == 0 && eff_dec_pol > 0 && zero_usb_mode && M <= 8) ? z_src : 0ULL;
    if (eff_z_mask != 0ULL || (use_rec_hyb_b && M >= 1 && M <= 8)) sync_b70_exp_tbl_if_dirty();
    if (ram_q2_mode && metal) exl3m_quant_bg_wait(metal);

    for (int l = N_DENSE_L; l < N_LAYERS; ++l) {
      const LayerVA &L = layers[l];
      const bool is_z = ((eff_z_mask >> L.moe_idx) & 1ULL) != 0;
      const bool next_is_z = (l + 1 < N_LAYERS) && (((eff_z_mask >> layers[l + 1].moe_idx) & 1ULL) != 0);
      if (is_z) {
        // Sprint 33A: Zero-USB B70-Only Layer Fast Path (ZERO USB D2H, ZERO M4 Metal, ZERO USB H2D, ZERO SSD!)
        double tz0 = now_ms();
        const int zdm = std::clamp(z_b70_dm, 0, 3);
        if (all_slot0 && use_rec_kda && !L.is_dsa && !batch_open && need_prev_post) {
          // Sprint 37C: Chain up to 3 consecutive locked Zero-USB KDA layers into ONE pre-recorded batch + 1 USB doorbell!
          int span = 1;
          while (span < 3 && (l + span) < N_LAYERS && !layers[l + span].is_dsa &&
                 (((eff_z_mask >> layers[l + span].moe_idx) & 1ULL) != 0)) {
            span++;
          }
          int hc_i = prev_has_cold ? 1 : 0;
          B70Recorded &rz = rec_z_kda[l][M][sr_i][hc_i][zdm][span - 1];
          if (!rz.bb_va) {
            int s0[MAX_DEC_M] = {};
            b70_batch_begin_record(b70);
            uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
            for (int sk = 0; sk < span; ++sk) {
              const LayerVA &Ls = layers[l + sk];
              uint64_t yc_va = (sk == 0) ? b70_sram_va(1) : d_y_shared;
              uint64_t y2_m  = (sk == 0 && hc_i) ? 2ULL : 0ULL;
              uint64_t app0[9] = {d_streams_f32, d_y_shared, yc_va, d_mhc_post, d_mhc_comb,
                                  Ls.hc_attn.fn_f16, d_mhc_part, (uint64_t)M, y2_m};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app0, 9, 1);
              emit_mhc_pre_fin(Ls.hc_attn, Ls.input_ln, M);
              emit_kda_attn(Ls, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
              uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                  Ls.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
              emit_mhc_pre_fin(Ls.hc_ffn, Ls.post_ln, M);
              emit_draft_moe_mc(Ls, M, zdm);
            }
            rz = b70_batch_end_record(b70, 0);
          }
          need_prev_post = false;
          int rc_z = (pending_sram_h2d_bytes > 0)
              ? b70_sram_write_and_submit_rec_async(b70, 16, y_cold_f16.data(), pending_sram_h2d_bytes, &rz)
              : b70_submit_recorded_async(b70, &rz);
          pending_sram_h2d_bytes = 0;
          if (rc_z != 0) { oracle_reap_wave(true); oracle_plan_valid = false; return -1; }
          l += (span - 1);
        } else {
          if (!batch_open) {
            b70_batch_begin(b70);
            sl_va = b70_batch_reserve_ind(b70, slot_ids, (size_t)M * 4);
            ps_va = b70_batch_reserve_ind(b70, pos_ids,  (size_t)M * 4);
            batch_open = true;
          }
          if (need_prev_post) {
            uint64_t app0[9] = {d_streams_f32, d_y_shared, d_y_cold, d_mhc_post, d_mhc_comb,
                                L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M, prev_has_cold ? 2ULL : 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app0, 9, 1);
            need_prev_post = false;
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
          if (!L.is_dsa) {
            emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, (M == 1) ? slot_ids[0] : -1, sl_va, save_replay);
          } else {
            emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                          slot_ids, pos_ids, kv_bases, sl_va, ps_va, nullptr, nullptr, save_replay);
          }
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
          emit_draft_moe_mc(L, M, zdm);
          if (b70_batch_submit_async(b70) != 0) { oracle_reap_wave(true); oracle_plan_valid = false; return -1; }
          batch_open = false;
        }
        prev_has_cold = false;
        need_prev_post = true;
        stats.ms_b70_moe += now_ms() - tz0;
        continue;
      }
      const bool has_next_pf = (draft_tier_mode == 0 && eff_dec_pol == 0 && layer_prefetch && pf_ahead_max > 0 && (l + 1 < N_LAYERS));
      double ta0 = now_ms();

      if (all_slot0 && use_rec_kda && M <= 31 && !L.is_dsa && !batch_open && need_prev_post) {
        // FAST PATH: Pre-recorded VRAM batch (fuses prev layer's k_mhc_post_f32 + Layer l KDA Batch A + pack_a + CQ!)
        // ZERO BB/IND USB upload, ZERO copy_u4 — ONE single 6-poke + 0xF2 USB submit!
        int hc_i = prev_has_cold ? 1 : 0;
        int pf_i = pack_rtl ? 2 : (has_next_pf ? 1 : 0);
        B70Recorded &rk = rec_kda_a[l][M][sr_i][hc_i][pf_i];
        if (!rk.bb_va) {
          int s0[MAX_DEC_M] = {};
          b70_batch_begin_record(b70);
          uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
          uint64_t yc_va = (M <= 31) ? b70_sram_va(1) : d_y_cold;
          uint64_t app0[9] = {d_streams_f32, d_y_shared, yc_va, d_mhc_post, d_mhc_comb,
                              L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M, hc_i ? 2ULL : 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app0, 9, 1);
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
          if (has_next_pf) {
            emit_router_pair(L, layers[l + 1], d_x_norm, M);
          } else {
            emit_f16_gemm(L.router_w, d_x_norm, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
            uint64_t art[5] = {d_rt_logits, L.router_b, d_rt_top_id, d_rt_top_w, (uint64_t)M};
            b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, art, 5, 1);
          }
          // Shared expert hoisted out of Batch A -> runs in Batch B overlapped with NVMe + Metal!
          uint64_t apk[7] = {d_rt_top_id, d_rt_top_w, d_rt_next_id, d_x_norm,
                             b70_sram_va(0), (uint64_t)M, has_next_pf ? 1ULL : 0ULL};
          uint32_t gx_pk = (uint32_t)((M * 518 + 15) / 16);
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, pack_rtl ? 0 : 1);
          if (pack_rtl) {
            uint64_t nu4_rtl = (uint64_t)M * (N_EXPERT / 4ULL);
            uint64_t ac_rtl[3] = {d_rt_logits, b70_sram_va(0) + base_pack_bytes, nu4_rtl};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nu4_rtl + 15) / 16), 1, 1, 16, 1, 1, ac_rtl, 3, 1);
          }
          rk = b70_batch_end_record(b70, 1);
        }
        need_prev_post = false;
        double rc_d2h = (pending_sram_h2d_bytes > 0)
            ? b70_sram_write_and_submit_rec_d2h(b70, 16, y_cold_f16.data(), pending_sram_h2d_bytes, &rk, pack_buf.data(), pack_bytes, 15.0)
            : b70_submit_recorded_and_d2h(b70, &rk, pack_buf.data(), pack_bytes, 15.0);
        pending_sram_h2d_bytes = 0;
        if (rc_d2h < 0) {
          if (pf_running) nvme_pool.wait_async();
          oracle_reap_wave(true); oracle_plan_valid = false;
          return -1;
        }
        if (draft_tier_mode == 0) stats.ms_b70_attn += now_ms() - ta0;
      } else if (can_rec_dsa && L.is_dsa && !batch_open && !pack_rtl && !has_next_pf && (l == N_DENSE_L || need_prev_post)) {
        // Sprint 37B: Pre-recorded Static DSA Batch A (all 11 DSA layers, M=1..8, pos<2048 -> ZERO BB/IND upload + fused y_cold SRAM H2D!)
        int di = (l - 3) / 4;
        int hc_i = (l > N_DENSE_L && prev_has_cold) ? 1 : 0;
        int bkt = (max_pos_s < 256) ? 0 : (max_pos_s < 512) ? 1 : (max_pos_s < 1024) ? 2 : 3;
        static constexpr int BKT_SEL[4] = {256, 512, 1024, 2048};
        B70Recorded &rd = rec_dsa_a[di][M][sr_i][hc_i][bkt];
        if (!rd.bb_va) {
          int s0[MAX_DEC_M] = {};
          b70_batch_begin_record(b70);
          uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
          if (l > N_DENSE_L) {
            uint64_t yc_va = b70_sram_va(1);
            uint64_t app0[9] = {d_streams_f32, d_y_shared, yc_va, d_mhc_post, d_mhc_comb,
                                L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M, hc_i ? 2ULL : 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app0, 9, 1);
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
          emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                        nullptr, nullptr, nullptr, rsl, d_dsa_qpos, nullptr, nullptr,
                        save_replay, 0, d_dsa_qpos + 64ULL, BKT_SEL[bkt]);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
          emit_f16_gemm(L.router_w, d_x_norm, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
          uint64_t art[5] = {d_rt_logits, L.router_b, d_rt_top_id, d_rt_top_w, (uint64_t)M};
          b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, art, 5, 1);
          uint64_t apk[7] = {d_rt_top_id, d_rt_top_w, d_rt_next_id, d_x_norm,
                             b70_sram_va(0), (uint64_t)M, 0ULL};
          uint32_t gx_pk = (uint32_t)((M * 518 + 15) / 16);
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, 1);
          rd = b70_batch_end_record(b70, 1);
        }
        need_prev_post = false;
        double rc_d2h = (pending_sram_h2d_bytes > 0)
            ? b70_sram_write_and_submit_rec_d2h(b70, 16, y_cold_f16.data(), pending_sram_h2d_bytes, &rd, pack_buf.data(), pack_bytes, 15.0)
            : b70_submit_recorded_and_d2h(b70, &rd, pack_buf.data(), pack_bytes, 15.0);
        pending_sram_h2d_bytes = 0;
        if (rc_d2h < 0) {
          if (pf_running) nvme_pool.wait_async();
          oracle_reap_wave(true); oracle_plan_valid = false;
          return -1;
        }
        if (draft_tier_mode == 0) stats.ms_b70_attn += now_ms() - ta0;
      } else {
        if (!batch_open) {
          b70_batch_begin(b70);
          sl_va = b70_batch_reserve_ind(b70, slot_ids, (size_t)M * 4);
          ps_va = b70_batch_reserve_ind(b70, pos_ids,  (size_t)M * 4);
          batch_open = true;
        }
        if (need_prev_post) {
          uint64_t app0[9] = {d_streams_f32, d_y_shared, d_y_cold, d_mhc_post, d_mhc_comb,
                              L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M, prev_has_cold ? 2ULL : 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app0, 9, 1);
          need_prev_post = false;
        }
        // Note: if !need_prev_post (Layer 3), Layer 2's k_mhc_post_pre ALREADY computed L.hc_attn pre-partials into d_mhc_part!
        {
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
        }
        if (!L.is_dsa) {
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, (M == 1) ? slot_ids[0] : -1, sl_va, save_replay);
        } else {
          emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                        slot_ids, pos_ids, kv_bases, sl_va, ps_va, nullptr, nullptr, save_replay);
        }
        {
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
        }
        if (has_next_pf) {
          emit_router_pair(L, layers[l + 1], d_x_norm, M);
        } else {
          emit_f16_gemm(L.router_w, d_x_norm, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
          uint64_t art[5] = {d_rt_logits, L.router_b, d_rt_top_id, d_rt_top_w, (uint64_t)M};
          b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, art, 5, 1);
        }
        // Shared expert hoisted out of Batch A -> runs in Batch B overlapped with NVMe + Metal!
        {
          uint64_t apk[7] = {d_rt_top_id, d_rt_top_w, d_rt_next_id, d_x_norm,
                             b70_sram_va(0), (uint64_t)M, has_next_pf ? 1ULL : 0ULL};
          uint32_t gx_pk = (uint32_t)((M * 518 + 15) / 16);
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, pack_rtl ? 0 : 1);
          if (pack_rtl) {
            uint64_t nu4_rtl = (uint64_t)M * (N_EXPERT / 4ULL);
            uint64_t ac_rtl[3] = {d_rt_logits, b70_sram_va(0) + base_pack_bytes, nu4_rtl};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nu4_rtl + 15) / 16), 1, 1, 16, 1, 1, ac_rtl, 3, 1);
          }
        }
        if (b70_batch_submit_and_d2h(b70, pack_buf.data(), pack_bytes, 15.0) < 0) {
          if (pf_running) nvme_pool.wait_async();
          oracle_reap_wave(true); oracle_plan_valid = false;
          return -1;
        }
        batch_open = false;
        if (draft_tier_mode == 0) stats.ms_b70_attn += now_ms() - ta0;
      }

      // Unpack packed Batch-A D2H payload (zero extra USB calls!)
      stats.bytes_usb_d2h += pack_bytes;
      const size_t b_id = (size_t)M * TOPK * 4ULL;
      const size_t b_w  = (size_t)M * TOPK * 4ULL;
      const size_t b_nx = (size_t)M * TOPK * 4ULL;
      memcpy(top_id_h.data(),  pack_buf.data(),               b_id);
      memcpy(top_w_h.data(),   pack_buf.data() + b_id,        b_w);
      memcpy(next_id_h.data(), pack_buf.data() + b_id + b_w,  b_nx);
      memcpy(x_host.data(),    pack_buf.data() + b_id + b_w + b_nx, (size_t)M * H_DIM * 2ULL);

      // Partition M*8 picks into: B70 hot | RAM hits | NVMe misses
      struct Pick { int gid, b70_sl, ram_sl, row; float w; };
      std::vector<Pick> b70_picks, ram_picks, miss_picks;
      float layer_ren[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
      std::vector<int> prot_slots;
      std::vector<int> oracle_used_this_layer;       // oracle_ring slots read zero-copy by Metal on this layer!
      if (promo.gid >= 0 && promo.ram_slot >= 0) prot_slots.push_back(promo.ram_slot);
      const int base_gid = L.moe_idx * N_EXPERT;
      if (probe_rt_out && M == 1) {
        memcpy(probe_rt_out + (size_t)L.moe_idx * TOPK, top_id_h.data(), TOPK * sizeof(int32_t));
      }
      // Sprint 27: Live Layer-by-Layer Oracle SSD Prefetch DURING Tier-1+Tier-2 Hybrid Drafting (starts at t=4ms on k=0!)
      if (draft_tier_mode >= 4 && oracle_plan_valid) {
        if (oracle_wave_active && nvme_pool.is_done()) {
          oracle_reap_wave(false, false);
        }
        for (int m = 0; m < M; ++m) {
          oracle_push_layer_rt(draft_k_step, L.moe_idx, top_id_h.data() + (size_t)m * TOPK);
        }
        if (!oracle_wave_active) {
          oracle_launch_wave(0, 41, self_spec_pf_batch, true, true);
        }
      }
      if (draft_tier_mode == 3 || draft_tier_mode == 6 || eff_dec_pol == 3) {
        // Sprint 27B+29A: Masked Top-8 over B70 (mode 3) or B70+RAM+OracleRing (mode 6 / eff_dec_pol==3) using fused pack_buf d_rt_logits!
        if (eff_dec_pol == 3) {
          // Track TRUE top-8 misses for BgNvmeFiller & frequency accounting even while computing top-8 resident!
          uint8_t ts3[N_EXPERT] = {};
          for (int m = 0; m < M; ++m) {
            for (int k = 0; k < TOPK; ++k) {
              int e = top_id_h[(size_t)m * TOPK + k];
              if (e < 0 || e >= N_EXPERT) continue;
              int gid = base_gid + e;
              bool first_s = (ts3[e] == 0);
              if (ts3[e] < 255) ts3[e]++;
              router_tot_counts[(size_t)gid]++;
              int bsl = exp_b70_slot[(size_t)gid];
              if (bsl >= 0) {
                if (first_s && b70_slot_ref[(size_t)bsl] < 3) b70_slot_ref[(size_t)bsl]++;
                stats.b70_hits++;
              } else {
                int rsl = lru.contains(gid);
                if (rsl >= 0) {
                  if (first_s) {
                    bool dummy = true;
                    lru.lookup_or_evict(gid, dummy, prot_slots, 0, -1, exp_freq.data());
                    prot_slots.push_back(rsl);
                  } else if (ts3[e] <= 3 && lru.slot_hits[(size_t)rsl] < 65535) {
                    lru.slot_hits[(size_t)rsl]++;
                  }
                  stats.ram_hits++;
                } else {
                  stats.nvme_misses++;
                  if (ghost_hits[(size_t)gid] < 255) ghost_hits[(size_t)gid]++;
                  if (ghost_hits[(size_t)gid] >= 2 || lru.has_free() || L.moe_idx < 12) {
                    float prio = exp_freq[(size_t)gid] + (L.moe_idx < 12 ? 3.0f : 1.0f);
                    bg_filler.enqueue(gid, prio);
                  }
                }
              }
            }
          }
          for (int e = 0; e < N_EXPERT; ++e) if (ts3[e] > 0) exp_freq[(size_t)(base_gid + e)] += std::min(2.2f, sqrtf((float)ts3[e]));
        }
        const float *rtl = (const float *)(pack_buf.data() + base_pack_bytes);
        float sc[N_EXPERT], sb[N_EXPERT];
        for (int m = 0; m < M; ++m) {
          const float *rm = rtl + (size_t)m * N_EXPERT;
          auto oracle_avail = [&](int osl) -> bool {
            return osl >= 0 && (!oracle_slot_busy[(size_t)osl] ||
                   std::find(oracle_used_this_layer.begin(), oracle_used_this_layer.end(), osl) != oracle_used_this_layer.end());
          };
          int best_e[TOPK]; float best_s[TOPK]; float wsum = 0.0f; int nk = 0;
          if (eff_dec_pol == 3 && !p3_fallback_ram) {
            // Sprint 29C: Keep 100% of TRUE top-8 resident in B70+RAM+OracleRing; fill remaining (8-nk) STRICTLY from B70 VRAM!
            // Eliminates 2.5x wasted fallback Metal compute while preserving 100% of true top-8 RAM hits!
            uint8_t picked[N_EXPERT] = {};
            for (int k = 0; k < TOPK; ++k) {
              int e = top_id_h[(size_t)m * TOPK + k];
              if (e < 0 || e >= N_EXPERT || picked[e]) continue;
              int gid = base_gid + e;
              int osl = oracle_ring ? oracle_gid_to_slot[(size_t)gid] : -1;
              if (exp_b70_slot[(size_t)gid] >= 0 || lru.contains(gid) >= 0 || oracle_avail(osl)) {
                float s = 1.0f / (1.0f + expf(-rm[e]));
                picked[e] = 1u;
                best_e[nk] = e; best_s[nk] = s; wsum += s; nk++;
              }
            }
            if (nk < TOPK) {
              for (int e = 0; e < N_EXPERT; ++e) {
                int gid = base_gid + e;
                if (!picked[e] && exp_b70_slot[(size_t)gid] >= 0) {
                  float s = 1.0f / (1.0f + expf(-rm[e]));
                  sc[e] = s;
                  sb[e] = s + host_router_b[L.moe_idx][e];
                } else {
                  sb[e] = -1e30f;
                }
              }
              while (nk < TOPK) {
                int be = -1; float bv = -1e29f;
                for (int e = 0; e < N_EXPERT; ++e) if (sb[e] > bv) { bv = sb[e]; be = e; }
                if (be < 0) break;
                best_e[nk] = be; best_s[nk] = sc[be]; wsum += sc[be]; sb[be] = -1e30f; nk++;
              }
            }
          } else {
            for (int e = 0; e < N_EXPERT; ++e) {
              int gid = base_gid + e;
              int osl = ((draft_tier_mode == 6 || eff_dec_pol == 3) && oracle_ring) ? oracle_gid_to_slot[(size_t)gid] : -1;
              bool avail = (exp_b70_slot[(size_t)gid] >= 0) ||
                           ((draft_tier_mode == 6 || eff_dec_pol == 3) && (lru.contains(gid) >= 0 || oracle_avail(osl)));
              float s = 1.0f / (1.0f + expf(-rm[e]));
              sc[e] = s;
              sb[e] = avail ? (s + host_router_b[L.moe_idx][e]) : -1e30f;
            }
            for (int k = 0; k < TOPK; ++k) {
              int be = -1; float bv = -1e29f;
              for (int e = 0; e < N_EXPERT; ++e) if (sb[e] > bv) { bv = sb[e]; be = e; }
              if (be < 0) break;
              best_e[nk] = be; best_s[nk] = sc[be]; wsum += sc[be]; sb[be] = -1e30f; nk++;
            }
          }
          float scale = (wsum > 1e-12f) ? (2.5f / wsum) : 0.0f;
          for (int k = 0; k < nk; ++k) {
            int gid = base_gid + best_e[k];
            float w = best_s[k] * scale;
            int bsl = exp_b70_slot[(size_t)gid];
            if (bsl >= 0) b70_picks.push_back({gid, bsl, -1, m, w});
            else {
              int rsl = lru.contains(gid);
              if (rsl >= 0) {
                if (eff_dec_pol == 3) prot_slots.push_back(rsl);
                ram_picks.push_back({gid, -1, rsl, m, w});
              } else if (oracle_ring) {
                int osl = oracle_gid_to_slot[(size_t)gid];
                if (oracle_avail(osl)) {
                  if (!oracle_slot_busy[(size_t)osl]) {
                    oracle_slot_busy[(size_t)osl] = 1u;
                    oracle_used_this_layer.push_back(osl);
                  }
                  ram_picks.push_back({gid, -1, 5 * 256 + osl, m, w});
                }
              }
            }
          }
        }
      } else {
      uint8_t step_seen[N_EXPERT] = {};
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < TOPK; ++k) {
          int e   = top_id_h[(size_t)m * TOPK + k];
          float w = top_w_h[(size_t)m * TOPK + k];
          int gid = base_gid + e;
          bool first_in_step = (step_seen[e] == 0);
          if (step_seen[e] < 255) step_seen[e]++;
          if (draft_tier_mode == 0) {
            router_tot_counts[(size_t)gid]++;
          }
          int bsl = exp_b70_slot[(size_t)gid];
          if (bsl >= 0) {
            if (draft_tier_mode == 0) {
              if (first_in_step && b70_slot_ref[(size_t)bsl] < 3) b70_slot_ref[(size_t)bsl]++;
              stats.b70_hits++;
            }
            b70_picks.push_back({gid, bsl, -1, m, w});
          } else {
            int rsl = lru.contains(gid);
            if (rsl >= 0) {
              if (draft_tier_mode == 0) {
                if (first_in_step) {
                  bool dummy = true;
                  lru.lookup_or_evict(gid, dummy, prot_slots, 0, -1, exp_freq.data());
                  prot_slots.push_back(rsl);
                } else if (step_seen[e] <= 3 && lru.slot_hits[(size_t)rsl] < 65535) {
                  // Sprint 28A: Credit multi-token speculative/batch hits so dynamic B70 promo matches K0 convergence!
                  lru.slot_hits[(size_t)rsl]++;
                }
                stats.ram_hits++;
              }
              ram_picks.push_back({gid, -1, rsl, m, w});
            } else if (draft_tier_mode >= 4 && oracle_ring && oracle_gid_to_slot[(size_t)gid] >= 0) {
              // Sprint 27: Free zero-SSD reuse of already-prefetched oracle_ring experts during k>=1 hybrid draft!
              int osl = oracle_gid_to_slot[(size_t)gid];
              if (oracle_slot_busy[(size_t)osl] == 0u ||
                  std::find(oracle_used_this_layer.begin(), oracle_used_this_layer.end(), osl) != oracle_used_this_layer.end()) {
                if (oracle_slot_busy[(size_t)osl] == 0u) {
                  oracle_slot_busy[(size_t)osl] = 1u;
                  oracle_used_this_layer.push_back(osl);
                }
                ram_picks.push_back({gid, -1, 5 * 256 + osl, m, w});
              }
            } else {
              if (draft_tier_mode == 0) {
                miss_picks.push_back({gid, -1, -1, m, w});
                stats.nvme_misses++;
              }
            }
          }
        }
      }
      if (draft_tier_mode == 0) {
        for (int e = 0; e < N_EXPERT; ++e) {
          if (step_seen[e] > 0) {
            exp_freq[(size_t)(base_gid + e)] += std::min(2.2f, sqrtf((float)step_seen[e]));
          }
        }
      }
      if (draft_tier_mode == 1 || draft_tier_mode == 2) {
        ram_picks.clear(); miss_picks.clear();
        if (draft_tier_mode == 2 && !b70_picks.empty()) {
          float sw[MAX_DEC_M] = {};
          for (const auto &pk : b70_picks) sw[pk.row] += pk.w;
          for (auto &pk : b70_picks) if (sw[pk.row] > 1e-6f) pk.w *= std::min(1.65f, 2.5f / sw[pk.row]);
        }
      } else if (draft_tier_mode == 4 || draft_tier_mode == 5) {
        miss_picks.clear();
        if (draft_tier_mode == 5 && (!b70_picks.empty() || !ram_picks.empty())) {
          float sw[MAX_DEC_M] = {};
          for (const auto &pk : b70_picks) sw[pk.row] += pk.w;
          for (const auto &pk : ram_picks) sw[pk.row] += pk.w;
          for (auto &pk : b70_picks) if (sw[pk.row] > 1e-6f) pk.w *= std::min(1.65f, 2.5f / sw[pk.row]);
          for (auto &pk : ram_picks) if (sw[pk.row] > 1e-6f) pk.w *= std::min(1.65f, 2.5f / sw[pk.row]);
        }
      } else if (eff_dec_pol == 1 || eff_dec_pol == 2) {
        // Sprint 29A+32B: UBC-First + Layer-Stratified Weight-Sum & Count Floor + Greedy Multi-Row Set-Cover!
        const bool is_sens_l = (L.moe_idx < 5 || L.moe_idx >= 37 || L.is_dsa);
        const int   l_min_k = (is_sens_l && decode_min_res_bnd >= 0) ? decode_min_res_bnd : eff_min_res;
        const float l_min_w = (is_sens_l && decode_min_res_wbnd >= 0.0f) ? decode_min_res_wbnd : decode_min_res_w;
        if (eff_dec_pol == 2 && p2_skip_metal_w > 0.0f && !ram_picks.empty()) {
          // Sprint 33C: Weight-Gated Zero-Metal Fast Path (skip M4 Metal + y_cold USB on rows where B70 K3 already covers >= p2_skip_metal_w!)
          float b70_rw[MAX_DEC_M] = {};
          for (const auto &pk : b70_picks) b70_rw[pk.row] += pk.w;
          std::vector<Pick> filt_ram;
          filt_ram.reserve(ram_picks.size());
          for (const auto &pk : ram_picks) {
            if (b70_rw[pk.row] < p2_skip_metal_w) filt_ram.push_back(pk);
          }
          ram_picks.swap(filt_ram);
        }
        if (eff_dec_pol == 2 && p2_skip_metal_k > 0 && !ram_picks.empty()) {
          int ram_cap = std::max(p2_skip_metal_k, l_min_k);
          int row_cnt[MAX_DEC_M] = {};
          for (const auto &pk : b70_picks) row_cnt[pk.row]++;
          if (ram_picks.size() > 1) {
            std::sort(ram_picks.begin(), ram_picks.end(), [](const Pick &a, const Pick &b) { return a.w > b.w; });
          }
          std::vector<Pick> filt_ram;
          filt_ram.reserve(ram_picks.size());
          for (const auto &pk : ram_picks) {
            if (row_cnt[pk.row] < ram_cap) {
              filt_ram.push_back(pk);
              row_cnt[pk.row]++;
            }
          }
          ram_picks.swap(filt_ram);
        }
        int   res_cnt[MAX_DEC_M] = {};
        float res_w[MAX_DEC_M]   = {};
        for (const auto &pk : b70_picks) { res_cnt[pk.row]++; res_w[pk.row] += pk.w; }
        for (const auto &pk : ram_picks) { res_cnt[pk.row]++; res_w[pk.row] += pk.w; }
        auto row_starved = [&](int r) -> bool {
          if (decode_min_res_m0 == 1 && r > 0) return false;
          float w_mult = (decode_min_res_m0 == 2 && r >= 2) ? 0.70f
                       : (decode_min_res_m0 == 3 && r >= 1) ? 0.80f : 1.0f;
          int   k_eff  = ((decode_min_res_m0 == 2 && r >= 2) || (decode_min_res_m0 == 3 && r >= 1))
                       ? std::max(0, l_min_k - 1) : l_min_k;
          return (k_eff > 0 && res_cnt[r] < k_eff) || (l_min_w > 0.0f && res_w[r] + 1e-5f < l_min_w * w_mult);
        };
        std::vector<uint8_t> kept(miss_picks.size(), 0u);
        std::vector<Pick> keep_misses;
        keep_misses.reserve(miss_picks.size());

        // Pass 1: Tier-2.5 VERIFIED-WARM UBC FIRST (state==2 -> 0.4 ms @ 18 GB/s, ZERO fake-UBC cold SSD stalls!)
        if (decode_use_ubc > 0 && decode_cache && !miss_picks.empty()) {
          if (decode_use_ubc == 1) {
            for (size_t i = 0; i < miss_picks.size(); ++i) {
              const auto &pk = miss_picks[i];
              if (pk.gid < N_MAIN_EXP && exp_in_ubc_tier[(size_t)pk.gid] == 2) {
                kept[i] = 1u;
                keep_misses.push_back(pk);
                res_cnt[pk.row]++;
                res_w[pk.row] += pk.w;
              }
            }
          } else {
            // decode_use_ubc == 2: Greedy set-cover over verified-warm UBC hits for starved rows ONLY!
            for (;;) {
              int best_gid = -1; float best_gain = 0.0f;
              for (size_t i = 0; i < miss_picks.size(); ++i) {
                if (kept[i]) continue;
                int g = miss_picks[i].gid;
                if (g >= N_MAIN_EXP || exp_in_ubc_tier[(size_t)g] != 2) continue;
                float gain = 0.0f;
                for (size_t j = i; j < miss_picks.size(); ++j) {
                  if (!kept[j] && miss_picks[j].gid == g && row_starved(miss_picks[j].row)) gain += miss_picks[j].w;
                }
                if (gain > best_gain) { best_gain = gain; best_gid = g; }
              }
              if (best_gid < 0) break;
              for (size_t i = 0; i < miss_picks.size(); ++i) {
                if (!kept[i] && miss_picks[i].gid == best_gid) {
                  kept[i] = 1u;
                  keep_misses.push_back(miss_picks[i]);
                  res_cnt[miss_picks[i].row]++;
                  res_w[miss_picks[i].row] += miss_picks[i].w;
                }
              }
            }
          }
        }

        // Pass 2: Greedy Multi-Row Set-Cover over remaining Tier-3 SSD misses (1 SSD read covers 2-4 shared rows at once!)
        if ((l_min_k > 0 || l_min_w > 0.0f) && !miss_picks.empty()) {
          for (;;) {
            bool any_st = false;
            for (int r = 0; r < M; ++r) if (row_starved(r)) { any_st = true; break; }
            if (!any_st) break;
            int best_gid = -1; float best_gain = -1.0f; float best_totw = -1.0f;
            for (size_t i = 0; i < miss_picks.size(); ++i) {
              if (kept[i]) continue;
              int g = miss_picks[i].gid;
              // Deduplicate inner scan by checking first unkept occurrence of g
              bool first_occ = true;
              for (size_t p = 0; p < i; ++p) if (!kept[p] && miss_picks[p].gid == g) { first_occ = false; break; }
              if (!first_occ) continue;
              float gain = 0.0f, totw = 0.0f;
              for (size_t j = i; j < miss_picks.size(); ++j) {
                if (!kept[j] && miss_picks[j].gid == g) {
                  totw += miss_picks[j].w;
                  if (row_starved(miss_picks[j].row)) gain += miss_picks[j].w;
                }
              }
              if (gain > 0.0f && (gain > best_gain + 1e-6f || (fabsf(gain - best_gain) <= 1e-6f && totw > best_totw))) {
                best_gain = gain; best_totw = totw; best_gid = g;
              }
            }
            if (best_gid < 0) break;
            for (size_t i = 0; i < miss_picks.size(); ++i) {
              if (!kept[i] && miss_picks[i].gid == best_gid) {
                kept[i] = 1u;
                keep_misses.push_back(miss_picks[i]);
                res_cnt[miss_picks[i].row]++;
                res_w[miss_picks[i].row] += miss_picks[i].w;
              }
            }
          }
        }
        if (bg_filler_want) {
          for (size_t i = 0; i < miss_picks.size(); ++i) {
            if (!kept[i]) bg_filler.enqueue(miss_picks[i].gid, exp_freq[(size_t)miss_picks[i].gid]);
          }
        }
        miss_picks.swap(keep_misses);
        if (eff_dec_pol == 2 && (!b70_picks.empty() || !ram_picks.empty() || !miss_picks.empty())) {
          float sw[MAX_DEC_M] = {};
          for (const auto &pk : b70_picks)  sw[pk.row] += pk.w;
          for (const auto &pk : ram_picks)  sw[pk.row] += pk.w;
          for (const auto &pk : miss_picks) sw[pk.row] += pk.w;
          for (int m = 0; m < std::min(M, 8); ++m) layer_ren[m] = (sw[m] > 1e-6f) ? std::min(decode_renorm_cap, 2.5f / sw[m]) : 1.0f;
          for (auto &pk : b70_picks)  if (sw[pk.row] > 1e-6f) pk.w *= std::min(decode_renorm_cap, 2.5f / sw[pk.row]);
          for (auto &pk : ram_picks)  if (sw[pk.row] > 1e-6f) pk.w *= std::min(decode_renorm_cap, 2.5f / sw[pk.row]);
          for (auto &pk : miss_picks) if (sw[pk.row] > 1e-6f) pk.w *= std::min(decode_renorm_cap, 2.5f / sw[pk.row]);
        }
        if (draft_tier_mode == 0) {
          float l_bh = (float)b70_picks.size() / (float)(M * TOPK);
          int st = layer_b70_steps[L.moe_idx];
          float al = (st < 6) ? (1.0f / (float)(st + 1)) : 0.18f;
          layer_b70_ema[L.moe_idx] = (st == 0) ? l_bh : ((1.0f - al) * layer_b70_ema[L.moe_idx] + al * l_bh);
          if (st < 1000) layer_b70_steps[L.moe_idx] = st + 1;
        }
      }
      }

      // Sprint 22+24: Reap zero-pollution oracle wave if done, OR cancel remaining unstarted experts on demand miss!
      if (draft_tier_mode == 0 && oracle_wave_active) {
        if (nvme_pool.is_done()) {
          oracle_reap_wave(false, false);
        } else if (!miss_picks.empty()) {
          bool need_pool_or_inflight = false;
          for (const auto &pk : miss_picks) {
            if (oracle_gid_to_slot[(size_t)pk.gid] < 0) { need_pool_or_inflight = true; break; }
          }
          if (need_pool_or_inflight) {
            double tn_ow = now_ms();
            oracle_reap_wave(true, true); // Between-expert cancel: finishes ONLY in-flight pread (0 discarded bytes!)
            stats.ms_nvme += now_ms() - tn_ow;
          }
        }
      }

      // Sprint 19: Non-blocking demand-first prefetch resolution (legacy L+1 heuristic when !oracle_plan_valid)
      // Only wait if a demand miss actually hits an inflight prefetched expert; if demand misses need SSD
      // for OTHER experts, cancel unused prefetch after current 1 MiB chunk; if 0 misses, don't stall at all!
      if (pf_running) {
        bool pf_needed = false;
        for (const auto &pk : miss_picks) {
          for (int k = 0; k < pf_in_n; ++k) {
            if (pf_ring_gid[pf_in_ring[k]] == pk.gid) { pf_needed = true; break; }
          }
          if (pf_needed) break;
        }
        if (pf_needed || nvme_pool.is_done()) {
          double tn_pf = now_ms();
          nvme_pool.wait_async();
          double wait_ms = now_ms() - tn_pf;
          double tot_pf_ms = now_ms() - pf_t0;
          stats.ms_nvme += wait_ms;
          uint64_t pf_bytes = (uint64_t)pf_in_n * TR_SLOT_BYTES;
          if (pf_in_ubc > 0 && tot_pf_ms / std::max(1, pf_in_n) < 2.0) {
            stats.bytes_t25_ubc += pf_bytes; stats.ms_ubc += tot_pf_ms; stats.ubc_hits += (uint64_t)pf_in_n;
          } else {
            stats.bytes_t3_nvme += pf_bytes; stats.ms_t3_nvme += tot_pf_ms; stats.nvme_cold_reads += (uint64_t)pf_in_n;
          }
          pf_running = false; pf_in_n = 0;
        } else if (!miss_picks.empty()) {
          double tn_pf = now_ms();
          bool cancelled = nvme_pool.cancel_and_wait();
          double wait_ms = now_ms() - tn_pf;
          stats.ms_nvme += wait_ms;
          if (cancelled) {
            for (int k = 0; k < pf_in_n; ++k) pf_ring_gid[pf_in_ring[k]] = -1;
          } else {
            double tot_pf_ms = now_ms() - pf_t0;
            uint64_t pf_bytes = (uint64_t)pf_in_n * TR_SLOT_BYTES;
            if (pf_in_ubc > 0 && tot_pf_ms / std::max(1, pf_in_n) < 2.2) {
              stats.bytes_t25_ubc += pf_bytes; stats.ms_ubc += tot_pf_ms; stats.ubc_hits += (uint64_t)pf_in_n;
            } else {
              stats.bytes_t3_nvme += pf_bytes; stats.ms_t3_nvme += tot_pf_ms; stats.nvme_cold_reads += (uint64_t)pf_in_n;
            }
          }
          pf_running = false; pf_in_n = 0;
        }
      }

      // Anti-Thrashing frequency-aware SLRU admission for NVMe misses!
      std::unordered_map<int, std::pair<int, int>> miss_info; // gid -> (min_row, count)
      for (const auto &pk : miss_picks) {
        auto it = miss_info.find(pk.gid);
        if (it == miss_info.end()) miss_info[pk.gid] = {pk.row, 1};
        else { it->second.first = std::min(it->second.first, pk.row); it->second.second++; }
      }
      std::unordered_map<int, int> miss_gid_to_slot;
      std::vector<std::pair<int, int>> miss_loads;   // (gid, metal_slot) needing real NVMe read
      std::vector<std::pair<int, int>> pf_copies;    // (pf_ring_idx, metal_slot) instant 0.13 ms RAM memcpy!
      std::vector<std::pair<int, int>> oracle_copies; // (oracle_osl, metal_slot) instant 0.13 ms RAM promote!
      int next_spec_scr = PF_DEC_RING_SLOTS;         // nvme_ring[16..63] = 48 zero-pollution scratch slots (Metal chunk 7!)
      auto slot_raw_ptr = [&](int msl) -> uint8_t * {
        if (msl >= 7 * 256) return nvme_ring + (size_t)(msl - 7 * 256) * TR_SLOT_STRIDE;
        if (msl < n_ram_slots) return lru.slot_raw(msl);
        if (oracle_ring && msl >= 5 * 256 && msl < 6 * 256) return oracle_ring + (size_t)(msl - 5 * 256) * TR_SLOT_STRIDE;
        return lru.slot_raw(msl);
      };
      auto slot_skew_ref = [&](int msl) -> uint32_t & {
        if (msl >= 7 * 256) return nvme_ring_skew[msl - 7 * 256];
        if (msl < n_ram_slots) return lru.slot_skew[(size_t)msl];
        if (oracle_ring && msl >= 5 * 256 && msl < 6 * 256) return oracle_slot_skew[(size_t)(msl - 5 * 256)];
        return lru.slot_skew[(size_t)msl];
      };
      for (auto &pk : miss_picks) {
        auto it = miss_gid_to_slot.find(pk.gid);
        if (it == miss_gid_to_slot.end()) {
          auto mi = miss_info[pk.gid];
          int sl = -1;
          const bool lru_full = !lru.has_free(); // Sprint 22B: ALWAYS refill empty RamLruK3 slots freed by dyn_promo (0 evictions!)
          // Sprint 27: Allow repeated session experts (ghost_hits >= 1) on row>=1 into RamLruK3 while blocking 1-off spec junk!
          bool is_spec_1off = (lru_full && spec_scratch && save_replay && M > 1 && mi.first >= 1 && mi.second == 1 && ghost_hits[(size_t)pk.gid] == 0);
          bool is_ubc_nodup = (lru_full && ubc_no_dup && decode_cache && exp_in_ubc_tier[(size_t)pk.gid] && ghost_hits[(size_t)pk.gid] < 2 && mi.second == 1);
          bool is_ghost_1st = (lru_full && ghost_admit && ghost_hits[(size_t)pk.gid] == 0 && mi.second == 1);

          // Sprint 22+22B: Check Zero-Pollution Oracle Prefetch Ring (Metal Chunk 5) FIRST!
          int osl = (oracle_ring && pk.gid >= 0 && pk.gid < N_MAIN_EXP) ? oracle_gid_to_slot[(size_t)pk.gid] : -1;
          if (osl >= 0) {
            stats.pf_hits++;
            oracle_hit_tot++;
            if (is_spec_1off || is_ubc_nodup || is_ghost_1st || ram_q2_mode) {
              // ZERO-COPY straight from Metal Chunk 5 (0 memcpy, 0 RamLruK3 eviction!)
              sl = 5 * 256 + osl;
              oracle_slot_busy[(size_t)osl] = 1u;
              oracle_used_this_layer.push_back(osl);
              if (ghost_hits[(size_t)pk.gid] < 255) ghost_hits[(size_t)pk.gid]++;
            } else {
              // Empty RamLruK3 slot OR proven multi-hit/repeat expert: graduate from oracle_ring -> RamLruK3 via 0.13 ms memcpy!
              int prob_d = (lru_full && M > 1 && mi.first >= 2 && mi.second == 1) ? 0 : -1;
              bool hit = false;
              int ev_gid = -1;
              sl = lru.lookup_or_evict(pk.gid, hit, prot_slots, 0, prob_d, exp_freq.data(), &ev_gid);
              if (ev_gid >= 0 && ev_gid < N_MAIN_EXP && exp_freq[(size_t)ev_gid] >= 1.2f) {
                ubc_admit(ev_gid);
              }
              prot_slots.push_back(sl);
              if (ghost_hits[(size_t)pk.gid] < 255) ghost_hits[(size_t)pk.gid]++;
              oracle_copies.push_back({osl, sl});
              oracle_slot_busy[(size_t)osl] = 1u;
              oracle_used_this_layer.push_back(osl);
            }
            miss_gid_to_slot[pk.gid] = sl;
            pk.ram_sl = sl;
            continue;
          }

          int pfi = -1;
          for (int i = 0; i < PF_DEC_RING_SLOTS; ++i) if (pf_ring_gid[i] == pk.gid) { pfi = i; break; }
          if ((is_spec_1off || is_ubc_nodup || is_ghost_1st || ram_q2_mode) && (pfi >= 0 || next_spec_scr < NVME_RING_SLOTS)) {
            if (pfi >= 0) {
              // Zero-copy prefetch hit directly in chunk-7 ring slot (0 memcpy!)
              sl = 7 * 256 + pfi;
              pf_ring_gid[pfi] = -1;
              stats.pf_hits++;
              pfi = -2; // already resolved!
            } else {
              sl = 7 * 256 + next_spec_scr++;
              slot_skew_ref(sl) = 0u;
            }
            if (ghost_hits[(size_t)pk.gid] < 255) ghost_hits[(size_t)pk.gid]++;
          } else {
            int prob_d = (lru_full && M > 1 && mi.first >= 2 && mi.second == 1) ? 0 : -1;
            uint16_t init_h = 0;
            bool hit = false;
            int ev_gid = -1;
            sl = lru.lookup_or_evict(pk.gid, hit, prot_slots, init_h, prob_d, exp_freq.data(), &ev_gid);
            if (ev_gid >= 0 && ev_gid < N_MAIN_EXP && exp_freq[(size_t)ev_gid] >= 1.2f) {
              ubc_admit(ev_gid); // Bounded soft demotion Tier-2 -> Tier-2.5 UBC (ZERO thrashing!)
            }
            prot_slots.push_back(sl);
            if (ghost_hits[(size_t)pk.gid] < 255) ghost_hits[(size_t)pk.gid]++;
          }
          miss_gid_to_slot[pk.gid] = sl;
          pk.ram_sl = sl;
          if (pfi >= 0) {
            pf_copies.push_back({pfi, sl});
            pf_ring_gid[pfi] = -1; // consumed
            stats.pf_hits++;
          } else if (pfi != -2) {
            // Sprint 28A: Dynamic W-TinyLFU Tier-2.5 UBC admission on 2nd+ session hit (1-off cold stays F_NOCACHE=1!)
            if (decode_cache && ubc_bypass_cold && ghost_hits[(size_t)pk.gid] >= 2) {
              ubc_admit(pk.gid);
            }
            miss_loads.push_back({pk.gid, sl});
          }
        } else {
          pk.ram_sl = it->second;
        }
      }

      // Helper to count distinct Metal groups for accurate T2 compute bandwidth accounting
      auto count_metal_bytes = [](const std::vector<uint32_t> &ex_v) -> uint64_t {
        if (ex_v.empty()) return 0ULL;
        uint32_t seen[256]; int ns = 0;
        for (uint32_t g : ex_v) {
          bool dup = false;
          for (int i = 0; i < ns; ++i) if (seen[i] == g) { dup = true; break; }
          if (!dup && ns < 256) seen[ns++] = g;
        }
        return (uint64_t)ns * EXP_TOTAL_BYTES;
      };

      // Sprint 26B: Do instant RAM copies (0.13 ms) BEFORE Overlap 1 so already-resident oracle_hits & pf_hits
      // execute IMMEDIATELY on M4 Metal alongside ram_picks (100% hidden behind Tier-3 SSD reads!)
      std::vector<Pick> ready_picks = ram_picks;
      std::vector<Pick> io_miss_picks;
      if (s26_multi_wave) {
        for (const auto &pc : pf_copies) {
          const uint8_t *src = nvme_ring + (size_t)pc.first * TR_SLOT_STRIDE + nvme_ring_skew[pc.first];
          memcpy(slot_raw_ptr(pc.second), src, TR_SLOT_BYTES);
          slot_skew_ref(pc.second) = 0u;
        }
        for (const auto &oc : oracle_copies) {
          const uint8_t *src = oracle_ring + (size_t)oc.first * TR_SLOT_STRIDE + oracle_slot_skew[(size_t)oc.first];
          memcpy(slot_raw_ptr(oc.second), src, TR_SLOT_BYTES);
          slot_skew_ref(oc.second) = 0u;
        }
        pf_copies.clear();
        oracle_copies.clear();
        io_miss_picks.reserve(miss_picks.size());
        for (const auto &pk : miss_picks) {
          bool needs_io = false;
          for (const auto &ml_p : miss_loads) { if (ml_p.first == pk.gid) { needs_io = true; break; } }
          if (needs_io) io_miss_picks.push_back(pk);
          else          ready_picks.push_back(pk);
        }
      } else {
        io_miss_picks = miss_picks;
      }

      // OVERLAP 1: Launch M4 Metal async on ALL ready RAM/Oracle/PF hits IMMEDIATELY (split Q2 vs K3 when ram_q2_mode!)
      double tm0 = now_ms();
      if (draft_tier_mode == 0) prof_hyb_layers++;
      double layer_nvme_ms0 = stats.ms_nvme;
      std::vector<Pick> ready_k3_extra;
      if (ram_q2_mode && !ready_picks.empty()) {
        std::vector<Pick> q2_only;
        q2_only.reserve(ready_picks.size());
        for (const auto &pk : ready_picks) {
          if (pk.ram_sl < n_ram_slots) q2_only.push_back(pk);
          else                         ready_k3_extra.push_back(pk);
        }
        ready_picks.swap(q2_only);
      }
      bool ram_submitted = !ready_picks.empty();
      if (ram_submitted) {
        std::vector<uint32_t> sls, exs, rws, sks; std::vector<float> ws;
        sls.reserve(ready_picks.size()); exs.reserve(ready_picks.size());
        rws.reserve(ready_picks.size()); sks.reserve(ready_picks.size()); ws.reserve(ready_picks.size());
        for (const auto &pk : ready_picks) {
          sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid);
          rws.push_back((uint32_t)pk.row);    ws.push_back(pk.w);
          sks.push_back(slot_skew_ref(pk.ram_sl));
        }
        if (ram_q2_mode) {
          uint64_t nu = count_metal_bytes(exs) / EXP_TOTAL_BYTES;
          stats.bytes_t2_metal += nu * Q2_TOTAL_BYTES;
          exl3m_q2_submit_async(metal, x_host.data(), M, (int)ready_picks.size(),
                                sls.data(), exs.data(), rws.data(), ws.data());
        } else {
          stats.bytes_t2_metal += count_metal_bytes(exs);
          exl3m_k3_submit_async_skew(metal, x_host.data(), M, (int)ready_picks.size(),
                                     sls.data(), exs.data(), rws.data(), ws.data(), sks.data());
        }
      }

      if (draft_tier_mode == 0) prof_met_sub += now_ms() - tm0;

      // OVERLAP 2: Submit Shared Expert + B70 Hot Experts ASYNC (100% hidden behind NVMe + Metal!)
      {
        double tb70_0 = now_ms();
        bool use_rhb = (draft_tier_mode == 0 && use_rec_hyb_b && use_rec_kda && k_rt_hyb_ren && d_hyb_ren_ptrs &&
                        (eff_dec_pol == 0 || eff_dec_pol == 2) && M >= 2 && M <= 6);
        if (use_rhb) {
          prof_rhb_hits++;
          B70Recorded &rhb = rec_hyb_b[l][M];
          if (!rhb.bb_va) {
            b70_batch_begin_record(b70);
            uint64_t pv = 0;
            emit_hyb_b_rec(L, M, &pv); // Sprint 37A: 100% bit-exact pre-recorded Batch B with CS-patched renorm!
            rhb = b70_batch_end_record(b70, 0);
            rhb.patch_vram = pv;
            rhb.patch_valid = 0;
          }
          int seen_s[64], ns = 0;
          for (const auto &pk : b70_picks) {
            bool dup = false;
            for (int i = 0; i < ns; ++i) if (seen_s[i] == pk.b70_sl) { dup = true; break; }
            if (!dup && ns < 64) { seen_s[ns++] = pk.b70_sl; stats.bytes_t1_vram += slot_total_bytes(pk.b70_sl); }
          }
          uint32_t ren_u32[8] = {};
          memcpy(ren_u32, layer_ren, (size_t)M * 4ULL);
          if (b70_submit_recorded_patched_async(b70, &rhb, ren_u32, M) != 0) {
            oracle_reap_wave(true); oracle_plan_valid = false; return -1;
          }
        } else {
        b70_batch_begin(b70);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_shared, M);
        if (!b70_picks.empty()) {
          if (M == 1) {
            int ng = (int)b70_picks.size();
            int gsl[16]; float gw[16];
            for (int i = 0; i < ng; ++i) {
              gsl[i] = b70_picks[i].b70_sl; gw[i] = b70_picks[i].w;
              stats.bytes_t1_vram += slot_total_bytes(gsl[i]);
            }
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, (size_t)ng * 4);
            uint64_t vw = b70_batch_reserve_ind(b70, gw,  (size_t)ng * 4);
            int Pgu = 8, Pd = 4;
            uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, (uint64_t)ng};
            b70_batch_dispatch(b70, k_m1_had, (uint32_t)(ng * 2 * 32), 1, 1, 16, 1, 1, a1, 5, 1);
            emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, ng, Pgu, 1);
            uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
            b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
            emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, ng, Pd, 1);
            uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_shared, (uint64_t)ng, (uint64_t)Pd};
            b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
          } else {
            // Sprint 22+30: Use MB=4 when tiered Q2/Q1 active (or M<=4), MB=16 for pure K3 M>4!
            const int MB_b70 = (M <= 4 || n_q2_experts > 0 || n_q1_experts > 0) ? 4 : 16;
            std::vector<int> g_slot, g_cnt, g_rows; std::vector<float> g_ws;
            for (const auto &pk : b70_picks) {
              int found = -1;
              for (int g = (int)g_slot.size() - 1; g >= 0; --g) {
                if (g_slot[(size_t)g] == pk.b70_sl && g_cnt[(size_t)g] < MB_b70) { found = g; break; }
              }
              if (found < 0) {
                found = (int)g_slot.size();
                g_slot.push_back(pk.b70_sl);
                g_cnt.push_back(0);
                for (int k = 0; k < MB_b70; ++k) { g_rows.push_back(0); g_ws.push_back(0.0f); }
              }
              int t = g_cnt[(size_t)found]++;
              g_rows[(size_t)found * MB_b70 + t] = pk.row;
              g_ws[(size_t)found * MB_b70 + t]   = pk.w;
            }
            for (int sl : g_slot) stats.bytes_t1_vram += slot_total_bytes(sl);
            for (int g0 = 0; g0 < (int)g_slot.size(); g0 += B70_GRP_BATCH) {
              int ng = std::min(B70_GRP_BATCH, (int)g_slot.size() - g0);
              emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, MB_b70, ng,
                                    g_slot.data() + g0, g_cnt.data() + g0,
                                    g_rows.data() + g0 * MB_b70, g_ws.data() + g0 * MB_b70);
            }
          }
        }
        if (b70_batch_submit_async(b70) != 0) { oracle_reap_wave(true); oracle_plan_valid = false; return -1; }
        }
        if (draft_tier_mode == 0) prof_met_b70b += now_ms() - tb70_0;
      }

      // OVERLAP 4 Helper: Frequency-Hysteresis Dynamic Tier Scheduler (T2 RAM <-> T1 B70 VRAM + Soft Demotion!)
      // Sprint 34D: In ram_q2_mode P2, run clean 1-per-step end-of-step promo (hidden behind 12ms MTP draft, ZERO mid-layer contention or slot races!)
      int evict_ram_gid_after_metal = -1;
      bool promo_bcs_pending = false;
      const size_t min_promo_misses = (eff_dec_pol > 0) ? 0ULL : 2ULL;
      auto run_dyn_promo = [&](bool allow_nowait_bcs) {
        if (!dyn_promo || step_promo_bcs_pending || !step_promo_commits.empty() || zero_usb_z > 0 ||
            (eff_dec_pol > 0 && ram_q2_mode) ||
            (eff_dec_pol > 0 && !bg_filler_want && miss_loads.empty()) ||
            n_b70_experts <= 0 || miss_loads.size() < min_promo_misses) return;
        if (eff_dec_pol > 0 && miss_loads.size() < 2 && step_promo_layers_done >= 1) return;
        if (promo.gid < 0) {
          int empty_bsl = -1;
          int empty_s0 = ram_q2_mode ? b70_k3_end : N_STAGE_B70;
          int empty_s1 = ram_q2_mode ? std::min(b70_q2_end, b70_active_end) : b70_active_end;
          for (int s = empty_s0; s < empty_s1; ++s) {
            bool in_pend = false;
            for (const auto &c : step_promo_commits) if (c.b70_slot == s) { in_pend = true; break; }
            if (!in_pend && b70_slot_gid[(size_t)s] < 0) { empty_bsl = s; break; }
          }
          int min_hits = (empty_bsl >= 0) ? (pending_b70_restore.empty() ? 3 : 6) : std::max(2, promo_min_hits);
          const float eff_hyst = std::max(1.25f, promo_hyst);
          int best_gid = -1, best_rsl = -1; float best_f = -1.0f;
          for (const auto &pk : ram_picks) {
            int h = (int)lru.slot_hits[(size_t)pk.ram_sl];
            float f = exp_freq[(size_t)pk.gid];
            if (h >= min_hits && exp_b70_slot[(size_t)pk.gid] < 0 && f > best_f) {
              best_f = f; best_gid = pk.gid; best_rsl = pk.ram_sl;
            }
          }
          if (best_gid >= 0) {
            int target_bsl = empty_bsl;
            int plo = promo_zone_lo(), phi = promo_zone_end();
            if (target_bsl < 0 && phi > plo) {
              // Scan 32 dynamic slots for lowest-frequency victim, enforcing promo_hyst hysteresis!
              int span = phi - plo;
              if (b70_clock_hand < plo || b70_clock_hand >= phi) b70_clock_hand = phi - 1;
              int cand_s = -1; float cand_f = 1e30f;
              int n_scan = std::min(span, 32);
              for (int step = 0; step < n_scan; ++step) {
                int s = b70_clock_hand;
                b70_clock_hand = (s > plo) ? (s - 1) : (phi - 1);
                bool in_use = false;
                for (const auto &bp : b70_picks) if (bp.b70_sl == s) { in_use = true; break; }
                if (in_use) continue;
                int og = b70_slot_gid[(size_t)s];
                if (og < 0) { cand_s = s; cand_f = -1.0f; break; }
                float vf = exp_freq[(size_t)og] * (1.0f + 0.10f * (float)b70_slot_ref[(size_t)s]);
                if (vf < cand_f) { cand_f = vf; cand_s = s; }
                if (b70_slot_ref[(size_t)s] > 0) b70_slot_ref[(size_t)s]--;
              }
              if (cand_s >= 0 && (cand_f < 0.0f || best_f > cand_f * eff_hyst)) {
                target_bsl = cand_s;
              }
            }
            if (target_bsl >= 0) {
              int old_gid = b70_slot_gid[(size_t)target_bsl];
              if (old_gid >= 0) {
                exp_b70_slot[(size_t)old_gid] = -1;
                b70_slot_gid[(size_t)target_bsl] = -1;
                b70_exp_tbl_dirty = true;
                // Soft demotion protection: keep evicted B70 expert eligible for Tier 2 RAM / bounded Tier 2.5 UBC!
                if (ghost_hits[(size_t)old_gid] < 2) ghost_hits[(size_t)old_gid] = 2;
                ubc_admit(old_gid);
                stats.b70_demotions++;
              }
              b70_slot_ref[(size_t)target_bsl] = 0;
              b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)target_bsl * SC_BYTES_PER_EXP,
                                  host_scales + (size_t)best_gid * 18432ULL, SC_BYTES_PER_EXP);
              stats.bytes_usb_h2d += SC_BYTES_PER_EXP;
              promo = {best_gid, best_rsl, target_bsl, 0};
            }
          }
        }
        if (promo.gid >= 0) {
          size_t lo_mb = (size_t)std::max(1, promo_chunk_hi_mb / 2);
          size_t budget = (miss_loads.size() >= 3 ? (size_t)promo_chunk_hi_mb : lo_mb) << 20;
          advance_promo_transfer(budget, allow_nowait_bcs, true, promo_bcs_pending, false, &evict_ram_gid_after_metal);
          step_promo_layers_done++;
        }
      };

      auto launch_next_pf = [&]() {
        if (draft_tier_mode != 0 || eff_dec_pol > 0) return;
        // Strict mutual exclusion on single nvme_pool: reap/cancel any stale pf_running BEFORE launching oracle or new pf!
        if (pf_running) {
          if (nvme_pool.cancel_and_wait()) {
            for (int k = 0; k < pf_in_n; ++k) pf_ring_gid[pf_in_ring[k]] = -1;
          }
          pf_running = false; pf_in_n = 0;
        }
        if (oracle_plan_valid && oracle_verify_wave > 0 && L.moe_idx + 1 < 42) {
          // Sprint 26A+27: Launch strict Queue-0 oracle prefetch first; if Queue-0 is empty, fall through to exact L+1 prefetch!
          int vw = (M <= 4) ? std::min(oracle_verify_wave, 1) : oracle_verify_wave;
          int launched = oracle_launch_wave(L.moe_idx + 1, L.moe_idx + oracle_pf_ahead, vw, false, true);
          if (launched > 0 || oracle_wave_active) return;
        }
        if (!has_next_pf || pf_ahead_max <= 0) return;
        const int next_base_gid = (L.moe_idx + 1) * N_EXPERT;
        const int pf_lim = (pf_scale_m && M >= 3 && pf_ahead_max == 1) ? 2 : pf_ahead_max;
        const int max_pf_rows = std::min(M, 3);
        std::vector<NvmeReq> pf_reqs;
        pf_reqs.reserve((size_t)pf_lim * 3);
        int issued = 0;
        pf_in_n = 0; pf_in_ubc = 0;
        for (int m = 0; m < max_pf_rows && issued < pf_lim; ++m) {
          for (int k = 0; k < TOPK && issued < pf_lim; ++k) {
            int ne = next_id_h[(size_t)m * TOPK + k];
            if (ne < 0 || ne >= N_EXPERT) continue;
            int ngid = next_base_gid + ne;
            if (exp_b70_slot[(size_t)ngid] >= 0 || lru.contains(ngid) >= 0 ||
                (oracle_ring && oracle_gid_to_slot[(size_t)ngid] >= 0)) continue;
            bool dup = false;
            for (int i = 0; i < PF_DEC_RING_SLOTS; ++i) if (pf_ring_gid[i] == ngid) { dup = true; break; }
            if (dup) continue;
            int ring_idx = pf_ring_head;
            pf_ring_head = (pf_ring_head + 1) % PF_DEC_RING_SLOTS;
            pf_ring_gid[ring_idx] = ngid;
            uint8_t *rptr = nvme_ring + (size_t)ring_idx * TR_SLOT_STRIDE;
            if (enqueue_expert_trellis_decode(ngid, rptr, nvme_ring_skew[ring_idx], pf_reqs)) pf_in_ubc++;
            if (pf_in_n < 16) pf_in_ring[pf_in_n++] = ring_idx;
            issued++;
          }
        }
        if (!pf_reqs.empty()) {
          pf_t0 = now_ms();
          int nt_pf = (pf_in_ubc > 0) ? std::max(dec_nvme_thr, 8) : dec_nvme_thr;
          nvme_pool.start_async(pf_reqs, nt_pf, true);
          pf_running = true;
        }
      };

      // OVERLAP 3: UBC-First + Zero-Bubble Tail-Minimizing Multi-Wave Pipeline (Sprint 26B!)
      if (s26_multi_wave) {
        pf_gids.clear();
        memset(y_cold_h.data(), 0, (size_t)M * H_DIM * sizeof(float));
        if (miss_loads.empty()) {
          if (eff_dec_pol > 0) run_dyn_promo(promo_sync_fix != 0);
          if (oracle_plan_valid) launch_next_pf();
          if (ram_submitted) {
            double twm0 = now_ms();
            double gms = 0.0;
            exl3m_k3_wait(metal, y_cold_h.data(), &gms);
            stats.ms_metal_gpu += gms;
            if (draft_tier_mode == 0) prof_met_wait += now_ms() - twm0;
          }
          if (!oracle_plan_valid) launch_next_pf();
        } else {
          // Partition VERIFIED-WARM Tier-2.5 UBC hits FIRST (state==2 -> 0.4 ms/exp) vs Tier-3 SSD (4.4 ms/exp)!
          auto is_ubc_gid = [&](int g) -> bool {
            return (decode_cache != 0 && (!ubc_bypass_cold || (g < N_MAIN_EXP && exp_in_ubc_tier[(size_t)g] == 2)));
          };
          auto it_part = std::stable_partition(miss_loads.begin(), miss_loads.end(),
                                               [&](const std::pair<int, int> &p) { return is_ubc_gid(p.first); });
          const size_t n_ubc = (size_t)(it_part - miss_loads.begin());
          const size_t N_tot = miss_loads.size();
          const size_t n_ssd = N_tot - n_ubc;
          // Sort Tier-3 SSD reads by shard/offset for peak sequential NVMe throughput!
          if (n_ssd >= 4) {
            std::sort(miss_loads.begin() + (ptrdiff_t)n_ubc, miss_loads.end(),
                      [&](const std::pair<int, int> &a, const std::pair<int, int> &b) {
                        const ExpertDesc &ea = experts[(size_t)a.first], &eb = experts[(size_t)b.first];
                        return (ea.tr_sid[0] != eb.tr_sid[0]) ? (ea.tr_sid[0] < eb.tr_sid[0]) : (ea.tr_off[0] < eb.tr_off[0]);
                      });
          }

          // Build tail-minimizing waves so final exposed Metal tail is <= 2 experts (~1.8 ms vs 6-14 ms)!
          struct WaveSpan { size_t s, e; bool is_ssd; };
          WaveSpan waves[4];
          int n_waves = 0;
          if (n_ubc > 0) waves[n_waves++] = {0, n_ubc, false};
          if (n_ssd > 0) {
            if (n_ssd < 4) {
              waves[n_waves++] = {n_ubc, N_tot, true};
            } else if (n_ssd < 10) {
              waves[n_waves++] = {n_ubc, N_tot - 2, true};
              waves[n_waves++] = {N_tot - 2, N_tot, true};
            } else {
              size_t w_last = 2;
              size_t w_mid  = std::max<size_t>(4, (n_ssd - w_last + 3) / 4);
              size_t w_first = n_ssd - w_mid - w_last;
              waves[n_waves++] = {n_ubc, n_ubc + w_first, true};
              waves[n_waves++] = {n_ubc + w_first, N_tot - w_last, true};
              waves[n_waves++] = {N_tot - w_last, N_tot, true};
            }
          }

          std::vector<NvmeReq> wave_reqs;
          double tn_all0 = now_ms(), tw_cur0 = 0.0;
          bool promo_ran = false;
          auto start_w_io = [&](int wi) {
            const auto &ws = waves[wi];
            wave_reqs.clear();
            wave_reqs.reserve((ws.e - ws.s) * 4);
            int ubc_c = 0;
            for (size_t i = ws.s; i < ws.e; ++i) {
              uint32_t &sk = slot_skew_ref(miss_loads[i].second);
              if (enqueue_expert_trellis_decode(miss_loads[i].first, slot_raw_ptr(miss_loads[i].second), sk,
                                                wave_reqs, false, (int)(i - ws.s))) ubc_c++;
            }
            int nt = (ubc_c > 0) ? std::max(dec_nvme_thr, 8) : dec_nvme_thr;
            tw_cur0 = now_ms();
            nvme_pool.start_async(wave_reqs, nt, false);
            if (!promo_ran && (eff_dec_pol > 0 || (ws.is_ssd && (ws.e - ws.s) >= 2))) {
              promo_ran = true;
              run_dyn_promo(promo_sync_fix != 0);
            }
          };
          auto wait_w_io = [&](int wi) {
            nvme_pool.wait_async();
            double dt_w = now_ms() - tw_cur0;
            int cnt_w = (int)(waves[wi].e - waves[wi].s);
            nvme_pool.account_wave_tiers(dt_w, cnt_w, stats);
            // Sprint 32C: Self-healing UBC state tracker (promote state 1->2 after cached read, demote evicted 2->1!)
            double ms_per_exp = dt_w / std::max(1, cnt_w);
            for (size_t i = waves[wi].s; i < waves[wi].e; ++i) {
              int g = miss_loads[i].first;
              if (g >= 0 && g < N_MAIN_EXP) {
                if (!waves[wi].is_ssd && cnt_w >= 2 && exp_in_ubc_tier[(size_t)g] == 2 && ms_per_exp >= 4.5) {
                  exp_in_ubc_tier[(size_t)g] = 1; // Evicted from macOS UBC -> stop treating as 0.4 ms hit!
                } else if (exp_in_ubc_tier[(size_t)g] == 1 && decode_cache) {
                  exp_in_ubc_tier[(size_t)g] = 2; // Just read through decode_shard_fds -> now warm in macOS UBC!
                }
              }
            }
          };
          auto submit_w_metal = [&](int wi) -> bool {
            const auto &ws = waves[wi];
            std::vector<uint32_t> sls, exs, rws, sks; std::vector<float> weights;
            for (const auto &pk : io_miss_picks) {
              bool in_w = false;
              for (size_t i = ws.s; i < ws.e; ++i) {
                if (miss_loads[i].first == pk.gid) { in_w = true; break; }
              }
              if (in_w) {
                sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid);
                rws.push_back((uint32_t)pk.row);    weights.push_back(pk.w);
                sks.push_back(slot_skew_ref(pk.ram_sl));
              }
            }
            if (sls.empty()) return false;
            stats.bytes_t2_metal += count_metal_bytes(exs);
            exl3m_k3_submit_async_skew(metal, x_host.data(), M, (int)sls.size(),
                                       sls.data(), exs.data(), rws.data(), weights.data(), sks.data());
            return true;
          };

          // Zero-bubble wave loop: start next IO BEFORE waiting ready/prev Metal!
          start_w_io(0);
          wait_w_io(0);
          if (n_waves > 1) {
            start_w_io(1);
          } else {
            stats.ms_nvme += now_ms() - tn_all0;
            if (oracle_plan_valid) launch_next_pf();
          }
          if (ram_submitted) {
            double twm0 = now_ms();
            double gms = 0.0;
            exl3m_k3_wait(metal, y_cold_h.data(), &gms);
            stats.ms_metal_gpu += gms;
            if (draft_tier_mode == 0) prof_met_wait += now_ms() - twm0;
          }
          if (n_waves == 1 && !oracle_plan_valid) launch_next_pf();
          for (int w = 0; w < n_waves; ++w) {
            bool w_sub = submit_w_metal(w);
            if (w + 1 < n_waves) {
              wait_w_io(w + 1);
              if (w + 2 < n_waves) {
                start_w_io(w + 2);
              } else {
                stats.ms_nvme += now_ms() - tn_all0;
                launch_next_pf();
              }
            }
            if (w_sub) {
              double gms = 0.0;
              exl3m_k3_wait(metal, y_miss_h.data(), &gms);
              stats.ms_metal_gpu += gms;
              for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
            }
          }
        }
      } else {
        // Legacy 2-wave path (s26_multi_wave == 0)
        double tn0 = now_ms();
        const bool split_miss = ((int)miss_loads.size() >= split_miss_min);
        const size_t miss_mid = split_miss ? std::min(miss_loads.size() - 1, (miss_loads.size() * 2 + 1) / 3) : miss_loads.size();
        std::vector<NvmeReq> miss_reqs_a, miss_reqs_b;
        int wa_ubc_cnt = 0, wb_ubc_cnt = 0;
        if (!miss_loads.empty()) {
          miss_reqs_a.reserve(miss_mid * 4);
          for (size_t i = 0; i < miss_mid; ++i) {
            uint32_t &sk = slot_skew_ref(miss_loads[i].second);
            if (enqueue_expert_trellis_decode(miss_loads[i].first, slot_raw_ptr(miss_loads[i].second), sk, miss_reqs_a, false, (int)i))
              wa_ubc_cnt++;
          }
          int nt_a = (wa_ubc_cnt > 0) ? std::max(dec_nvme_thr, 8) : dec_nvme_thr;
          nvme_pool.start_async(miss_reqs_a, nt_a, false);
        }
        for (const auto &pc : pf_copies) {
          const uint8_t *src = nvme_ring + (size_t)pc.first * TR_SLOT_STRIDE + nvme_ring_skew[pc.first];
          memcpy(slot_raw_ptr(pc.second), src, TR_SLOT_BYTES);
          slot_skew_ref(pc.second) = 0u;
        }
        for (const auto &oc : oracle_copies) {
          const uint8_t *src = oracle_ring + (size_t)oc.first * TR_SLOT_STRIDE + oracle_slot_skew[(size_t)oc.first];
          memcpy(slot_raw_ptr(oc.second), src, TR_SLOT_BYTES);
          slot_skew_ref(oc.second) = 0u;
        }
        pf_gids.clear();
        if (!promo_sync_fix) run_dyn_promo(false);
        else if (!split_miss) run_dyn_promo(true);
        if (!miss_loads.empty()) nvme_pool.wait_async();
        double t_wa_ms = now_ms() - tn0;
        if (!miss_loads.empty()) nvme_pool.account_wave_tiers(t_wa_ms, (int)miss_mid, stats);
        double tn_b0 = now_ms();
        if (split_miss) {
          miss_reqs_b.reserve((miss_loads.size() - miss_mid) * 4);
          for (size_t i = miss_mid; i < miss_loads.size(); ++i) {
            uint32_t &sk = slot_skew_ref(miss_loads[i].second);
            if (enqueue_expert_trellis_decode(miss_loads[i].first, slot_raw_ptr(miss_loads[i].second), sk, miss_reqs_b, false, (int)(i - miss_mid)))
              wb_ubc_cnt++;
          }
          int nt_b = (wb_ubc_cnt > 0) ? std::max(dec_nvme_thr, 8) : dec_nvme_thr;
          nvme_pool.start_async(miss_reqs_b, nt_b, false);
        }
        memset(y_cold_h.data(), 0, (size_t)M * H_DIM * sizeof(float));
        if (ram_submitted) {
          double twm0 = now_ms();
          double gms = 0.0;
          exl3m_k3_wait(metal, y_cold_h.data(), &gms);
          stats.ms_metal_gpu += gms;
          if (draft_tier_mode == 0) prof_met_wait += now_ms() - twm0;
        }
        if (split_miss) {
          std::vector<uint32_t> sl_a, ex_a, rw_a, sk_a, sl_b, ex_b, rw_b, sk_b;
          std::vector<float> ws_a, ws_b;
          for (const auto &pk : io_miss_picks) {
            bool in_b = false;
            for (size_t i = miss_mid; i < miss_loads.size(); ++i) if (miss_loads[i].first == pk.gid) { in_b = true; break; }
            if (in_b) { sl_b.push_back((uint32_t)pk.ram_sl); ex_b.push_back((uint32_t)pk.gid); rw_b.push_back((uint32_t)pk.row); ws_b.push_back(pk.w); sk_b.push_back(slot_skew_ref(pk.ram_sl)); }
            else      { sl_a.push_back((uint32_t)pk.ram_sl); ex_a.push_back((uint32_t)pk.gid); rw_a.push_back((uint32_t)pk.row); ws_a.push_back(pk.w); sk_a.push_back(slot_skew_ref(pk.ram_sl)); }
          }
          bool a_sub = !sl_a.empty();
          if (a_sub) {
            stats.bytes_t2_metal += count_metal_bytes(ex_a);
            exl3m_k3_submit_async_skew(metal, x_host.data(), M, (int)sl_a.size(), sl_a.data(), ex_a.data(), rw_a.data(), ws_a.data(), sk_a.data());
          }
          if (promo_sync_fix && t_wa_ms >= 2.5) run_dyn_promo(true);
          nvme_pool.wait_async();
          double t_wb_ms = now_ms() - tn_b0;
          nvme_pool.account_wave_tiers(t_wb_ms, (int)(miss_loads.size() - miss_mid), stats);
          stats.ms_nvme += now_ms() - tn0;
          launch_next_pf();
          if (a_sub) {
            double gms = 0.0;
            exl3m_k3_wait(metal, y_miss_h.data(), &gms);
            stats.ms_metal_gpu += gms;
            for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
          }
          if (!sl_b.empty()) {
            double gms = 0.0;
            stats.bytes_t2_metal += count_metal_bytes(ex_b);
            exl3m_k3_run_skew(metal, x_host.data(), M, (int)sl_b.size(), sl_b.data(), ex_b.data(), rw_b.data(), ws_b.data(), sk_b.data(), y_miss_h.data(), &gms);
            stats.ms_metal_gpu += gms;
            for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
          }
        } else {
          if (!miss_loads.empty()) stats.ms_nvme += now_ms() - tn0;
          launch_next_pf();
          if (!io_miss_picks.empty()) {
            std::vector<uint32_t> sls, exs, rws, sks; std::vector<float> ws;
            for (const auto &pk : io_miss_picks) { sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid); rws.push_back((uint32_t)pk.row); ws.push_back(pk.w); sks.push_back(slot_skew_ref(pk.ram_sl)); }
            double gms = 0.0;
            double tk30 = now_ms();
            stats.bytes_t2_metal += count_metal_bytes(exs);
            exl3m_k3_submit_async_skew(metal, x_host.data(), M, (int)io_miss_picks.size(), sls.data(), exs.data(), rws.data(), ws.data(), sks.data());
            exl3m_k3_wait(metal, y_miss_h.data(), &gms);
            stats.ms_metal_gpu += gms;
            if (draft_tier_mode == 0) prof_met_k3 += now_ms() - tk30;
            for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
          }
        }
      }
      if (draft_tier_mode == 0) {
        double dt_m = (now_ms() - tm0) - (stats.ms_nvme - layer_nvme_ms0);
        stats.ms_metal += (dt_m > 0.0) ? dt_m : 0.0;
      }
      for (int osl : oracle_used_this_layer) oracle_slot_busy[(size_t)osl] = 0u;
      if (draft_tier_mode == 0 && oracle_ring) oracle_free_before_layer(L.moe_idx + 1);
      if (promo_bcs_pending) { b70_bcs_wait(b70, 15.0); promo_bcs_pending = false; }
      if (evict_ram_gid_after_metal >= 0) lru.evict_gid(evict_ram_gid_after_metal);
      // Sprint 31C+34B: Fast working-set admission of fetched min_res/UBC K=3 misses into T2 M4 RAM Q2!
      // Admits on 2nd sighting (ghost_hits>=1) or any free slot (refilling freed promo slots -> ZERO RAM shrinkage!)
      if (ram_q2_mode && eff_dec_pol > 0 && !miss_loads.empty() && step_q2_adm < q2_adm_per_step) {
        double tadm0 = now_ms();
        for (const auto &ml_p : miss_loads) {
          if (step_q2_adm >= q2_adm_per_step) break;
          int gid = ml_p.first, scr_sl = ml_p.second;
          if (exp_b70_slot[(size_t)gid] >= 0 || lru.contains(gid) >= 0) continue;
          if (ghost_hits[(size_t)gid] < 1 && !lru.has_free()) continue;
          bool hit = false; int ev_gid = -1;
          int dst_sl = lru.lookup_or_evict(gid, hit, prot_slots, 2, 0, exp_freq.data(), &ev_gid);
          const uint8_t *src_p = slot_raw_ptr(scr_sl) + slot_skew_ref(scr_sl);
          if (exl3m_quant_k3_to_q2_bg(metal, src_p, lru.slot_raw(dst_sl)) == 0) {
            lru.slot_skew[(size_t)dst_sl] = 0u;
            prot_slots.push_back(dst_sl);
            if (ev_gid >= 0 && ev_gid < N_MAIN_EXP && exp_freq[(size_t)ev_gid] >= 1.2f) ubc_admit(ev_gid);
            step_q2_adm++;
          }
        }
        if (draft_tier_mode == 0) prof_met_adm += now_ms() - tadm0;
      }

      if (!ready_k3_extra.empty()) {
        double tk3e0 = now_ms();
        std::vector<uint32_t> sls, exs, rws, sks; std::vector<float> ws;
        for (const auto &pk : ready_k3_extra) {
          sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid);
          rws.push_back((uint32_t)pk.row);    ws.push_back(pk.w);
          sks.push_back(slot_skew_ref(pk.ram_sl));
        }
        stats.bytes_t2_metal += count_metal_bytes(exs);
        double gms = 0.0;
        exl3m_k3_run_skew(metal, x_host.data(), M, (int)ready_k3_extra.size(),
                          sls.data(), exs.data(), rws.data(), ws.data(), sks.data(), y_miss_h.data(), &gms);
        stats.ms_metal_gpu += gms;
        for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
        if (draft_tier_mode == 0) prof_met_k3 += now_ms() - tk3e0;
      }
      // Upload y_cold: FP16 (2x smaller USB H2D!) for layers 3..43 (consumed by fused k_mhc_post_pre y2_mode=2!),
      // and FP32 for final layer 44 (consumed by k_mhc_post_f32)!
      bool has_cold = (!ready_picks.empty() || !ready_k3_extra.empty() || !io_miss_picks.empty());
      if (has_cold) {
        double tu1 = now_ms();
        if (l + 1 < N_LAYERS) {
          const size_t n_el = (size_t)M * H_DIM;
          const float *src_f = y_cold_h.data();
          __fp16 *dst_h = (__fp16 *)y_cold_f16.data();
          for (size_t i = 0; i < n_el; i += 4) {
            float32x4_t v = vld1q_f32(src_f + i);
            vst1_f16(dst_h + i, vcvt_f16_f32(v));
          }
          bool next_is_rec_kda = (all_slot0 && use_rec_kda && M <= 31 && !layers[l + 1].is_dsa && !next_is_z);
          bool next_is_rec_dsa = (can_rec_dsa && layers[l + 1].is_dsa && !next_is_z && !pack_rtl && !has_next_pf);
          bool next_is_rec_z   = (all_slot0 && use_rec_kda && M >= 1 && M <= 8 && !layers[l + 1].is_dsa && next_is_z);
          if (next_is_rec_kda || next_is_rec_dsa || next_is_rec_z) {
            // Sprint 36C+37B: Defer y_cold SRAM H2D -> fused into Layer l+1's rec_kda_a / rec_dsa_a / rec_z_kda (0 copy_u4!)
            pending_sram_h2d_bytes = n_el * 2ULL;
          } else {
            b70_h2d_fast_nowait(b70, d_y_cold, y_cold_f16.data(), n_el * 2ULL);
          }
          stats.bytes_usb_h2d += n_el * 2ULL;
        } else {
          b70_h2d_fast_nowait(b70, d_y_cold, y_cold_h.data(), (size_t)M * H_DIM * 4ULL);
          stats.bytes_usb_h2d += (size_t)M * H_DIM * 4ULL;
        }
        if (draft_tier_mode == 0) stats.ms_usb += now_ms() - tu1;
      }
      need_prev_post = true;
      prev_has_cold = has_cold;
    }
    if (pf_running) {
      if (nvme_pool.cancel_and_wait()) {
        for (int k = 0; k < pf_in_n; ++k) pf_ring_gid[pf_in_ring[k]] = -1;
      }
      pf_running = false; pf_in_n = 0;
    }
    if (draft_tier_mode == 0) {
      if (oracle_wave_active) oracle_reap_wave(true);
      oracle_plan_valid = false;
      uint64_t dh_b = stats.b70_hits - step_b70_h0;
      uint64_t dt_p = dh_b + (stats.ram_hits - step_ram_h0) + (stats.nvme_misses - step_nvm_m0);
      if (dt_p > 0) {
        float sh = (float)dh_b / (float)dt_p;
        b70_hit_ema = 0.75f * b70_hit_ema + 0.25f * sh;
        if (!p9_cruising && b70_hit_ema >= p9_thresh) p9_cruising = true;
        else if (p9_cruising && b70_hit_ema < p9_thresh - 0.04f) p9_cruising = false;
      }
    }

    // 4. Final layer mHC post + contract (mean of 4 streams) + RMSNorm + optional LM head + Top-32!
    double tl0 = now_ms();
    if (!batch_open) { b70_batch_begin(b70); batch_open = true; }
    if (need_prev_post) {
      uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_cold, d_mhc_post, d_mhc_comb,
                         (uint64_t)M, prev_has_cold ? 1ULL : 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
      need_prev_post = false;
    }
    {
      uint64_t raw_flag = (save_h_for_mtp && (mtp_mode & 2)) ? 1ULL : 0ULL;
      uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16,
                        save_h_for_mtp ? d_mtp_prev_h : d_h_final_f32, (uint64_t)M, raw_flag};
      b70_batch_dispatch(b70, k_mhc_cont_f32, (uint32_t)M, 1, 1, 16, 1, 1, ac, 6, 1);
    }
    // Sprint 34A: Fuse LM-head + Top-32 + Zero-USB rt_log into ONE SRAM_VA_0 USB D2H (replaces 5 USB round-trips with 1!)
    const bool use_fused_d2h = (compute_logits && top32_out && !logits_out && M <= 8 && k_pack_batch_dft != nullptr);
    int32_t z_rt_buf[8 * 42 * TOPK];
    bool have_z_rt = false;
    if (compute_logits) {
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, M);
      if (top32_out) {
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)M, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, (uint32_t)(M * 64), 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)M};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 16, 1, 1, a2, 7, 1);
        if (use_fused_d2h) {
          int inc_rt = (eff_z_mask != 0ULL) ? 1 : 0;
          int n_lse  = (M + 3) >> 2;
          int tot_u4 = M * 16 + n_lse + (inc_rt ? M * 84 : 0);
          uint32_t lx_pk = k_pack_batch_dft->simd ? (uint32_t)k_pack_batch_dft->simd : 16u;
          uint32_t gx_pk = ((uint32_t)tot_u4 + lx_pk - 1u) / lx_pk;
          uint64_t apk[7] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log,
                             b70_sram_va(0), (uint64_t)M, (uint64_t)inc_rt};
          b70_batch_dispatch(b70, k_pack_batch_dft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 7, 1);
        }
      }
    }
    if (use_fused_d2h) {
      int inc_rt = (eff_z_mask != 0ULL) ? 1 : 0;
      int n_lse  = (M + 3) >> 2;
      size_t tot_b = (size_t)(M * 16 + n_lse + (inc_rt ? M * 84 : 0)) * 16ULL;
      uint8_t fused_out[16384];
      if (b70_batch_submit_and_d2h(b70, fused_out, tot_b, 15.0) < 0) return -1;
      stats.bytes_usb_d2h += tot_b;
      const size_t off_val = (size_t)M * 128ULL;
      const size_t off_lse = off_val + (size_t)M * 128ULL;
      const size_t off_rt  = off_lse + (size_t)n_lse * 16ULL;
      for (int m = 0; m < M; ++m) {
        memcpy(top32_out[m].ids,  fused_out + (size_t)m * 128ULL, 128);
        memcpy(top32_out[m].vals, fused_out + off_val + (size_t)m * 128ULL, 128);
        float lse_v = 0.0f;
        memcpy(&lse_v, fused_out + off_lse + (size_t)m * 4ULL, 4);
        top32_out[m].lse = lse_v;
      }
      if (inc_rt) {
        memcpy(z_rt_buf, fused_out + off_rt, (size_t)M * 42ULL * TOPK * 4ULL);
        have_z_rt = true;
      }
    } else {
      if (b70_batch_submit(b70, 15.0) < 0) return -1;
    }

    if (eff_z_mask != 0ULL) {
      // Sprint 33A+34A: Exact router accounting & deduplicated Tier-1 VRAM byte accounting across all Zero-USB layers!
      if (!have_z_rt) {
        size_t z_bytes = (size_t)M * 42ULL * TOPK * 4ULL;
        b70_d2h_fast(b70, d_dft_rt_log, z_rt_buf, z_bytes);
        stats.bytes_usb_d2h += z_bytes;
      }
      for (int ml = 0; ml < 42; ++ml) {
        if (((eff_z_mask >> ml) & 1ULL) == 0ULL) continue;
        int bg = ml * N_EXPERT;
        uint8_t seen[N_EXPERT] = {};
        int z_hits = 0;
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < TOPK; ++k) {
            int e = z_rt_buf[(m * 42 + ml) * TOPK + k];
            if (e < 0 || e >= N_EXPERT) continue;
            int gid = bg + e;
            bool first_s = (seen[e] == 0);
            if (seen[e] < 255) seen[e]++;
            router_tot_counts[(size_t)gid]++;
            int bsl = exp_b70_slot[(size_t)gid];
            if (bsl >= 0) {
              z_hits++;
              stats.b70_hits++;
              if (first_s) {
                stats.bytes_t1_vram += slot_total_bytes(bsl);
                if (b70_slot_ref[(size_t)bsl] < 3) b70_slot_ref[(size_t)bsl]++;
              }
            } else {
              stats.nvme_misses++;
            }
          }
        }
        {
          float l_bh = (float)z_hits / (float)(M * TOPK);
          int st = layer_b70_steps[ml];
          float al = (st < 6) ? (1.0f / (float)(st + 1)) : 0.18f;
          layer_b70_ema[ml] = (st == 0) ? l_bh : ((1.0f - al) * layer_b70_ema[ml] + al * l_bh);
          if (st < 1000) layer_b70_steps[ml] = st + 1;
        }
        for (int e = 0; e < N_EXPERT; ++e) if (seen[e] > 0) exp_freq[(size_t)(bg + e)] += std::min(2.2f, sqrtf((float)seen[e]));
      }
    }

    if (compute_logits && !use_fused_d2h) {
      if (top32_out) {
        int32_t ids_h[MAX_DEC_M * 32]; float vals_h[MAX_DEC_M * 32], lse_h[MAX_DEC_M];
        b70_d2h_fast(b70, d_tk_out_ids,  ids_h,  (size_t)M * 32 * 4);
        b70_d2h_fast(b70, d_tk_out_vals, vals_h, (size_t)M * 32 * 4);
        b70_d2h_fast(b70, d_tk_out_lse,  lse_h,  (size_t)M * 4);
        for (int m = 0; m < M; ++m) {
          memcpy(top32_out[m].ids,  ids_h  + m * 32, 32 * 4);
          memcpy(top32_out[m].vals, vals_h + m * 32, 32 * 4);
          top32_out[m].lse = lse_h[m];
        }
      }
      if (logits_out) {
        b70_d2h_fast(b70, d_logits, logits_out, (size_t)M * VOCAB * 4);
      }
    }
    if (draft_tier_mode == 0) {
      stats.ms_lmhead += now_ms() - tl0;
      stats.tokens_done += (uint64_t)M;
      freq_decay_toks += (uint64_t)M;
      if (freq_decay_toks >= 64ULL) {
        freq_decay_toks = 0;
        for (float &f : exp_freq) f *= 0.97f;
      }
      if (ghost_admit) {
        ghost_decay_toks += (uint64_t)M;
        if (ghost_decay_toks >= 512ULL) {
          ghost_decay_toks = 0;
          for (uint8_t &g : ghost_hits) g >>= 1;
        }
      }
      // Sprint 35A+35C: Fast-Converging Online Adaptive Zero-USB (locks in ~0.5s after 3 steps; ONLY 28 middle/late KDA layers!)
      if (adaptive_z_thresh > 0.0f) {
        for (int ml = 4; ml < 42; ++ml) {
          if (layers[N_DENSE_L + ml].is_dsa) continue;
          if (layer_b70_steps[ml] >= 3 && layer_b70_ema[ml] >= adaptive_z_thresh) {
            adaptive_z_mask |= (1ULL << ml);
          } else if (layer_b70_ema[ml] < adaptive_z_thresh - adaptive_z_hyst) {
            adaptive_z_mask &= ~(1ULL << ml);
          }
        }
      } else {
        adaptive_z_mask = 0ULL;
      }
      // Sprint 29A+30+34D+35C: Anti-Cannibalization Same-Layer-First Dynamic Scheduler (hidden behind MTP draft!)
      const bool allow_step_promo = (bg_filler_want || (ram_q2_mode && n_q2_experts > 0 && q2_adm_per_step > 0));
      if (eff_dec_pol > 0 && !step_promo_bcs_pending && step_promo_commits.empty() && zero_usb_z == 0 && allow_step_promo && dyn_promo && n_b70_experts > 0 && b70_has_bcs(b70)) {
        int plo = promo_zone_lo(), phi = promo_zone_end();
        if (promo.gid < 0 && phi > plo) {
          int best_gid = -1, best_rsl = -1; float best_sc = -1.0f, best_raw_f = -1.0f;
          for (int s = 0; s < lru.n_slots; ++s) {
            int g = lru.slot_key[(size_t)s];
            if (g < 0 || exp_b70_slot[(size_t)g] >= 0) continue;
            if ((int)lru.slot_hits[(size_t)s] < promo_min_hits) continue;
            float rf = exp_freq[(size_t)g];
            float sc = rf;
            if (adaptive_z_thresh > 0.0f) {
              int ml = g / N_EXPERT;
              if (ml >= 4 && !layers[N_DENSE_L + ml].is_dsa &&
                  layer_b70_ema[ml] >= 0.48f && layer_b70_ema[ml] < adaptive_z_thresh + 0.04f) {
                sc *= (1.25f + 0.60f * layer_b70_ema[ml]);
              }
            }
            if (sc > best_sc) { best_sc = sc; best_raw_f = rf; best_gid = g; best_rsl = s; }
          }
          if (best_gid >= 0) {
            int bml = best_gid / N_EXPERT;
            int l_b70_cnt[42] = {};
            for (int s = N_STAGE_B70; s < b70_active_end; ++s) {
              int og = b70_slot_gid[(size_t)s];
              if (og >= 0 && og < N_MAIN_EXP) l_b70_cnt[og / N_EXPERT]++;
            }
            // Step 1: Prefer swapping out the coldest B70-Q2 expert in the SAME layer (ZERO cross-layer cannibalization!)
            int cand_s = -1; float cand_f = 1e30f;
            for (int s = plo; s < phi; ++s) {
              int og = b70_slot_gid[(size_t)s];
              if (og < 0) { cand_s = s; cand_f = -1.0f; break; }
              if (og / N_EXPERT != bml) continue;
              float vf = exp_freq[(size_t)og] * (1.0f + 0.10f * (float)b70_slot_ref[(size_t)s]);
              if (vf < cand_f) { cand_f = vf; cand_s = s; }
            }
            // Step 2: Only if same-layer had no cold victim, scan CLOCK hand while protecting locked/Z-biased/sensitive layers!
            if (cand_s < 0 || (cand_f >= 0.0f && best_raw_f <= cand_f * promo_hyst)) {
              int span = phi - plo;
              if (b70_clock_hand < plo || b70_clock_hand >= phi) b70_clock_hand = phi - 1;
              for (int stp = 0; stp < std::min(span, 64); ++stp) {
                int s = b70_clock_hand;
                b70_clock_hand = (s > plo) ? (s - 1) : (phi - 1);
                int og = b70_slot_gid[(size_t)s];
                if (og < 0) { cand_s = s; cand_f = -1.0f; break; }
                int oml = og / N_EXPERT;
                if (adaptive_z_thresh > 0.0f) {
                  if (((adaptive_z_mask >> oml) & 1ULL) || layer_b70_ema[oml] >= adaptive_z_thresh - 0.05f) continue;
                  if (((adaptive_z_bias_mask >> oml) & 1ULL) && oml != bml && l_b70_cnt[oml] <= 84) continue;
                }
                if ((oml < 4 || layers[N_DENSE_L + oml].is_dsa) && oml != bml && l_b70_cnt[oml] <= 56) continue;
                float vf = exp_freq[(size_t)og] * (1.0f + 0.10f * (float)b70_slot_ref[(size_t)s]);
                if (vf < cand_f) { cand_f = vf; cand_s = s; }
                if (b70_slot_ref[(size_t)s] > 0) b70_slot_ref[(size_t)s]--;
              }
            }
            // Sprint 35B+35C: Enforce hysteresis on RAW frequency (zero promo thrashing -> ~40-100 true hot promos/req!)
            if (cand_s >= 0 && (cand_f < 0.0f || best_raw_f > cand_f * promo_hyst)) {
              int old_gid = b70_slot_gid[(size_t)cand_s];
              if (old_gid >= 0) {
                exp_b70_slot[(size_t)old_gid] = -1; b70_slot_gid[(size_t)cand_s] = -1;
                b70_exp_tbl_dirty = true; ubc_admit(old_gid); stats.b70_demotions++;
              }
              b70_slot_ref[(size_t)cand_s] = 0;
              // Sprint 37E: Upload scales via CCS0 k_copy (100% L3-coherent, never stale in B70 18 MiB L2/L3!)
              b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)cand_s * SC_BYTES_PER_EXP,
                                  host_scales + (size_t)best_gid * 18432ULL, SC_BYTES_PER_EXP);
              stats.bytes_usb_h2d += SC_BYTES_PER_EXP;
              promo = {best_gid, best_rsl, cand_s, 0};
            }
          }
        }
        if (promo.gid >= 0) {
          advance_promo_transfer((size_t)p6_promo_kb << 10, true, false, step_promo_bcs_pending, true, nullptr);
        }
      }
      stats.ms_total += now_ms() - t_all;
    }
    return 0;
  }

  // =========================================================================
  // Single-Pass Layer-Major BF16 Prefill (T_grp up to 98,304 tokens -> >1,000 tok/s!)
  // Processes tokens [0..n_toks-1] into slot `slot` starting at `slots[slot].pos`!
  // If `leave_final_streams_on_b70 == true`, leaves post-Layer-44 `pf_streams_bf16` intact for
  // teacher-forced logprobs OR last-token LM head!
  // =========================================================================
  int prefill_layer_major(int slot, int kv_base, const int *token_ids, int n_toks,
                          bool compute_last_logits, Top32Pkt *last_top32, bool keep_final_streams = false)
  {
    if (n_toks <= 0) return 0;
    bg_filler.pause_and_wait(true);
    finish_step_promo_bcs();
    if (slot > 0 || kv_base > 0) ensure_kda_multi_slots();
    else                         ensure_kv_cap(kv_base + slots[slot].pos + n_toks + 64);
    // Sprint 11C: Keep main USB4/BCS0 prefill thread at USER_INTERACTIVE (above M4 SME workers -> ZERO wb70 preemption!)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    double t_pf0 = now_ms();
    // Prefill owns nvme_ring for double-buffered waves -> invalidate decode circular prefetch tags!
    for (int i = 0; i < NVME_RING_SLOTS; ++i) pf_ring_gid[i] = -1;
    pf_ring_head = 0;
    if (slots[slot].pos == 0) {
      for (int ml = 0; ml < 42; ++ml) { layer_b70_ema[ml] = 0.50f; layer_b70_steps[ml] = 0; }
      adaptive_z_mask = 0ULL;
    }
    if (n_toks >= 8192 && oracle_ring) {
      // Sprint 26: Hand back 1.13 GiB decode-only oracle_ring pages during giant prefills -> 0.00 MiB swap at 93.4K!
      oracle_reset_plan();
      madvise(oracle_ring, oracle_ring_bytes, MADV_FREE);
    }
    int done = 0;

    while (done < n_toks) {
      int T = std::min(pf_t_grp_max, n_toks - done);
      bool is_last_grp = (done + T == n_toks);
      int pos0 = slots[slot].pos;
      setup_pf_workspace(T);

      // 1. Gather BF16 embeddings in C_CHUNK slices -> init pf_streams_bf16[T, 4, 4096]
      //    Use cached emb_fd (F_NOCACHE=0) so repeated token embeddings hit macOS page cache (< 20 ms for 93.4K!)
      std::vector<uint16_t> emb_c((size_t)C_CHUNK * H_DIM);
      for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
        int C = std::min(C_CHUNK, T - c0);
        for (int i = 0; i < C; ++i) {
          int tid = std::clamp(token_ids[done + c0 + i], 0, VOCAB - 1);
          read_file_exact(emb_fd, emb_c.data() + (size_t)i * H_DIM,
                          H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
        }
        b70_h2d_fast_nowait(b70, d_emb_in, emb_c.data(), (size_t)C * H_DIM * 2ULL);
        b70_batch_begin(b70);
        uint64_t dst_st = pf_streams_bf16 + (uint64_t)c0 * HC_DIM * 2ULL;
        uint64_t ai[3] = {d_emb_in, dst_st, (uint64_t)C};
        b70_batch_dispatch(b70, k_init_bf16, (uint32_t)(C * 256), 1, 1, 16, 1, 1, ai, 3, 1);
        if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
      }

      // Zero-copy Metal shared buffers for MoE prefill (eliminates 430 MiB duplicate x_q4_h / y_q4_h at 93.4K!)
      const bool use_x4 = (pf_use_x4 == 2) || (pf_use_x4 == 1 && T >= 2048);
      if (exl3m_k3_pf_ensure_cap(metal, T) != 0) { release_pf_workspace(); return -1; }
      std::vector<int32_t>  top_id_h((size_t)T * TOPK + 64ULL);
      std::vector<float>    top_w_h((size_t)T * TOPK + 64ULL);

      // Zero-overhead phase wall-clock profiler (printed once per giant prefill T >= 16384!)
      double pp_attn = 0, pp_d2h_top = 0, pp_bucket = 0, pp_d2h_q4 = 0, pp_pfbeg = 0;
      double pp_ramsub = 0, pp_b70hot = 0, pp_w0j = 0, pp_wsubm = 0, pp_wb70 = 0;
      double pp_wnvmej = 0, pp_wn_m = 0, pp_wn_a = 0, pp_wn_io = 0, pp_endw = 0, pp_ew_m = 0, pp_ew_a = 0, pp_ew_pk = 0, pp_ew_cp = 0, pp_h2dq4 = 0, pp_post = 0;
      uint64_t pp_touch_sum = 0, pp_touch_den = 0;

      // Sprint 11C: Cross-layer BCS0-overlapped h2dq4 state (overlaps Layer l's cold q4 H2D inside Layer l+1's b70_attn!)
      constexpr int H2D_GRP = 8192;
      struct PendingPostH2D {
        bool active = false;
        int  nt = 0;
        int  n_groups = 0;
        std::vector<int> grp_off;
        uint8_t *q4_src = nullptr;
        uint64_t idx_va = 0;
        uint32_t grp_bcs_seq = 0u;
        bool pack_cb0_pend = false;
        bool pack_cb1_pend = false;
        std::vector<uint32_t> h_tidx_bg;
        std::thread pack_bg_thr;
        std::atomic<bool> g1_ready{true};
        bool cpu_pack_active = false;
        ~PendingPostH2D() { if (pack_bg_thr.joinable()) pack_bg_thr.join(); }
      } pend_h2d;

      // 2. Layer-Major Loop (l = 0..44)
      for (int l = 0; l < N_LAYERS; ++l) {
        const LayerVA &L = layers[l];

        // 2a. Attention Sublayer (in C_CHUNK = 1024 slices on B70)
        // Sprint 8C: When L.is_moe && use_x4 && pf_overlap_d2h && T > C_CHUNK, drain chunk (c0-1)'s
        // 5x <=512 KiB pf_q4 D2H slices IN PARALLEL with chunk c0's 5 GPU sub-batches via b70_d2h_fast_and_submit_bb!
        double ta0 = now_ms();
        struct D2HSlice { uint64_t src_va; uint8_t *dst; size_t len; };
        std::deque<D2HSlice> d2h_q;
        const bool do_ov_d2h = (L.is_moe && use_x4 && pf_overlap_d2h && T > C_CHUNK);
        const bool do_bcs_d2h = (do_ov_d2h && pf_bcs_d2h && b70_has_bcs(b70) != 0);
        const bool defer_shared = (L.is_moe && T >= 2048 && use_vnni_gemm && use_shared_whole_t &&
                                   !(do_ov_d2h && !do_bcs_d2h) &&
                                   e_deq_vnni[L.mlp_gate.bits] && e_deq_vnni[L.mlp_up.bits] &&
                                   e_deq_vnni[L.mlp_down.bits] && e_gemm_vnni);
        const bool prof_this_l = (prof_attn >= 2 && T >= 16384 && (l == 0 || l == 3 || l == 4));
        const bool prof_wall_l = (prof_attn >= 1 && T >= 16384 && (l == 1 || l == 5 || l == 7));
        double pa_mhc1 = 0, pa_mhc2 = 0, pa_mlp = 0, pa_rt = 0, pa_d2h = 0, pa_h2d = 0, pa_unp = 0, pa_sub = 0, pa_pkw = 0;
        if (prof_this_l) {
          prof_sub_active = true;
          pa_kda_qkv = pa_kda_fgb = pa_kda_del = pa_kda_op = 0;
          pa_dsa_qkv = pa_dsa_idx = pa_dsa_mla = pa_dsa_op = 0;
        }
        // Sprint 13B + 16: Pre-dequantize & fold (suh*H128, H128*svh) KDA/DSA EXL3 projections ONCE into pf_vnni_cache!
        if (pf_vnni_cache != 0) {
          const bool can_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir && e_gemm_vnni_dir16);
          b70_batch_begin(b70);
          auto emit_pd = [&](const Exl3MatVA &W, uint64_t dst_va, int fl) {
            int tot_nt = W.N_dim / 16;
            int tk_blks = ((W.K_dim / 16) + 3) / 4;
            uint64_t adq[6] = {W.trellis, dst_va, (uint64_t)W.K_dim, (uint64_t)W.N_dim, 0ULL, (uint64_t)tot_nt};
            b70_batch_dispatch(b70, e_deq_vnni[W.bits], (uint32_t)(tot_nt * tk_blks), 1, 1, 1, 1, 1, adq, 6, fl);
          };
          auto emit_fn = [&](const Exl3MatVA &W, uint64_t dst_va, int fl) {
            uint64_t a[4] = {dst_va, W.svh, (uint64_t)W.K_dim, (uint64_t)W.N_dim};
            b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((W.N_dim / 128) * (W.K_dim / 16)), 1, 1, 1, 1, 1, a, 4, fl);
          };
          auto emit_fk = [&](const Exl3MatVA &W, uint64_t dst_va, int fl) {
            uint64_t a[4] = {dst_va, W.suh, (uint64_t)W.K_dim, (uint64_t)W.N_dim};
            b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((W.N_dim / 16) * (W.K_dim / 128)), 1, 1, 1, 1, 1, a, 4, fl);
          };
          if (!L.is_dsa) {
            emit_pd(L.kda.qkv_proj, pf_vnni_cache, 0);
            emit_pd(L.kda.o_proj,   pf_vnni_cache + (192ULL << 20), 1);
            if (can_dir) {
              emit_fn(L.kda.qkv_proj, pf_vnni_cache, 0);
              emit_fn(L.kda.o_proj,   pf_vnni_cache + (192ULL << 20), 1);
              emit_fk(L.kda.qkv_proj, pf_vnni_cache, 0);
              emit_fk(L.kda.o_proj,   pf_vnni_cache + (192ULL << 20), 1);
            }
          } else {
            emit_pd(L.dsa.q_a,    pf_vnni_cache + (0ULL  << 20), 0);
            emit_pd(L.dsa.q_b,    pf_vnni_cache + (12ULL << 20), 0);
            emit_pd(L.dsa.kv_a,   pf_vnni_cache + (60ULL << 20), 0);
            emit_pd(L.dsa.wq_b,   pf_vnni_cache + (64ULL << 20), 0);
            emit_pd(L.dsa.o_proj, pf_vnni_cache + (76ULL << 20), 1);
            if (can_dir) {
              emit_fn(L.dsa.q_a,    pf_vnni_cache + (0ULL  << 20), 0);
              emit_fn(L.dsa.q_b,    pf_vnni_cache + (12ULL << 20), 0);
              emit_fn(L.dsa.kv_a,   pf_vnni_cache + (60ULL << 20), 0);
              emit_fn(L.dsa.wq_b,   pf_vnni_cache + (64ULL << 20), 0);
              emit_fn(L.dsa.o_proj, pf_vnni_cache + (76ULL << 20), 1);
              emit_fk(L.dsa.q_a,    pf_vnni_cache + (0ULL  << 20), 0);
              emit_fk(L.dsa.q_b,    pf_vnni_cache + (12ULL << 20), 0);
              emit_fk(L.dsa.kv_a,   pf_vnni_cache + (60ULL << 20), 0);
              emit_fk(L.dsa.wq_b,   pf_vnni_cache + (64ULL << 20), 0);
              emit_fk(L.dsa.o_proj, pf_vnni_cache + (76ULL << 20), 1);
            }
          }
          if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
        }
        struct BcsD2hChunk { size_t off, len; uint32_t ccs_seq; int rows; };
        std::deque<BcsD2hChunk> bcs_d2h_q;
        int d2h_done_rows = 0;
        int unpacked_rows = 0;
        const int bcs_d2h_coal = pf_bcs_d2h_coal;
        const int bcs_d2h_lead = pf_bcs_d2h_lead;
        bool amx_begin_deferred = false;
        bool metal_zero_deferred = false;
        if (do_ov_d2h) {
          // Sprint 9C + 18G: Defer Metal zero_y + CPU AMX zero until CPU pack_bg_thr finishes reading pf_y & y_out_bf16!
          if (pend_h2d.cpu_pack_active) {
            metal_zero_deferred = true;
            if (T >= 4096 && pf_amx_pct > 0) amx_begin_deferred = true;
          } else {
            exl3m_k3_pf_zero_y_async(metal, T);
            if (T >= 4096 && pf_amx_pct > 0) {
              if (pend_h2d.pack_cb0_pend || pend_h2d.pack_cb1_pend) amx_begin_deferred = true;
              else amx_pf.begin_layer_async(T);
            }
          }
        }
        uint8_t *q4_host_base = do_ov_d2h ? (uint8_t *)exl3m_k3_pf_q4_ptr(metal) : nullptr;
        auto submit_sub = [&]() -> int {
          if (d2h_q.empty()) return b70_batch_submit_async(b70);
          int sl = 0;
          uint64_t bb_va = b70_batch_stage_async(b70, &sl);
          if (!bb_va) return -1;
          D2HSlice s = d2h_q.front();
          d2h_q.pop_front();
          return b70_d2h_fast_and_submit_bb(b70, s.src_va, s.dst, s.len, bb_va, sl);
        };

        struct SplitCtx {
          Glm53Engine *self;
          std::deque<D2HSlice> *q;
          int err;
        } sctx{this, &d2h_q, 0};
        auto do_split_cb = [](void *ud) -> int {
          auto *sc = (SplitCtx *)ud;
          int rc = 0;
          if (sc->q->empty()) {
            rc = b70_batch_submit_async(sc->self->b70);
          } else {
            int sl = 0;
            uint64_t bb_va = b70_batch_stage_async(sc->self->b70, &sl);
            if (!bb_va) { sc->err = -1; return -1; }
            D2HSlice s = sc->q->front();
            sc->q->pop_front();
            rc = b70_d2h_fast_and_submit_bb(sc->self->b70, s.src_va, s.dst, s.len, bb_va, sl);
          }
          if (rc != 0) { sc->err = rc; return rc; }
          b70_batch_begin(sc->self->b70);
          return 0;
        };

        const bool defer_dense_mlp = (!L.is_moe && pf_vnni_cache != 0 && use_vnni_gemm &&
                                      e_deq_vnni[L.mlp_gate.bits] && e_gemm_vnni);
        const int mhc_step = (T >= 16384 && pf_mhc_sub < C_CHUNK) ? pf_mhc_sub : C_CHUNK;
        const bool defer_mhc_post = (mhc_step < C_CHUNK);
        const int raw_fuse = (prof_this_l || (do_ov_d2h && !do_bcs_d2h)) ? 1
            : (!L.is_moe ? 4 : (L.is_dsa ? (pf_mla_s >= 64 ? pf_dsa_fuse : std::min(2, pf_dsa_fuse)) : pf_kda_fuse));
        const int eff_fuse = (raw_fuse >= 4) ? 4 : ((raw_fuse >= 2) ? 2 : 1);
        const int h2d_trig = (eff_fuse == 4) ? 3 : 1;
        bool attn_batch_open = false;
        int  fused_c0 = 0, fused_rows = 0, fused_cnt = 0;
        int  queued_d2h_rows = 0;
        if (do_bcs_d2h) b70_set_force_bcs_stage(b70, 1);
        for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
          int C = std::min(C_CHUNK, T - c0);
          const bool is_last_chunk = (c0 + C >= T);
          const bool next_is_last_chunk = (!is_last_chunk && (c0 + 2 * C_CHUNK >= T));
          const int k_in_g_cur = (c0 % H2D_GRP) / C_CHUNK;
          const bool is_flush_chunk = is_last_chunk || (do_bcs_d2h && next_is_last_chunk) ||
              (fused_cnt + 1 >= eff_fuse) || (((k_in_g_cur + 1) % eff_fuse) == 0);
          const bool split5 = (do_ov_d2h && !do_bcs_d2h && !d2h_q.empty());
          int (*cb_fn)(void *) = split5 ? +do_split_cb : nullptr;
          if (!attn_batch_open) {
            b70_batch_begin(b70);
            attn_batch_open = true;
            fused_c0 = c0;
            fused_rows = 0;
            fused_cnt = 0;
          }
          fused_rows += C;
          fused_cnt++;
          // Sprint 11C + 18G + 18R: Fuse Layer (l-1) cold q4 unpack directly into chunk c0's main batch!
          // Eliminates 504 tiny <=512B standalone batches (and slow b70_vwrite fallback!) across 42 MoE layers.
          if (pend_h2d.active && (c0 % H2D_GRP) == 0) {
            int g = c0 / H2D_GRP;
            int off_g = pend_h2d.grp_off[(size_t)g];
            int len_g = pend_h2d.grp_off[(size_t)(g + 1)] - off_g;
            int c_span = std::min(H2D_GRP, T - c0);
            if (pend_h2d.grp_bcs_seq != 0u) {
              b70_batch_wait_bcs(b70, pend_h2d.grp_bcs_seq);
              pend_h2d.grp_bcs_seq = 0u;
            }
            if (len_g > 0) {
              uint64_t au[4] = {pf_q4 + (uint64_t)c0 * XPORT4_BYTES,
                                pend_h2d.idx_va + (uint64_t)off_g * 4ULL, pf_y_acc, (uint64_t)len_g};
              b70_batch_dispatch(b70, k_x4_unpack_idx, (uint32_t)(len_g * 128), 1, 1, 16, 1, 1, au, 4, 1);
            }
            if (!defer_mhc_post) {
              uint64_t ap[8] = {pf_streams_bf16, pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL, d_y_tmp,
                                pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                                pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                                (uint64_t)c0, (uint64_t)c_span, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(c_span * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            }
          }
          // Fat Batch 1: L2-pinned mHC (optional Layer l-1 FFN post + Layer l attn pre) + (KDA qkv_proj OR DSA q_a..wq_b!)
          double t_pa = prof_this_l ? now_ms() : 0.0;
          for (int s0 = 0; s0 < C; s0 += mhc_step) {
            int sc = std::min(mhc_step, C - s0);
            if (pend_h2d.active && defer_mhc_post) {
              uint64_t ap[8] = {pf_streams_bf16, pf_y_acc + (uint64_t)(c0 + s0) * H_DIM * 4ULL, d_y_tmp,
                                pf_mhc_post + (uint64_t)(c0 + s0) * 4ULL * 4ULL,
                                pf_mhc_comb + (uint64_t)(c0 + s0) * 16ULL * 4ULL,
                                (uint64_t)(c0 + s0), (uint64_t)sc, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(sc * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            }
            emit_mhc_pre_bf16(L.hc_attn, L.input_ln,
                              d_mhc_pre  + (uint64_t)s0 * 4ULL * 4ULL,
                              d_mhc_post + (uint64_t)s0 * 4ULL * 4ULL,
                              d_mhc_comb + (uint64_t)s0 * 16ULL * 4ULL,
                              d_x_norm   + (uint64_t)s0 * H_DIM * 2ULL,
                              c0 + s0, sc);
          }
          if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mhc1 += now_ms() - t_pa; b70_batch_begin(b70); }
          // Fat Batches 1 -> 2 -> 3 inside emit_kda_attn / emit_dsa_attn (each >= 4.1 ms >> 2.0 ms D2H!)
          if (!L.is_dsa) {
            emit_kda_attn(L, d_x_norm, d_y_tmp, C, true, slot, 0, false, cb_fn, &sctx,
                          pf_vnni_cache, pf_vnni_cache ? (pf_vnni_cache + (192ULL << 20)) : 0ULL);
          } else {
            emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, C, true, slot, pos0 + c0, kv_base,
                          nullptr, nullptr, nullptr, 0, 0, cb_fn, &sctx, false, pf_vnni_cache);
          }
          if (sctx.err != 0) { release_pf_workspace(); return -1; }
          if (split5) {
            if (submit_sub() != 0) { release_pf_workspace(); return -1; }
            b70_batch_begin(b70);
          }
          // Fat Batch 4: L2-pinned mHC attn post + mHC FFN pre + Shared Expert!
          if (prof_this_l) t_pa = now_ms();
          {
            const bool save_ffn_pf = (L.is_moe || defer_dense_mlp);
            for (int s0 = 0; s0 < C; s0 += mhc_step) {
              int sc = std::min(mhc_step, C - s0);
              uint64_t ap[8] = {pf_streams_bf16, d_y_tmp + (uint64_t)s0 * H_DIM * 4ULL, d_y_tmp,
                                d_mhc_post + (uint64_t)s0 * 4ULL * 4ULL,
                                d_mhc_comb + (uint64_t)s0 * 16ULL * 4ULL,
                                (uint64_t)(c0 + s0), (uint64_t)sc, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(sc * 64), 1, 1, 16, 1, 1, ap, 8, 1);
              uint64_t dst_pre  = save_ffn_pf ? (pf_mhc_pre  + (uint64_t)(c0 + s0) * 4ULL * 4ULL)  : (d_mhc_pre  + (uint64_t)s0 * 4ULL * 4ULL);
              uint64_t dst_post = save_ffn_pf ? (pf_mhc_post + (uint64_t)(c0 + s0) * 4ULL * 4ULL)  : (d_mhc_post + (uint64_t)s0 * 4ULL * 4ULL);
              uint64_t dst_comb = save_ffn_pf ? (pf_mhc_comb + (uint64_t)(c0 + s0) * 16ULL * 4ULL) : (d_mhc_comb + (uint64_t)s0 * 16ULL * 4ULL);
              uint64_t dst_xn   = save_ffn_pf ? (pf_x_norm   + (uint64_t)(c0 + s0) * H_DIM * 2ULL) : (d_x_norm   + (uint64_t)s0 * H_DIM * 2ULL);
              emit_mhc_pre_bf16(L.hc_ffn, L.post_ln, dst_pre, dst_post, dst_comb, dst_xn, c0 + s0, sc);
            }
          }
          if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mhc2 += now_ms() - t_pa; t_pa = now_ms(); b70_batch_begin(b70); }

          if (!L.is_moe) {
            if (!defer_dense_mlp) {
              emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C, d_qkv_raw, 96ULL << 20);
              uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                (uint64_t)c0, (uint64_t)C, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            }
            if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mlp += now_ms() - t_pa; attn_batch_open = false; }
            else if (is_flush_chunk) {
              if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
              attn_batch_open = false;
            }
          } else {
            uint64_t xn_c = pf_x_norm + (uint64_t)c0 * H_DIM * 2ULL;
            uint64_t ya_c = pf_y_acc  + (uint64_t)c0 * H_DIM * 4ULL;
            // Shared expert: either inline per chunk OR deferred to Sprint 13A Whole-T VNNI || BCS0!
            if (!defer_shared) {
              emit_exl3_swiglu_mlp(xn_c, L.mlp_gate, L.mlp_up, L.mlp_down, ya_c, C, d_qkv_raw, 96ULL << 20);
            }
            if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mlp += now_ms() - t_pa; t_pa = now_ms(); b70_batch_begin(b70); }
            if (split5) {
              if (submit_sub() != 0) { release_pf_workspace(); return -1; }
              b70_batch_begin(b70);
            }
            // Fat Batch 5: Router top-8 + xport4 pack (1.54 ms > 0.95 ms for 262 KiB tail slice!)
            emit_f16_gemm(L.router_w, xn_c, d_rt_logits, C, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
            uint64_t art[5] = {d_rt_logits, L.router_b,
                               pf_top_id + (uint64_t)c0 * TOPK * 4ULL,
                               pf_top_w  + (uint64_t)c0 * TOPK * 4ULL, (uint64_t)C};
            b70_batch_dispatch(b70, k_router, (uint32_t)C, 1, 1, 16, 1, 1, art, 5, 1);
            if (use_x4) {
              uint64_t ax4[3] = {xn_c, pf_q4 + (uint64_t)c0 * XPORT4_BYTES, (uint64_t)C};
              b70_batch_dispatch(b70, k_x4_pack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, ax4, 3, is_flush_chunk ? 0 : 1);
            }
            if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_rt += now_ms() - t_pa; t_pa = now_ms(); b70_batch_begin(b70); }
            if (do_bcs_d2h) {
              if (!is_flush_chunk) continue;
              double ts0 = prof_wall_l ? now_ms() : 0.0;
              if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
              attn_batch_open = false;
              if (prof_wall_l) pa_sub += now_ms() - ts0;
              uint32_t cur_seq = b70_ccs_seq(b70);
              bcs_d2h_q.push_back({(size_t)fused_c0 * XPORT4_BYTES, (size_t)fused_rows * XPORT4_BYTES, cur_seq, fused_rows});
              queued_d2h_rows += fused_rows;
              // Sprint 11C + 18P + 18R: Coalesced 1-call-per-group BCS0 H2D (~6.6-10 MB @ 750 MB/s!) at first submit in Group g
              if (pend_h2d.active) {
                int g = c0 / H2D_GRP;
                int k_in_g = (c0 % H2D_GRP) / C_CHUNK;
                double tpw0 = prof_wall_l ? now_ms() : 0.0;
                if (g == 0 && k_in_g == h2d_trig) {
                  if (pend_h2d.cpu_pack_active) {
                    while (!pend_h2d.g1_ready.load(std::memory_order_acquire)) std::this_thread::yield();
                  } else if (pend_h2d.pack_cb0_pend) {
                    exl3m_k3_pf_wait_pack_slice(metal, 0, pend_h2d.pack_cb1_pend ? 0 : 1, &stats.ms_metal_gpu);
                    pend_h2d.pack_cb0_pend = false;
                    if (!pend_h2d.pack_cb1_pend && amx_begin_deferred) {
                      amx_pf.begin_layer_async(T);
                      amx_begin_deferred = false;
                    }
                  }
                }
                if (g == 1 && (k_in_g == (eff_fuse - 1) || is_last_chunk)) {
                  if (pend_h2d.cpu_pack_active) {
                    if (pend_h2d.pack_bg_thr.joinable()) pend_h2d.pack_bg_thr.join();
                    pend_h2d.cpu_pack_active = false;
                    if (metal_zero_deferred) {
                      exl3m_k3_pf_zero_y_async(metal, T);
                      metal_zero_deferred = false;
                    }
                    if (amx_begin_deferred) {
                      amx_pf.begin_layer_async(T);
                      amx_begin_deferred = false;
                    }
                  } else if (pend_h2d.pack_cb1_pend) {
                    exl3m_k3_pf_wait_pack_slice(metal, 1, 1, &stats.ms_metal_gpu);
                    pend_h2d.pack_cb1_pend = false;
                    if (amx_begin_deferred) {
                      amx_pf.begin_layer_async(T);
                      amx_begin_deferred = false;
                    }
                  }
                }
                if (prof_wall_l) pa_pkw += now_ms() - tpw0;
                if (g + 1 < pend_h2d.n_groups && k_in_g == h2d_trig) {
                  int off_n = pend_h2d.grp_off[(size_t)(g + 1)];
                  int len_n = pend_h2d.grp_off[(size_t)(g + 2)] - off_n;
                  if (len_n > 0) {
                    uint32_t bseq = 0u;
                    double th0 = prof_wall_l ? now_ms() : 0.0;
                    if (b70_bcs_h2d_nowait(
                            b70,
                            pf_q4 + (uint64_t)((g + 1) * H2D_GRP) * XPORT4_BYTES,
                            pend_h2d.q4_src + (size_t)off_n * XPORT4_BYTES,
                            (size_t)len_n * XPORT4_BYTES,
                            0u, 1, &bseq) != 0) { release_pf_workspace(); return -1; }
                    if (prof_wall_l) pa_h2d += now_ms() - th0;
                    pend_h2d.grp_bcs_seq = bseq;
                  }
                }
              }
              // Sprint 18P + 18R: Flush coalesced 9.0 MiB (4 chunks) BCS0 D2H while keeping >= 4 chunks queued in CCS0!
              auto flush_d2h_n = [&](size_t nf) -> int {
                size_t f_off = bcs_d2h_q.front().off;
                size_t f_len = 0;
                uint32_t f_seq = 0u;
                int f_rows = 0;
                for (size_t fi = 0; fi < nf; ++fi) {
                  f_len += bcs_d2h_q.front().len;
                  f_seq = bcs_d2h_q.front().ccs_seq;
                  f_rows += bcs_d2h_q.front().rows;
                  bcs_d2h_q.pop_front();
                }
                queued_d2h_rows -= f_rows;
                double td0 = prof_wall_l ? now_ms() : 0.0;
                if (b70_bcs_d2h(b70, pf_q4 + f_off, q4_host_base + f_off, f_len, f_seq) != 0) return -1;
                if (prof_wall_l) pa_d2h += now_ms() - td0;
                d2h_done_rows += f_rows;
                if (d2h_done_rows - unpacked_rows >= 8192) {
                  double tu0_u = prof_wall_l ? now_ms() : 0.0;
                  exl3m_k3_pf_unpack_q4_slice(metal, unpacked_rows, d2h_done_rows - unpacked_rows);
                  if (prof_wall_l) pa_unp += now_ms() - tu0_u;
                  unpacked_rows = d2h_done_rows;
                }
                return 0;
              };
              while (!bcs_d2h_q.empty() && queued_d2h_rows >= (bcs_d2h_coal + bcs_d2h_lead) * C_CHUNK) {
                size_t nf = 0;
                int acc_r = 0;
                while (nf < bcs_d2h_q.size() && acc_r < bcs_d2h_coal * C_CHUNK) {
                  acc_r += bcs_d2h_q[nf].rows;
                  nf++;
                }
                if (flush_d2h_n(nf) != 0) { release_pf_workspace(); return -1; }
              }
              // Leave only 1 tail chunk (253..1024 rows) for d2h_q4 || wave0_reader so d2h_q4 stays <=0.13s!
              if (is_last_chunk && bcs_d2h_q.size() > 1) {
                if (flush_d2h_n(bcs_d2h_q.size() - 1) != 0) { release_pf_workspace(); return -1; }
              }
            } else {
              if (submit_sub() != 0) { release_pf_workspace(); return -1; }
              attn_batch_open = false;
              if (do_ov_d2h) {
                if (d2h_q.empty() && c0 - unpacked_rows >= 8192) {
                  exl3m_k3_pf_unpack_q4_slice(metal, unpacked_rows, c0 - unpacked_rows);
                  unpacked_rows = c0;
                }
                size_t base_off = (size_t)c0 * XPORT4_BYTES;
                size_t tot_b    = (size_t)C  * XPORT4_BYTES;
                for (size_t off = 0; off < tot_b; off += 524288ULL) {
                  size_t slen = std::min<size_t>(524288ULL, tot_b - off);
                  d2h_q.push_back({pf_q4 + base_off + off, q4_host_base + base_off + off, slen});
                }
              }
            }
          }
        }
        if (do_bcs_d2h) b70_set_force_bcs_stage(b70, 0);
        // Sprint 14C Pass B: L0..L2 Dense MLP dequanted ONCE into 288 MiB pf_vnni_cache (eliminates 91x K=4 dequant!)
        if (defer_dense_mlp) {
          double t_dmlp = prof_this_l ? now_ms() : 0.0;
          b70_batch_begin(b70);
          auto emit_dpd = [&](const Exl3MatVA &W, uint64_t dst_va, int fl) {
            int tot_nt = W.N_dim / 16;
            int tk_blks = ((W.K_dim / 16) + 3) / 4;
            uint64_t adq[6] = {W.trellis, dst_va, (uint64_t)W.K_dim, (uint64_t)W.N_dim, 0ULL, (uint64_t)tot_nt};
            b70_batch_dispatch(b70, e_deq_vnni[W.bits], (uint32_t)(tot_nt * tk_blks), 1, 1, 1, 1, 1, adq, 6, fl);
          };
          const uint64_t pv_g = pf_vnni_cache;
          const uint64_t pv_u = pf_vnni_cache + (96ULL << 20);
          const uint64_t pv_d = pf_vnni_cache + (192ULL << 20);
          emit_dpd(L.mlp_gate, pv_g, 0);
          emit_dpd(L.mlp_up,   pv_u, 0);
          emit_dpd(L.mlp_down, pv_d, 1);
          if (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir) {
            uint64_t fg[4] = {pv_g, L.mlp_gate.suh, (uint64_t)L.mlp_gate.K_dim, (uint64_t)L.mlp_gate.N_dim};
            uint64_t fu[4] = {pv_u, L.mlp_up.suh,   (uint64_t)L.mlp_up.K_dim,   (uint64_t)L.mlp_up.N_dim};
            uint64_t fd[4] = {pv_d, L.mlp_down.svh, (uint64_t)L.mlp_down.K_dim, (uint64_t)L.mlp_down.N_dim};
            b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((L.mlp_gate.N_dim / 16) * (L.mlp_gate.K_dim / 128)), 1, 1, 1, 1, 1, fg, 4, 0);
            b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((L.mlp_up.N_dim   / 16) * (L.mlp_up.K_dim   / 128)), 1, 1, 1, 1, 1, fu, 4, 0);
            b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((L.mlp_down.N_dim / 128) * (L.mlp_down.K_dim / 16)), 1, 1, 1, 1, 1, fd, 4, 1);
          }
          if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
          int in_b = 0;
          for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
            int C = std::min(C_CHUNK, T - c0);
            if (in_b == 0) b70_batch_begin(b70);
            uint64_t xn_c = pf_x_norm + (uint64_t)c0 * H_DIM * 2ULL;
            emit_exl3_swiglu_mlp(xn_c, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C, 0, 0, pv_g, pv_u, pv_d);
            uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp,
                              pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                              pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                              (uint64_t)c0, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            if (++in_b >= 4 || c0 + C >= T) {
              in_b = 0;
              if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
            }
          }
          if (prof_this_l) {
            b70_batch_wait(b70, 60.0);
            pa_mlp += now_ms() - t_dmlp;
          }
        }
        double ta_dt = now_ms() - ta0;
        if (prof_this_l) {
          prof_sub_active = false;
          if (!L.is_dsa) {
            fprintf(stderr, "glm53: ATTN_PROF L%d(KDA%s) tot=%.0fms | mhc1=%.0f qkv=%.0f fgb=%.0f del=%.0f op=%.0f mhc2=%.0f mlp=%.0f rt=%.0f\n",
                    l, L.is_moe ? "+MoE" : "+Dense", ta_dt, pa_mhc1, pa_kda_qkv, pa_kda_fgb, pa_kda_del, pa_kda_op, pa_mhc2, pa_mlp, pa_rt);
          } else {
            fprintf(stderr, "glm53: ATTN_PROF L%d(DSA) tot=%.0fms | mhc1=%.0f qkv=%.0f idx=%.0f mla=%.0f op=%.0f mhc2=%.0f mlp=%.0f rt=%.0f\n",
                    l, ta_dt, pa_mhc1, pa_dsa_qkv, pa_dsa_idx, pa_dsa_mla, pa_dsa_op, pa_mhc2, pa_mlp, pa_rt);
          }
        }
        if (prof_wall_l) {
          fprintf(stderr, "glm53: ATTN_WALL L%d(%s%s) tot=%.0fms | bcs_d2h=%.0f bcs_h2d=%.0f sub=%.0f pkw=%.0f unp=%.0f (0-sync true wall!)\n",
                  l, L.is_dsa ? "DSA" : "KDA", L.is_moe ? "+MoE" : "+Dense", ta_dt, pa_d2h, pa_h2d, pa_sub, pa_pkw, pa_unp);
        }
        stats.ms_b70_attn += ta_dt;
        pp_attn += ta_dt;
        if (pend_h2d.pack_bg_thr.joinable()) {
          pend_h2d.pack_bg_thr.join();
          pend_h2d.cpu_pack_active = false;
        }
        if (metal_zero_deferred) {
          exl3m_k3_pf_zero_y_async(metal, T);
          metal_zero_deferred = false;
        }
        if (pend_h2d.pack_cb0_pend) {
          exl3m_k3_pf_wait_pack_slice(metal, 0, pend_h2d.pack_cb1_pend ? 0 : 1, &stats.ms_metal_gpu);
          pend_h2d.pack_cb0_pend = false;
        }
        if (pend_h2d.pack_cb1_pend) {
          exl3m_k3_pf_wait_pack_slice(metal, 1, 1, &stats.ms_metal_gpu);
          pend_h2d.pack_cb1_pend = false;
        }
        if (amx_begin_deferred) {
          amx_pf.begin_layer_async(T);
          amx_begin_deferred = false;
        }
        pend_h2d.active = false;
        if (!L.is_moe) continue;

        // 2b. MoE Routing & 4-Engine Overlapped Execution!
        double tu0 = now_ms();
        if (do_bcs_d2h) {
          size_t top_b256 = ((size_t)T * TOPK * 4ULL + 255ULL) & ~255ULL;
          uint32_t end_ccs = b70_ccs_seq(b70);
          b70_bcs_d2h(b70, pf_top_id, top_id_h.data(), top_b256, end_ccs);
          b70_bcs_d2h(b70, pf_top_w,  top_w_h.data(),  top_b256, 0u);
        } else {
          b70_d2h_fast(b70, pf_top_id, top_id_h.data(), (size_t)T * TOPK * 4);
          b70_d2h_fast(b70, pf_top_w,  top_w_h.data(),  (size_t)T * TOPK * 4);
        }
        double d_top = now_ms() - tu0;
        stats.ms_usb += d_top;
        pp_d2h_top += d_top;

        double tbk0 = now_ms();
        // Bucket tokens per expert e in 0..287 (pre-reserved to avoid realloc churn at 93.4K!)
        std::vector<std::pair<uint32_t, float>> exp_pairs[N_EXPERT];
        const size_t est_p = ((size_t)T * TOPK) / N_EXPERT + 32ULL;
        for (int e = 0; e < N_EXPERT; ++e) exp_pairs[e].reserve(est_p);
        for (int t = 0; t < T; ++t) {
          for (int k = 0; k < TOPK; ++k) {
            int e = top_id_h[(size_t)t * TOPK + k];
            float w = top_w_h[(size_t)t * TOPK + k];
            exp_pairs[e].push_back({(uint32_t)t, w});
          }
        }

        const int base_gid = L.moe_idx * N_EXPERT;
        std::vector<int> b70_hot_e, ram_hit_e, nvme_cold_e;
        for (int e = 0; e < N_EXPERT; ++e) {
          if (exp_pairs[e].empty()) continue;
          int gid = base_gid + e;
          router_tot_counts[(size_t)gid] += exp_pairs[e].size();
          exp_freq[(size_t)gid] += std::min(2.5f, 0.25f * sqrtf((float)exp_pairs[e].size()));
          if (exp_b70_slot[(size_t)gid] >= 0 && exp_b70_slot[(size_t)gid] < b70_k3_end) {
            b70_hot_e.push_back(e);
            stats.b70_hits += exp_pairs[e].size();
          } else if (!ram_q2_mode && lru.contains(gid) >= 0) {
            ram_hit_e.push_back(e);
            stats.ram_hits += exp_pairs[e].size();
          } else {
            nvme_cold_e.push_back(e);
            stats.nvme_misses += exp_pairs[e].size();
          }
        }
        auto sort_desc = [&](std::vector<int> &v) {
          std::sort(v.begin(), v.end(), [&](int a, int b) { return exp_pairs[a].size() > exp_pairs[b].size(); });
        };
        sort_desc(ram_hit_e);
        sort_desc(nvme_cold_e);

        constexpr int N_BANKS = 4;                 // Sprint 18H: 4-bank NVMe ring (4 x 16 = 64 slots -> optimal 14 full waves, 0 Metal/AMX wait!)
        constexpr int HALF = NVME_RING_SLOTS / N_BANKS; // 16 slots per bank (full nb=6..7 B70 waves + best SSD sort!)
        bool pf_use_cached_fd = (decode_cache != 0 && T <= short_pf_cache_max);

        // Sprint 11D: Joint Analytic Heavy-RAM + Heavy-Cold 3-Engine Wave Scheduler!
        //   Heaviest RAM SLRU experts (R=3K..12K) get 5-10x higher payoff per USB4 byte than light cold experts,
        //   AND their BCS0 upload overlaps 100% with wave0 NVMe read (zero extra NVMe IO, zero extra RAM/VRAM!).
        int n_cold = (int)nvme_cold_e.size();
        int n_ram_h = (int)ram_hit_e.size();
        int n_waves = (n_cold + HALF - 1) / HALF;
        std::vector<std::vector<int>> wave_b70((size_t)n_waves), wave_m4((size_t)n_waves);
        std::vector<int> ram_b70_e, ram_m4_e;
        if (n_cold > 0 || n_ram_h > 0) {
          size_t r_hot = 0;
          for (int e : b70_hot_e) r_hot += exp_pairs[e].size();
          std::vector<size_t> pref_ram((size_t)n_ram_h + 1, 0);
          for (int i = 0; i < n_ram_h; ++i) pref_ram[(size_t)i + 1] = pref_ram[(size_t)i] + exp_pairs[ram_hit_e[(size_t)i]].size();
          size_t tot_ram_r = pref_ram[(size_t)n_ram_h];
          std::vector<size_t> pref_r((size_t)n_cold + 1, 0);
          for (int i = 0; i < n_cold; ++i) pref_r[(size_t)i + 1] = pref_r[(size_t)i] + exp_pairs[nvme_cold_e[(size_t)i]].size();
          size_t tot_cold_r = pref_r[(size_t)n_cold];

          const bool use_bcs_sched = (b70_has_bcs(b70) != 0);
          const int max_b70_w = use_bcs_sched ? N_STAGE_BANK : N_STAGE_B70;
          const int full_w_cap = (use_bcs_sched && pf_wave_b70_cap > 0) ? std::min(max_b70_w, pf_wave_b70_cap) : max_b70_w;
          bool want_skip_w0 = (!use_bcs_sched && n_waves >= 2 && (int)b70_hot_e.size() >= 8 && T >= pf_b70_min_t);
          int max_b70_waves = want_skip_w0 ? (n_waves - 1) : n_waves;
          int cap_pct = (n_cold * pf_b70_pct + 50) / 100;
          int max_k = (T >= pf_b70_min_t && pf_b70_pct > 0 && n_cold > 0)
              ? std::min({n_cold, max_b70_waves * max_b70_w, cap_pct}) : 0;
          int ram_cap_lim = (pf_ram_b70_cap > 0) ? std::min<int>(N_STAGE_BANK, pf_ram_b70_cap) : N_STAGE_BANK;
          int max_kr = (pf_ram_b70 && use_bcs_sched && T >= pf_b70_min_t && pf_b70_pct > 0)
              ? std::min<int>(n_ram_h, ram_cap_lim) : 0;

          // Sprint 18J: Per-wave B70 slot caps matched to next wave's NVMe IO window (zero penultimate/full-wave overshoot!)
          std::vector<int> wave_cap((size_t)n_waves, 0);
          int early_b70_cap = 0;
          if (n_waves == 1) {
            wave_cap[0] = max_b70_w;
            early_b70_cap = max_b70_w;
          } else {
            int n_last = n_cold - (n_waves - 1) * HALF;
            int penult_c = full_w_cap;
            if (pf_penult_cap && use_bcs_sched) {
              penult_c = std::min(full_w_cap, std::max(0, (int)std::floor((double)n_last * 4.75 / pf_b70_usb_ms)));
            }
            int ew0 = want_skip_w0 ? 1 : 0;
            for (int w = ew0; w < n_waves - 1; ++w) {
              wave_cap[(size_t)w] = (w == n_waves - 2) ? penult_c : full_w_cap;
              early_b70_cap += wave_cap[(size_t)w];
            }
            wave_cap[(size_t)(n_waves - 1)] = max_b70_w;
          }
          if (n_waves >= 2) {
            int k_hard_cap = use_bcs_sched ? early_b70_cap : (early_b70_cap + max_b70_w);
            if (max_k > k_hard_cap) max_k = k_hard_cap;
          }

          int best_kr = 0, best_k = 0;
          double best_t = 1e30;
          double b70_hot_ms = (double)b70_hot_e.size() * 0.4 + (double)r_hot * (pf_b70_ms_kt * 1e-3);
          double io_w0_ms    = (n_cold > 0) ? (double)std::min(n_cold, HALF) * 4.75 : 0.0;
          double io_waves_ms = (n_cold > HALF) ? (double)(n_cold - HALF) * 4.75 : 0.0;
          for (int kr = 0; kr <= max_kr; ++kr) {
            size_t r_rb70 = pref_ram[(size_t)kr];
            size_t r_rm4  = tot_ram_r - r_rb70;
            double ram_usb_ms = (kr > 0)
                ? std::max(0.0, (double)kr * pf_b70_usb_ms - (n_cold > 0 ? 35.0 : 0.0)) : 0.0;
            double ram_stage_ms = std::max(io_w0_ms, (double)kr * pf_b70_usb_ms + 12.0);
            for (int k = 0; k <= max_k; ++k) {
              double b70_comp_ms = b70_hot_ms + (double)(r_rb70 + pref_r[(size_t)k]) * (pf_b70_ms_kt * 1e-3);
              double tm = (double)((n_ram_h - kr) + (n_cold - k)) * pf_m4_ovh_ms
                        + (double)(r_rm4 + (tot_cold_r - pref_r[(size_t)k])) * (pf_m4_ms_kt * 1e-3);
              double score = 0.0;
              if (pf_io_sched && use_bcs_sched) {
                int k_early = std::min(k, early_b70_cap);
                int k_tail  = std::max(0, k - early_b70_cap);
                double wave_stage_ms = std::max(io_waves_ms, (double)k_early * pf_b70_usb_ms)
                                     + (double)k_tail * pf_b70_usb_ms;
                double tb = std::max(b70_comp_ms, ram_stage_ms + wave_stage_ms);
                double wall_est = std::max(tb, tm);
                double sub_bal  = std::max((double)k_early * pf_b70_usb_ms, tm);
                score = wall_est + 0.01 * sub_bal;
              } else {
                double tb = use_bcs_sched
                    ? std::max(b70_comp_ms, ram_usb_ms + (double)k * pf_b70_usb_ms)
                    : (b70_comp_ms + (double)k * 18.2);
                score = (tb > tm) ? tb : tm;
              }
              if (score < best_t) { best_t = score; best_kr = kr; best_k = k; }
            }
          }
          ram_b70_e.assign(ram_hit_e.begin(), ram_hit_e.begin() + best_kr);
          ram_m4_e.assign(ram_hit_e.begin() + best_kr, ram_hit_e.end());

          bool skip_w0 = (want_skip_w0 && best_k > 0 && (n_cold - best_k) >= HALF);
          int w_start = skip_w0 ? 1 : 0;
          // Sprint 8E/10B/18J: IO-Proportional wave_cap-balanced B70 packing across [w_start..n_waves-2]!
          std::vector<double> b70_load((size_t)n_waves, 0.0);
          std::vector<double> m4_load((size_t)n_waves, 0.0);
          if (skip_w0) m4_load[0] = (double)(tot_ram_r - pref_ram[(size_t)best_kr]) * 0.5;
          int b70_early = (n_waves >= 2) ? std::min(best_k, early_b70_cap) : best_k;
          int b70_w_lim = (n_waves >= 2) ? (n_waves - 1) : n_waves;
          for (int i = 0; i < b70_early; ++i) {
            int e = nvme_cold_e[(size_t)i];
            int best_w = -1;
            double best_ratio = 1e30;
            double best_l = 1e30;
            for (int w = w_start; w < b70_w_lim; ++w) {
              int cap_w = wave_cap[(size_t)w];
              int cnt = (int)wave_b70[(size_t)w].size();
              if (cnt >= cap_w) continue;
              double ratio = (double)cnt / (double)cap_w;
              if (ratio < best_ratio - 1e-9 || (std::abs(ratio - best_ratio) <= 1e-9 && b70_load[(size_t)w] < best_l)) {
                best_ratio = ratio;
                best_l = b70_load[(size_t)w];
                best_w = w;
              }
            }
            wave_b70[(size_t)best_w].push_back(e);
            b70_load[(size_t)best_w] += (double)exp_pairs[e].size();
          }
          for (int i = b70_early; i < best_k; ++i) {
            wave_b70[(size_t)(n_waves - 1)].push_back(nvme_cold_e[(size_t)i]);
          }
          int m4_early_cap = 0;
          if (n_waves >= 2) {
            for (int w = 0; w < n_waves - 1; ++w) m4_early_cap += HALF - (int)wave_b70[(size_t)w].size();
          }
          int m4_tot = n_cold - best_k;
          int m4_early_n = (n_waves >= 2) ? std::min(m4_tot, m4_early_cap) : m4_tot;
          int m4_w_lim = (n_waves >= 2) ? (n_waves - 1) : n_waves;
          for (int i = 0; i < m4_early_n; ++i) {
            int e = nvme_cold_e[(size_t)(best_k + i)];
            int best_w = -1;
            double best_l = 1e30;
            for (int w = 0; w < m4_w_lim; ++w) {
              if ((int)(wave_b70[(size_t)w].size() + wave_m4[(size_t)w].size()) < HALF && m4_load[(size_t)w] < best_l) {
                best_l = m4_load[(size_t)w];
                best_w = w;
              }
            }
            wave_m4[(size_t)best_w].push_back(e);
            m4_load[(size_t)best_w] += (double)exp_pairs[e].size() + 150.0;
          }
          for (int i = m4_early_n; i < m4_tot; ++i) {
            wave_m4[(size_t)(n_waves - 1)].push_back(nvme_cold_e[(size_t)(best_k + i)]);
          }
          if ((l == N_DENSE_L || l == 4 || l == 20 || l == 43) && T >= 16384) {
            fprintf(stderr, "glm53: pf_sched L%d T=%d hot=%zu(%.0fK) ram=%d(%.0fK->B70:%d/%.0fK) cold=%d -> B70=%d(%.1f%% tok,cap=%d) M4=%d est=%.0fms\n",
                    l, T, b70_hot_e.size(), r_hot / 1000.0, n_ram_h, tot_ram_r / 1000.0,
                    best_kr, pref_ram[(size_t)best_kr] / 1000.0,
                    n_cold, best_k, tot_cold_r ? 100.0 * pref_r[(size_t)best_k] / (double)tot_cold_r : 0.0,
                    early_b70_cap, n_cold - best_k, best_t);
          }
        }

        auto read_wave = [&](int w, int half_idx) {
          const auto &wb = wave_b70[(size_t)w];
          const auto &wm = wave_m4[(size_t)w];
          int nb = (int)wb.size(), nm = (int)wm.size();
          std::vector<NvmeReq> reqs;
          reqs.reserve((size_t)(nb + nm) * 3);
          for (int k = 0; k < nb; ++k) {
            int gid = base_gid + wb[(size_t)k];
            uint8_t *dst = nvme_ring + (size_t)(half_idx * HALF + k) * TR_SLOT_BYTES;
            enqueue_expert_trellis_reqs(gid, dst, pf_use_cached_fd || (decode_cache && exp_in_ubc_tier[(size_t)gid]), reqs);
          }
          for (int j = 0; j < nm; ++j) {
            int gid = base_gid + wm[(size_t)j];
            uint8_t *dst = nvme_ring + (size_t)(half_idx * HALF + nb + j) * TR_SLOT_BYTES;
            enqueue_expert_trellis_reqs(gid, dst, pf_use_cached_fd || (decode_cache && exp_in_ubc_tier[(size_t)gid]), reqs);
          }
          double tn0 = now_ms();
          nvme_pool.read_batch(reqs);
          stats.ms_nvme += now_ms() - tn0;
        };

        pp_bucket += now_ms() - tbk0;

        // Start Wave-0 NVMe read IN PARALLEL with tail pf_q4 D2H + pf_begin + ram_hit_e + b70_hot_e!
        std::thread wave0_reader;
        if (!nvme_cold_e.empty()) {
          wave0_reader = std::thread([&]() { read_wave(0, 0); });
        }

        // Use 100% exact FP16 Metal for short prompts (T < 4096 -> top1>=0.988, KL<=0.0030!),
        // and full 8-core BF16 SME (pf_amx_pct) for large prefills (T >= 4096)!
        const int eff_amx_pct = (T >= 4096) ? pf_amx_pct : 0;
        bool host_has_work = (!ram_m4_e.empty() || !nvme_cold_e.empty());
        bool begin_waited = false;
        bool amx_ran_layer = false;
        if (host_has_work) {
          double tu1 = now_ms();
          if (do_bcs_d2h) {
            if (!bcs_d2h_q.empty()) {
              size_t f_off = bcs_d2h_q.front().off;
              size_t f_len = 0;
              uint32_t f_seq = 0u;
              while (!bcs_d2h_q.empty()) {
                f_len += bcs_d2h_q.front().len;
                f_seq = bcs_d2h_q.front().ccs_seq;
                bcs_d2h_q.pop_front();
              }
              if (b70_bcs_d2h(b70, pf_q4 + f_off, q4_host_base + f_off, f_len, f_seq) != 0) {
                release_pf_workspace(); return -1;
              }
            }
          } else if (do_ov_d2h) {
            // 99% of pf_q4 already downloaded during b70_attn; drain only the last chunk's <= 5 slices!
            while (!d2h_q.empty()) {
              D2HSlice s = d2h_q.front();
              d2h_q.pop_front();
              b70_d2h_fast(b70, s.src_va, s.dst, s.len);
            }
          } else if (use_x4) {
            b70_d2h_fast(b70, pf_q4, exl3m_k3_pf_q4_ptr(metal), (size_t)T * XPORT4_BYTES);
          } else {
            b70_d2h_fast(b70, pf_x_norm, (void *)exl3m_k3_pf_x_ptr(metal), (size_t)T * H_DIM * 2ULL);
          }
          double d_q4 = now_ms() - tu1;
          stats.ms_usb += d_q4;
          pp_d2h_q4 += d_q4;

          // Launch Metal pf_begin ASYNC and overlap 8-core AMX y_out zeroing; when do_ov_d2h is active,
          // y_out zero + AMX zero + >90% of pf_q4 unpack ALREADY finished during b70_attn!
          double tpb0 = now_ms();
          if (do_ov_d2h) {
            if (T > unpacked_rows) exl3m_k3_pf_unpack_q4_slice(metal, unpacked_rows, T - unpacked_rows);
            if (eff_amx_pct > 0) amx_pf.wait_begin();
          } else {
            exl3m_k3_pf_begin(metal, nullptr, T, use_x4 ? 1 : 0);
            if (eff_amx_pct > 0) amx_pf.begin_layer(T);
          }
          pp_pfbeg += now_ms() - tpb0;
        } else if (do_ov_d2h) {
          amx_pf.wait_begin();
        }
        const uint16_t *x_host_f16 = host_has_work ? exl3m_k3_pf_x_ptr(metal) : nullptr;
        double wb_deduct_ms = 0.0;
        auto ensure_begin_for_cpu = [&]() {
          if (!begin_waited && host_has_work) {
            double twb = now_ms();
            exl3m_k3_pf_wait_begin(metal, &stats.ms_metal_gpu);
            double d = now_ms() - twb;
            pp_pfbeg += d;
            wb_deduct_ms += d;
            begin_waited = true;
          }
        };

        // Helper: push AMX expert job, splitting large-R (> 1536) into up to 4 parallel slices across all 8 M4 CPU cores!
        auto push_amx_split = [&](std::vector<Exl3AmxK3Pf::BatchJob> &aj, int gid, const uint8_t *trp,
                                  const std::vector<std::pair<uint32_t, float>> &prs) {
          int tot_r = (int)prs.size();
          int n_spl = (tot_r > 1536) ? std::min(4, (tot_r + 1023) / 1024) : 1;
          int ch = (tot_r + n_spl - 1) / n_spl;
          for (int s = 0; s < n_spl; ++s) {
            int off = s * ch;
            int cr = std::min(ch, tot_r - off);
            if (cr > 0) aj.push_back({host_scales + (size_t)gid * 18432ULL, trp, prs.data() + off, cr});
          }
        };

        // Protect all in-flight ram_hit_e slots (+ active promo slot) if short-prompt RAM warm-insert is enabled!
        // In ram_q2_mode, never let tiny T<64 prompts overwrite pre-warmed stats_multidomain RAM Q2 slots with 1-hit experts!
        const bool do_warm_ram = (zero_usb_z == 0 && (!ram_q2_mode || T >= 64) && T <= pf_warm_ram_max && pf_warm_per_layer > 0 && !nvme_cold_e.empty());
        std::vector<int> warm_prot;
        if (do_warm_ram) {
          warm_prot.reserve(ram_hit_e.size() + (size_t)pf_warm_per_layer + 2);
          if (promo.gid >= 0 && promo.ram_slot >= 0) warm_prot.push_back(promo.ram_slot);
        }
        if (!ram_m4_e.empty()) {
          double trs0 = now_ms();
          size_t tot_r = 0; for (int e : ram_m4_e) tot_r += exp_pairs[e].size();
          size_t amx_target = (tot_r * (size_t)eff_amx_pct) / 100ULL;
          size_t amx_acc = 0;
          std::vector<Exl3AmxK3Pf::BatchJob> ajobs;
          std::vector<const void *> m_ptrs;
          std::vector<uint32_t> m_gids;
          std::vector<int32_t> m_pu, m_pr; std::vector<float> m_pw;
          for (int e : ram_m4_e) {
            int gid = base_gid + e;
            int sl = lru.contains(gid);
            if (do_warm_ram && sl >= 0) warm_prot.push_back(sl);
            const uint8_t *trp = lru.slot_data(sl);
            size_t sz_e = exp_pairs[e].size();
            if (sz_e >= 16 && (amx_acc + sz_e / 2 <= amx_target)) {
              push_amx_split(ajobs, gid, trp, exp_pairs[e]);
              amx_acc += sz_e;
            } else {
              int u = (int)m_ptrs.size();
              m_ptrs.push_back(trp);
              m_gids.push_back((uint32_t)gid);
              for (const auto &pr : exp_pairs[e]) {
                m_pu.push_back(u); m_pr.push_back((int32_t)pr.first); m_pw.push_back(pr.second);
              }
            }
          }
          if (!m_ptrs.empty()) {
            // Dedicated tbl_slot=4 for ram_hit_e (serializes behind pf_begin_cb on Metal queue with ZERO CPU wait!)
            exl3m_k3_pf_submit_batch(metal, 4, (int)m_ptrs.size(), m_ptrs.data(), m_gids.data(),
                                     (int)m_pu.size(), m_pu.data(), m_pr.data(), m_pw.data());
          }
          if (!ajobs.empty()) {
            double w0 = wb_deduct_ms;
            ensure_begin_for_cpu();
            amx_pf.submit_async(x_host_f16, std::move(ajobs), 1000);
            amx_ran_layer = true;
            pp_ramsub -= (wb_deduct_ms - w0);
          }
          pp_ramsub += now_ms() - trs0;
        }
        const size_t warm_cap = warm_prot.size() + (size_t)pf_warm_per_layer;

        // Helper to dispatch a list of (b70_slot, expert_e) onto B70 XMX DPAS (Two-Stage K3 VNNI for R>=256, MB=64/16 for light)!
        auto run_b70_experts = [&](const std::vector<std::pair<int, int>> &list, bool async_mode = false, uint32_t wait_bcs_seq = 0) -> int {
          // Sprint 11B: Run all heavy experts (R >= moe_vnni_min_r) via Two-Stage K3 Dequant ONCE + XMX 32x32 VNNI!
          uint32_t rem_bcs_wait = wait_bcs_seq;
          bool v_open = false;
          int v_bytes = 0;
          std::vector<int> g64_sl, g64_cn, g64_rw; std::vector<float> g64_ws;
          std::vector<int> g16_sl, g16_cn, g16_rw; std::vector<float> g16_ws;
          const bool can_vnni = (use_moe_vnni && e_deq_vnni[3] && e_gemm_vnni && k_vnni_had && k_vnni_acc);
          for (const auto &se : list) {
            int bsl = se.first, e = se.second;
            const auto &prs = exp_pairs[e];
            if (can_vnni && (int)prs.size() >= moe_vnni_min_r) {
              if (emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs,
                                          async_mode, rem_bcs_wait, v_open, v_bytes) != 0) return -1;
              continue;
            }
            size_t i = 0;
            while (i < prs.size()) {
              size_t rem = prs.size() - i;
              if (rem > 16) {
                int cnt = (int)std::min<size_t>(64, rem);
                g64_sl.push_back(bsl); g64_cn.push_back(cnt);
                for (int t = 0; t < 64; ++t) {
                  g64_rw.push_back((t < cnt) ? (int)prs[i + t].first : 0);
                  g64_ws.push_back((t < cnt) ? prs[i + t].second : 0.0f);
                }
                i += (size_t)cnt;
              } else {
                int cnt = (int)rem;
                g16_sl.push_back(bsl); g16_cn.push_back(cnt);
                for (int t = 0; t < 16; ++t) {
                  g16_rw.push_back((t < cnt) ? (int)prs[i + t].first : 0);
                  g16_ws.push_back((t < cnt) ? prs[i + t].second : 0.0f);
                }
                i += (size_t)cnt;
              }
            }
          }
          if (v_open) {
            if (async_mode) { if (b70_batch_submit_async(b70) != 0) return -1; }
            else            { if (b70_batch_submit(b70, 60.0) < 0) return -1; }
          }
          // Sprint 10C: Pack up to 4 B70_GRP_BATCH waves per single b70_batch_submit_async (4x fewer USB submits!)
          bool did_wait_bcs = (rem_bcs_wait == 0u);
          int in_batch = 0;
          auto flush_moe_batch = [&]() -> int {
            if (in_batch == 0) return 0;
            in_batch = 0;
            if (async_mode) return (b70_batch_submit_async(b70) == 0) ? 0 : -1;
            return (b70_batch_submit(b70, 60.0) >= 0) ? 0 : -1;
          };
          for (int g0 = 0; g0 < (int)g64_sl.size(); g0 += B70_GRP_BATCH) {
            int ng = std::min(B70_GRP_BATCH, (int)g64_sl.size() - g0);
            if (in_batch == 0) {
              b70_batch_begin(b70);
              if (!did_wait_bcs && rem_bcs_wait != 0) { b70_batch_wait_bcs(b70, rem_bcs_wait); did_wait_bcs = true; }
            }
            emit_b70_moe_grp_wave(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, 64, ng,
                                  g64_sl.data() + g0, g64_cn.data() + g0,
                                  g64_rw.data() + g0 * 64, g64_ws.data() + g0 * 64);
            if (++in_batch == 4) { if (flush_moe_batch() != 0) return -1; }
          }
          for (int g0 = 0; g0 < (int)g16_sl.size(); g0 += B70_GRP_BATCH) {
            int ng = std::min(B70_GRP_BATCH, (int)g16_sl.size() - g0);
            if (in_batch == 0) {
              b70_batch_begin(b70);
              if (!did_wait_bcs && rem_bcs_wait != 0) { b70_batch_wait_bcs(b70, rem_bcs_wait); did_wait_bcs = true; }
            }
            emit_b70_moe_grp_wave(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, 16, ng,
                                  g16_sl.data() + g0, g16_cn.data() + g0,
                                  g16_rw.data() + g0 * 16, g16_ws.data() + g0 * 16);
            if (++in_batch == 4) { if (flush_moe_batch() != 0) return -1; }
          }
          if (flush_moe_batch() != 0) return -1;
          return 0;
        };

        // Sprint 13B: Launch Whole-T Pre-VNNI Shared Expert ASYNC (8 batches << 24 BB slots -> 0.5 ms CPU!)
        // THEN immediately upload ram_b70_e over BCS0 (100-175 ms!) IN 100% HARDWARE PARALLEL WITH CCS0's
        // 98 ms Shared Expert + wave0 NVMe + M4 Metal/SME! Only AFTER ram_b70_e BCS0 finishes do we enqueue
        // b70_hot_e & ram_b70_e compute (so BB ring NEVER stalls on Shared Expert)!
        double l_dsh = 0.0, l_drb = 0.0, l_dhot = 0.0, l_dw0j = 0.0;
        if (defer_shared) {
          double tsh0 = now_ms();
          if (emit_shared_whole_t(L, pf_x_norm, pf_y_acc, T) != 0) {
            if (wave0_reader.joinable()) wave0_reader.join();
            release_pf_workspace(); return -1;
          }
          if (prof_this_l) {
            b70_batch_wait(b70, 60.0);
            fprintf(stderr, "glm53: SHARED_WHOLE_T L%d T=%d wall=%.0fms\n", l, T, now_ms() - tsh0);
          }
          l_dsh = now_ms() - tsh0;
          stats.ms_b70_moe += l_dsh;
          pp_b70hot += l_dsh;
        }

        const bool hot_deferred = (!b70_hot_e.empty() && !nvme_cold_e.empty() && wave_b70[0].empty());
        uint32_t ccs_bank_seq[2] = {0u, 0u};
        if (!ram_b70_e.empty()) {
          double trb0 = now_ms();
          alignas(64) uint8_t rb_sc[N_STAGE_BANK * SC_BYTES_PER_EXP];
          const void *rb_ptrs[N_STAGE_BANK];
          int nr = (int)ram_b70_e.size();
          if (nr <= N_STAGE_BANK) {
            std::vector<std::pair<int, int>> rb_list; rb_list.reserve((size_t)nr);
            for (int k = 0; k < nr; ++k) {
              int e = ram_b70_e[(size_t)k];
              int gid = base_gid + e;
              int rsl = lru.contains(gid);
              memcpy(rb_sc + (size_t)k * SC_BYTES_PER_EXP, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
              rb_ptrs[k] = lru.slot_data(rsl);
              rb_list.push_back({N_STAGE_BANK + k, e});
            }
            uint32_t bseq = 0u;
            int brc = b70_bcs_h2d_sg_nowait(
                b70,
                b70_sc_pool + (uint64_t)N_STAGE_BANK * SC_BYTES_PER_EXP, rb_sc, (size_t)nr * SC_BYTES_PER_EXP,
                b70_tr_pool + (uint64_t)N_STAGE_BANK * TR_SLOT_BYTES, rb_ptrs, TR_SLOT_BYTES, nr,
                0u, &bseq);
            if (brc != 0 || run_b70_experts(rb_list, true, bseq) != 0) {
              if (wave0_reader.joinable()) wave0_reader.join();
              release_pf_workspace(); return -1;
            }
            ccs_bank_seq[1] = b70_ccs_seq(b70);
          } else {
            for (int bk = 0; bk < 2; ++bk) {
              int i0 = bk * N_STAGE_BANK;
              int cnt = std::min(N_STAGE_BANK, nr - i0);
              if (cnt <= 0) break;
              int slot0 = bk * N_STAGE_BANK;
              std::vector<std::pair<int, int>> rb_list; rb_list.reserve((size_t)cnt);
              for (int k = 0; k < cnt; ++k) {
                int e = ram_b70_e[(size_t)(i0 + k)];
                int gid = base_gid + e;
                int rsl = lru.contains(gid);
                memcpy(rb_sc + (size_t)k * SC_BYTES_PER_EXP, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
                rb_ptrs[k] = lru.slot_data(rsl);
                rb_list.push_back({slot0 + k, e});
              }
              uint32_t bseq = 0u;
              int brc = b70_bcs_h2d_sg_nowait(
                  b70,
                  b70_sc_pool + (uint64_t)slot0 * SC_BYTES_PER_EXP, rb_sc, (size_t)cnt * SC_BYTES_PER_EXP,
                  b70_tr_pool + (uint64_t)slot0 * TR_SLOT_BYTES, rb_ptrs, TR_SLOT_BYTES, cnt,
                  0u, &bseq);
              if (brc != 0 || run_b70_experts(rb_list, true, bseq) != 0) {
                if (wave0_reader.joinable()) wave0_reader.join();
                release_pf_workspace(); return -1;
              }
              ccs_bank_seq[bk] = b70_ccs_seq(b70);
            }
          }
          l_drb = now_ms() - trb0;
          stats.ms_b70_moe += l_drb;
          pp_wb70 += l_drb;
        }
        if (!hot_deferred && !b70_hot_e.empty()) {
          double tm_b70 = now_ms();
          std::vector<std::pair<int, int>> hot_list;
          hot_list.reserve(b70_hot_e.size());
          for (int e : b70_hot_e) hot_list.push_back({exp_b70_slot[(size_t)(base_gid + e)], e});
          if (run_b70_experts(hot_list, true) != 0) { if (wave0_reader.joinable()) wave0_reader.join(); release_pf_workspace(); return -1; }
          l_dhot = now_ms() - tm_b70;
          stats.ms_b70_moe += l_dhot;
          pp_b70hot += l_dhot;
        }
        double tw0j = now_ms();
        if (wave0_reader.joinable()) wave0_reader.join();
        l_dw0j = now_ms() - tw0j;
        pp_w0j += l_dw0j;
        if ((l == N_DENSE_L || l == 4 || l == 20 || l == 43) && T >= 16384) {
          fprintf(stderr, "glm53: W0_PROF L%d sh=%.1fms rb=%.1fms(nr=%zu) hot=%.1fms(nh=%zu) w0j=%.1fms\n",
                  l, l_dsh, l_drb, ram_b70_e.size(), l_dhot, b70_hot_e.size(), l_dw0j);
        }

        std::vector<int> pf_evict_ram_gids;
        if (!nvme_cold_e.empty()) {
          std::thread next_reader;
          alignas(64) uint8_t sc_pack[N_STAGE_B70 * SC_BYTES_PER_EXP];
          const bool use_bcs_wave = (b70_has_bcs(b70) != 0);
          int bcs_pb = 0;
          int n_empty_b70 = 0;
          if (T >= 8 && T <= 512 && dyn_promo && n_b70_experts > 0 && use_bcs_wave) {
            for (int s = N_STAGE_B70; s < b70_active_end; ++s) if (b70_slot_gid[(size_t)s] < 0) n_empty_b70++;
          }
          const bool do_pf_b70_fill = (n_empty_b70 > 0 && pending_b70_restore.empty());
          const int rem_layers = std::max(1, N_LAYERS - l);
          const int layer_fill_cap = do_pf_b70_fill
              ? std::min(16, (n_empty_b70 + rem_layers - 1) / rem_layers + 1) : 0;
          int pf_b70_filled = 0;
          bool pf_b70_bcs_used = false;
          size_t pf_ram_fill_idx = 0;

          for (int w = 0; w < n_waves; ++w) {
            int cur_bank  = w % N_BANKS;
            int next_bank = (w + 1) % N_BANKS;
            const auto &wb = wave_b70[(size_t)w];
            const auto &wm = wave_m4[(size_t)w];
            int nb = (int)wb.size();
            int nm = (int)wm.size();

            double tsm0 = now_ms();
            size_t tot_hr = 0;
            for (int e : wm) tot_hr += exp_pairs[e].size();
            size_t amx_tgt = (tot_hr * (size_t)eff_amx_pct) / 100ULL;
            size_t amx_acc = 0;
            std::vector<Exl3AmxK3Pf::BatchJob> ajobs;
            std::vector<const void *> m_ptrs;
            std::vector<uint32_t> m_gids;
            std::vector<int32_t> m_pu, m_pr; std::vector<float> m_pw;

            for (int j = 0; j < nm; ++j) {
              int e   = wm[(size_t)j];
              int gid = base_gid + e;
              const uint8_t *trp = nvme_ring + (size_t)(cur_bank * HALF + nb + j) * TR_SLOT_BYTES;
              size_t sz_e = exp_pairs[e].size();
              if (sz_e >= 16 && (amx_acc + sz_e / 2 <= amx_tgt)) {
                push_amx_split(ajobs, gid, trp, exp_pairs[e]);
                amx_acc += sz_e;
              } else {
                int u = (int)m_ptrs.size();
                m_ptrs.push_back(trp);
                m_gids.push_back((uint32_t)gid);
                for (const auto &pr : exp_pairs[e]) {
                  m_pu.push_back(u); m_pr.push_back((int32_t)pr.first); m_pw.push_back(pr.second);
                }
              }
            }

            if (!m_ptrs.empty()) {
              exl3m_k3_pf_submit_batch(metal, cur_bank, (int)m_ptrs.size(), m_ptrs.data(), m_gids.data(),
                                       (int)m_pu.size(), m_pu.data(), m_pr.data(), m_pw.data());
            }
            if (!ajobs.empty()) {
              ensure_begin_for_cpu();
              amx_pf.submit_async(x_host_f16, std::move(ajobs), cur_bank);
              amx_ran_layer = true;
            }
            pp_wsubm += now_ms() - tsm0;

            double next_mgpu = 0.0, wn_dm = 0.0, wn_da = 0.0, wn_dio = 0.0;
            if (w + 1 < n_waves) {
              next_reader = std::thread([&, w, next_bank]() {
                double t0_r = now_ms();
                exl3m_k3_pf_wait_slot(metal, next_bank, &next_mgpu);
                double t1_r = now_ms();
                if (amx_ran_layer) amx_pf.wait_tag(next_bank);
                double t2_r = now_ms();
                read_wave(w + 1, next_bank);
                double t3_r = now_ms();
                wn_dm = t1_r - t0_r; wn_da = t2_r - t1_r; wn_dio = t3_r - t2_r;
              });
            }

            if (do_warm_ram && warm_prot.size() < warm_cap) {
              const size_t min_r = (T <= 48) ? 1ULL : 2ULL;
              const size_t q2_layer_lim = ram_q2_mode ? std::min<size_t>(warm_cap, ram_hit_e.size() + 4ULL) : warm_cap;
              for (int j = 0; j < nm && warm_prot.size() < q2_layer_lim; ++j) {
                int e = wm[(size_t)j];
                if (exp_pairs[e].size() < min_r) continue;
                int gid = base_gid + e;
                if (lru.contains(gid) >= 0) continue;
                bool hit = false;
                int sl = lru.lookup_or_evict(gid, hit, warm_prot, 0, 0, exp_freq.data());
                if (!hit && sl >= 0 && std::find(warm_prot.begin(), warm_prot.end(), sl) == warm_prot.end()) {
                  const uint8_t *trp = nvme_ring + (size_t)(cur_bank * HALF + nb + j) * TR_SLOT_BYTES;
                  if (ram_q2_mode) {
                    if (exl3m_quant_k3_to_q2_bg(metal, trp, lru.slot_raw(sl)) == 0) {
                      lru.slot_skew[(size_t)sl] = 0u;
                      warm_prot.push_back(sl);
                    }
                  } else {
                    memcpy(lru.slot_raw(sl), trp, TR_SLOT_BYTES);
                    lru.slot_skew[(size_t)sl] = 0u;
                    warm_prot.push_back(sl);
                  }
                }
              }
            }

            double d_wb = 0.0, d_bcs = 0.0, d_ccs = 0.0;
            if (w == 0 && hot_deferred) {
              double tm_b70 = now_ms();
              std::vector<std::pair<int, int>> hot_list;
              hot_list.reserve(b70_hot_e.size());
              for (int e : b70_hot_e) hot_list.push_back({exp_b70_slot[(size_t)(base_gid + e)], e});
              if (run_b70_experts(hot_list, true) != 0) {
                if (next_reader.joinable()) next_reader.join();
                release_pf_workspace();
                return -1;
              }
              double d_hot = now_ms() - tm_b70;
              stats.ms_b70_moe += d_hot;
              pp_b70hot += d_hot;
            } else if (nb > 0) {
              double tb_st = now_ms();
              std::vector<std::pair<int, int>> st_list;
              st_list.reserve((size_t)nb);
              if (use_bcs_wave) {
                int pb = bcs_pb;
                bcs_pb ^= 1;
                int slot0 = pb * N_STAGE_BANK;
                for (int k = 0; k < nb; ++k) {
                  int e   = wb[(size_t)k];
                  int gid = base_gid + e;
                  memcpy(sc_pack + (size_t)k * SC_BYTES_PER_EXP, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
                  st_list.push_back({slot0 + k, e});
                }
                uint32_t bcs_w_seq = 0u;
                int brc = b70_bcs_h2d_pair_nowait(
                    b70,
                    b70_sc_pool + (uint64_t)slot0 * SC_BYTES_PER_EXP, sc_pack, (size_t)nb * SC_BYTES_PER_EXP,
                    b70_tr_pool + (uint64_t)slot0 * TR_SLOT_BYTES,
                    nvme_ring + (size_t)(cur_bank * HALF) * TR_SLOT_BYTES, (size_t)nb * TR_SLOT_BYTES,
                    ccs_bank_seq[pb], &bcs_w_seq);
                double tb_mid = now_ms();
                d_bcs = tb_mid - tb_st;
                if (brc != 0 || run_b70_experts(st_list, true, bcs_w_seq) != 0) {
                  if (next_reader.joinable()) next_reader.join();
                  release_pf_workspace();
                  return -1;
                }
                d_ccs = now_ms() - tb_mid;
                ccs_bank_seq[pb] = b70_ccs_seq(b70);
              } else {
                for (int k = 0; k < nb; ++k) {
                  int e   = wb[(size_t)k];
                  int gid = base_gid + e;
                  memcpy(sc_pack + (size_t)k * SC_BYTES_PER_EXP, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
                  st_list.push_back({k, e});
                }
                b70_h2d_fast_nowait(b70, b70_sc_pool, sc_pack, (size_t)nb * SC_BYTES_PER_EXP);
                b70_h2d_fast_nowait(b70, b70_tr_pool,
                                    nvme_ring + (size_t)(cur_bank * HALF) * TR_SLOT_BYTES,
                                    (size_t)nb * TR_SLOT_BYTES);
                if (run_b70_experts(st_list, true) != 0) {
                  if (next_reader.joinable()) next_reader.join();
                  release_pf_workspace();
                  return -1;
                }
              }
              d_wb = now_ms() - tb_st;
              stats.ms_b70_moe += d_wb;
              pp_wb70 += d_wb;
            }

            if (do_pf_b70_fill && nb == 0 && pf_b70_filled < layer_fill_cap && (w + 1 < n_waves || n_empty_b70 > 0)) {
              const int wave_cap = (w + 1 < n_waves) ? 3 : 1;
              int w_done = 0;
              auto promote_empty_b70 = [&](int gid, const uint8_t *trp, bool from_ram) -> bool {
                if (exp_b70_slot[(size_t)gid] >= 0 || n_empty_b70 <= 0) return false;
                int target_bsl = -1;
                for (int s = N_STAGE_B70; s < std::min(b70_k3_end, b70_active_end); ++s) {
                  if (b70_slot_gid[(size_t)s] < 0) { target_bsl = s; break; }
                }
                if (target_bsl < 0) return false;
                n_empty_b70--;
                b70_bcs_h2d_pair_nowait(
                    b70,
                    b70_sc_pool + (uint64_t)target_bsl * SC_BYTES_PER_EXP,
                    host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP,
                    b70_tr_pool + (uint64_t)target_bsl * TR_SLOT_BYTES,
                    trp, TR_SLOT_BYTES, 0u, nullptr);
                exp_b70_slot[(size_t)gid] = target_bsl;
                b70_slot_gid[(size_t)target_bsl] = gid;
                b70_slot_ref[(size_t)target_bsl] = 1u;
                b70_exp_tbl_dirty = true;
                if (from_ram) pf_evict_ram_gids.push_back(gid);
                stats.b70_promos++;
                pf_b70_bcs_used = true;
                w_done++;
                pf_b70_filled++;
                return true;
              };
              while (pf_ram_fill_idx < ram_hit_e.size() && w_done < wave_cap && pf_b70_filled < layer_fill_cap) {
                int e = ram_hit_e[pf_ram_fill_idx++];
                int gid = base_gid + e;
                int rsl = lru.contains(gid);
                if (rsl >= 0) promote_empty_b70(gid, lru.slot_data(rsl), true);
              }
              for (int j = 0; j < nm && w_done < wave_cap && pf_b70_filled < layer_fill_cap; ++j) {
                int e = wm[(size_t)j];
                if (exp_pairs[e].size() < 2) continue;
                int gid = base_gid + e;
                const uint8_t *trp = nvme_ring + (size_t)(cur_bank * HALF + j) * TR_SLOT_BYTES;
                promote_empty_b70(gid, trp, false);
              }
            }

            double tnj0 = now_ms();
            if (next_reader.joinable()) next_reader.join();
            double d_nj = now_ms() - tnj0;
            stats.ms_metal_gpu += next_mgpu;
            pp_wnvmej += d_nj;
            pp_wn_m += wn_dm; pp_wn_a += wn_da; pp_wn_io += wn_dio;
            if (l == 3 && T >= 16384) {
              size_t rb = 0, rm = 0;
              for (int e : wb) rb += exp_pairs[e].size();
              for (int e : wm) rm += exp_pairs[e].size();
              fprintf(stderr, "glm53: WAVE_PROF L3 w=%02d nb=%d(%.1fK) nm=%d(%.1fK) | wb70=%.1f(bcs=%.1f,ccs=%.1f) wnj=%.1f(m=%.1f,a=%.1f,io=%.1f)\n",
                      w, nb, rb/1e3, nm, rm/1e3, d_wb, d_bcs, d_ccs, d_nj, wn_dm, wn_da, wn_dio);
            }
          }
          if (pf_b70_bcs_used) b70_bcs_wait(b70, 15.0);
        }

        // Wait for M4 Metal + M4 SME, compact touched-only rows -> fused y_metal+y_amx xport4 pack -> H2D -> B70!
        std::vector<uint32_t> h_tidx;
        bool use_compact_x4 = false;
        bool compact_unpacked = false;
        bool deferred_post = false;
        if (host_has_work) {
          double tw_m = now_ms();
          exl3m_k3_pf_wait_compute(metal, &stats.ms_metal_gpu);
          double tw_m1 = now_ms();
          pp_ew_m += tw_m1 - tw_m;
          for (int egid : pf_evict_ram_gids) lru.evict_gid(egid);
          if (amx_ran_layer) {
            amx_pf.wait();
            stats.ms_amx += amx_pf.last_ms;
          }
          double tw_a1 = now_ms();
          pp_ew_a += tw_a1 - tw_m1;
          bool piped_x4_done = false;
          if (use_x4) {
            std::vector<uint8_t> h_touch((size_t)T, 0);
            for (int e : ram_m4_e) for (const auto &pr : exp_pairs[e]) h_touch[pr.first] = 1;
            for (int w = 0; w < n_waves; ++w)
              for (int e : wave_m4[(size_t)w])
                for (const auto &pr : exp_pairs[e]) h_touch[pr.first] = 1;
            h_tidx.reserve((size_t)T);
            for (int t = 0; t < T; ++t) if (h_touch[(size_t)t]) h_tidx.push_back((uint32_t)t);
            pp_touch_sum += h_tidx.size();
            pp_touch_den += (uint64_t)T;
            if ((int)h_tidx.size() < T) {
              use_compact_x4 = true;
              const int nt = (int)h_tidx.size();
              // Sprint 11C: Cross-Layer BCS0-Overlapped h2dq4!
              // Pack q4 -> nvme_ring (1 ms memcpy), upload h_tidx -> d_moe_meta + Group 0 -> pf_q4[0..8192),
              // then stream Groups 1..N-1 via BCS0 100% INSIDE Layer (l+1)'s b70_attn window (saves ~7 s)!
              if (pf_overlap_h2d && do_bcs_d2h && (l + 1 < N_LAYERS) && T >= 16384 && nt >= 8192 &&
                  (!amx_ran_layer || amx_pf.use_bf16_y) &&
                  (size_t)nt * XPORT4_BYTES <= (size_t)NVME_RING_SLOTS * TR_SLOT_BYTES &&
                  ((size_t)nt * 4ULL + 255ULL) <= (4ULL << 20)) {
                void *amx_p = amx_ran_layer ? amx_pf.bf16_ptr() : nullptr;
                size_t amx_b = amx_ran_layer ? amx_pf.bf16_bytes() : 0;
                int n_grps = (T + H2D_GRP - 1) / H2D_GRP;
                pend_h2d.grp_off.assign((size_t)n_grps + 1, 0);
                int p_idx = 0;
                for (int g = 0; g < n_grps; ++g) {
                  int lim = std::min(T, (g + 1) * H2D_GRP);
                  while (p_idx < nt && (int)h_tidx[(size_t)p_idx] < lim) p_idx++;
                  pend_h2d.grp_off[(size_t)(g + 1)] = p_idx;
                }
                int len0 = pend_h2d.grp_off[1];
                int len1 = (n_grps >= 2) ? (pend_h2d.grp_off[2] - len0) : 0;
                int len_rest = nt - (len0 + len1);

                // Sprint 18G: 10-Core M4 NEON CPU pack (eliminates 65 ms/layer AGXMetal pf_amx_bf16 page-wiring stall!)
                // Group 0 packs in ~1.8 ms on CPU, then Groups 1..N-1 pack async in pack_bg_thr inside Layer l+1 b70_attn!
                if (pend_h2d.pack_bg_thr.joinable()) pend_h2d.pack_bg_thr.join();
                pend_h2d.cpu_pack_active = false;
                pend_h2d.pack_cb0_pend = false;
                pend_h2d.pack_cb1_pend = false;
                double tpk0 = now_ms();
                double d_idx_u = 0.0;
                uint32_t bseq_g0 = 0u;
                size_t idx_bytes = ((size_t)nt * 4ULL + 255ULL) & ~255ULL;
                if (h_tidx.size() * 4ULL < idx_bytes) h_tidx.resize(idx_bytes / 4ULL, 0u);
                if (use_cpu_pack) {
                  const float *ym_ptr = exl3m_k3_pf_y_ptr(metal);
                  const uint16_t *ya_ptr = (const uint16_t *)amx_p;
                  if (len0 > 0) {
                    pack_idx_to_q4_neon(ym_ptr, ya_ptr, h_tidx.data(), 0, len0, nvme_ring, 8, QOS_CLASS_USER_INTERACTIVE);
                  }
                  double t_pk0_end = now_ms();
                  if (len1 > 0 || len_rest > 0) {
                    pend_h2d.h_tidx_bg = h_tidx;
                    pend_h2d.g1_ready.store(len1 == 0, std::memory_order_relaxed);
                    pend_h2d.cpu_pack_active = true;
                    const uint32_t *idx_bg = pend_h2d.h_tidx_bg.data();
                    uint8_t *q4_dst = nvme_ring;
                    pend_h2d.pack_bg_thr = std::thread([ym_ptr, ya_ptr, idx_bg, len0, len1, len_rest, q4_dst, &pend_h2d]() {
                      if (len1 > 0) {
                        pack_idx_to_q4_neon(ym_ptr, ya_ptr, idx_bg, len0, len1, q4_dst, 4, QOS_CLASS_DEFAULT);
                        pend_h2d.g1_ready.store(true, std::memory_order_release);
                      }
                      if (len_rest > 0) {
                        pack_idx_to_q4_neon(ym_ptr, ya_ptr, idx_bg, len0 + len1, len_rest, q4_dst, 4, QOS_CLASS_DEFAULT);
                      }
                    });
                  }
                  double tpk1 = now_ms();
                  double tu_g0 = tpk1;
                  if (b70_bcs_h2d_nowait(b70, d_moe_meta, h_tidx.data(), idx_bytes, 0u, 0, &bseq_g0) != 0) {
                    if (pend_h2d.pack_bg_thr.joinable()) pend_h2d.pack_bg_thr.join();
                    pend_h2d.cpu_pack_active = false;
                    release_pf_workspace(); return -1;
                  }
                  d_idx_u = now_ms() - tu_g0;
                  if (l == 3 || l == 4 || l == 5 || l == 43) {
                    fprintf(stderr, "glm53: PK_PROF L%d(CPU) nt=%d len0=%d len1=%d rest=%d | pack0=%.2fms spawn=%.2fms idx_u=%.2fms\n",
                            l, nt, len0, len1, len_rest, t_pk0_end - tpk0, tpk1 - t_pk0_end, d_idx_u);
                  }
                  pp_ew_pk += (tpk1 - tpk0);
                  double d_ew0 = (tpk1 - tw_m);
                  stats.ms_metal += d_ew0; pp_endw += d_ew0;
                } else {
                  int did_copy = 0;
                  if (len0 > 0) {
                    exl3m_k3_pf_pack_idx_q4_chunk7_slice_async(metal, h_tidx.data(), nt, 0, len0, amx_p, amx_b, 0, 1);
                    did_copy = 1;
                  }
                  double tu_g0 = now_ms();
                  if (b70_bcs_h2d_nowait(b70, d_moe_meta, h_tidx.data(), idx_bytes, 0u, 0, &bseq_g0) != 0) {
                    if (len0 > 0) exl3m_k3_pf_wait_pack_slice(metal, 0, 1, &stats.ms_metal_gpu);
                    release_pf_workspace(); return -1;
                  }
                  d_idx_u = now_ms() - tu_g0;
                  double tw_g0_0 = now_ms();
                  double g0_before = stats.ms_metal_gpu;
                  if (len0 > 0) {
                    exl3m_k3_pf_wait_pack_slice(metal, 0, (len1 == 0 && len_rest == 0) ? 1 : 0, &stats.ms_metal_gpu);
                  }
                  double tw_g0_1 = now_ms();
                  double g0_gpu = stats.ms_metal_gpu - g0_before;
                  if (len1 > 0) {
                    exl3m_k3_pf_pack_idx_q4_chunk7_slice_async(metal, h_tidx.data(), nt, len0, len1, amx_p, amx_b, 0, !did_copy);
                    did_copy = 1;
                    pend_h2d.pack_cb0_pend = true;
                  }
                  if (len_rest > 0) {
                    exl3m_k3_pf_pack_idx_q4_chunk7_slice_async(metal, h_tidx.data(), nt, len0 + len1, len_rest, amx_p, amx_b, 1, !did_copy);
                    did_copy = 1;
                    pend_h2d.pack_cb1_pend = true;
                  }
                  double tpk1 = now_ms();
                  if (l == 3 || l == 4 || l == 5 || l == 43) {
                    fprintf(stderr, "glm53: PK_PROF L%d(GPU) nt=%d len0=%d len1=%d rest=%d | sub0=%.2fms idx_u=%.2fms wait0=%.2fms(gpu=%.2fms) sub12=%.2fms\n",
                            l, nt, len0, len1, len_rest, tu_g0 - tpk0, d_idx_u, tw_g0_1 - tw_g0_0, g0_gpu, tpk1 - tw_g0_1);
                  }
                  pp_ew_pk += (tpk1 - tw_g0_0) + (tu_g0 - tpk0);
                  double d_ew0 = (tpk1 - tw_m) - d_idx_u;
                  stats.ms_metal += d_ew0; pp_endw += d_ew0;
                }

                double tu_g1 = now_ms();
                if (len0 > 0) {
                  if (b70_bcs_h2d_nowait(b70, pf_q4, nvme_ring, (size_t)len0 * XPORT4_BYTES, 0u, 1, &bseq_g0) != 0) {
                    if (pend_h2d.pack_cb0_pend) exl3m_k3_pf_wait_pack_slice(metal, 0, 0, &stats.ms_metal_gpu);
                    if (pend_h2d.pack_cb1_pend) exl3m_k3_pf_wait_pack_slice(metal, 1, 1, &stats.ms_metal_gpu);
                    release_pf_workspace(); return -1;
                  }
                }
                double d_g0 = d_idx_u + (now_ms() - tu_g1);
                stats.ms_usb += d_g0; pp_h2dq4 += d_g0;

                pend_h2d.active      = true;
                pend_h2d.nt          = nt;
                pend_h2d.n_groups    = n_grps;
                pend_h2d.q4_src      = nvme_ring;
                pend_h2d.idx_va      = d_moe_meta;
                pend_h2d.grp_bcs_seq = bseq_g0;
                piped_x4_done    = true;
                compact_unpacked = true;
                deferred_post    = true;
              } else if (nt >= 8192 && (!amx_ran_layer || amx_pf.use_bf16_y)) {
                // Sprint 9C: 4-slice pipelined (Metal pf_pack_idx_q4 || USB4 h2dq4 || B70 k_x4_unpack_idx)!
                // Hides ~75% of Metal pack + ~75% of B70 unpack behind the ~300 ms USB4 h2dq4 stream!
                void *amx_p = amx_ran_layer ? amx_pf.bf16_ptr() : nullptr;
                size_t amx_b = amx_ran_layer ? amx_pf.bf16_bytes() : 0;
                int step = (((nt + 3) / 4) + 63) & ~63;
                int n_sl = (nt + step - 1) / step;
                exl3m_k3_pf_pack_idx_slice_async(metal, h_tidx.data(), nt, 0, std::min(step, nt), amx_p, amx_b, 0);
                double d_ew0 = now_ms() - tw_m;
                stats.ms_metal += d_ew0; pp_endw += d_ew0;

                double tu_idx = now_ms();
                if (b70_has_bcs(b70)) {
                  size_t idx_bytes = ((size_t)nt * 4ULL + 255ULL) & ~255ULL;
                  if (h_tidx.size() * 4ULL < idx_bytes) h_tidx.resize(idx_bytes / 4ULL, 0u);
                  b70_bcs_h2d_nowait(b70, pf_top_id, h_tidx.data(), idx_bytes, 0u, 0, nullptr);
                } else {
                  b70_h2d_fast_nowait(b70, pf_top_id, h_tidx.data(), (size_t)nt * 4ULL);
                }
                double d_idx = now_ms() - tu_idx;
                stats.ms_usb += d_idx; pp_h2dq4 += d_idx;

                uint8_t *q4_p = (uint8_t *)exl3m_k3_pf_q4_ptr(metal);
                for (int s = 0; s < n_sl; ++s) {
                  int off = s * step;
                  int len = std::min(step, nt - off);
                  double tpk = now_ms();
                  exl3m_k3_pf_wait_pack_slice(metal, s & 1, (s + 1 == n_sl) ? 1 : 0, &stats.ms_metal_gpu);
                  if (s + 1 < n_sl) {
                    int noff = (s + 1) * step;
                    exl3m_k3_pf_pack_idx_slice_async(metal, h_tidx.data(), nt, noff, std::min(step, nt - noff),
                                                     amx_p, amx_b, (s + 1) & 1);
                  }
                  double d_pk = now_ms() - tpk;
                  stats.ms_metal += d_pk; pp_endw += d_pk;

                  double tu_s = now_ms();
                  uint32_t bcs_q4_seq = 0u;
                  if (b70_has_bcs(b70)) {
                    b70_bcs_h2d_nowait(b70, pf_q4 + (uint64_t)off * XPORT4_BYTES,
                                       q4_p + (size_t)off * XPORT4_BYTES, (size_t)len * XPORT4_BYTES,
                                       0u, 1, &bcs_q4_seq);
                  } else {
                    b70_h2d_fast_nowait(b70, pf_q4 + (uint64_t)off * XPORT4_BYTES,
                                        q4_p + (size_t)off * XPORT4_BYTES, (size_t)len * XPORT4_BYTES);
                  }
                  double d_us = now_ms() - tu_s;
                  stats.ms_usb += d_us; pp_h2dq4 += d_us;

                  double tpo_s = now_ms();
                  b70_batch_begin(b70);
                  if (bcs_q4_seq != 0u) b70_batch_wait_bcs(b70, bcs_q4_seq);
                  for (int i0 = 0; i0 < len; i0 += 16384) {
                    int cn = std::min(16384, len - i0);
                    uint64_t au[4] = {pf_q4 + (uint64_t)(off + i0) * XPORT4_BYTES,
                                      pf_top_id + (uint64_t)(off + i0) * 4ULL, pf_y_acc, (uint64_t)cn};
                    b70_batch_dispatch(b70, k_x4_unpack_idx, (uint32_t)(cn * 128), 1, 1, 16, 1, 1, au, 4,
                                       (s + 1 == n_sl && i0 + cn >= len) ? 1 : 0);
                  }
                  if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
                  pp_post += now_ms() - tpo_s;
                }
                piped_x4_done = true;
                compact_unpacked = true;
              } else if (nt > 0) {
                if (amx_ran_layer && !amx_pf.use_bf16_y) {
                  amx_pf.add_into(exl3m_k3_pf_y_ptr(metal), T);
                  exl3m_k3_pf_pack_idx_q4(metal, h_tidx.data(), nt, nullptr, 0, &stats.ms_metal_gpu);
                } else {
                  exl3m_k3_pf_pack_idx_q4(metal, h_tidx.data(), nt,
                                          amx_ran_layer ? amx_pf.bf16_ptr() : nullptr,
                                          amx_ran_layer ? amx_pf.bf16_bytes() : 0, &stats.ms_metal_gpu);
                }
              }
            } else {
              if (amx_ran_layer && amx_pf.use_bf16_y) {
                exl3m_k3_pf_pack_add_bf16(metal, amx_pf.bf16_ptr(), amx_pf.bf16_bytes(), &stats.ms_metal_gpu);
              } else {
                if (amx_ran_layer) amx_pf.add_into(exl3m_k3_pf_y_ptr(metal), T);
                exl3m_k3_pf_pack_out(metal, nullptr, 1, &stats.ms_metal_gpu);
              }
            }
          } else {
            if (amx_ran_layer) amx_pf.add_into(exl3m_k3_pf_y_ptr(metal), T);
            exl3m_k3_pf_pack_out(metal, nullptr, 0, &stats.ms_metal_gpu);
          }
          if (!piped_x4_done) {
            double d_ew = now_ms() - tw_m;
            stats.ms_metal += d_ew;
            pp_endw += d_ew;

            if (use_x4) {
              double tu2 = now_ms();
              if (use_compact_x4) {
                if (!h_tidx.empty()) {
                  // pf_top_id is unused after d2h_top and has 8x capacity -> zero extra VRAM!
                  b70_h2d_fast_nowait(b70, pf_top_id, h_tidx.data(), h_tidx.size() * 4ULL);
                  b70_h2d_fast_nowait(b70, pf_q4, exl3m_k3_pf_q4_ptr(metal), h_tidx.size() * XPORT4_BYTES);
                }
              } else {
                b70_h2d_fast_nowait(b70, pf_q4, exl3m_k3_pf_q4_ptr(metal), (size_t)T * XPORT4_BYTES);
              }
              double d_h2d = now_ms() - tu2;
              stats.ms_usb += d_h2d;
              pp_h2dq4 += d_h2d;
            }
          }
        }

        // Apply cold y + mHC FFN post-apply across T tokens in C_CHUNK slices!
        if (deferred_post) continue;
        double tpo0 = now_ms();
        if (host_has_work && use_x4 && use_compact_x4 && !compact_unpacked && !h_tidx.empty()) {
          b70_batch_begin(b70);
          const int nt = (int)h_tidx.size();
          for (int i0 = 0; i0 < nt; i0 += 16384) {
            int cn = std::min(16384, nt - i0);
            uint64_t au[4] = {pf_q4 + (uint64_t)i0 * XPORT4_BYTES, pf_top_id + (uint64_t)i0 * 4ULL, pf_y_acc, (uint64_t)cn};
            b70_batch_dispatch(b70, k_x4_unpack_idx, (uint32_t)(cn * 128), 1, 1, 16, 1, 1, au, 4, (i0 + cn >= nt) ? 1 : 0);
          }
          if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
        }
        // Sprint 10C: Single-batch vectorized mHC FFN post-apply when use_x4 (42 batches vs 3,864 -> post 2.57s -> 0.04s!)
        if (!host_has_work || use_x4) {
          b70_batch_begin(b70);
          for (int c0 = 0; c0 < T; c0 += 16384) {
            int C = std::min(16384, T - c0);
            uint64_t ya_c = pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL;
            if (host_has_work && use_x4 && !use_compact_x4) {
              uint64_t au[3] = {pf_q4 + (uint64_t)c0 * XPORT4_BYTES, ya_c, (uint64_t)C};
              b70_batch_dispatch(b70, k_x4_unpack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, au, 3, 1);
            }
            uint64_t ap[8] = {pf_streams_bf16, ya_c, d_y_tmp,
                              pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                              pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                              (uint64_t)c0, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, (c0 + C >= T) ? 1 : 0);
          }
          if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
        } else {
          for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
            int C = std::min(C_CHUNK, T - c0);
            double tu2 = now_ms();
            b70_h2d_fast_nowait(b70, d_y_tmp, exl3m_k3_pf_y_ptr(metal) + (size_t)c0 * H_DIM, (size_t)C * H_DIM * 4ULL);
            stats.ms_usb += now_ms() - tu2;
            b70_batch_begin(b70);
            uint64_t ya_c = pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL;
            uint64_t ap[8] = {pf_streams_bf16, ya_c, d_y_tmp,
                              pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                              pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                              (uint64_t)c0, (uint64_t)C, 1ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
          }
        }
        pp_post += now_ms() - tpo0;
      } // end layer loop

      if (T >= 16384) {
        fprintf(stderr,
                "glm53: PREFILL_PROF T=%d (s): tot=%.2f attn=%.2f d2h_top=%.2f bucket=%.2f d2h_q4=%.2f pfbeg=%.2f "
                "ramsub=%.2f b70hot=%.2f w0j=%.2f wsubm=%.2f wb70=%.2f wnvmej=%.2f(m=%.2f,a=%.2f,io=%.2f) endw=%.2f(m=%.2f,a=%.2f,pk=%.2f,cp=%.2f) h2dq4=%.2f(t=%.1f%%) post=%.2f\n",
                T, (now_ms() - t_pf0)/1e3, pp_attn/1e3, pp_d2h_top/1e3, pp_bucket/1e3, pp_d2h_q4/1e3, pp_pfbeg/1e3,
                pp_ramsub/1e3, pp_b70hot/1e3, pp_w0j/1e3, pp_wsubm/1e3, pp_wb70/1e3,
                pp_wnvmej/1e3, pp_wn_m/1e3, pp_wn_a/1e3, pp_wn_io/1e3, pp_endw/1e3, pp_ew_m/1e3, pp_ew_a/1e3, pp_ew_pk/1e3, pp_ew_cp/1e3, pp_h2dq4/1e3,
                pp_touch_den ? (100.0 * (double)pp_touch_sum / (double)pp_touch_den) : 100.0, pp_post/1e3);
      }

      slots[slot].pos += T;

      // Also advance MTP DSA KV cache during Slot 0 prefill? Wait:
      // For MTP speculative decoding after prefill, MTP Layer 45 only needs KV entries from the prompt if MTP runs at prompt len!
      // Wait: if we prefill MTP's DSA KV on the prompt (only 1 layer, 100% resident on B70 -> ~0.3 s even at 93K!),
      // then MTP drafting immediately has 100% EXACT full-context attention from token 1!!
      // Let's advance MTP's KV cache on the last token's hidden state (or run MTP prefill cleanly when has_mtp && slot == 0 && !keep_final_streams)!
      if (is_last_grp && compute_last_logits) {
        b70_batch_begin(b70);
        uint64_t raw_flag = (mtp_mode & 2) ? 1ULL : 0ULL;
        uint64_t ac[7] = {pf_streams_bf16, final_norm_va, d_h_final_f16, d_mtp_prev_h, (uint64_t)(T - 1), 1ULL, raw_flag};
        b70_batch_dispatch(b70, k_mhc_cont_bf, 1, 1, 1, 16, 1, 1, ac, 7, 1);
        emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
        if (last_top32) {
          uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
          b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
          uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
          b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2, 7, 1);
        }
        if (b70_batch_submit(b70, 15.0) < 0) return -1;
        if (last_top32) {
          b70_d2h_fast(b70, d_tk_out_ids,  last_top32->ids,  32 * 4);
          b70_d2h_fast(b70, d_tk_out_vals, last_top32->vals, 32 * 4);
          b70_d2h_fast(b70, d_tk_out_lse,  &last_top32->lse, 4);
        }
      }

      // If has_mtp && slot == 0 && !keep_final_streams: prefill MTP Layer 45 KV cache for tokens [done .. done+T-2]!
      // Wait: MTP at position p takes (emb(token[p+1]), prev_h(pos p)) -> predicts token[p+2]!
      // Note: at p=0..n_toks-2 we have BOTH token[p+1] and prev_h[p] in pf_streams_bf16!
      // Running MTP prefill over T tokens takes only ~0.04 s (for 4K) to ~0.9 s (for 93K) since ALL 288 MTP experts are in B70 VRAM!
      if (has_mtp && mtp_k > 0 && slot == 0 && !keep_final_streams && T > 1) {
        int m_cnt = is_last_grp ? (T - 1) : T; // need token[done + i + 1]
        prefill_mtp_kv_from_streams(token_ids + done + 1, pos0, m_cnt);
        slots[0].mtp_pos = pos0 + m_cnt;
      }

      if (!keep_final_streams) release_pf_workspace(pf_defer_restore != 0);
      done += T;
    }

    // Release large prefill buffers so decode stays super lean on 16 GiB Mac mini!
    if (n_toks > 256) {
      exl3m_k3_pf_release_large(metal);
      amx_pf.release_large_y();
    }
    stats.tokens_done += (uint64_t)n_toks;
    stats.ms_total += now_ms() - t_pf0;
    return 0;
  }

  // Prefill MTP Layer 45 DSA KV cache & k_pool from `pf_streams_bf16[0..m_cnt-1]` + `next_toks[0..m_cnt-1]`!
  // Sprint 12G: Dequantize eh_proj (64 MiB) & kv_a (4 MiB) to Pre-VNNI FP16 ONCE in d_qkv_raw,
  // and pipeline 600 MB/s BCS0 H2D embeddings into ping-pong d_qkv_conv with async CCS0 (~4.5x faster at 93.4K!).
  void prefill_mtp_kv_from_streams(const int *next_toks, int pos0, int m_cnt) {
    double t_mp0 = now_ms();
    const bool use_bcs = (b70_has_bcs(b70) != 0 && m_cnt >= 256);
    const bool eh_predeq = (m_cnt >= 256 && use_vnni_gemm && e_gemm_vnni &&
                            (mtp.eh_proj.bits >= 3 && mtp.eh_proj.bits <= 5) && e_deq_vnni[mtp.eh_proj.bits]);
    const bool kv_predeq = (m_cnt >= 256 && use_vnni_gemm && e_gemm_vnni &&
                            (mtp.dsa.kv_a.bits >= 3 && mtp.dsa.kv_a.bits <= 5) && e_deq_vnni[mtp.dsa.kv_a.bits]);
    const uint64_t w_eh_va = d_qkv_raw;                    // 8192*4096*2 = 64 MiB
    const uint64_t w_kv_va = d_qkv_raw + (64ULL << 20);    // 4096*512*2  =  4 MiB (total 68 MiB <= 96 MiB!)
    const bool mtp_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir);
    if (eh_predeq || kv_predeq) {
      b70_batch_begin(b70);
      if (eh_predeq) {
        int K = mtp.eh_proj.K_dim, N = mtp.eh_proj.N_dim, b = mtp.eh_proj.bits;
        int tk_blks = ((K / 16) + 3) / 4;
        uint64_t adq[6] = {mtp.eh_proj.trellis, w_eh_va, (uint64_t)K, (uint64_t)N, 0ULL, (uint64_t)(N / 16)};
        b70_batch_dispatch(b70, e_deq_vnni[b], (uint32_t)((N / 16) * tk_blks), 1, 1, 1, 1, 1, adq, 6, kv_predeq ? 0 : 1);
      }
      if (kv_predeq) {
        int K = mtp.dsa.kv_a.K_dim, N = mtp.dsa.kv_a.N_dim, b = mtp.dsa.kv_a.bits;
        int tk_blks = ((K / 16) + 3) / 4;
        uint64_t adq[6] = {mtp.dsa.kv_a.trellis, w_kv_va, (uint64_t)K, (uint64_t)N, 0ULL, (uint64_t)(N / 16)};
        b70_batch_dispatch(b70, e_deq_vnni[b], (uint32_t)((N / 16) * tk_blks), 1, 1, 1, 1, 1, adq, 6, 1);
      }
      if (mtp_dir) {
        if (eh_predeq) {
          uint64_t fn[4] = {w_eh_va, mtp.eh_proj.svh, (uint64_t)mtp.eh_proj.K_dim, (uint64_t)mtp.eh_proj.N_dim};
          b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((mtp.eh_proj.N_dim / 128) * (mtp.eh_proj.K_dim / 16)), 1, 1, 1, 1, 1, fn, 4, kv_predeq ? 0 : 1);
        }
        if (kv_predeq) {
          uint64_t fn[4] = {w_kv_va, mtp.dsa.kv_a.svh, (uint64_t)mtp.dsa.kv_a.K_dim, (uint64_t)mtp.dsa.kv_a.N_dim};
          b70_batch_dispatch(b70, e_vnni_fold_n, (uint32_t)((mtp.dsa.kv_a.N_dim / 128) * (mtp.dsa.kv_a.K_dim / 16)), 1, 1, 1, 1, 1, fn, 4, 1);
        }
        if (eh_predeq) {
          uint64_t fk[4] = {w_eh_va, mtp.eh_proj.suh, (uint64_t)mtp.eh_proj.K_dim, (uint64_t)mtp.eh_proj.N_dim};
          b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((mtp.eh_proj.N_dim / 16) * (mtp.eh_proj.K_dim / 128)), 1, 1, 1, 1, 1, fk, 4, kv_predeq ? 0 : 1);
        }
        if (kv_predeq) {
          uint64_t fk[4] = {w_kv_va, mtp.dsa.kv_a.suh, (uint64_t)mtp.dsa.kv_a.K_dim, (uint64_t)mtp.dsa.kv_a.N_dim};
          b70_batch_dispatch(b70, e_vnni_fold_k, (uint32_t)((mtp.dsa.kv_a.N_dim / 16) * (mtp.dsa.kv_a.K_dim / 128)), 1, 1, 1, 1, 1, fk, 4, 1);
        }
      }
      b70_batch_submit_async(b70);
    }
    const uint64_t emb_va[2] = {d_qkv_conv, d_qkv_conv + (16ULL << 20)};
    uint32_t ccs_done_seq[2] = {0u, 0u};
    std::vector<uint16_t> emb_c((size_t)C_CHUNK * H_DIM);
    int pb = 0;
    for (int c0 = 0; c0 < m_cnt; c0 += C_CHUNK) {
      int C = std::min(C_CHUNK, m_cnt - c0);
      for (int i = 0; i < C; ++i) {
        int tid = std::clamp(next_toks[c0 + i], 0, VOCAB - 1);
        read_file_exact(emb_fd, emb_c.data() + (size_t)i * H_DIM,
                        H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
      }
      uint64_t cur_emb = use_bcs ? emb_va[pb] : d_emb_in;
      uint32_t bcs_seq = 0u;
      if (use_bcs) {
        b70_bcs_h2d_nowait(b70, cur_emb, emb_c.data(), (size_t)C * H_DIM * 2ULL, ccs_done_seq[pb], 1, &bcs_seq);
      } else {
        b70_h2d_fast_nowait(b70, cur_emb, emb_c.data(), (size_t)C * H_DIM * 2ULL);
      }
      std::vector<int> p_seq((size_t)C), s_zero((size_t)C, 0);
      for (int i = 0; i < C; ++i) p_seq[(size_t)i] = pos0 + c0 + i;

      b70_batch_begin(b70);
      if (use_bcs && bcs_seq != 0u) b70_batch_wait_bcs(b70, bcs_seq);
      uint64_t p_va = b70_batch_reserve_ind(b70, p_seq.data(),  (size_t)C * 4);
      uint64_t s_va = b70_batch_reserve_ind(b70, s_zero.data(), (size_t)C * 4);
      // Contract pf_streams_bf16[c0..c0+C] -> d_y_tmp (FP32 prev_h)
      {
        uint64_t raw_flag = (mtp_mode & 2) ? 1ULL : 0ULL;
        uint64_t ac[7] = {pf_streams_bf16, final_norm_va, d_x_norm, d_y_tmp, (uint64_t)c0, (uint64_t)C, raw_flag};
        b70_batch_dispatch(b70, k_mhc_cont_bf, (uint32_t)C, 1, 1, 16, 1, 1, ac, 7, 1);
      }
      // mtp_eh_norm_cat -> d_kda_of16 ([C, 8192] FP16!)
      {
        uint64_t swap_flag = (mtp_mode & 1) ? 1ULL : 0ULL;
        uint64_t aeh[7] = {cur_emb, d_y_tmp, mtp.enorm, mtp.hnorm, d_kda_of16, (uint64_t)C, swap_flag};
        b70_batch_dispatch(b70, k_mtp_eh, (uint32_t)C, 1, 1, 16, 1, 1, aeh, 7, 1);
      }
      // eh_proj [8192 -> 4096] -> d_y_tmp -> input_ln -> d_x_norm
      if (eh_predeq && mtp_dir && C >= 2) {
        int K = mtp.eh_proj.K_dim, N = mtp.eh_proj.N_dim;
        uint64_t agd[6] = {d_kda_of16, w_eh_va, d_y_tmp, (uint64_t)C, (uint64_t)K, (uint64_t)N};
        uint32_t gx = (uint32_t)((N / 32) * ((C + 31) / 32));
        esimd_dispatch(e_gemm_vnni_dir, gx, vnni_opt_lx(gx), agd, 6, 1);
      } else if (eh_predeq && C >= 32) {
        int K = mtp.eh_proj.K_dim, N = mtp.eh_proj.N_dim;
        int Mp = ((C + 31) / 32) * 32;
        uint64_t ah[6] = {d_kda_of16, mtp.eh_proj.suh, d_xh_blk, (uint64_t)C, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
        uint64_t agm[9] = {d_xh_blk, w_eh_va, d_part0, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                           (uint64_t)Mp, 0ULL, (uint64_t)(N / 16)};
        uint32_t gx = (uint32_t)((N / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, gx, vnni_opt_lx(gx), agm, 9, 1);
        uint64_t ar[6] = {d_part0, mtp.eh_proj.svh, d_y_tmp, (uint64_t)C, (uint64_t)N, 1ULL};
        b70_batch_dispatch(b70, e_red, (uint32_t)(C * (N / 128)), 1, 1, 1, 1, 1, ar, 6, 1);
      } else {
        emit_exl3(d_kda_of16, mtp.eh_proj, d_y_tmp, false, C, 0, 0, eh_predeq ? 0 : d_qkv_raw, eh_predeq ? 0 : (96ULL << 20));
      }
      {
        uint64_t an[6] = {d_y_tmp, mtp.input_ln, d_x_norm, (uint64_t)C, (uint64_t)H_DIM, f32_u64(1e-5f)};
        b70_batch_dispatch(b70, k_rmsnorm, (uint32_t)C, 1, 1, 16, 1, 1, an, 6, 1);
      }
      // MTP DSA KV store + KPool compress!
      if (kv_predeq && mtp_dir && C >= 2) {
        int K = mtp.dsa.kv_a.K_dim, N = mtp.dsa.kv_a.N_dim;
        uint64_t agd[6] = {d_x_norm, w_kv_va, d_dsa_kv_raw, (uint64_t)C, (uint64_t)K, (uint64_t)N};
        uint32_t gx = (uint32_t)((N / 32) * ((C + 31) / 32));
        esimd_dispatch(e_gemm_vnni_dir, gx, vnni_opt_lx(gx), agd, 6, 1);
      } else if (kv_predeq && C >= 32) {
        int K = mtp.dsa.kv_a.K_dim, N = mtp.dsa.kv_a.N_dim;
        int Mp = ((C + 31) / 32) * 32;
        uint64_t ah[6] = {d_x_norm, mtp.dsa.kv_a.suh, d_xh_blk, (uint64_t)C, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
        uint64_t agm[9] = {d_xh_blk, w_kv_va, d_part0, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                           (uint64_t)Mp, 0ULL, (uint64_t)(N / 16)};
        uint32_t gx = (uint32_t)((N / 32) * (Mp / 32));
        esimd_dispatch(e_gemm_vnni, gx, vnni_opt_lx(gx), agm, 9, 1);
        uint64_t ar[6] = {d_part0, mtp.dsa.kv_a.svh, d_dsa_kv_raw, (uint64_t)C, (uint64_t)N, 1ULL};
        b70_batch_dispatch(b70, e_red, (uint32_t)(C * (N / 128)), 1, 1, 1, 1, 1, ar, 6, 1);
      } else {
        emit_exl3(d_x_norm, mtp.dsa.kv_a, d_dsa_kv_raw, false, C);
      }
      {
        uint64_t akv[8] = {d_dsa_kv_raw, mtp.dsa.kv_a_ln, mtp.dsa.kv_cache, mtp.dsa.kv_sc, s_va, p_va, (uint64_t)C, (uint64_t)max_ctx};
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)C, 1, 1, 16, 1, 1, akv, 8, 1);
      }
      emit_f16_gemm(mtp.dsa.wk, d_x_norm, d_dsa_idx_k, C, H_DIM, 128, 0, 0, 1.0f, 1);
      {
        uint64_t akl[5] = {d_dsa_idx_k, mtp.dsa.k_norm_w, mtp.dsa.k_norm_b, d_dsa_idx_k, (uint64_t)C};
        b70_batch_dispatch(b70, k_idx_kln, (uint32_t)C, 1, 1, 16, 1, 1, akl, 5, 1);
      }
      emit_f16_gemm(mtp.dsa.kpool_gate, d_x_norm, d_dsa_idx_g, C, H_DIM, 128, 0, 0, 1.0f, 1);
      int p0 = (pos0 + c0) >> 2, p1 = (pos0 + c0 + C) >> 2;
      if (p1 > p0) {
        uint64_t acp[8] = {d_dsa_idx_k, d_dsa_idx_g, mtp.dsa.tail_k, mtp.dsa.tail_g,
                           mtp.dsa.kpool_ape, mtp.dsa.k_pool, (uint64_t)(pos0 + c0), (uint64_t)C};
        b70_batch_dispatch(b70, k_kp_comp, (uint32_t)(p1 - p0), 1, 1, 16, 1, 1, acp, 8, 1);
      }
      uint64_t ast[6] = {d_dsa_idx_k, d_dsa_idx_g, mtp.dsa.tail_k, mtp.dsa.tail_g, (uint64_t)(pos0 + c0), (uint64_t)C};
      b70_batch_dispatch(b70, k_kp_tail, 128 / 16, 1, 1, 16, 1, 1, ast, 6, 1);
      if (use_bcs) {
        b70_batch_submit_async(b70);
        ccs_done_seq[pb] = b70_ccs_seq(b70);
        pb ^= 1;
      } else {
        b70_batch_submit(b70, 30.0);
      }
    }
    if (use_bcs) b70_batch_wait(b70, 30.0);
    if (m_cnt >= 1024) {
      fprintf(stderr, "glm53: mtp_pf T=%d in %.2f s (predeq=%d/%d bcs=%d)\n",
              m_cnt, (now_ms() - t_mp0) / 1000.0, eh_predeq ? 1 : 0, kv_predeq ? 1 : 0, use_bcs ? 1 : 0);
    }
  }

  // =========================================================================
  // Single MTP Draft Step (100% B70 VRAM resident -> ~4-5 ms/token!)
  // Uses d_mtp_prev_h[0] (FP32) + emb(in_tok) at position `mpos` -> updates d_mtp_prev_h[0] & returns Top32Pkt!
  // =========================================================================
  int mtp_draft_step(int in_tok, int mpos, Top32Pkt &out_pkt) {
    // Sprint 37C: 1-USB-transaction Pre-Recorded MTP Layer 45 (SRAM_VA_1 direct emb+meta -> ZERO copy_u4, ZERO BB/IND upload!)
    if (use_rec_kda && use_rec_dsa && !mtp_offload && !kda_multi_active && mpos >= 0 && mpos < 2048) {
      if (rec_mtp_kv_stride != active_kv_stride) {
        memset(rec_mtp_m1, 0, sizeof(rec_mtp_m1));
        rec_mtp_kv_stride = active_kv_stride;
      }
      int bkt = (mpos < 256) ? 0 : (mpos < 512) ? 1 : (mpos < 1024) ? 2 : 3;
      static constexpr int BKT_SEL[4] = {256, 512, 1024, 2048};
      B70Recorded &rm = rec_mtp_m1[bkt];
      if (!rm.bb_va) {
        const uint64_t s1_va = b70_sram_va(1);
        const uint64_t sl_va = s1_va + H_DIM * 2ULL + 0ULL;
        const uint64_t ps_va = s1_va + H_DIM * 2ULL + 4ULL;
        const uint64_t ns_va = s1_va + H_DIM * 2ULL + 8ULL;
        b70_batch_begin_record(b70);
        {
          uint64_t swap_flag = (mtp_mode & 1) ? 1ULL : 0ULL;
          uint64_t aeh[7] = {s1_va, d_mtp_prev_h, mtp.enorm, mtp.hnorm, d_mtp_eh, 1ULL, swap_flag};
          b70_batch_dispatch(b70, k_mtp_eh, 1, 1, 1, 16, 1, 1, aeh, 7, 1);
        }
        emit_exl3(d_mtp_eh, mtp.eh_proj, d_mtp_res, false, 1);
        {
          uint64_t an[6] = {d_mtp_res, mtp.input_ln, d_x_norm, 1ULL, (uint64_t)H_DIM, f32_u64(1e-5f)};
          b70_batch_dispatch(b70, k_rmsnorm, 1, 1, 1, 16, 1, 1, an, 6, 1);
        }
        emit_dsa_attn(mtp.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0,
                      nullptr, nullptr, nullptr, sl_va, ps_va, nullptr, nullptr, false, 0, ns_va, BKT_SEL[bkt]);
        {
          uint64_t aar[7] = {d_mtp_res, d_y_tmp, mtp.post_ln, d_x_norm, d_y_tmp, 1ULL, 0ULL};
          b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar, 7, 1);
        }
        // Overlapped MTP Router || Shared Expert || 8 Routed Experts (collapses 13 serial barriers -> 7!)
        {
          const Exl3MatVA &Wg = mtp.sh_gate, &Wu = mtp.sh_up, &Wd = mtp.sh_down;
          const int K = Wg.K_dim, FF = Wg.N_dim, b = Wg.bits;
          const int Pgu_s = (FF <= 2048) ? 32 : 8, Pd_s = 32, Ps_rt = 16;
          const uint64_t xh_up = d_xh_blk + (1ULL << 20);
          const uint64_t p_rt  = d_part0  + (1ULL << 20);
          // S1: Router GEMV || Sh.gate e_had || Sh.up e_had -> 1 barrier
          uint64_t art_g[8] = {mtp.router_w, d_x_norm, p_rt, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, f32_u64(1.0f), (uint64_t)Ps_rt};
          uint64_t ahg[6]   = {d_x_norm, Wg.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
          uint64_t ahu[6]   = {d_x_norm, Wu.suh, xh_up,    1ULL, (uint64_t)K, 1ULL};
          b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(((N_EXPERT + 7) / 8) * Ps_rt), 1, 1, 1, 1, 1, art_g, 8, 0);
          b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahg, 6, 0);
          b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahu, 6, 1);
          // S2: Router red || Sh.gate GEMV || Sh.up GEMV -> 1 barrier
          uint64_t art_r[6] = {p_rt, d_rt_logits, 1ULL, (uint64_t)N_EXPERT, (uint64_t)Ps_rt, f32_u64(1.0f)};
          uint64_t agg[6]   = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s};
          uint64_t agu[6]   = {xh_up,    Wu.trellis, d_part1, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s};
          b70_batch_dispatch(b70, k_f32_red, (uint32_t)((N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, art_r, 6, 0);
          b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu_s), 1, 1, 1, 1, 1, agg, 6, 0);
          b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu_s), 1, 1, 1, 1, 1, agu, 6, 1);
          // S3: k_router || Sh.SwiGLU+Had -> 1 barrier
          uint64_t art[5] = {d_rt_logits, mtp.router_b, d_rt_top_id, d_rt_top_w, 1ULL};
          uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                              1ULL, (uint64_t)FF, (uint64_t)Pgu_s, 1ULL, 0ULL};
          b70_batch_dispatch(b70, k_router, 1, 1, 1, 16, 1, 1, art, 5, 0);
          b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(FF / 128), 1, 1, 16, 1, 1, asw, 11, 1);
          // S4: Routed k_m1_had || Sh.down GEMV -> 1 barrier
          int ng = TOPK, Pgu = 8, Pd = 4;
          uint64_t a1[5]  = {d_x_norm, mtp.sc_pool, d_rt_top_id, d_moe_xh_gu, (uint64_t)ng};
          uint64_t agd[6] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd_s};
          b70_batch_dispatch(b70, k_m1_had, (uint32_t)(ng * 2 * 32), 1, 1, 16, 1, 1, a1, 5, 0);
          b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((K / 64) * Pd_s), 1, 1, 1, 1, 1, agd, 6, 1);
          // S5: Routed gu || Sh.down e_red -> 1 barrier
          if (mtp_q2_mode) {
            uint64_t a2[8] = {d_moe_xh_gu, mtp.tr_pool, d_rt_top_id, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu, 0ULL, (uint64_t)N_EXPERT};
            b70_batch_dispatch(b70, e_moe_q2_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 8, 0);
          } else {
            uint64_t a2[7] = {d_moe_xh_gu, mtp.tr_pool, d_rt_top_id, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu, 1000000ULL};
            b70_batch_dispatch(b70, e_moe_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 7, 0);
          }
          uint64_t ard[6] = {d_part0, Wd.svh, d_y_shared, 1ULL, (uint64_t)K, (uint64_t)Pd_s};
          b70_batch_dispatch(b70, e_red, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ard, 6, 1);
          // S6..S8: Routed SwiGLU -> Down -> Combine
          uint64_t a3[6] = {d_moe_part_gu, mtp.sc_pool, d_rt_top_id, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
          b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
          if (mtp_q2_mode) {
            uint64_t a4[8] = {d_moe_xh_d, mtp.tr_pool, d_rt_top_id, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd, 0ULL, (uint64_t)N_EXPERT};
            b70_batch_dispatch(b70, e_moe_q2_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 8, 1);
          } else {
            uint64_t a4[7] = {d_moe_xh_d, mtp.tr_pool, d_rt_top_id, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd, 1000000ULL};
            b70_batch_dispatch(b70, e_moe_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 7, 1);
          }
          uint64_t a5[8] = {d_moe_part_d, mtp.sc_pool, d_rt_top_id, d_rt_top_w, d_y_shared, d_y_tmp, (uint64_t)ng, (uint64_t)Pd};
          b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
        }
        {
          uint64_t wf32 = (mtp_mode & 4) ? 2ULL : 1ULL;
          uint64_t aar[7] = {d_mtp_res, d_y_tmp, mtp.shared_norm, d_h_final_f16, d_mtp_prev_h, 1ULL, wf32};
          b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar, 7, 1);
        }
        emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
        {
          uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
          b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
          uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
          b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2, 7, 1);
          uint64_t apk[7] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0), 1ULL, 0ULL};
          uint32_t lx_pk = k_pack_batch_dft->simd ? (uint32_t)k_pack_batch_dft->simd : 16u;
          uint32_t gx_pk = (17u + lx_pk - 1u) / lx_pk;
          b70_batch_dispatch(b70, k_pack_batch_dft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 7, 1);
        }
        rm = b70_batch_end_record(b70, 1);
      }
      uint8_t emb_pkt[H_DIM * 2 + 16];
      int tid = std::clamp(in_tok, 0, VOCAB - 1);
      read_file_exact(emb_fd, emb_pkt, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
      int32_t meta4[4] = {0, mpos, mpos + 1, 0};
      memcpy(emb_pkt + H_DIM * 2ULL, meta4, 16);
      uint8_t pk_buf[272];
      if (b70_sram_write_and_submit_rec_d2h(b70, 16, emb_pkt, sizeof(emb_pkt), &rm, pk_buf, sizeof(pk_buf), 15.0) < 0) return -1;
      stats.bytes_usb_h2d += sizeof(emb_pkt);
      stats.bytes_usb_d2h += sizeof(pk_buf);
      memcpy(out_pkt.ids,  pk_buf + 0,   128);
      memcpy(out_pkt.vals, pk_buf + 128, 128);
      memcpy(&out_pkt.lse, pk_buf + 256, 4);
      return 0;
    }
    uint16_t emb1[H_DIM];
    int tid = std::clamp(in_tok, 0, VOCAB - 1);
    read_file_exact(emb_fd, emb1, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    b70_h2d_fast_nowait(b70, d_emb_in, emb1, H_DIM * 2ULL);

    int sl0 = 0, kb0 = 0;
    b70_batch_begin(b70);
    uint64_t sl_va = b70_batch_reserve_ind(b70, &sl0, 4);
    uint64_t ps_va = b70_batch_reserve_ind(b70, &mpos, 4);

    // 1. mtp_eh_norm_cat -> eh_proj -> d_mtp_res -> input_ln -> d_x_norm
    {
      uint64_t swap_flag = (mtp_mode & 1) ? 1ULL : 0ULL;
      uint64_t aeh[7] = {d_emb_in, d_mtp_prev_h, mtp.enorm, mtp.hnorm, d_mtp_eh, 1ULL, swap_flag};
      b70_batch_dispatch(b70, k_mtp_eh, 1, 1, 1, 16, 1, 1, aeh, 7, 1);
    }
    emit_exl3(d_mtp_eh, mtp.eh_proj, d_mtp_res, false, 1);
    {
      uint64_t an[6] = {d_mtp_res, mtp.input_ln, d_x_norm, 1ULL, (uint64_t)H_DIM, f32_u64(1e-5f)};
      b70_batch_dispatch(b70, k_rmsnorm, 1, 1, 1, 16, 1, 1, an, 6, 1);
    }

    // 2. MTP DSA/MLA attention -> residual add + post_ln
    emit_dsa_attn(mtp.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0, &sl0, &mpos, &kb0, sl_va, ps_va);
    {
      uint64_t aar[7] = {d_mtp_res, d_y_tmp, mtp.post_ln, d_x_norm, d_y_tmp, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar, 7, 1);
    }

    // 3. MTP Router + Shared Expert (+ 8 Routed Experts on M4 Metal if mtp_offload else B70 VRAM!)
    emit_f16_gemm(mtp.router_w, d_x_norm, d_rt_logits, 1, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
    {
      uint64_t art[5] = {d_rt_logits, mtp.router_b, d_rt_top_id, d_rt_top_w, 1ULL};
      b70_batch_dispatch(b70, k_router, 1, 1, 1, 16, 1, 1, art, 5, 1);
    }

    if (mtp_offload) {
      // Sprint 12B Zero-VRAM-Tax MTP: D2H top_id/top_w/x_norm (8.2 KiB) -> overlap B70 shared || M4 Metal 8 MTP experts!
      uint64_t apk[7] = {d_rt_top_id, d_rt_top_w, d_rt_next_id, d_x_norm, b70_sram_va(0), 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_pack_a, (518u + 15u) / 16u, 1, 1, 16, 1, 1, apk, 7, 1);
      uint8_t pack_buf[8288];
      if (b70_batch_submit_and_d2h(b70, pack_buf, sizeof(pack_buf), 15.0) < 0) return -1;

      // Launch MTP shared expert ASYNC on B70 while M4 CPU+Metal computes the 8 routed MTP experts!
      b70_batch_begin(b70);
      emit_exl3_swiglu_mlp(d_x_norm, mtp.sh_gate, mtp.sh_up, mtp.sh_down, d_y_shared, 1);
      if (b70_batch_submit_async(b70) != 0) return -1;

      int32_t top_id_h[TOPK];
      float   top_w_h[TOPK];
      uint16_t x_host[H_DIM];
      memcpy(top_id_h, pack_buf, TOPK * 4);
      memcpy(top_w_h,  pack_buf + TOPK * 4, TOPK * 4);
      memcpy(x_host,   pack_buf + TOPK * 12, H_DIM * 2);

      // Resolve 8 MTP experts against persistent mtp_arena LRU (chunk 6 -> NEVER wiped by prefill, ~2.5 ms/draft!)
      int rslots[TOPK];
      std::vector<uint8_t> used_slot((size_t)mtp_ram_slots, 0);
      for (int k = 0; k < TOPK; ++k) {
        int e = top_id_h[k];
        int found = -1;
        for (int s = 0; s < mtp_ram_slots; ++s) {
          if (mtp_ring_eid[(size_t)s] == e) { found = s; break; }
        }
        rslots[k] = found;
        if (found >= 0) {
          used_slot[(size_t)found] = 1;
          mtp_ring_age[(size_t)found] = ++mtp_ring_tick;
        }
      }
      std::vector<NvmeReq> mreqs;
      for (int k = 0; k < TOPK; ++k) {
        if (rslots[k] >= 0) continue;
        int e = top_id_h[k];
        int victim = -1;
        uint64_t best_age = UINT64_MAX;
        for (int s = 0; s < mtp_ram_slots; ++s) {
          if (used_slot[(size_t)s]) continue;
          if (mtp_ring_eid[(size_t)s] < 0) { victim = s; break; }
          if (mtp_ring_age[(size_t)s] < best_age) { best_age = mtp_ring_age[(size_t)s]; victim = s; }
        }
        used_slot[(size_t)victim] = 1;
        mtp_ring_eid[(size_t)victim] = e;
        mtp_ring_age[(size_t)victim] = ++mtp_ring_tick;
        rslots[k] = victim;
        enqueue_expert_trellis_reqs(N_MAIN_EXP + e,
                                    mtp_arena + (size_t)victim * TR_SLOT_STRIDE,
                                    true, mreqs);
      }
      if (!mreqs.empty()) nvme_pool.read_batch(mreqs);

      uint32_t sls[TOPK], exs[TOPK], rws[TOPK];
      for (int k = 0; k < TOPK; ++k) {
        sls[k] = 6u * 256u + (uint32_t)rslots[k];
        exs[k] = (uint32_t)(N_MAIN_EXP + top_id_h[k]);
        rws[k] = 0u;
      }
      float y_cold_h[H_DIM];
      double gms = 0.0;
      exl3m_k3_run(metal, x_host, 1, TOPK, sls, exs, rws, top_w_h, y_cold_h, &gms);
      b70_h2d_fast_nowait(b70, d_y_cold, y_cold_h, H_DIM * 4ULL);

      // Batch 2 on B70: d_mtp_res += d_y_shared; d_mtp_res += d_y_cold + shared_norm -> lm_head + Top-32!
      b70_batch_begin(b70);
      {
        uint64_t aar0[7] = {d_mtp_res, d_y_shared, mtp.shared_norm, d_h_final_f16, d_mtp_prev_h, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar0, 7, 1);
        uint64_t wf32 = (mtp_mode & 4) ? 2ULL : 1ULL;
        uint64_t aar1[7] = {d_mtp_res, d_y_cold, mtp.shared_norm, d_h_final_f16, d_mtp_prev_h, 1ULL, wf32};
        b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar1, 7, 1);
      }
    } else {
      emit_exl3_swiglu_mlp(d_x_norm, mtp.sh_gate, mtp.sh_up, mtp.sh_down, d_y_shared, 1);

      // 4. All 8 routed experts execute on B70 immediately! (d_rt_top_id IS the exact MTP slot 0..287!)
      {
        int ng = TOPK, Pgu = 8, Pd = 4;
        uint64_t a1[5] = {d_x_norm, mtp.sc_pool, d_rt_top_id, d_moe_xh_gu, (uint64_t)ng};
        b70_batch_dispatch(b70, k_m1_had, (uint32_t)(ng * 2 * 32), 1, 1, 16, 1, 1, a1, 5, 1);
        if (mtp_q2_mode) {
          uint64_t a2[8] = {d_moe_xh_gu, mtp.tr_pool, d_rt_top_id, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu, 0ULL, (uint64_t)N_EXPERT};
          b70_batch_dispatch(b70, e_moe_q2_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 8, 1);
        } else {
          uint64_t a2[7] = {d_moe_xh_gu, mtp.tr_pool, d_rt_top_id, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu, 1000000ULL};
          b70_batch_dispatch(b70, e_moe_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 7, 1);
        }
        uint64_t a3[6] = {d_moe_part_gu, mtp.sc_pool, d_rt_top_id, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
        b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
        if (mtp_q2_mode) {
          uint64_t a4[8] = {d_moe_xh_d, mtp.tr_pool, d_rt_top_id, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd, 0ULL, (uint64_t)N_EXPERT};
          b70_batch_dispatch(b70, e_moe_q2_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 8, 1);
        } else {
          uint64_t a4[7] = {d_moe_xh_d, mtp.tr_pool, d_rt_top_id, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd, 1000000ULL};
          b70_batch_dispatch(b70, e_moe_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 7, 1);
        }
        uint64_t a5[8] = {d_moe_part_d, mtp.sc_pool, d_rt_top_id, d_rt_top_w, d_y_shared, d_y_tmp, (uint64_t)ng, (uint64_t)Pd};
        b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
      }

      // 5. Residual add + shared_head.norm -> update d_mtp_prev_h[0] & run shared lm_head + Top-32!
      {
        uint64_t wf32 = (mtp_mode & 4) ? 2ULL : 1ULL;
        uint64_t aar[7] = {d_mtp_res, d_y_tmp, mtp.shared_norm, d_h_final_f16, d_mtp_prev_h, 1ULL, wf32};
        b70_batch_dispatch(b70, k_add_rms, 1, 1, 1, 16, 1, 1, aar, 7, 1);
      }
    }
    emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
    {
      uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
      b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
      uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
      b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2, 7, 1);
      uint64_t apk[7] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0), 1ULL, 0ULL};
      uint32_t lx_pk = k_pack_batch_dft->simd ? (uint32_t)k_pack_batch_dft->simd : 16u;
      uint32_t gx_pk = (17u + lx_pk - 1u) / lx_pk;
      b70_batch_dispatch(b70, k_pack_batch_dft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 7, 1);
    }
    uint8_t pk_buf[272];
    if (b70_batch_submit_and_d2h(b70, pk_buf, sizeof(pk_buf), 15.0) < 0) return -1;
    stats.bytes_usb_d2h += sizeof(pk_buf);
    memcpy(out_pkt.ids,  pk_buf + 0,   128);
    memcpy(out_pkt.vals, pk_buf + 128, 128);
    memcpy(&out_pkt.lse, pk_buf + 256, 4);
    return 0;
  }

  void sync_b70_exp_tbl_if_dirty() {
    if (!b70_exp_tbl_dirty || !d_b70_exp_slot) return;
    b70_h2d_fast_nowait(b70, d_b70_exp_slot, exp_b70_slot.data(), (size_t)N_MAIN_EXP * sizeof(int));
    stats.bytes_usb_h2d += (size_t)N_MAIN_EXP * sizeof(int);
    b70_exp_tbl_dirty = false;
  }

  // Exact Slot-0 KDA + DSA-tail checkpoint save / restore / replay for lossless speculative rollback!
  void ckpt_save_slot0() {
    if (use_rec_kda && !kda_multi_active) {
      if (!rec_ckpt_save.bb_va) {
        b70_batch_begin_record(b70);
        for (int l = 0; l < N_LAYERS; ++l) {
          if (!layers[l].is_dsa) {
            uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
            uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {layers[l].kda.conv_pool, layers[l].kda.conv_ckpt, nc};
            uint64_t a2[3] = {layers[l].kda.S_pool,    layers[l].kda.S_ckpt,    ns};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
          } else {
            uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {layers[l].dsa.tail_k, layers[l].dsa.tail_k_ckpt, nt};
            uint64_t a2[3] = {layers[l].dsa.tail_g, layers[l].dsa.tail_g_ckpt, nt};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
          }
        }
        rec_ckpt_save = b70_batch_end_record(b70, 0);
      }
      // Strictly FIFO on CCS0 -> async submit with zero stall!
      b70_submit_recorded_async(b70, &rec_ckpt_save);
      return;
    }
    b70_batch_begin(b70);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) {
        uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
        uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
        uint64_t a1[3] = {layers[l].kda.conv_pool, layers[l].kda.conv_ckpt, nc};
        uint64_t a2[3] = {layers[l].kda.S_pool,    layers[l].kda.S_ckpt,    ns};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
      } else {
        uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
        uint64_t a1[3] = {layers[l].dsa.tail_k, layers[l].dsa.tail_k_ckpt, nt};
        uint64_t a2[3] = {layers[l].dsa.tail_g, layers[l].dsa.tail_g_ckpt, nt};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
      }
    }
    b70_batch_submit_async(b70);
  }

  // Fast 1-BB pre-recorded Slot-0 restore (used right after 100%-on-B70 self-speculative drafting before lossless verify!)
  void ckpt_restore_slot0() {
    if (use_rec_kda && !kda_multi_active) {
      if (!rec_ckpt_restore.bb_va) {
        b70_batch_begin_record(b70);
        for (int l = 0; l < N_LAYERS; ++l) {
          if (!layers[l].is_dsa) {
            uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
            uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {layers[l].kda.conv_ckpt, layers[l].kda.conv_pool, nc};
            uint64_t a2[3] = {layers[l].kda.S_ckpt,    layers[l].kda.S_pool,    ns};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
          } else {
            uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {layers[l].dsa.tail_k_ckpt, layers[l].dsa.tail_k, nt};
            uint64_t a2[3] = {layers[l].dsa.tail_g_ckpt, layers[l].dsa.tail_g, nt};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
          }
        }
        rec_ckpt_restore = b70_batch_end_record(b70, 0);
      }
      b70_submit_recorded_async(b70, &rec_ckpt_restore);
      return;
    }
    b70_batch_begin(b70);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) {
        uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
        uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
        uint64_t a1[3] = {layers[l].kda.conv_ckpt, layers[l].kda.conv_pool, nc};
        uint64_t a2[3] = {layers[l].kda.S_ckpt,    layers[l].kda.S_pool,    ns};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
      } else {
        uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
        uint64_t a1[3] = {layers[l].dsa.tail_k_ckpt, layers[l].dsa.tail_k, nt};
        uint64_t a2[3] = {layers[l].dsa.tail_g_ckpt, layers[l].dsa.tail_g, nt};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
      }
    }
    b70_batch_submit_async(b70);
  }

  // Sprint 23B: Overlapped 100%-on-B70 Zero-USB MoE sublayer (Router || Shared Expert || 8-Routed MoE)!
  // Collapses 13 serial GPU barriers down to 8 (-210 barriers/draft across 42 layers) with 100% disjoint scratch!
  void emit_draft_moe_m1(const LayerVA &L, int draft_mode) {
    const Exl3MatVA &Wg = L.mlp_gate, &Wu = L.mlp_up, &Wd = L.mlp_down;
    const int K = Wg.K_dim, FF = Wg.N_dim, b = Wg.bits;
    const int Pgu_s = 32, Pd_s = 32, Ps_rt = 32;
    const uint64_t xh_up = d_xh_blk + (1ULL << 20);
    const uint64_t p_rt  = d_part0  + (1ULL << 20); // disjoint from Sh.gate d_part0 (64 KiB) & Sh.up d_part1 (d_qkv_conv)!
    const uint64_t tbl_va  = d_b70_exp_slot + (uint64_t)L.moe_idx * (uint64_t)N_EXPERT * 4ULL;
    const uint64_t rlog_va = d_dft_rt_log   + (uint64_t)L.moe_idx * (uint64_t)TOPK * 4ULL;

    // Step 1: router_w GEMV || Sh.gate e_had || Sh.up e_had -> 1 barrier!
    {
      uint64_t art_g[8] = {L.router_w, d_x_norm, p_rt, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 0ULL, f32_u64(1.0f), (uint64_t)Ps_rt};
      uint64_t ahg[6]   = {d_x_norm, Wg.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      uint64_t ahu[6]   = {d_x_norm, Wu.suh, xh_up,    1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_f16_gemv1, (uint32_t)(((N_EXPERT + 7) / 8) * Ps_rt), 1, 1, 1, 1, 1, art_g, 8, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahg, 6, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahu, 6, 1);
    }
    // Step 2: router reduce || Sh.gate GEMV || Sh.up GEMV -> 1 barrier!
    {
      uint64_t rrt[6] = {p_rt, d_rt_logits, 1ULL, (uint64_t)N_EXPERT, (uint64_t)Ps_rt, f32_u64(1.0f)};
      uint64_t agg[6] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s};
      uint64_t agu[6] = {xh_up,    Wu.trellis, d_part1, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((N_EXPERT + 15) / 16), 1, 1, 16, 1, 1, rrt, 6, 0);
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu_s), 1, 1, 1, 1, 1, agg, 6, 0);
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu_s), 1, 1, 1, 1, 1, agu, 6, 1);
    }
    // Step 3: k_rt_b70_draft || Sh SwiGLU+Hadd -> 1 barrier!
    {
      uint64_t art[7]  = {d_rt_logits, L.router_b, tbl_va, d_dft_slots, d_dft_ws, rlog_va, (uint64_t)draft_mode};
      uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk, 1ULL, (uint64_t)FF, (uint64_t)Pgu_s, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_rt_b70_draft, 1, 1, 1, 16, 1, 1, art, 7, 0);
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(FF / 128), 1, 1, 16, 1, 1, asw, 11, 1);
    }
    // Step 4: Routed k_m1_had || Sh.down GEMV -> 1 barrier!
    constexpr int Pgu = 4, Pd = 4;
    {
      uint64_t a1[5]  = {d_x_norm, b70_sc_pool, d_dft_slots, d_moe_xh_gu, 8ULL};
      uint64_t agd[6] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd_s};
      b70_batch_dispatch(b70, k_m1_had, 8u * 2u * 32u, 1, 1, 16, 1, 1, a1, 5, 0);
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((K / 64) * Pd_s), 1, 1, 1, 1, 1, agd, 6, 1);
    }
    // Step 5: Routed K3||Q2||Q1 || Sh.down e_red -> 1 barrier!
    {
      emit_b70_moe_m1_tiered(false, d_moe_xh_gu, d_dft_slots, d_moe_part_gu, 8, Pgu, 0);
      uint64_t ard[6] = {d_part0, Wd.svh, d_y_shared, 1ULL, (uint64_t)K, (uint64_t)Pd_s};
      b70_batch_dispatch(b70, e_red, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ard, 6, 1);
    }
    // Step 6..8: Routed SwiGLU -> Down (K3||Q2||Q1) -> Combine (+ d_y_shared)
    uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, d_dft_slots, d_moe_xh_d, 8ULL, (uint64_t)Pgu};
    b70_batch_dispatch(b70, k_m1_sw, 8u * 16u, 1, 1, 16, 1, 1, a3, 6, 1);
    emit_b70_moe_m1_tiered(true, d_moe_xh_d, d_dft_slots, d_moe_part_d, 8, Pd, 1);
    uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, d_dft_slots, d_dft_ws, d_y_shared, d_y_shared, 8ULL, (uint64_t)Pd};
    b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
  }

  // Sprint 21: 100%-On-B70 Zero-USB Self-Speculative Draft Step (ALL 45 layers + LM head + Top32 + 42x8 router log!)
  // Uses pre-recorded static batches for Dense (L0..2), 10x 3-layer KDA spans, and L44+LM-head tail -> ONE 1,616 B USB D2H!
  int self_draft_step_b70(int in_tok, int pos, int draft_mode, Top32Pkt &out_pkt, int32_t *out_rt_42x8) {
    if (kda_multi_active) return -1;
    draft_mode = std::clamp(draft_mode, 0, 3);
    ensure_kv_cap(pos + 2);
    sync_b70_exp_tbl_if_dirty();

    uint8_t emb_pkt[H_DIM * 2 + 16];
    int tid = std::clamp(in_tok, 0, VOCAB - 1);
    read_file_exact(emb_fd, emb_pkt, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    int32_t meta4[4] = {0, pos, pos + 1, 0};
    memcpy(emb_pkt + H_DIM * 2ULL, meta4, 16);
    b70_h2d_fast_nowait(b70, d_emb_in, emb_pkt, sizeof(emb_pkt));
    stats.bytes_usb_h2d += sizeof(emb_pkt);

    // Sprint 25B: 4-Quarter Super-Recorded ALL-45-Layer Static Draft (pos < 2048 -> 4 submits vs 23, ZERO dynamic BB uploads!)
    if (use_rec_kda && pos < 2048) {
      const int bkt = (pos < 256) ? 0 : ((pos < 512) ? 1 : ((pos < 1024) ? 2 : 3));
      const int bkt_msel = 256 << bkt;
      const uint64_t sl0_va = d_emb_in + H_DIM * 2ULL + 0ULL;
      const uint64_t pos_va = d_emb_in + H_DIM * 2ULL + 4ULL;
      const uint64_t nsl_va = d_emb_in + H_DIM * 2ULL + 8ULL;
      static constexpr int Q_END[4] = {12, 24, 36, 45};
      static int s25_prof_cnt = 0;
      const bool do_qp = (getenv("GLM53_DRAFT_PROF") != nullptr && s25_prof_cnt == 1);
      double qt[4] = {};
      for (int q = 0; q < 4; ++q) {
        B70Recorded &rq = rec_draft_q[q][bkt][draft_mode];
        if (!rq.bb_va) {
          int l0 = (q == 0) ? 0 : Q_END[q - 1];
          int l1 = Q_END[q];
          b70_batch_begin_record(b70);
          if (q == 0) {
            uint64_t ai[3] = {d_emb_in, d_streams_f32, 1ULL};
            b70_batch_dispatch(b70, k_init_f32, 256, 1, 1, 16, 1, 1, ai, 3, 1);
          }
          for (int l = l0; l < l1; ++l) {
            const LayerVA &L = layers[l];
            if (l == 0) {
              uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, 1ULL};
              b70_batch_dispatch(b70, k_mhc_pre_part, 128, 1, 1, 16, 1, 1, a1, 4, 1);
            }
            {
              emit_mhc_pre_fin(L.hc_attn, L.input_ln, 1);
            }
            if (!L.is_dsa) {
              emit_kda_attn(L, d_x_norm, d_y_tmp, 1, false, 0, sl0_va, false);
            } else {
              emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0,
                            nullptr, nullptr, nullptr, sl0_va, pos_va, nullptr, nullptr, false, 0, nsl_va, bkt_msel);
            }
            {
              uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                  L.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
              emit_mhc_pre_fin(L.hc_ffn, L.post_ln, 1);
            }
            if (l < N_DENSE_L) {
              emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, 1);
              uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                  layers[l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
            } else {
              emit_draft_moe_m1(L, draft_mode);
              if (l + 1 < N_LAYERS) {
                uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                    layers[l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
                b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
              } else {
                uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, 1ULL, 0ULL};
                b70_batch_dispatch(b70, k_mhc_post_f32, 64, 1, 1, 16, 1, 1, ap0, 7, 1);
                uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16, d_h_final_f32, 1ULL, 0ULL};
                b70_batch_dispatch(b70, k_mhc_cont_f32, 1, 1, 1, 16, 1, 1, ac, 6, 1);
                emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
                uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
                b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
                uint64_t a2t[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
                b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2t, 7, 1);
                uint64_t apk[5] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0)};
                uint32_t lx_pk = k_pack_draft->simd ? (uint32_t)k_pack_draft->simd : 16u;
                uint32_t gx_pk = (101u + lx_pk - 1u) / lx_pk;
                b70_batch_dispatch(b70, k_pack_draft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 5, 1);
              }
            }
          }
          rq = b70_batch_end_record(b70, (q == 3) ? 1 : 0);
        }
        double tq0 = do_qp ? now_ms() : 0.0;
        if (q < 3) {
          if (b70_submit_recorded_async(b70, &rq) != 0) return -1;
          if (do_qp) { b70_batch_wait(b70, 10.0); qt[q] = now_ms() - tq0; }
        } else {
          uint8_t pk_buf[1616];
          if (b70_submit_recorded_and_d2h(b70, &rq, pk_buf, sizeof(pk_buf), 15.0) < 0) return -1;
          if (do_qp) {
            qt[3] = now_ms() - tq0;
            fprintf(stderr, "DRAFT_PROF_S25B(4Q): tot=%.2fms | Q0(L0..11)=%.2f | Q1(L12..23)=%.2f | Q2(L24..35)=%.2f | Q3(L36..44+LM)=%.2f\n",
                    qt[0]+qt[1]+qt[2]+qt[3], qt[0], qt[1], qt[2], qt[3]);
          }
          s25_prof_cnt++;
          stats.bytes_usb_d2h += sizeof(pk_buf);
          memcpy(out_pkt.ids,  pk_buf + 0,   128);
          memcpy(out_pkt.vals, pk_buf + 128, 128);
          memcpy(&out_pkt.lse, pk_buf + 256, 4);
          int32_t rt_tmp[42 * TOPK];
          memcpy(rt_tmp, pk_buf + 272, sizeof(rt_tmp));
          if (out_rt_42x8) memcpy(out_rt_42x8, rt_tmp, sizeof(rt_tmp));
          uint64_t hit_exps = 0;
          if (draft_mode == 2) hit_exps = 42ULL * TOPK;
          else {
            for (int ml = 0; ml < 42; ++ml) {
              int base_g = ml * N_EXPERT;
              for (int j = 0; j < TOPK; ++j) {
                int e = rt_tmp[ml * TOPK + j];
                if (e >= 0 && e < N_EXPERT && exp_b70_slot[(size_t)(base_g + e)] >= 0) hit_exps++;
              }
            }
          }
          stats.bytes_t1_vram += FIXED_STEP_BYTES + hit_exps * EXP_TOTAL_BYTES;
          return 0;
        }
      }
    }

    // 1. Dense Layers 0..2 (pre-recorded static batch, leaves Layer 3 Attn pre-partials ready in d_mhc_part!)
    B70Recorded &rd = rec_dense[1][0];
    if (!rd.bb_va) {
      int s0[1] = {0};
      b70_batch_begin_record(b70);
      uint64_t ai[3] = {d_emb_in, d_streams_f32, 1ULL};
      b70_batch_dispatch(b70, k_init_f32, 256, 1, 1, 16, 1, 1, ai, 3, 1);
      uint64_t rsl = b70_batch_reserve_ind(b70, s0, 4);
      for (int l = 0; l < N_DENSE_L; ++l) {
        const LayerVA &L = layers[l];
        if (l == 0) {
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, 1ULL};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, 1, 1, 16, 1, 1, a1, 4, 1);
        }
        emit_mhc_pre_fin(L.hc_attn, L.input_ln, 1);
        emit_kda_attn(L, d_x_norm, d_y_tmp, 1, false, 0, rsl, false);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L.hc_ffn, L.post_ln, 1);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, 1);
        uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            layers[l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
      }
      rd = b70_batch_end_record(b70, 0);
    }
    if (b70_submit_recorded_async(b70, &rd) != 0) return -1;

    static int draft_prof_cnt = 0;
    const bool do_dprof = (getenv("GLM53_DRAFT_PROF") != nullptr && draft_prof_cnt == 1);
    double dp_t0 = do_dprof ? now_ms() : 0.0, dp_dense = 0.0, dp_dsa = 0.0, dp_kda = 0.0, dp_tail = 0.0;
    if (do_dprof) { b70_batch_wait(b70, 10.0); dp_dense = now_ms() - dp_t0; }

    // 2. Alternating 11 dynamic DSA layers (pos-dependent) + 10 pre-recorded 3-layer KDA spans + 1 pre-recorded L44+LM tail!
    int sl_arr[1] = {0}, ps_arr[1] = {pos}, kb_arr[1] = {0};
    for (int di = 0; di < 11; ++di) {
      int dsa_l = 3 + 4 * di;
      const LayerVA &Ld = layers[dsa_l];
      double dpt = do_dprof ? now_ms() : 0.0;
      b70_batch_begin(b70);
      uint64_t sl_va = b70_batch_reserve_ind(b70, sl_arr, 4);
      uint64_t ps_va = b70_batch_reserve_ind(b70, ps_arr, 4);
      {
        emit_mhc_pre_fin(Ld.hc_attn, Ld.input_ln, 1);
      }
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0,
                    sl_arr, ps_arr, kb_arr, sl_va, ps_va, nullptr, nullptr, false);
      {
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            Ld.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(Ld.hc_ffn, Ld.post_ln, 1);
      }
      emit_draft_moe_m1(Ld, draft_mode);
      {
        uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                            layers[dsa_l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;
      if (do_dprof) { b70_batch_wait(b70, 10.0); dp_dsa += now_ms() - dpt; }

      if (di < 10) {
        double dpk = do_dprof ? now_ms() : 0.0;
        B70Recorded &rs = rec_draft_kda_span[di][draft_mode];
        if (!rs.bb_va) {
          int s0[1] = {0};
          b70_batch_begin_record(b70);
          uint64_t rsl = b70_batch_reserve_ind(b70, s0, 4);
          for (int k = 1; k <= 3; ++k) {
            int lk = dsa_l + k;
            const LayerVA &Lk = layers[lk];
            emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, 1);
            emit_kda_attn(Lk, d_x_norm, d_y_tmp, 1, false, 0, rsl, false);
            uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                Lk.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
            emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, 1);
            emit_draft_moe_m1(Lk, draft_mode);
            uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                layers[lk + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
          }
          rs = b70_batch_end_record(b70, 0);
        }
        if (b70_submit_recorded_async(b70, &rs) != 0) return -1;
        if (do_dprof) { b70_batch_wait(b70, 10.0); dp_kda += now_ms() - dpk; }
      }
    }

    // 3. Tail: Layer 44 (KDA MoE) + Final Contract/Norm + LM Head + Top32 + pack_draft_out_d2h (ONE 1,616 B USB D2H!)
    double dptail0 = do_dprof ? now_ms() : 0.0;
    B70Recorded &rt = rec_draft_tail[draft_mode];
    if (!rt.bb_va) {
      int s0[1] = {0};
      const LayerVA &L44 = layers[44];
      b70_batch_begin_record(b70);
      uint64_t rsl = b70_batch_reserve_ind(b70, s0, 4);
      {
        emit_mhc_pre_fin(L44.hc_attn, L44.input_ln, 1);
      }
      emit_kda_attn(L44, d_x_norm, d_y_tmp, 1, false, 0, rsl, false);
      {
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L44.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L44.hc_ffn, L44.post_ln, 1);
      }
      emit_draft_moe_m1(L44, draft_mode);
      {
        uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_f32, 64, 1, 1, 16, 1, 1, ap0, 7, 1);
        uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16, d_h_final_f32, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_cont_f32, 1, 1, 1, 16, 1, 1, ac, 6, 1);
      }
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
      {
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
        b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2, 7, 1);
        uint64_t apk[5] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0)};
        uint32_t lx_pk = k_pack_draft->simd ? (uint32_t)k_pack_draft->simd : 16u;
        uint32_t gx_pk = (101u + lx_pk - 1u) / lx_pk;
        b70_batch_dispatch(b70, k_pack_draft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 5, 1);
      }
      rt = b70_batch_end_record(b70, 1);
    }
    uint8_t pk_buf[1616];
    if (b70_submit_recorded_and_d2h(b70, &rt, pk_buf, sizeof(pk_buf), 15.0) < 0) return -1;
    if (do_dprof) {
      dp_tail = now_ms() - dptail0;
      fprintf(stderr, "DRAFT_PROF_M1: tot=%.2fms | dense(3L)=%.2fms | 11xDSA=%.2fms(%.2f/L) | 30xKDA=%.2fms(%.2f/L) | L44+LM=%.2fms\n",
              dp_dense + dp_dsa + dp_kda + dp_tail, dp_dense, dp_dsa, dp_dsa / 11.0, dp_kda, dp_kda / 30.0, dp_tail);
    }
    draft_prof_cnt++;
    stats.bytes_usb_d2h += sizeof(pk_buf);
    memcpy(out_pkt.ids,  pk_buf + 0,   128);
    memcpy(out_pkt.vals, pk_buf + 128, 128);
    memcpy(&out_pkt.lse, pk_buf + 256, 4);
    int32_t rt_tmp[42 * TOPK];
    memcpy(rt_tmp, pk_buf + 272, sizeof(rt_tmp));
    if (out_rt_42x8) memcpy(out_rt_42x8, rt_tmp, sizeof(rt_tmp));

    // Exact Tier-1 B70 VRAM bandwidth accounting for this draft step!
    uint64_t hit_exps = 0;
    if (draft_mode == 2) {
      hit_exps = 42ULL * TOPK;
    } else {
      for (int ml = 0; ml < 42; ++ml) {
        int base_g = ml * N_EXPERT;
        for (int j = 0; j < TOPK; ++j) {
          int e = rt_tmp[ml * TOPK + j];
          if (e >= 0 && e < N_EXPERT && exp_b70_slot[(size_t)(base_g + e)] >= 0) hit_exps++;
        }
      }
    }
    stats.bytes_t1_vram += FIXED_STEP_BYTES + hit_exps * EXP_TOTAL_BYTES;
    return 0;
  }

  // Sprint 23C: Generalized 100%-On-B70 Zero-USB Self-Spec Draft Step for ANY active slot (0..MAX_SLOTS-1)!
  int self_draft_step_b70_slot(int slot_id, int kv_base, int in_tok, int pos, int draft_mode,
                               Top32Pkt &out_pkt, int32_t *out_rt_42x8) {
    if (slot_id == 0 && kv_base == 0 && !kda_multi_active) {
      return self_draft_step_b70(in_tok, pos, draft_mode, out_pkt, out_rt_42x8);
    }
    draft_mode = std::clamp(draft_mode, 0, 3);
    sync_b70_exp_tbl_if_dirty();

    uint16_t emb1[H_DIM];
    int tid = std::clamp(in_tok, 0, VOCAB - 1);
    read_file_exact(emb_fd, emb1, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    b70_h2d_fast_nowait(b70, d_emb_in, emb1, H_DIM * 2ULL);
    stats.bytes_usb_h2d += H_DIM * 2ULL;

    int sl_arr[1] = {slot_id}, ps_arr[1] = {pos}, kb_arr[1] = {kv_base};
    // 1. Dense Layers 0..2
    {
      b70_batch_begin(b70);
      uint64_t ai[3] = {d_emb_in, d_streams_f32, 1ULL};
      b70_batch_dispatch(b70, k_init_f32, 256, 1, 1, 16, 1, 1, ai, 3, 1);
      uint64_t rsl = b70_batch_reserve_ind(b70, sl_arr, 4);
      for (int l = 0; l < N_DENSE_L; ++l) {
        const LayerVA &L = layers[l];
        if (l == 0) {
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, 1ULL};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, 1, 1, 16, 1, 1, a1, 4, 1);
        }
        emit_mhc_pre_fin(L.hc_attn, L.input_ln, 1);
        emit_kda_attn(L, d_x_norm, d_y_tmp, 1, false, slot_id, rsl, false);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L.hc_ffn, L.post_ln, 1);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, 1);
        uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            layers[l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;
    }
    // 2. 11 DSA + 10x 3-layer KDA spans
    for (int di = 0; di < 11; ++di) {
      int dsa_l = 3 + 4 * di;
      const LayerVA &Ld = layers[dsa_l];
      b70_batch_begin(b70);
      uint64_t sl_va = b70_batch_reserve_ind(b70, sl_arr, 4);
      uint64_t ps_va = b70_batch_reserve_ind(b70, ps_arr, 4);
      {
        emit_mhc_pre_fin(Ld.hc_attn, Ld.input_ln, 1);
      }
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0,
                    sl_arr, ps_arr, kb_arr, sl_va, ps_va, nullptr, nullptr, false);
      {
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            Ld.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(Ld.hc_ffn, Ld.post_ln, 1);
      }
      emit_draft_moe_m1(Ld, draft_mode);
      {
        uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                            layers[dsa_l + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;

      if (di < 10) {
        b70_batch_begin(b70);
        uint64_t rsl = b70_batch_reserve_ind(b70, sl_arr, 4);
        for (int k = 1; k <= 3; ++k) {
          int lk = dsa_l + k;
          const LayerVA &Lk = layers[lk];
          emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, 1);
          emit_kda_attn(Lk, d_x_norm, d_y_tmp, 1, false, slot_id, rsl, false);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              Lk.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, 1);
          emit_draft_moe_m1(Lk, draft_mode);
          uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                              layers[lk + 1].hc_attn.fn_f16, d_mhc_part, 1ULL, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app2, 9, 1);
        }
        if (b70_batch_submit_async(b70) != 0) return -1;
      }
    }
    // 3. Tail: L44 + LM head + Top32 + pack_draft_out_d2h (1,616 B D2H!)
    b70_batch_begin(b70);
    {
      const LayerVA &L44 = layers[44];
      uint64_t rsl = b70_batch_reserve_ind(b70, sl_arr, 4);
      emit_mhc_pre_fin(L44.hc_attn, L44.input_ln, 1);
      emit_kda_attn(L44, d_x_norm, d_y_tmp, 1, false, slot_id, rsl, false);
      uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                          L44.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app1, 9, 1);
      emit_mhc_pre_fin(L44.hc_ffn, L44.post_ln, 1);
      emit_draft_moe_m1(L44, draft_mode);
      uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_f32, 64, 1, 1, 16, 1, 1, ap0, 7, 1);
      uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16, d_h_final_f32, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_mhc_cont_f32, 1, 1, 1, 16, 1, 1, ac, 6, 1);
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, 1);
      uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, 1ULL, (uint64_t)VOCAB};
      b70_batch_dispatch(b70, k_tk1, 64, 1, 1, 16, 1, 1, a1, 6, 1);
      uint64_t a2t[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, 1ULL};
      b70_batch_dispatch(b70, k_tk2, 1, 1, 1, 16, 1, 1, a2t, 7, 1);
      uint64_t apk[5] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0)};
      uint32_t lx_pk = k_pack_draft->simd ? (uint32_t)k_pack_draft->simd : 16u;
      uint32_t gx_pk = (101u + lx_pk - 1u) / lx_pk;
      b70_batch_dispatch(b70, k_pack_draft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 5, 1);
    }
    uint8_t pk_buf[1616];
    if (b70_batch_submit_and_d2h(b70, pk_buf, sizeof(pk_buf), 15.0) < 0) return -1;
    stats.bytes_usb_d2h += sizeof(pk_buf);
    memcpy(out_pkt.ids,  pk_buf + 0,   128);
    memcpy(out_pkt.vals, pk_buf + 128, 128);
    memcpy(&out_pkt.lse, pk_buf + 256, 4);
    int32_t rt_tmp[42 * TOPK];
    memcpy(rt_tmp, pk_buf + 272, sizeof(rt_tmp));
    if (out_rt_42x8) memcpy(out_rt_42x8, rt_tmp, sizeof(rt_tmp));
    uint64_t routed_bytes = 0;
    const uint64_t avg_b = (n_b70_experts > 0)
        ? ((uint64_t)n_k3_experts * EXP_TOTAL_BYTES + (uint64_t)n_q2_experts * Q2_TOTAL_BYTES + (uint64_t)n_q1_experts * Q1_TOTAL_BYTES) / (uint64_t)n_b70_experts
        : EXP_TOTAL_BYTES;
    if (draft_mode == 2) routed_bytes = 42ULL * TOPK * avg_b;
    else {
      for (int ml = 0; ml < 42; ++ml) {
        int base_g = ml * N_EXPERT;
        int hits_l = 0;
        for (int j = 0; j < TOPK; ++j) {
          int e = rt_tmp[ml * TOPK + j];
          int bsl = (e >= 0 && e < N_EXPERT) ? exp_b70_slot[(size_t)(base_g + e)] : -1;
          if (bsl >= 0) { routed_bytes += slot_total_bytes(bsl); hits_l++; }
        }
        if (draft_mode == 3 && hits_l < 6) routed_bytes += (uint64_t)(6 - hits_l) * avg_b;
      }
    }
    stats.bytes_t1_vram += FIXED_STEP_BYTES + routed_bytes;
    return 0;
  }

  // Sprint 37A+37C: 100%-Bit-Exact Pre-Recorded Hybrid Batch B (Overlapped Shared || Routed + 100%-Inline CS-Patched Renorm!)
  // ptrs[0..4] static per-layer VA table; r0..r5 live at COMPUTE_WALKER inline_b[8..31] (ZERO Indirect/L3 cache!)
  void emit_hyb_b_rec(const LayerVA &L, int M, uint64_t *out_patch_vram) {
    const uint64_t ptrs_va = d_hyb_ren_ptrs + (uint64_t)L.moe_idx * 64ULL;
    const uint64_t one_f   = 0x3F800000ULL;
    if (M >= 2 && M <= 4) {
      // Sprint 37C: 100% Disjoint Shared || Routed MoE Overlap (collapses 13 serial GPU barriers -> 7!)
      const Exl3MatVA &Wg = L.mlp_gate, &Wu = L.mlp_up, &Wd = L.mlp_down;
      const int K = Wg.K_dim, FF = Wg.N_dim, b = Wg.bits;
      const int MB = 4, NT = 2, Mp = 4;
      B70Kernel *dk = e_dpas4[b];
      const int Pgu_s = (FF <= 2048) ? sh_mb4_p : 4, Pd_s = sh_mb4_p;
      const uint64_t xh_up = d_xh_blk + (1ULL << 20);
      const uint64_t va_sl = d_moe_meta + 0ULL;
      const uint64_t va_cn = d_moe_meta + 256ULL;
      const uint64_t va_rw = d_moe_meta + 512ULL;
      const uint64_t va_ws = d_moe_meta + 1024ULL;
      const uint64_t va_at = d_moe_meta + 1536ULL;
      const uint64_t va_co = d_moe_meta + 1792ULL;
      const uint64_t va_cg = d_moe_meta + 2048ULL;
      const int max_g = M * TOPK;
      const int Pgu = moe_mb4_p, Pd = moe_mb4_p;

      // S1: k_rt_hyb_ren (save patch_vram immediately!) || Sh.gate e_had || Sh.up e_had -> 1 barrier
      uint64_t art[7] = {ptrs_va, one_f, one_f, one_f, one_f, one_f, one_f};
      b70_batch_dispatch(b70, k_rt_hyb_ren, (uint32_t)M, 1, 1, 16, 1, 1, art, 7, 0);
      if (out_patch_vram) *out_patch_vram = b70_batch_last_arg_vram(b70, k_rt_hyb_ren, 1);
      uint64_t ahg[6] = {d_x_norm, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      uint64_t ahu[6] = {d_x_norm, Wu.suh, xh_up,    (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);

      // S2: k_grp_dft_mb4 || Sh.gate DPAS || Sh.up DPAS -> 1 barrier
      uint64_t agrp[12] = {d_dft_slots, d_dft_ws, va_sl, va_cn, va_rw, va_ws,
                           va_at, va_co, va_cg, 0ULL, (uint64_t)M, (uint64_t)max_g};
      uint64_t agg[8] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp};
      uint64_t agu[8] = {xh_up,    Wu.trellis, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp};
      b70_batch_dispatch(b70, k_grp_dft_mb4, 1, 1, 1, 16, 1, 1, agrp, 12, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu_s), 1, 1, 1, 1, 1, agg, 8, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu_s), 1, 1, 1, 1, 1, agu, 8, 1);

      // S3: k_grp_had || Sh.SwiGLU+Had -> 1 barrier
      uint64_t ahad[8] = {d_x_norm, b70_sc_pool, va_sl, va_cn, va_rw, d_moe_xh_gu, (uint64_t)max_g, 4ULL};
      uint64_t asw_s[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                            (uint64_t)M, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp, 1ULL};
      b70_batch_dispatch(b70, k_grp_had, (uint32_t)(max_g * 2 * 32), 1, 1, 16, 1, 1, ahad, 8, 0);
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(M * (FF / 128)), 1, 1, 16, 1, 1, asw_s, 11, 1);

      // S4: Routed gu (K3||Q2) || Sh.down DPAS -> 1 barrier
      emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, va_sl, va_cn, d_moe_part_gu, max_g, Pgu, 0);
      uint64_t agd[8] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)M, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd_s, (uint64_t)Mp};
      b70_batch_dispatch(b70, dk, (uint32_t)(((K / 16) / NT) * (Mp / MB) * Pd_s), 1, 1, 1, 1, 1, agd, 8, 1);

      // S5: Routed k_grp_sw || Sh.down e_red -> 1 barrier
      uint64_t asw[8] = {d_moe_part_gu, b70_sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)max_g, (uint64_t)Pgu, 4ULL};
      uint64_t ard[6] = {d_part0, Wd.svh, d_y_shared, (uint64_t)M, (uint64_t)K, (uint64_t)Pd_s};
      b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(max_g * 16), 1, 1, 16, 1, 1, asw, 8, 0);
      b70_batch_dispatch(b70, e_red, (uint32_t)(M * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);

      // S6..S8: Routed dn -> k_grp_dn -> k_csr_acc (+= d_y_shared)
      emit_b70_moe_mb4_tiered(true, d_moe_xh_d, va_sl, va_cn, d_moe_part_d, max_g, Pd, 1);
      uint64_t afw[9] = {d_moe_part_d, b70_sc_pool, va_sl, va_cn, va_ws, d_moe_y_grp, (uint64_t)max_g, (uint64_t)Pd, 4ULL};
      b70_batch_dispatch(b70, k_grp_dn, (uint32_t)(max_g * 32), 1, 1, 16, 1, 1, afw, 9, 1);
      uint64_t acsr[6] = {d_moe_y_grp, va_at, va_co, va_cg, d_y_shared, (uint64_t)M};
      b70_batch_dispatch(b70, k_csr_acc, (uint32_t)(M * 256), 1, 1, 16, 1, 1, acsr, 6, 1);
      return;
    }
    emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_shared, M);
    uint64_t art[7] = {ptrs_va, one_f, one_f, one_f, one_f, one_f, one_f};
    b70_batch_dispatch(b70, k_rt_hyb_ren, (uint32_t)M, 1, 1, 16, 1, 1, art, 7, 1);
    if (out_patch_vram) *out_patch_vram = b70_batch_last_arg_vram(b70, k_rt_hyb_ren, 1);
    if (M == 1) {
      constexpr int Pgu = 8, Pd = 4;
      uint64_t a1[5] = {d_x_norm, b70_sc_pool, d_dft_slots, d_moe_xh_gu, 8ULL};
      b70_batch_dispatch(b70, k_m1_had, 8u * 2u * 32u, 1, 1, 16, 1, 1, a1, 5, 1);
      emit_b70_moe_m1_tiered(false, d_moe_xh_gu, d_dft_slots, d_moe_part_gu, 8, Pgu, 1);
      uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, d_dft_slots, d_moe_xh_d, 8ULL, (uint64_t)Pgu};
      b70_batch_dispatch(b70, k_m1_sw, 8u * 16u, 1, 1, 16, 1, 1, a3, 6, 1);
      emit_b70_moe_m1_tiered(true, d_moe_xh_d, d_dft_slots, d_moe_part_d, 8, Pd, 1);
      uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, d_dft_slots, d_dft_ws, d_y_shared, d_y_shared, 8ULL, (uint64_t)Pd};
      b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
      return;
    }
    const uint64_t va_sl = d_moe_meta + 0ULL;
    const uint64_t va_cn = d_moe_meta + 256ULL;
    const uint64_t va_rw = d_moe_meta + 512ULL;
    const uint64_t va_ws = d_moe_meta + 1024ULL;
    const uint64_t va_at = d_moe_meta + 1536ULL;
    const uint64_t va_co = d_moe_meta + 1792ULL;
    const uint64_t va_cg = d_moe_meta + 2048ULL;
    constexpr int Pgu = 4, Pd = 4;
    for (int m0 = 0; m0 < M; m0 += 4) {
      int m_cnt = std::min(4, M - m0);
      int max_g = m_cnt * TOPK;
      uint64_t agrp[12] = {d_dft_slots, d_dft_ws, va_sl, va_cn, va_rw, va_ws,
                           va_at, va_co, va_cg, (uint64_t)m0, (uint64_t)m_cnt, (uint64_t)max_g};
      b70_batch_dispatch(b70, k_grp_dft_mb4, 1, 1, 1, 16, 1, 1, agrp, 12, 1);
      uint64_t ahad[8] = {d_x_norm, b70_sc_pool, va_sl, va_cn, va_rw, d_moe_xh_gu, (uint64_t)max_g, 4ULL};
      b70_batch_dispatch(b70, k_grp_had, (uint32_t)(max_g * 2 * 32), 1, 1, 16, 1, 1, ahad, 8, 1);
      emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, va_sl, va_cn, d_moe_part_gu, max_g, Pgu, 1);
      uint64_t asw[8] = {d_moe_part_gu, b70_sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)max_g, (uint64_t)Pgu, 4ULL};
      b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(max_g * 16), 1, 1, 16, 1, 1, asw, 8, 1);
      emit_b70_moe_mb4_tiered(true, d_moe_xh_d, va_sl, va_cn, d_moe_part_d, max_g, Pd, 1);
      uint64_t afw[9] = {d_moe_part_d, b70_sc_pool, va_sl, va_cn, va_ws, d_moe_y_grp, (uint64_t)max_g, (uint64_t)Pd, 4ULL};
      b70_batch_dispatch(b70, k_grp_dn, (uint32_t)(max_g * 32), 1, 1, 16, 1, 1, afw, 9, 1);
      uint64_t acsr[6] = {d_moe_y_grp, va_at, va_co, va_cg, d_y_shared, (uint64_t)m_cnt};
      b70_batch_dispatch(b70, k_csr_acc, (uint32_t)(m_cnt * 256), 1, 1, 16, 1, 1, acsr, 6, 1);
    }
  }

  // Sprint 29C: Batched Multi-Token (M = 1..8) 100%-On-B70 Grouped XMX DPAS Draft/P6 MoE Sublayer!
  // Deduplicates M*8 expert picks ON-GPU via k_grp_dft_mb4 -> 1 wave (M<=4) or 2 waves (M=5..8) of e_moe_gu4/e_moe_dn4!
  // 1.8x less VRAM reads than ungrouped M1 GEMVs, ZERO USB round-trips!
  void emit_draft_moe_mc(const LayerVA &L, int M, int draft_mode, bool skip_router_gemm = false) {
    if (M == 1) { emit_draft_moe_m1(L, draft_mode); return; }
    if (M >= 2 && M <= 4 && !skip_router_gemm) {
      // Sprint 37C: 100% Disjoint Router || Shared || Routed Overlap for Zero-USB MoE (collapses 14 serial barriers -> 8!)
      const Exl3MatVA &Wg = L.mlp_gate, &Wu = L.mlp_up, &Wd = L.mlp_down;
      const int K = Wg.K_dim, FF = Wg.N_dim, b = Wg.bits;
      const int MB = 4, NT = 2, Mp = 4;
      B70Kernel *dk = e_dpas4[b];
      const int Pgu_s = (FF <= 2048) ? sh_mb4_p : 4, Pd_s = sh_mb4_p, Ps_rt = 16;
      const uint64_t xh_up = d_xh_blk + (1ULL << 20);
      const uint64_t p_rt  = d_part0  + (1ULL << 20);
      const uint64_t tbl_va = d_b70_exp_slot + (uint64_t)L.moe_idx * (uint64_t)N_EXPERT * 4ULL;
      const uint64_t va_sl = d_moe_meta + 0ULL;
      const uint64_t va_cn = d_moe_meta + 256ULL;
      const uint64_t va_rw = d_moe_meta + 512ULL;
      const uint64_t va_ws = d_moe_meta + 1024ULL;
      const uint64_t va_at = d_moe_meta + 1536ULL;
      const uint64_t va_co = d_moe_meta + 1792ULL;
      const uint64_t va_cg = d_moe_meta + 2048ULL;
      const int max_g = M * TOPK;
      const int Pgu = moe_mb4_p, Pd = moe_mb4_p;

      // S1: Router e_f16_32 || Sh.gate e_had || Sh.up e_had -> 1 barrier
      uint64_t art_g[10] = {L.router_w, d_x_norm, p_rt, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)N_EXPERT,
                            0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Ps_rt};
      uint64_t ahg[6] = {d_x_norm, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      uint64_t ahu[6] = {d_x_norm, Wu.suh, xh_up,    (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
      b70_batch_dispatch(b70, e_f16_32, (uint32_t)(((N_EXPERT + 31) / 32) * Ps_rt), 1, 1, 1, 1, 1, art_g, 10, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 0);
      b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);

      // S2: Router k_f32_red || Sh.gate DPAS || Sh.up DPAS -> 1 barrier
      uint64_t art_r[6] = {p_rt, d_rt_logits, (uint64_t)M, (uint64_t)N_EXPERT, (uint64_t)Ps_rt, f32_u64(1.0f)};
      uint64_t agg[8] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp};
      uint64_t agu[8] = {xh_up,    Wu.trellis, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)(((M * N_EXPERT) + 15) / 16), 1, 1, 16, 1, 1, art_r, 6, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu_s), 1, 1, 1, 1, 1, agg, 8, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu_s), 1, 1, 1, 1, 1, agu, 8, 1);

      // S3: k_rt_b70_draft (M rows) || Sh.SwiGLU+Had -> 1 barrier
      for (int m = 0; m < M; ++m) {
        uint64_t rt_in  = d_rt_logits  + (uint64_t)m * N_EXPERT * 4ULL;
        uint64_t sl_out = d_dft_slots  + (uint64_t)m * 64ULL;
        uint64_t ws_out = d_dft_ws     + (uint64_t)m * 64ULL;
        uint64_t rl_out = d_dft_rt_log + ((uint64_t)m * 42ULL + (uint64_t)L.moe_idx) * TOPK * 4ULL;
        uint64_t art[7] = {rt_in, L.router_b, tbl_va, sl_out, ws_out, rl_out, (uint64_t)draft_mode};
        b70_batch_dispatch(b70, k_rt_b70_draft, 1, 1, 1, 16, 1, 1, art, 7, 0);
      }
      uint64_t asw_s[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                            (uint64_t)M, (uint64_t)FF, (uint64_t)Pgu_s, (uint64_t)Mp, 1ULL};
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(M * (FF / 128)), 1, 1, 16, 1, 1, asw_s, 11, 1);

      // S4: k_grp_dft_mb4 || Sh.down DPAS -> 1 barrier
      uint64_t agrp[12] = {d_dft_slots, d_dft_ws, va_sl, va_cn, va_rw, va_ws,
                           va_at, va_co, va_cg, 0ULL, (uint64_t)M, (uint64_t)max_g};
      uint64_t agd[8] = {d_xh_blk, Wd.trellis, d_part0, (uint64_t)M, (uint64_t)FF, (uint64_t)K, (uint64_t)Pd_s, (uint64_t)Mp};
      b70_batch_dispatch(b70, k_grp_dft_mb4, 1, 1, 1, 16, 1, 1, agrp, 12, 0);
      b70_batch_dispatch(b70, dk, (uint32_t)(((K / 16) / NT) * (Mp / MB) * Pd_s), 1, 1, 1, 1, 1, agd, 8, 1);

      // S5: k_grp_had || Sh.down e_red -> 1 barrier
      uint64_t ahad[8] = {d_x_norm, b70_sc_pool, va_sl, va_cn, va_rw, d_moe_xh_gu, (uint64_t)max_g, 4ULL};
      uint64_t ard[6]  = {d_part0, Wd.svh, d_y_shared, (uint64_t)M, (uint64_t)K, (uint64_t)Pd_s};
      b70_batch_dispatch(b70, k_grp_had, (uint32_t)(max_g * 2 * 32), 1, 1, 16, 1, 1, ahad, 8, 0);
      b70_batch_dispatch(b70, e_red, (uint32_t)(M * (K / 128)), 1, 1, 1, 1, 1, ard, 6, 1);

      // S6..S9: Routed gu -> sw -> dn -> k_grp_dn -> k_csr_acc (+= d_y_shared)
      emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, va_sl, va_cn, d_moe_part_gu, max_g, Pgu, 1);
      uint64_t asw[8] = {d_moe_part_gu, b70_sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)max_g, (uint64_t)Pgu, 4ULL};
      b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(max_g * 16), 1, 1, 16, 1, 1, asw, 8, 1);
      emit_b70_moe_mb4_tiered(true, d_moe_xh_d, va_sl, va_cn, d_moe_part_d, max_g, Pd, 1);
      uint64_t afw[9] = {d_moe_part_d, b70_sc_pool, va_sl, va_cn, va_ws, d_moe_y_grp, (uint64_t)max_g, (uint64_t)Pd, 4ULL};
      b70_batch_dispatch(b70, k_grp_dn, (uint32_t)(max_g * 32), 1, 1, 16, 1, 1, afw, 9, 1);
      uint64_t acsr[6] = {d_moe_y_grp, va_at, va_co, va_cg, d_y_shared, (uint64_t)M};
      b70_batch_dispatch(b70, k_csr_acc, (uint32_t)(M * 256), 1, 1, 16, 1, 1, acsr, 6, 1);
      return;
    }
    emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_shared, M);
    if (!skip_router_gemm) {
      emit_f16_gemm(L.router_w, d_x_norm, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1, 1);
    }
    const uint64_t tbl_va = d_b70_exp_slot + (uint64_t)L.moe_idx * (uint64_t)N_EXPERT * 4ULL;
    for (int m = 0; m < M; ++m) {
      uint64_t rt_in  = d_rt_logits  + (uint64_t)m * N_EXPERT * 4ULL;
      uint64_t sl_out = d_dft_slots  + (uint64_t)m * 64ULL;
      uint64_t ws_out = d_dft_ws     + (uint64_t)m * 64ULL;
      uint64_t rl_out = d_dft_rt_log + ((uint64_t)m * 42ULL + (uint64_t)L.moe_idx) * TOPK * 4ULL;
      uint64_t art[7] = {rt_in, L.router_b, tbl_va, sl_out, ws_out, rl_out, (uint64_t)draft_mode};
      b70_batch_dispatch(b70, k_rt_b70_draft, 1, 1, 1, 16, 1, 1, art, 7, (m + 1 == M) ? 1 : 0);
    }
    const uint64_t va_sl   = d_moe_meta + 0ULL;
    const uint64_t va_cn   = d_moe_meta + 256ULL;
    const uint64_t va_rw   = d_moe_meta + 512ULL;
    const uint64_t va_ws   = d_moe_meta + 1024ULL;
    const uint64_t va_at   = d_moe_meta + 1536ULL;
    const uint64_t va_co   = d_moe_meta + 1792ULL;
    const uint64_t va_cg   = d_moe_meta + 2048ULL;
    constexpr int Pgu = 4, Pd = 4;
    for (int m0 = 0; m0 < M; m0 += 4) {
      int m_cnt = std::min(4, M - m0);
      int max_g = m_cnt * TOPK; // 8, 16, 24, or 32 (all fit easily in d_moe_* at MB=4, P=4!)
      uint64_t agrp[12] = {d_dft_slots, d_dft_ws, va_sl, va_cn, va_rw, va_ws,
                           va_at, va_co, va_cg, (uint64_t)m0, (uint64_t)m_cnt, (uint64_t)max_g};
      b70_batch_dispatch(b70, k_grp_dft_mb4, 1, 1, 1, 16, 1, 1, agrp, 12, 1);

      uint64_t ahad[8] = {d_x_norm, b70_sc_pool, va_sl, va_cn, va_rw, d_moe_xh_gu, (uint64_t)max_g, 4ULL};
      b70_batch_dispatch(b70, k_grp_had, (uint32_t)(max_g * 2 * 32), 1, 1, 16, 1, 1, ahad, 8, 1);

      emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, va_sl, va_cn, d_moe_part_gu, max_g, Pgu, 1);

      uint64_t asw[8] = {d_moe_part_gu, b70_sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)max_g, (uint64_t)Pgu, 4ULL};
      b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(max_g * 16), 1, 1, 16, 1, 1, asw, 8, 1);

      emit_b70_moe_mb4_tiered(true, d_moe_xh_d, va_sl, va_cn, d_moe_part_d, max_g, Pd, 1);

      uint64_t afw[9] = {d_moe_part_d, b70_sc_pool, va_sl, va_cn, va_ws, d_moe_y_grp, (uint64_t)max_g, (uint64_t)Pd, 4ULL};
      b70_batch_dispatch(b70, k_grp_dn, (uint32_t)(max_g * 32), 1, 1, 16, 1, 1, afw, 9, 1);

      uint64_t acsr[6] = {d_moe_y_grp, va_at, va_co, va_cg, d_y_shared, (uint64_t)m_cnt};
      b70_batch_dispatch(b70, k_csr_acc, (uint32_t)(m_cnt * 256), 1, 1, 16, 1, 1, acsr, 6, 1);
    }
  }

  // Sprint 29C+31A: 100%-On-B70 Zero-USB Batched Decode / MTP-Verify / C4 Step (M = 1..8) + Optional P8 11-DSA Hybrid!
  // Pre-records Dense L0..2, 10x 3-layer KDA spans, and L44+LM+pack_batch_draft_out_d2h -> 0 or 11 USB round-trips!
  int step_b70_only_batch(int M, const int *slot_ids, const int *pos_ids, const int *kv_bases,
                          const int *token_ids, int draft_mode, bool save_replay, bool save_h_for_mtp,
                          Top32Pkt *out_pkts, int32_t *out_rt_Mx42x8, bool hyb_dsa = false) {
    if (M < 1 || M > 8) return -1;
    draft_mode = std::clamp(draft_mode, 0, 3);
    bool all_slot0 = !kda_multi_active;
    for (int m = 0; m < M; ++m) if (slot_ids[m] != 0 || kv_bases[m] != 0) all_slot0 = false;
    if (!hyb_dsa && M == 1 && all_slot0 && !save_replay && !save_h_for_mtp) {
      return self_draft_step_b70(token_ids[0], pos_ids[0], draft_mode, out_pkts[0], out_rt_Mx42x8);
    }
    sync_b70_exp_tbl_if_dirty();

    uint8_t emb_pkt[8 * H_DIM * 2 + 32];
    const size_t emb_b = (size_t)M * H_DIM * 2ULL;
    for (int m = 0; m < M; ++m) {
      int tid = std::clamp(token_ids[m], 0, VOCAB - 1);
      read_file_exact(emb_fd, emb_pkt + (size_t)m * H_DIM * 2ULL, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    }
    int32_t sl_pad[8] = {};
    for (int m = 0; m < M; ++m) sl_pad[m] = slot_ids[m];
    memcpy(emb_pkt + emb_b, sl_pad, 32);
    b70_h2d_fast_nowait(b70, d_emb_in, emb_pkt, emb_b + 32);
    stats.bytes_usb_h2d += emb_b + 32;
    const uint64_t m_sl_va = d_emb_in + emb_b;

    const bool use_rec = (all_slot0 && use_rec_kda);
    const int sr_i = save_replay ? 1 : 0;
    const int mtp_i = save_h_for_mtp ? 1 : 0;
    const int kda_pf_slot = all_slot0 ? 0 : -1;

    // 1. Dense Layers 0..2
    if (use_rec) {
      B70Recorded &rd = rec_dense[M][sr_i];
      if (!rd.bb_va) {
        int s0[MAX_DEC_M] = {};
        b70_batch_begin_record(b70);
        uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)M};
        b70_batch_dispatch(b70, k_init_f32, (uint32_t)(M * 256), 1, 1, 16, 1, 1, ai, 3, 1);
        uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
        for (int l = 0; l < N_DENSE_L; ++l) {
          const LayerVA &L = layers[l];
          if (l == 0) {
            uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
            b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
          emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
          uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
        }
        rd = b70_batch_end_record(b70, 0);
      }
      if (b70_submit_recorded_async(b70, &rd) != 0) return -1;
    } else {
      b70_batch_begin(b70);
      uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)M};
      b70_batch_dispatch(b70, k_init_f32, (uint32_t)(M * 256), 1, 1, 16, 1, 1, ai, 3, 1);
      for (int l = 0; l < N_DENSE_L; ++l) {
        const LayerVA &L = layers[l];
        if (l == 0) {
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
        }
        emit_mhc_pre_fin(L.hc_attn, L.input_ln, M);
        emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, kda_pf_slot, m_sl_va, save_replay);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L.hc_ffn, L.post_ln, M);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
        uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;
    }

    // 2. 11 dynamic DSA layers (Zero-USB B70-only OR Sprint 31A P8 B70||M4-Metal Hybrid!) + 10x pre-recorded 3-layer KDA spans!
    int32_t dsa_rt_log[11][8 * TOPK];
    std::vector<uint8_t>  dsa_pack_buf;
    std::vector<uint16_t> dsa_x_host, dsa_ycold_f16;
    std::vector<float>    dsa_ycold_f32;
    const size_t dsa_pack_bytes = (size_t)M * 8288ULL;
    if (hyb_dsa) {
      dsa_pack_buf.resize(dsa_pack_bytes);
      dsa_x_host.resize((size_t)M * H_DIM);
      dsa_ycold_f32.resize((size_t)M * H_DIM);
      dsa_ycold_f16.resize((size_t)M * H_DIM);
    }
    for (int di = 0; di < 11; ++di) {
      int dsa_l = 3 + 4 * di;
      const LayerVA &Ld = layers[dsa_l];
      if (!hyb_dsa) {
        b70_batch_begin(b70);
        uint64_t ps_va = b70_batch_reserve_ind(b70, pos_ids, (size_t)M * 4);
        {
          emit_mhc_pre_fin(Ld.hc_attn, Ld.input_ln, M);
        }
        emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                      slot_ids, pos_ids, kv_bases, m_sl_va, ps_va, nullptr, nullptr, save_replay);
        {
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              Ld.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(Ld.hc_ffn, Ld.post_ln, M);
        }
        emit_draft_moe_mc(Ld, M, draft_mode);
        {
          uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                              layers[dsa_l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
        }
        if (b70_batch_submit_async(b70) != 0) return -1;
      } else {
        // Sprint 31A P8: 11-DSA Hybrid Layer (1 packed USB D2H -> B70 Hot || M4 Metal Q2/K3 overlap -> fast H2D y_cold!)
        double ta0 = now_ms();
        b70_batch_begin(b70);
        uint64_t ps_va = b70_batch_reserve_ind(b70, pos_ids, (size_t)M * 4);
        emit_mhc_pre_fin(Ld.hc_attn, Ld.input_ln, M);
        emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                      slot_ids, pos_ids, kv_bases, m_sl_va, ps_va, nullptr, nullptr, save_replay);
        {
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              Ld.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(Ld.hc_ffn, Ld.post_ln, M);
        }
        emit_f16_gemm(Ld.router_w, d_x_norm, d_rt_logits, M, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
        {
          uint64_t art[5] = {d_rt_logits, Ld.router_b, d_rt_top_id, d_rt_top_w, (uint64_t)M};
          b70_batch_dispatch(b70, k_router, (uint32_t)M, 1, 1, 16, 1, 1, art, 5, 1);
          uint64_t apk[7] = {d_rt_top_id, d_rt_top_w, d_rt_next_id, d_x_norm, b70_sram_va(0), (uint64_t)M, 0ULL};
          uint32_t gx_pk = (uint32_t)((M * 518 + 15) / 16);
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, 1);
        }
        if (b70_batch_submit_and_d2h(b70, dsa_pack_buf.data(), dsa_pack_bytes, 15.0) < 0) return -1;
        stats.bytes_usb_d2h += dsa_pack_bytes;
        stats.ms_b70_attn += now_ms() - ta0;

        const size_t b_id = (size_t)M * TOPK * 4ULL;
        const size_t b_w  = (size_t)M * TOPK * 4ULL;
        const size_t b_nx = (size_t)M * TOPK * 4ULL;
        int32_t top_id[8 * TOPK]; float top_w[8 * TOPK];
        memcpy(top_id, dsa_pack_buf.data(), b_id);
        memcpy(top_w,  dsa_pack_buf.data() + b_id, b_w);
        memcpy(dsa_x_host.data(), dsa_pack_buf.data() + b_id + b_w + b_nx, (size_t)M * H_DIM * 2ULL);
        memcpy(dsa_rt_log[di], top_id, b_id);

        struct DPick { int gid, b70_sl, ram_sl, row; float w; };
        std::vector<DPick> b70_p, ram_p;
        b70_p.reserve((size_t)M * TOPK); ram_p.reserve((size_t)M * TOPK);
        const int base_gid = Ld.moe_idx * N_EXPERT;
        float sw[8] = {};
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < TOPK; ++k) {
            int e = top_id[m * TOPK + k];
            if (e < 0 || e >= N_EXPERT) continue;
            float w = top_w[m * TOPK + k];
            int gid = base_gid + e;
            int bsl = exp_b70_slot[(size_t)gid];
            if (bsl >= 0) { b70_p.push_back({gid, bsl, -1, m, w}); sw[m] += w; }
            else {
              int rsl = lru.contains(gid);
              if (rsl >= 0) { ram_p.push_back({gid, -1, rsl, m, w}); sw[m] += w; }
            }
          }
        }
        // HYBREN renormalization (capped at decode_renorm_cap = 1.45x!)
        for (auto &pk : b70_p) if (sw[pk.row] > 1e-6f) pk.w *= std::min(decode_renorm_cap, 2.5f / sw[pk.row]);
        for (auto &pk : ram_p) if (sw[pk.row] > 1e-6f) pk.w *= std::min(decode_renorm_cap, 2.5f / sw[pk.row]);

        // OVERLAP 1: Submit M4 Metal (Q2 or K3) ASYNC on DSA RAM hits!
        double tm0 = now_ms();
        bool has_ram = !ram_p.empty();
        if (has_ram) {
          uint32_t sls[64], exs[64], rws[64], sks[64]; float ws[64];
          uint32_t seen_ex[64]; int nu = 0;
          int nr = (int)ram_p.size();
          for (int i = 0; i < nr; ++i) {
            sls[i] = (uint32_t)ram_p[i].ram_sl; exs[i] = (uint32_t)ram_p[i].gid;
            rws[i] = (uint32_t)ram_p[i].row;    ws[i]  = ram_p[i].w;
            sks[i] = lru.slot_skew[(size_t)ram_p[i].ram_sl];
            bool dup = false;
            for (int j = 0; j < nu; ++j) if (seen_ex[j] == exs[i]) { dup = true; break; }
            if (!dup && nu < 64) seen_ex[nu++] = exs[i];
          }
          stats.bytes_t2_metal += (uint64_t)nu * (ram_q2_mode ? Q2_TOTAL_BYTES : EXP_TOTAL_BYTES);
          if (ram_q2_mode) {
            exl3m_q2_submit_async(metal, dsa_x_host.data(), M, nr, sls, exs, rws, ws);
          } else {
            exl3m_k3_submit_async_skew(metal, dsa_x_host.data(), M, nr, sls, exs, rws, ws, sks);
          }
        }

        // OVERLAP 2: Submit B70 Shared MLP + B70 Hot MoE ASYNC (runs simultaneously with M4 Metal!)
        {
          b70_batch_begin(b70);
          emit_exl3_swiglu_mlp(d_x_norm, Ld.mlp_gate, Ld.mlp_up, Ld.mlp_down, d_y_shared, M);
          if (!b70_p.empty()) {
            if (M == 1) {
              int ng = (int)b70_p.size();
              int gsl[16]; float gw[16];
              for (int i = 0; i < ng; ++i) { gsl[i] = b70_p[i].b70_sl; gw[i] = b70_p[i].w; }
              uint64_t vs = b70_batch_reserve_ind(b70, gsl, (size_t)ng * 4);
              uint64_t vw = b70_batch_reserve_ind(b70, gw,  (size_t)ng * 4);
              int Pgu = 8, Pd = 4;
              uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, (uint64_t)ng};
              b70_batch_dispatch(b70, k_m1_had, (uint32_t)(ng * 2 * 32), 1, 1, 16, 1, 1, a1, 5, 1);
              emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, ng, Pgu, 1);
              uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
              b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
              emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, ng, Pd, 1);
              uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_shared, (uint64_t)ng, (uint64_t)Pd};
              b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
            } else {
              constexpr int MB_b70 = 4;
              std::vector<int> g_slot, g_cnt, g_rows; std::vector<float> g_ws;
              for (const auto &pk : b70_p) {
                int found = -1;
                for (int g = (int)g_slot.size() - 1; g >= 0; --g) {
                  if (g_slot[(size_t)g] == pk.b70_sl && g_cnt[(size_t)g] < MB_b70) { found = g; break; }
                }
                if (found < 0) {
                  found = (int)g_slot.size();
                  g_slot.push_back(pk.b70_sl); g_cnt.push_back(0);
                  for (int k = 0; k < MB_b70; ++k) { g_rows.push_back(0); g_ws.push_back(0.0f); }
                }
                int t = g_cnt[(size_t)found]++;
                g_rows[(size_t)found * MB_b70 + t] = pk.row;
                g_ws[(size_t)found * MB_b70 + t]   = pk.w;
              }
              for (int g0 = 0; g0 < (int)g_slot.size(); g0 += B70_GRP_BATCH) {
                int ng = std::min(B70_GRP_BATCH, (int)g_slot.size() - g0);
                emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, MB_b70, ng,
                                      g_slot.data() + g0, g_cnt.data() + g0,
                                      g_rows.data() + g0 * MB_b70, g_ws.data() + g0 * MB_b70);
              }
            }
          }
          if (b70_batch_submit_async(b70) != 0) return -1;
        }

        // Wait M4 Metal (hidden behind B70!) + NEON FP32->FP16 + fast H2D d_y_cold!
        if (has_ram) {
          double gms = 0.0;
          exl3m_k3_wait(metal, dsa_ycold_f32.data(), &gms);
          stats.ms_metal_gpu += gms;
          stats.ms_metal += now_ms() - tm0;
          double tu0 = now_ms();
          const size_t n_el = (size_t)M * H_DIM;
          const float *sf = dsa_ycold_f32.data();
          __fp16 *dh = (__fp16 *)dsa_ycold_f16.data();
          for (size_t i = 0; i < n_el; i += 4) vst1_f16(dh + i, vcvt_f16_f32(vld1q_f32(sf + i)));
          b70_h2d_fast_nowait(b70, d_y_cold, dsa_ycold_f16.data(), n_el * 2ULL);
          stats.bytes_usb_h2d += n_el * 2ULL;
          stats.ms_usb += now_ms() - tu0;
        }
        // DSA Batch C (async!): fuse d_y_shared + d_y_cold into streams & prep KDA span input!
        {
          b70_batch_begin(b70);
          uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_cold, d_mhc_post, d_mhc_comb,
                              layers[dsa_l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, has_ram ? 2ULL : 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
          if (b70_batch_submit_async(b70) != 0) return -1;
        }
      }

      if (di < 10) {
        if (use_rec) {
          B70Recorded &rk = rec_p6_kda[M][sr_i][di][draft_mode];
          if (!rk.bb_va) {
            int s0[MAX_DEC_M] = {};
            b70_batch_begin_record(b70);
            uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
            for (int k = 1; k <= 3; ++k) {
              int lk = dsa_l + k;
              const LayerVA &Lk = layers[lk];
              emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, M);
              emit_kda_attn(Lk, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
              uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                  Lk.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
              emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, M);
              emit_draft_moe_mc(Lk, M, draft_mode);
              uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                  layers[lk + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
            }
            rk = b70_batch_end_record(b70, 0);
          }
          if (b70_submit_recorded_async(b70, &rk) != 0) return -1;
        } else {
          b70_batch_begin(b70);
          for (int k = 1; k <= 3; ++k) {
            int lk = dsa_l + k;
            const LayerVA &Lk = layers[lk];
            emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, M);
            emit_kda_attn(Lk, d_x_norm, d_y_tmp, M, false, kda_pf_slot, m_sl_va, save_replay);
            uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                Lk.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
            emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, M);
            emit_draft_moe_mc(Lk, M, draft_mode);
            uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                layers[lk + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app2, 9, 1);
          }
          if (b70_batch_submit_async(b70) != 0) return -1;
        }
      }
    }

    // 3. Tail: Layer 44 + mHC post + contract/norm (writing d_mtp_prev_h if save_h_for_mtp!) + LM head + Top32 + 1-D2H pack!
    const uint32_t n_id_u4  = (uint32_t)(M * 8);
    const uint32_t n_val_u4 = (uint32_t)(M * 8);
    const uint32_t n_lse_u4 = (uint32_t)((M + 3) >> 2);
    const uint32_t n_rt_u4  = (uint32_t)(M * 84);
    const uint32_t tot_u4   = n_id_u4 + n_val_u4 + n_lse_u4 + n_rt_u4;
    const size_t   pk_bytes = (size_t)tot_u4 * 16ULL;
    uint8_t pk_buf[13000];

    auto emit_tail_body = [&](uint64_t rsl_va, int pf_sl) {
      const LayerVA &L44 = layers[44];
      emit_mhc_pre_fin(L44.hc_attn, L44.input_ln, M);
      emit_kda_attn(L44, d_x_norm, d_y_tmp, M, false, pf_sl, rsl_va, save_replay);
      uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                          L44.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app1, 9, 1);
      emit_mhc_pre_fin(L44.hc_ffn, L44.post_ln, M);
      emit_draft_moe_mc(L44, M, draft_mode);
      uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
      uint64_t raw_flag = (save_h_for_mtp && (mtp_mode & 2)) ? 1ULL : 0ULL;
      uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16,
                        save_h_for_mtp ? d_mtp_prev_h : d_h_final_f32, (uint64_t)M, raw_flag};
      b70_batch_dispatch(b70, k_mhc_cont_f32, (uint32_t)M, 1, 1, 16, 1, 1, ac, 6, 1);
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, M);
      uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)M, (uint64_t)VOCAB};
      b70_batch_dispatch(b70, k_tk1, (uint32_t)(M * 64), 1, 1, 16, 1, 1, a1, 6, 1);
      uint64_t a2t[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)M};
      b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 16, 1, 1, a2t, 7, 1);
      uint64_t apk[7] = {d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, d_dft_rt_log, b70_sram_va(0), (uint64_t)M, 1ULL};
      uint32_t lx_pk = k_pack_batch_dft->simd ? (uint32_t)k_pack_batch_dft->simd : 16u;
      uint32_t gx_pk = (tot_u4 + lx_pk - 1u) / lx_pk;
      b70_batch_dispatch(b70, k_pack_batch_dft, gx_pk, 1, 1, lx_pk, 1, 1, apk, 7, 1);
    };

    if (use_rec) {
      B70Recorded &rt = rec_p6_tail[M][sr_i][mtp_i][draft_mode];
      if (!rt.bb_va) {
        int s0[MAX_DEC_M] = {};
        b70_batch_begin_record(b70);
        uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
        emit_tail_body(rsl, 0);
        rt = b70_batch_end_record(b70, 1);
      }
      if (b70_submit_recorded_and_d2h(b70, &rt, pk_buf, pk_bytes, 15.0) < 0) return -1;
    } else {
      b70_batch_begin(b70);
      emit_tail_body(m_sl_va, kda_pf_slot);
      if (b70_batch_submit_and_d2h(b70, pk_buf, pk_bytes, 15.0) < 0) return -1;
    }

    stats.bytes_usb_d2h += pk_bytes;
    const size_t off_val = (size_t)n_id_u4 * 16ULL;
    const size_t off_lse = off_val + (size_t)n_val_u4 * 16ULL;
    const size_t off_rt  = off_lse + (size_t)n_lse_u4 * 16ULL;
    for (int m = 0; m < M; ++m) {
      memcpy(out_pkts[m].ids,  pk_buf + (size_t)m * 128ULL, 128);
      memcpy(out_pkts[m].vals, pk_buf + off_val + (size_t)m * 128ULL, 128);
      memcpy(&out_pkts[m].lse, pk_buf + off_lse + (size_t)m * 4ULL, 4);
    }
    int32_t rt_tmp[8 * 42 * TOPK];
    memcpy(rt_tmp, pk_buf + off_rt, (size_t)M * 42ULL * TOPK * 4ULL);
    if (hyb_dsa) {
      for (int di = 0; di < 11; ++di) {
        int ml = 4 * di;
        for (int m = 0; m < M; ++m) {
          memcpy(&rt_tmp[(m * 42 + ml) * TOPK], &dsa_rt_log[di][m * TOPK], TOPK * sizeof(int32_t));
        }
      }
    }
    if (out_rt_Mx42x8) memcpy(out_rt_Mx42x8, rt_tmp, (size_t)M * 42ULL * TOPK * 4ULL);

    // Accurate deduplicated Tier-1 B70 VRAM byte accounting (exact K3/Q2/Q1 bytes per unique expert!)
    uint64_t routed_bytes = 0;
    const uint64_t avg_b = (n_b70_experts > 0)
        ? ((uint64_t)n_k3_experts * EXP_TOTAL_BYTES + (uint64_t)n_q2_experts * Q2_TOTAL_BYTES + (uint64_t)n_q1_experts * Q1_TOTAL_BYTES) / (uint64_t)n_b70_experts
        : EXP_TOTAL_BYTES;
    for (int ml = 0; ml < 42; ++ml) {
      int bg = ml * N_EXPERT;
      for (int m0 = 0; m0 < M; m0 += 4) {
        int m1 = std::min(M, m0 + 4);
        uint8_t seen_e[N_EXPERT] = {};
        int u_miss = 0;
        for (int m = m0; m < m1; ++m) {
          for (int k = 0; k < TOPK; ++k) {
            int e = rt_tmp[(m * 42 + ml) * TOPK + k];
            if (e < 0 || e >= N_EXPERT || seen_e[e]) continue;
            seen_e[e] = 1u;
            int bsl = exp_b70_slot[(size_t)(bg + e)];
            if (bsl >= 0) routed_bytes += slot_total_bytes(bsl);
            else u_miss++;
          }
        }
        if ((draft_mode == 2 || draft_mode == 3) && u_miss > 0) {
          int fill_u = (draft_mode == 2) ? std::max((m1 - m0) == 1 ? u_miss : 0, (u_miss + 1) / 2) : (u_miss / 3);
          routed_bytes += (uint64_t)fill_u * avg_b;
        }
      }
    }
    stats.bytes_t1_vram += FIXED_STEP_BYTES + routed_bytes;
    return 0;
  }

  // Sprint 24D + 26C: Batched Multi-Slot (C = 2..4) 100%-On-B70 Zero-USB Draft Step with Pre-Recorded KDA/Dense/Tail!
  // Reads all 45 dense/KDA/DSA/Shared/Router/LM-head layers ONCE across all C active requests!
  int self_draft_step_multi_b70(int C, const int *slot_ids, const int *kv_bases, const int *in_toks, const int *pos_arr,
                                int draft_mode, Top32Pkt *out_pkts, int32_t *out_rt_Cx42x8) {
    if (C == 1) {
      return self_draft_step_b70_slot(slot_ids[0], kv_bases[0], in_toks[0], pos_arr[0], draft_mode, out_pkts[0], out_rt_Cx42x8);
    }
    if (C < 1 || C > MAX_SLOTS) return -1;
    draft_mode = std::clamp(draft_mode, 0, 3);
    sync_b70_exp_tbl_if_dirty();

    // Pack [emb_h(C*8192 B) | slot_ids(16 B)] in ONE H2D so pre-recorded Dense/KDA/Tail read dynamic slot_ids from VRAM!
    const bool use_mrec = (use_rec_kda && kda_multi_active);
    if (use_mrec && rec_draft_multi_s_va != layers[0].kda.S_pool) {
      memset(rec_draft_multi_dense, 0, sizeof(rec_draft_multi_dense));
      memset(rec_draft_multi_kda,   0, sizeof(rec_draft_multi_kda));
      memset(rec_draft_multi_tail,  0, sizeof(rec_draft_multi_tail));
      rec_draft_multi_s_va = layers[0].kda.S_pool;
    }
    uint8_t emb_pkt[MAX_SLOTS * H_DIM * 2 + 16];
    const size_t emb_b = (size_t)C * H_DIM * 2ULL;
    for (int c = 0; c < C; ++c) {
      int tid = std::clamp(in_toks[c], 0, VOCAB - 1);
      read_file_exact(emb_fd, emb_pkt + (size_t)c * H_DIM * 2ULL, H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    }
    int32_t sl4[4] = {};
    for (int c = 0; c < C; ++c) sl4[c] = slot_ids[c];
    memcpy(emb_pkt + emb_b, sl4, 16);
    b70_h2d_fast_nowait(b70, d_emb_in, emb_pkt, emb_b + 16);
    stats.bytes_usb_h2d += emb_b + 16;
    const uint64_t m_sl_va = d_emb_in + emb_b;

    // 1. Dense Layers 0..2 (M = C batched, pre-recorded!)
    if (use_mrec) {
      B70Recorded &rd = rec_draft_multi_dense[C];
      if (!rd.bb_va) {
        b70_batch_begin_record(b70);
        uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)C};
        b70_batch_dispatch(b70, k_init_f32, (uint32_t)(C * 256), 1, 1, 16, 1, 1, ai, 3, 1);
        for (int l = 0; l < N_DENSE_L; ++l) {
          const LayerVA &L = layers[l];
          if (l == 0) {
            uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)C};
            b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)C, 1, 16, 1, 1, a1, 4, 1);
          }
          emit_mhc_pre_fin(L.hc_attn, L.input_ln, C);
          emit_kda_attn(L, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
          uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
          emit_mhc_pre_fin(L.hc_ffn, L.post_ln, C);
          emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C);
          uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app2, 9, 1);
        }
        rd = b70_batch_end_record(b70, 0);
      }
      if (b70_submit_recorded_async(b70, &rd) != 0) return -1;
    } else {
      b70_batch_begin(b70);
      uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)C};
      b70_batch_dispatch(b70, k_init_f32, (uint32_t)(C * 256), 1, 1, 16, 1, 1, ai, 3, 1);
      for (int l = 0; l < N_DENSE_L; ++l) {
        const LayerVA &L = layers[l];
        if (l == 0) {
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)C};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)C, 1, 16, 1, 1, a1, 4, 1);
        }
        emit_mhc_pre_fin(L.hc_attn, L.input_ln, C);
        emit_kda_attn(L, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L.hc_ffn, L.post_ln, C);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C);
        uint64_t app2[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            layers[l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;
    }

    // 2. 11 DSA (dynamic) + 10x pre-recorded 3-layer KDA spans (M = C batched!)
    for (int di = 0; di < 11; ++di) {
      int dsa_l = 3 + 4 * di;
      const LayerVA &Ld = layers[dsa_l];
      b70_batch_begin(b70);
      uint64_t ps_va = b70_batch_reserve_ind(b70, pos_arr, (size_t)C * 4);
      {
        emit_mhc_pre_fin(Ld.hc_attn, Ld.input_ln, C);
      }
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, C, false, 0, 0, 0,
                    slot_ids, pos_arr, kv_bases, m_sl_va, ps_va, nullptr, nullptr, false);
      {
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            Ld.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(Ld.hc_ffn, Ld.post_ln, C);
      }
      emit_draft_moe_mc(Ld, C, draft_mode);
      {
        uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                            layers[dsa_l + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app2, 9, 1);
      }
      if (b70_batch_submit_async(b70) != 0) return -1;

      if (di < 10) {
        if (use_mrec) {
          B70Recorded &rk = rec_draft_multi_kda[C][di][draft_mode];
          if (!rk.bb_va) {
            b70_batch_begin_record(b70);
            for (int k = 1; k <= 3; ++k) {
              int lk = dsa_l + k;
              const LayerVA &Lk = layers[lk];
              emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, C);
              emit_kda_attn(Lk, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
              uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                  Lk.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
              emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, C);
              emit_draft_moe_mc(Lk, C, draft_mode);
              uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                  layers[lk + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app2, 9, 1);
            }
            rk = b70_batch_end_record(b70, 0);
          }
          if (b70_submit_recorded_async(b70, &rk) != 0) return -1;
        } else {
          b70_batch_begin(b70);
          for (int k = 1; k <= 3; ++k) {
            int lk = dsa_l + k;
            const LayerVA &Lk = layers[lk];
            emit_mhc_pre_fin(Lk.hc_attn, Lk.input_ln, C);
            emit_kda_attn(Lk, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
            uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                Lk.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
            emit_mhc_pre_fin(Lk.hc_ffn, Lk.post_ln, C);
            emit_draft_moe_mc(Lk, C, draft_mode);
            uint64_t app2[9] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb,
                                layers[lk + 1].hc_attn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app2, 9, 1);
          }
          if (b70_batch_submit_async(b70) != 0) return -1;
        }
      }
    }

    // 3. Tail: Layer 44 + LM head + Top32 (pre-recorded!) -> single sync + D2H!
    if (use_mrec) {
      B70Recorded &rt = rec_draft_multi_tail[C][draft_mode];
      if (!rt.bb_va) {
        const LayerVA &L44 = layers[44];
        b70_batch_begin_record(b70);
        emit_mhc_pre_fin(L44.hc_attn, L44.input_ln, C);
        emit_kda_attn(L44, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L44.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L44.hc_ffn, L44.post_ln, C);
        emit_draft_moe_mc(L44, C, draft_mode);
        uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
        uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16, d_h_final_f32, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_cont_f32, (uint32_t)C, 1, 1, 16, 1, 1, ac, 6, 1);
        emit_exl3(d_h_final_f16, lm_head, d_logits, false, C);
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)C, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, (uint32_t)(C * 64), 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2t[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)C};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)C, 1, 1, 16, 1, 1, a2t, 7, 1);
        rt = b70_batch_end_record(b70, 0);
      }
      if (b70_submit_recorded_async(b70, &rt) != 0 || b70_batch_wait(b70, 15.0) < 0) return -1;
    } else {
      b70_batch_begin(b70);
      {
        const LayerVA &L44 = layers[44];
        emit_mhc_pre_fin(L44.hc_attn, L44.input_ln, C);
        emit_kda_attn(L44, d_x_norm, d_y_tmp, C, false, -1, m_sl_va, false);
        uint64_t app1[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                            L44.hc_ffn.fn_f16, d_mhc_part, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)C, 1, 16, 1, 1, app1, 9, 1);
        emit_mhc_pre_fin(L44.hc_ffn, L44.post_ln, C);
        emit_draft_moe_mc(L44, C, draft_mode);
        uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_shared, d_mhc_post, d_mhc_comb, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
        uint64_t ac[6] = {d_streams_f32, final_norm_va, d_h_final_f16, d_h_final_f32, (uint64_t)C, 0ULL};
        b70_batch_dispatch(b70, k_mhc_cont_f32, (uint32_t)C, 1, 1, 16, 1, 1, ac, 6, 1);
        emit_exl3(d_h_final_f16, lm_head, d_logits, false, C);
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)C, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, (uint32_t)(C * 64), 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2t[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)C};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)C, 1, 1, 16, 1, 1, a2t, 7, 1);
      }
      if (b70_batch_submit(b70, 15.0) < 0) return -1;
    }
    int32_t ids_h[MAX_SLOTS * 32]; float vals_h[MAX_SLOTS * 32], lse_h[MAX_SLOTS];
    int32_t rt_tmp[MAX_SLOTS * 42 * TOPK];
    b70_d2h_fast(b70, d_tk_out_ids,  ids_h,  (size_t)C * 32 * 4);
    b70_d2h_fast(b70, d_tk_out_vals, vals_h, (size_t)C * 32 * 4);
    b70_d2h_fast(b70, d_tk_out_lse,  lse_h,  (size_t)C * 4);
    b70_d2h_fast(b70, d_dft_rt_log,  rt_tmp, (size_t)C * 42 * TOPK * 4);
    stats.bytes_usb_d2h += (size_t)C * (32 * 8 + 4 + 42 * TOPK * 4);
    for (int c = 0; c < C; ++c) {
      memcpy(out_pkts[c].ids,  ids_h  + c * 32, 128);
      memcpy(out_pkts[c].vals, vals_h + c * 32, 128);
      out_pkts[c].lse = lse_h[c];
    }
    if (out_rt_Cx42x8) memcpy(out_rt_Cx42x8, rt_tmp, (size_t)C * 42 * TOPK * 4);
    uint64_t hit_exps = 0;
    if (draft_mode == 2) hit_exps = (uint64_t)C * 42ULL * TOPK;
    else {
      for (int c = 0; c < C; ++c) {
        for (int ml = 0; ml < 42; ++ml) {
          int base_g = ml * N_EXPERT;
          for (int j = 0; j < TOPK; ++j) {
            int e = rt_tmp[(c * 42 + ml) * TOPK + j];
            if (e >= 0 && e < N_EXPERT && exp_b70_slot[(size_t)(base_g + e)] >= 0) hit_exps++;
          }
        }
      }
    }
    stats.bytes_t1_vram += FIXED_STEP_BYTES + hit_exps * EXP_TOTAL_BYTES;
    return 0;
  }
  void ckpt_copy_multi(int C, const int *slot_ids, bool is_restore) {
    const uint64_t s_slot_b = 64ULL * 16384ULL * 4ULL;
    const uint64_t c_slot_b = 24576ULL * 3ULL * 2ULL;
    const uint64_t c_str_b  = (c_slot_b + 255ULL) & ~255ULL;
    const uint64_t t_slot_b = 4ULL * 128ULL * 4ULL;
    const uint64_t t_str_b  = (t_slot_b + 255ULL) & ~255ULL;
    const uint64_t nc = c_slot_b / 16ULL, ns = s_slot_b / 16ULL, nt = t_slot_b / 16ULL;
    b70_batch_begin(b70);
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      for (int l = 0; l < N_LAYERS; ++l) {
        if (!layers[l].is_dsa) {
          uint64_t c_live = layers[l].kda.conv_pool + (uint64_t)sl * c_slot_b;
          uint64_t c_ck   = layers[l].kda.conv_ckpt_multi + (uint64_t)sl * c_str_b;
          uint64_t s_live = layers[l].kda.S_pool + (uint64_t)sl * s_slot_b;
          uint64_t s_ck   = layers[l].kda.S_ckpt_multi + (uint64_t)sl * s_slot_b;
          uint64_t a1[3] = {is_restore ? c_ck : c_live, is_restore ? c_live : c_ck, nc};
          uint64_t a2[3] = {is_restore ? s_ck : s_live, is_restore ? s_live : s_ck, ns};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
        } else {
          uint64_t tk_live = layers[l].dsa.tail_k + (uint64_t)sl * t_slot_b;
          uint64_t tk_ck   = layers[l].dsa.tail_k_ckpt_multi + (uint64_t)sl * t_str_b;
          uint64_t tg_live = layers[l].dsa.tail_g + (uint64_t)sl * t_slot_b;
          uint64_t tg_ck   = layers[l].dsa.tail_g_ckpt_multi + (uint64_t)sl * t_str_b;
          uint64_t a1[3] = {is_restore ? tk_ck : tk_live, is_restore ? tk_live : tk_ck, nt};
          uint64_t a2[3] = {is_restore ? tg_ck : tg_live, is_restore ? tg_live : tg_ck, nt};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
        }
      }
    }
    b70_batch_submit_async(b70);
  }

  void ckpt_replay_slot_slice(int sl, int row_off, int n_acc, int pos0) {
    if (n_acc <= 0) return;
    const uint64_t s_slot_b = 64ULL * 16384ULL * 4ULL;
    const uint64_t c_slot_b = 24576ULL * 3ULL * 2ULL;
    const uint64_t c_str_b  = (c_slot_b + 255ULL) & ~255ULL;
    const uint64_t t_slot_b = 4ULL * 128ULL * 4ULL;
    const uint64_t t_str_b  = (t_slot_b + 255ULL) & ~255ULL;
    const uint64_t nc = c_slot_b / 16ULL, ns = s_slot_b / 16ULL, nt = t_slot_b / 16ULL;
    int sl_arr[MAX_DEC_M], ps_arr[MAX_DEC_M];
    for (int i = 0; i < n_acc; ++i) { sl_arr[i] = sl; ps_arr[i] = pos0 + i; }
    b70_batch_begin(b70);
    uint64_t sl_va = b70_batch_reserve_ind(b70, sl_arr, (size_t)n_acc * 4);
    uint64_t ps_va = b70_batch_reserve_ind(b70, ps_arr, (size_t)n_acc * 4);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) {
        const KdaWeightsVA &Kda = layers[l].kda;
        uint64_t c_live = Kda.conv_pool + (uint64_t)sl * c_slot_b;
        uint64_t c_ck   = Kda.conv_ckpt_multi + (uint64_t)sl * c_str_b;
        uint64_t s_live = Kda.S_pool + (uint64_t)sl * s_slot_b;
        uint64_t s_ck   = Kda.S_ckpt_multi + (uint64_t)sl * s_slot_b;
        uint64_t a1[3] = {c_ck, c_live, nc};
        uint64_t a2[3] = {s_ck, s_live, ns};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
        uint64_t rq = Kda.replay_qkv   + (uint64_t)row_off * 24576ULL * 4ULL;
        uint64_t rd = Kda.replay_decay + (uint64_t)row_off * 8192ULL  * 4ULL;
        uint64_t rb = Kda.replay_beta  + (uint64_t)row_off * 64ULL    * 4ULL;
        uint64_t ac[6] = {rq, Kda.conv1d, Kda.conv_pool, sl_va, d_qkv_conv, (uint64_t)n_acc};
        b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
        uint64_t an[8] = {d_qkv_conv, d_kda_fg, d_kda_ab, Kda.A_log, Kda.dt_bias, d_kda_g, d_kda_ab + 1024ULL, (uint64_t)n_acc};
        b70_batch_dispatch(b70, k_kda_ngb, (uint32_t)(n_acc * 64), 1, 1, 16, 1, 1, an, 8, 1);
        uint64_t ad[6] = {d_qkv_conv, rd, rb, s_live, d_kda_out, (uint64_t)n_acc};
        b70_batch_dispatch(b70, e_kda_pf, 64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
      } else {
        const DsaWeightsVA &D = layers[l].dsa;
        uint64_t tk_live = D.tail_k + (uint64_t)sl * t_slot_b;
        uint64_t tk_ck   = D.tail_k_ckpt_multi + (uint64_t)sl * t_str_b;
        uint64_t tg_live = D.tail_g + (uint64_t)sl * t_slot_b;
        uint64_t tg_ck   = D.tail_g_ckpt_multi + (uint64_t)sl * t_str_b;
        uint64_t a1[3] = {tk_ck, tk_live, nt};
        uint64_t a2[3] = {tg_ck, tg_live, nt};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
        uint64_t rik = D.replay_idx_k + (uint64_t)row_off * 128ULL * 4ULL;
        uint64_t rig = D.replay_idx_g + (uint64_t)row_off * 128ULL * 4ULL;
        uint64_t aup[10] = {rik, rig, D.tail_k, D.tail_g, D.kpool_ape, D.k_pool,
                            sl_va, ps_va, (uint64_t)n_acc, (uint64_t)(active_kv_stride / 4)};
        b70_batch_dispatch(b70, k_kp_upd, 1, 1, 1, 16, 1, 1, aup, 10, 1);
      }
    }
    b70_batch_submit_async(b70);
  }

  // Restore Slot-0 KDA + DSA tail checkpoint & replay exact `n_acc` accepted tokens (100% bit-exact up to 128K!)
  void replay_dsa_tails_slot0(int n_acc, int pos0) {
    if (n_acc <= 0) return;
    int s0[MAX_DEC_M] = {}, ps[MAX_DEC_M] = {};
    for (int i = 0; i < n_acc; ++i) ps[i] = pos0 + i;
    b70_batch_begin(b70);
    uint64_t sl_va = b70_batch_reserve_ind(b70, s0, (size_t)n_acc * 4);
    uint64_t ps_va = b70_batch_reserve_ind(b70, ps, (size_t)n_acc * 4);
    uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa || !layers[l].dsa.replay_idx_k) continue;
      const DsaWeightsVA &D = layers[l].dsa;
      uint64_t a1[3] = {D.tail_k_ckpt, D.tail_k, nt};
      uint64_t a2[3] = {D.tail_g_ckpt, D.tail_g, nt};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
      uint64_t aup[10] = {D.replay_idx_k, D.replay_idx_g, D.tail_k, D.tail_g, D.kpool_ape, D.k_pool,
                          sl_va, ps_va, (uint64_t)n_acc, (uint64_t)(active_kv_stride / 4)};
      b70_batch_dispatch(b70, k_kp_upd, 1, 1, 1, 16, 1, 1, aup, 10, 1);
    }
    b70_batch_submit_async(b70);
  }

  void ckpt_replay_slot0(int n_acc, int pos0, bool also_restore_mtp_tail) {
    if (use_rec_kda && !kda_multi_active && !also_restore_mtp_tail && n_acc >= 1 && n_acc <= MAX_DEC_M) {
      B70Recorded &rr = rec_ckpt_replay[n_acc];
      if (!rr.bb_va) {
        int s0_arr[MAX_DEC_M] = {};
        b70_batch_begin_record(b70);
        uint64_t sl_va = b70_batch_reserve_ind(b70, s0_arr, (size_t)n_acc * 4);
        for (int l = 0; l < N_LAYERS; ++l) {
          if (!layers[l].is_dsa) {
            const KdaWeightsVA &Kda = layers[l].kda;
            uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
            uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {Kda.conv_ckpt, Kda.conv_pool, nc};
            uint64_t a2[3] = {Kda.S_ckpt,    Kda.S_pool,    ns};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 1);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
            uint64_t ac[6] = {Kda.replay_qkv, Kda.conv1d, Kda.conv_pool, sl_va, d_qkv_conv, (uint64_t)n_acc};
            b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
            uint64_t an[8] = {d_qkv_conv, d_kda_fg, d_kda_ab, Kda.A_log, Kda.dt_bias, d_kda_g, d_kda_ab + 1024ULL, (uint64_t)n_acc};
            b70_batch_dispatch(b70, k_kda_ngb, (uint32_t)(n_acc * 64), 1, 1, 16, 1, 1, an, 8, 1);
            uint64_t ad[6] = {d_qkv_conv, Kda.replay_decay, Kda.replay_beta, Kda.S_pool, d_kda_out, (uint64_t)n_acc};
            b70_batch_dispatch(b70, e_kda_pf, 64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
          }
        }
        if (has_mtp && n_acc > 1) {
          uint64_t nh = (H_DIM * 4ULL) / 16ULL;
          uint64_t ac[3] = {d_mtp_prev_h + (uint64_t)(n_acc - 1) * H_DIM * 4ULL, d_mtp_prev_h, nh};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nh + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 1);
        }
        rr = b70_batch_end_record(b70, 0);
      }
      b70_submit_recorded_async(b70, &rr);
      replay_dsa_tails_slot0(n_acc, pos0);
      return;
    }
    int s0_arr[MAX_DEC_M] = {};
    b70_batch_begin(b70);
    uint64_t sl_va = b70_batch_reserve_ind(b70, s0_arr, (size_t)n_acc * 4);
    for (int l = 0; l < N_LAYERS; ++l) {
      if (!layers[l].is_dsa) {
        const KdaWeightsVA &Kda = layers[l].kda;
        uint64_t nc = (24576ULL * 3ULL * 2ULL) / 16ULL;
        uint64_t ns = (64ULL * 16384ULL * 4ULL) / 16ULL;
        uint64_t a1[3] = {Kda.conv_ckpt, Kda.conv_pool, nc};
        uint64_t a2[3] = {Kda.S_ckpt,    Kda.S_pool,    ns};
        b70_batch_dispatch(b70, k_copy, (uint32_t)((nc + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 1);
        b70_batch_dispatch(b70, k_copy, (uint32_t)((ns + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
        // Replay exact `n_acc` tokens of conv1d + L2-norm + delta!
        // Note: replay_qkv is raw pre-conv, replay_decay & replay_beta are already computed!
        uint64_t ac[6] = {Kda.replay_qkv, Kda.conv1d, Kda.conv_pool, sl_va, d_qkv_conv, (uint64_t)n_acc};
        b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
        // L2-norm q & k (pass dummy f_raw/b_raw into unused decay/beta output; then use saved replay_decay/beta!)
        uint64_t an[8] = {d_qkv_conv, d_kda_fg, d_kda_ab, Kda.A_log, Kda.dt_bias, d_kda_g, d_kda_ab + 1024ULL, (uint64_t)n_acc};
        b70_batch_dispatch(b70, k_kda_ngb, (uint32_t)(n_acc * 64), 1, 1, 16, 1, 1, an, 8, 1);
        uint64_t ad[7] = {d_qkv_conv, Kda.replay_decay, Kda.replay_beta, Kda.S_pool, sl_va, d_kda_out, (uint64_t)n_acc};
        b70_batch_dispatch(b70, k_kda_dec, 64 * 8, 1, 1, 16, 1, 1, ad, 7, 1);
      }
    }
    // Note: for DSA tail_k/tail_g, any written positions > pos0+n_acc-1 will be overwritten by future tokens anyway,
    // EXCEPT if (pos0 + n_acc) % 4 != 0 AND the rejected tokens overwrote slot s >= (pos0+n_acc)%4 -> doesn't matter because
    // slot s will be overwritten before pool completes! What if a rejected token completed a pool that had (pos0+n_acc)%4 != 0?
    // That pool index >= (pos0+n_acc)/4, so it will also be overwritten when the real tokens fill it, AND its prior valid
    // tail entries 0..(pos0+n_acc)%4 - 1 were NOT touched! Only if rejected tokens wrapped mod 4 past 0..(pos0+n_acc)%4 - 1!
    // Wait: M_ver <= 5 (K_dft <= 4), so at most 4 rejected tokens CAN wrap around mod 4 and overwrite tail slot 0!
    // GOOD CATCH!! Let's handle DSA tail cleanly: for MTP K_dft = 3 (M_ver = 4), at most 3 rejected tokens!
    // Even if 3 rejected tokens wrap mod 4: if (pos0 + n_acc) % 4 > 0 AND (pos0 + M_ver - 1)/4 > (pos0 + n_acc - 1)/4,
    // restoring tail_k/g is only needed if we kept the tail!Wait: we ALREADY have exact `n_acc` accepted hidden states
    // in `d_mtp_prev_h`? No, easiest guaranteed-exact fix: keep `K_dft <= 3` (M_ver <= 4), then `M_ver - 1 = 3 < 4`!
    // Check: if `n_acc >= 1` and `M_ver = 4`, the `M_ver - n_acc <= 3` rejected positions are
    // `pos0 + n_acc .. pos0 + 3`. Can ANY of those 3 positions share `(pos & 3)` with ANY of the tail entries
    // `((pos0+n_acc)&~3) .. pos0+n_acc-1`?
    // Let `r = (pos0 + n_acc) % 4`. The live tail entries occupy `0 .. r-1`. The rejected positions occupy
    // `r, r+1, ..., r + (3 - n_acc)`. Since `n_acc >= 1`, `3 - n_acc <= 2`, so the rejected positions are at most `r, r+1, r+2`!
    // Wait: if `r = 3` and `n_acc = 1`: rejected are `3, 0, 1` -> WOULD overwrite `0` and `1`!!
    // THANK GOODNESS I PROVED THAT BY HAND!!
    // Fix: during MTP verify, save `idx_k` & `idx_g` for the `M_ver` tokens OR simply save `tail_k`/`tail_g` before verify
    // AND wait: if `n_acc < M_ver`, `tail_k_ckpt` holds positions `0 .. (pos0%4)-1`, so we only need to replay `n_acc` tokens
    // of `kpool_update` from a tiny `8 * 128 * 4 = 4 KiB` replay buffer per DSA layer! Wait: let's just copy `d_mtp_prev_h[n_acc-1]`
    // into `d_mtp_prev_h[0]` here AND restore `mtp.dsa.tail_k/g` if `also_restore_mtp_tail`!
    if (also_restore_mtp_tail && has_mtp) {
      uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
      uint64_t a1[3] = {mtp.dsa.tail_k_ckpt, mtp.dsa.tail_k, nt};
      uint64_t a2[3] = {mtp.dsa.tail_g_ckpt, mtp.dsa.tail_g, nt};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 1);
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
    }
    // Copy d_mtp_prev_h[n_acc - 1] -> d_mtp_prev_h[0] for next MTP draft round!
    if (n_acc > 1) {
      uint64_t nh = (H_DIM * 4ULL) / 16ULL;
      uint64_t ac[3] = {d_mtp_prev_h + (uint64_t)(n_acc - 1) * H_DIM * 4ULL, d_mtp_prev_h, nh};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nh + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 1);
    }
    b70_batch_submit(b70, 10.0);
    replay_dsa_tails_slot0(n_acc, pos0);
  }

  // Advance MTP KV cache on Slot 0 for the `n_acc` accepted tokens after verify (so MTP stays 100% synced!)
  void advance_mtp_kv_accepted(const int *acc_toks, int n_acc, int pos0) {
    if (!has_mtp || n_acc <= 0) return;
    // Note: d_mtp_prev_h[0..n_acc-1] STILL holds the main model's exact post-norm hidden states from verify!
    // Wait: call this BEFORE overwriting d_mtp_prev_h[0] with d_mtp_prev_h[n_acc-1]!
    std::vector<uint16_t> emb((size_t)n_acc * H_DIM);
    int s0[8] = {0}, ps[8] = {0};
    for (int i = 0; i < n_acc; ++i) {
      int tid = std::clamp(acc_toks[i], 0, VOCAB - 1);
      read_file_exact(emb_fd, emb.data() + (size_t)i * H_DIM,
                      H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
      s0[i] = 0;
      ps[i] = pos0 + i;
    }
    b70_h2d_fast_nowait(b70, d_emb_in, emb.data(), emb.size() * 2);
    b70_batch_begin(b70);
    uint64_t sl_va = b70_batch_reserve_ind(b70, s0, (size_t)n_acc * 4);
    uint64_t ps_va = b70_batch_reserve_ind(b70, ps, (size_t)n_acc * 4);
    {
      uint64_t swap_flag = (mtp_mode & 1) ? 1ULL : 0ULL;
      uint64_t aeh[7] = {d_emb_in, d_mtp_prev_h, mtp.enorm, mtp.hnorm, d_mtp_eh, (uint64_t)n_acc, swap_flag};
      b70_batch_dispatch(b70, k_mtp_eh, (uint32_t)n_acc, 1, 1, 16, 1, 1, aeh, 7, 1);
    }
    emit_exl3(d_mtp_eh, mtp.eh_proj, d_mtp_res, false, n_acc);
    {
      uint64_t an[6] = {d_mtp_res, mtp.input_ln, d_x_norm, (uint64_t)n_acc, (uint64_t)H_DIM, f32_u64(1e-5f)};
      b70_batch_dispatch(b70, k_rmsnorm, (uint32_t)n_acc, 1, 1, 16, 1, 1, an, 6, 1);
    }
    emit_exl3(d_x_norm, mtp.dsa.kv_a, d_dsa_kv_raw, false, n_acc);
    {
      uint64_t akv[8] = {d_dsa_kv_raw, mtp.dsa.kv_a_ln, mtp.dsa.kv_cache, mtp.dsa.kv_sc, sl_va, ps_va, (uint64_t)n_acc, (uint64_t)active_kv_stride};
      b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)n_acc, 1, 1, 16, 1, 1, akv, 8, 1);
    }
    emit_f16_gemm(mtp.dsa.wk, d_x_norm, d_dsa_idx_k, n_acc, H_DIM, 128, 0, 0, 1.0f, 1);
    {
      uint64_t akl[5] = {d_dsa_idx_k, mtp.dsa.k_norm_w, mtp.dsa.k_norm_b, d_dsa_idx_k, (uint64_t)n_acc};
      b70_batch_dispatch(b70, k_idx_kln, (uint32_t)n_acc, 1, 1, 16, 1, 1, akl, 5, 1);
    }
    emit_f16_gemm(mtp.dsa.kpool_gate, d_x_norm, d_dsa_idx_g, n_acc, H_DIM, 128, 0, 0, 1.0f, 1);
    {
      uint64_t aup[10] = {d_dsa_idx_k, d_dsa_idx_g, mtp.dsa.tail_k, mtp.dsa.tail_g, mtp.dsa.kpool_ape, mtp.dsa.k_pool,
                          sl_va, ps_va, (uint64_t)n_acc, (uint64_t)(active_kv_stride / 4)};
      b70_batch_dispatch(b70, k_kp_upd, 1, 1, 1, 16, 1, 1, aup, 10, 1);
    }
    b70_batch_submit_async(b70);
  }

  // =========================================================================
  // High-Level Public Operations (Prefill, MTP Stream, Multi-Slot, Ref Panel)
  // =========================================================================
  int slot_prefill(int slot, int kv_base, const int *token_ids, int n_toks,
                   float temperature, float top_p, int top_k, uint64_t seed)
  {
    if (slot < 0 || slot >= MAX_SLOTS || n_toks <= 0) return -1;
    // Set active_kv_stride: full max_ctx if C=1 Slot 0 at kv_base=0, else max_ctx/MAX_SLOTS!
    if (slot == 0 && kv_base == 0) {
      active_kv_stride = max_ctx;
      release_session_lends(n_toks + 512, false);
      if (n_toks <= 2048 && pending_b70_restore_count() > 0) {
        int n_pend = pending_b70_restore_count();
        double tr0 = now_ms();
        restore_b70_step(n_pend);
        fprintf(stderr, "glm53: restored %d lent tail B70 slots before decode in %.1f s\n", n_pend, (now_ms() - tr0) / 1000.0);
      }
      ensure_kv_cap(n_toks + 64);
    } else {
      active_kv_stride = (max_ctx / MAX_SLOTS) & ~3;
      ensure_kda_multi_slots();
    }
    reset_slot(slot, kv_base);
    if (slot == 0) slot0_history.assign(token_ids, token_ids + n_toks);

    Top32Pkt last_pkt{};
    if (n_toks >= 8) {
      if (prefill_layer_major(slot, kv_base, token_ids, n_toks, true, &last_pkt, false) != 0) return -1;
    } else {
      for (int i = 0; i < n_toks; ++i) {
        int sl = slot, ps = slots[slot].pos, kb = kv_base;
        bool is_last = (i == n_toks - 1);
        if (step_batch(1, &sl, &ps, &kb, &token_ids[i], is_last, is_last ? &last_pkt : nullptr,
                       nullptr, false, is_last && slot == 0 && has_mtp) != 0) return -1;
        slots[slot].pos++;
      }
      if (has_mtp && slot == 0 && n_toks > 1) {
        // Short prompt (<8 tokens): MTP starts cleanly from current token!
        slots[0].mtp_pos = slots[0].pos - 1;
      }
    }
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int ids[32]; float probs[32];
    int n = build_top32_dist(last_pkt, temperature, top_p, top_k, ids, probs);
    return sample_dist(ids, probs, n, rng);
  }

  // True Multi-Request Batched Layer-Major Prefill (R = 2..4 simultaneous prompts, T_tot <= PF_SMALL_T = 2048):
  // Runs ALL R prompts through ONE shared pass of the 42 MoE layers -> reads each cold NVMe expert ONCE instead of R times!
  int slots_prefill_multi(int R, const int *slot_arr, const int *kv_base_arr,
                          const int *all_toks, const int *lens_arr,
                          const float *temps, const float *top_ps, const int *top_ks,
                          const uint64_t *seeds, int *out_first_toks)
  {
    if (R <= 0 || R > MAX_SLOTS) return -1;
    if (R == 1) {
      int ft = slot_prefill(slot_arr[0], kv_base_arr[0], all_toks, lens_arr[0],
                            temps[0], top_ps[0], top_ks[0], seeds[0]);
      if (ft < 0) return -1;
      out_first_toks[0] = ft;
      return 0;
    }
    int offs[MAX_SLOTS];
    int T = 0;
    for (int r = 0; r < R; ++r) {
      if (slot_arr[r] < 0 || slot_arr[r] >= MAX_SLOTS || lens_arr[r] <= 0) return -1;
      offs[r] = T;
      T += lens_arr[r];
    }
    if (T > pf_t_grp_max) return -1;

    active_kv_stride = (max_ctx / MAX_SLOTS) & ~3;
    bg_filler.pause_and_wait(true);
    finish_step_promo_bcs();
    ensure_kda_multi_slots();
    for (int r = 0; r < R; ++r) reset_slot(slot_arr[r], kv_base_arr[r]);

    double t_pf0 = now_ms();
    for (int i = 0; i < NVME_RING_SLOTS; ++i) pf_ring_gid[i] = -1;
    pf_ring_head = 0;
    setup_pf_workspace(T);

    // 1. Gather BF16 embeddings for all T tokens across all R prompts -> pf_streams_bf16[0..T-1]
    std::vector<uint16_t> emb_c((size_t)C_CHUNK * H_DIM);
    for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
      int C = std::min(C_CHUNK, T - c0);
      for (int i = 0; i < C; ++i) {
        int tid = std::clamp(all_toks[c0 + i], 0, VOCAB - 1);
        read_file_exact(emb_fd, emb_c.data() + (size_t)i * H_DIM,
                        H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
      }
      b70_h2d_fast_nowait(b70, d_emb_in, emb_c.data(), (size_t)C * H_DIM * 2ULL);
      b70_batch_begin(b70);
      uint64_t dst_st = pf_streams_bf16 + (uint64_t)c0 * HC_DIM * 2ULL;
      uint64_t ai[3] = {d_emb_in, dst_st, (uint64_t)C};
      b70_batch_dispatch(b70, k_init_bf16, (uint32_t)(C * 256), 1, 1, 16, 1, 1, ai, 3, 1);
      if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
    }

    const bool use_x4 = (pf_use_x4 == 2) || (pf_use_x4 == 1 && T >= 2048);
    if (exl3m_k3_pf_ensure_cap(metal, T) != 0) { release_pf_workspace(); return -1; }
    std::vector<int32_t> top_id_h((size_t)T * TOPK);
    std::vector<float>   top_w_h((size_t)T * TOPK);

    // 2. Layer-Major Loop (l = 0..44) across all R prompts simultaneously!
    for (int l = 0; l < N_LAYERS; ++l) {
      const LayerVA &L = layers[l];

      // 2a. Per-request Attention + FFN pre (each request updates its own KDA/DSA slot state!)
      double ta0 = now_ms();
      for (int r = 0; r < R; ++r) {
        int r_len = lens_arr[r], r_off = offs[r];
        int r_sl = slot_arr[r], r_kb = kv_base_arr[r], r_pos0 = slots[r_sl].pos;
        for (int c0 = 0; c0 < r_len; c0 += C_CHUNK) {
          int C = std::min(C_CHUNK, r_len - c0);
          int g0 = r_off + c0;
          b70_batch_begin(b70);
          emit_mhc_pre_bf16(L.hc_attn, L.input_ln, d_mhc_pre, d_mhc_post, d_mhc_comb, d_x_norm, g0, C);
          if (!L.is_dsa) {
            emit_kda_attn(L, d_x_norm, d_y_tmp, C, true, r_sl, 0, false);
          } else {
            emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, C, true, r_sl, r_pos0 + c0, r_kb,
                          nullptr, nullptr, nullptr, 0, 0);
          }
          {
            uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              (uint64_t)g0, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
          }
          {
            uint64_t dst_pre  = L.is_moe ? (pf_mhc_pre  + (uint64_t)g0 * 4ULL * 4ULL)  : d_mhc_pre;
            uint64_t dst_post = L.is_moe ? (pf_mhc_post + (uint64_t)g0 * 4ULL * 4ULL)  : d_mhc_post;
            uint64_t dst_comb = L.is_moe ? (pf_mhc_comb + (uint64_t)g0 * 16ULL * 4ULL) : d_mhc_comb;
            uint64_t dst_xn   = L.is_moe ? (pf_x_norm   + (uint64_t)g0 * H_DIM * 2ULL) : d_x_norm;
            emit_mhc_pre_bf16(L.hc_ffn, L.post_ln, dst_pre, dst_post, dst_comb, dst_xn, g0, C);
          }
          if (!L.is_moe) {
            emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C);
            uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              (uint64_t)g0, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
          } else {
            uint64_t xn_c = pf_x_norm + (uint64_t)g0 * H_DIM * 2ULL;
            uint64_t ya_c = pf_y_acc  + (uint64_t)g0 * H_DIM * 4ULL;
            emit_exl3_swiglu_mlp(xn_c, L.mlp_gate, L.mlp_up, L.mlp_down, ya_c, C);
            emit_f16_gemm(L.router_w, xn_c, d_rt_logits, C, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
            uint64_t art[5] = {d_rt_logits, L.router_b,
                               pf_top_id + (uint64_t)g0 * TOPK * 4ULL,
                               pf_top_w  + (uint64_t)g0 * TOPK * 4ULL, (uint64_t)C};
            b70_batch_dispatch(b70, k_router, (uint32_t)C, 1, 1, 16, 1, 1, art, 5, 1);
            if (use_x4) {
              uint64_t ax4[3] = {xn_c, pf_q4 + (uint64_t)g0 * XPORT4_BYTES, (uint64_t)C};
              b70_batch_dispatch(b70, k_x4_pack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, ax4, 3, 0);
            }
          }
          if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
        }
      }
      stats.ms_b70_attn += now_ms() - ta0;
      if (!L.is_moe) continue;

      // 2b. ONE SHARED MoE pass over all T tokens from all R requests (each cold expert read ONCE!)
      double tu0 = now_ms();
      b70_d2h_fast(b70, pf_top_id, top_id_h.data(), (size_t)T * TOPK * 4);
      b70_d2h_fast(b70, pf_top_w,  top_w_h.data(),  (size_t)T * TOPK * 4);
      if (use_x4) b70_d2h_fast(b70, pf_q4,     exl3m_k3_pf_q4_ptr(metal),        (size_t)T * XPORT4_BYTES);
      else        b70_d2h_fast(b70, pf_x_norm, (void *)exl3m_k3_pf_x_ptr(metal), (size_t)T * H_DIM * 2ULL);
      stats.ms_usb += now_ms() - tu0;

      std::vector<std::pair<uint32_t, float>> exp_pairs[N_EXPERT];
      const size_t est_p = ((size_t)T * TOPK) / N_EXPERT + 32ULL;
      for (int e = 0; e < N_EXPERT; ++e) exp_pairs[e].reserve(est_p);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
          int e = top_id_h[(size_t)t * TOPK + k];
          float w = top_w_h[(size_t)t * TOPK + k];
          exp_pairs[e].push_back({(uint32_t)t, w});
        }
      }

      const int base_gid = L.moe_idx * N_EXPERT;
      std::vector<int> b70_hot_e, ram_hit_e, nvme_cold_e;
      for (int e = 0; e < N_EXPERT; ++e) {
        if (exp_pairs[e].empty()) continue;
        int gid = base_gid + e;
        router_tot_counts[(size_t)gid] += exp_pairs[e].size();
        exp_freq[(size_t)gid] += std::min(6.0f, 0.4f * sqrtf((float)exp_pairs[e].size()));
        if (exp_b70_slot[(size_t)gid] >= 0 && exp_b70_slot[(size_t)gid] < b70_k3_end) {
          b70_hot_e.push_back(e);
          stats.b70_hits += exp_pairs[e].size();
        } else if (!ram_q2_mode && lru.contains(gid) >= 0) {
          ram_hit_e.push_back(e);
          stats.ram_hits += exp_pairs[e].size();
        } else {
          nvme_cold_e.push_back(e);
          stats.nvme_misses += exp_pairs[e].size();
        }
      }

      const int eff_amx_pct_b = (T >= 4096) ? pf_amx_pct : 0;
      bool host_has_work = (!ram_hit_e.empty() || !nvme_cold_e.empty());
      bool b_amx_ran = false;
      if (host_has_work) {
        exl3m_k3_pf_begin(metal, nullptr, T, use_x4 ? 1 : 0);
        if (eff_amx_pct_b > 0) {
          amx_pf.begin_layer(T);
          exl3m_k3_pf_wait_begin(metal, &stats.ms_metal_gpu);
        }
      }
      const uint16_t *x_host_f16 = host_has_work ? exl3m_k3_pf_x_ptr(metal) : nullptr;

      const bool do_warm_b = (zero_usb_z == 0 && !ram_q2_mode && T <= pf_warm_ram_max && pf_warm_per_layer > 0 && !nvme_cold_e.empty());
      std::vector<int> warm_prot_b;
      if (do_warm_b) {
        warm_prot_b.reserve(ram_hit_e.size() + (size_t)pf_warm_per_layer + 2);
        if (promo.gid >= 0 && promo.ram_slot >= 0) warm_prot_b.push_back(promo.ram_slot);
      }
      if (!ram_hit_e.empty()) {
        std::vector<Exl3AmxK3Pf::BatchJob> ajobs;
        std::vector<const void *> m_ptrs; std::vector<uint32_t> m_gids;
        std::vector<int32_t> m_pu, m_pr; std::vector<float> m_pw;
        for (size_t idx_r = 0; idx_r < ram_hit_e.size(); ++idx_r) {
          int e = ram_hit_e[idx_r];
          int gid = base_gid + e;
          int rsl = lru.contains(gid);
          if (do_warm_b && rsl >= 0) warm_prot_b.push_back(rsl);
          const uint8_t *trp = lru.slot_data(rsl);
          const auto &prs = exp_pairs[e];
          bool to_amx = ((int)(idx_r * 100 / std::max<size_t>(1, ram_hit_e.size())) < eff_amx_pct_b && (int)prs.size() >= 16);
          if (to_amx) {
            ajobs.push_back({host_scales + (size_t)gid * 18432ULL, trp, prs.data(), (int)prs.size()});
          } else {
            int32_t u = (int32_t)m_ptrs.size();
            m_ptrs.push_back(trp); m_gids.push_back((uint32_t)gid);
            for (const auto &pr : prs) { m_pu.push_back(u); m_pr.push_back((int32_t)pr.first); m_pw.push_back(pr.second); }
          }
        }
        if (!m_ptrs.empty()) {
          exl3m_k3_pf_submit_batch(metal, 3, (int)m_ptrs.size(), m_ptrs.data(), m_gids.data(),
                                   (int)m_pu.size(), m_pu.data(), m_pr.data(), m_pw.data());
        }
        if (!ajobs.empty()) { amx_pf.submit_async(x_host_f16, std::move(ajobs), 1000); b_amx_ran = true; }
      }
      const size_t warm_cap_b = warm_prot_b.size() + (size_t)pf_warm_per_layer;

      auto run_b70_experts = [&](const std::vector<std::pair<int, int>> &list, bool async_mode = false) -> int {
        uint32_t rem_bcs_wait = 0u;
        bool v_open = false;
        int v_chunks = 0;
        const bool can_vnni = (use_moe_vnni && e_deq_vnni[3] && e_gemm_vnni && k_vnni_had && k_vnni_acc);
        std::vector<int> g64_sl, g64_cn, g64_rw; std::vector<float> g64_ws;
        std::vector<int> g16_sl, g16_cn, g16_rw; std::vector<float> g16_ws;
        for (const auto &se : list) {
          int bsl = se.first, e = se.second;
          const auto &prs = exp_pairs[e];
          if (can_vnni && (int)prs.size() >= moe_vnni_min_r) {
            if (emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs,
                                        async_mode, rem_bcs_wait, v_open, v_chunks) != 0) return -1;
            continue;
          }
          size_t i = 0;
          while (i < prs.size()) {
            size_t rem = prs.size() - i;
            if (rem > 16) {
              int cnt = (int)std::min<size_t>(64, rem);
              g64_sl.push_back(bsl); g64_cn.push_back(cnt);
              for (int t = 0; t < 64; ++t) {
                g64_rw.push_back((t < cnt) ? (int)prs[i + t].first : 0);
                g64_ws.push_back((t < cnt) ? prs[i + t].second : 0.0f);
              }
              i += (size_t)cnt;
            } else {
              int cnt = (int)rem;
              g16_sl.push_back(bsl); g16_cn.push_back(cnt);
              for (int t = 0; t < 16; ++t) {
                g16_rw.push_back((t < cnt) ? (int)prs[i + t].first : 0);
                g16_ws.push_back((t < cnt) ? prs[i + t].second : 0.0f);
              }
              i += (size_t)cnt;
            }
          }
        }
        if (v_open) {
          if (async_mode) { if (b70_batch_submit_async(b70) != 0) return -1; }
          else            { if (b70_batch_submit(b70, 60.0) < 0) return -1; }
        }
        for (int g0 = 0; g0 < (int)g64_sl.size(); g0 += B70_GRP_BATCH) {
          int ng = std::min(B70_GRP_BATCH, (int)g64_sl.size() - g0);
          b70_batch_begin(b70);
          emit_b70_moe_grp_wave(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, 64, ng,
                                g64_sl.data() + g0, g64_cn.data() + g0,
                                g64_rw.data() + g0 * 64, g64_ws.data() + g0 * 64);
          if (async_mode) { if (b70_batch_submit_async(b70) != 0) return -1; }
          else            { if (b70_batch_submit(b70, 60.0) < 0) return -1; }
        }
        for (int g0 = 0; g0 < (int)g16_sl.size(); g0 += B70_GRP_BATCH) {
          int ng = std::min(B70_GRP_BATCH, (int)g16_sl.size() - g0);
          b70_batch_begin(b70);
          emit_b70_moe_grp_wave(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, 16, ng,
                                g16_sl.data() + g0, g16_cn.data() + g0,
                                g16_rw.data() + g0 * 16, g16_ws.data() + g0 * 16);
          if (async_mode) { if (b70_batch_submit_async(b70) != 0) return -1; }
          else            { if (b70_batch_submit(b70, 60.0) < 0) return -1; }
        }
        return 0;
      };

      constexpr int HALF = NVME_RING_SLOTS / 2;
      bool b_use_cached_fd = (decode_cache != 0 && T <= short_pf_cache_max);
      auto read_wave = [&](int w, int half_idx) {
        int i0 = w * HALF;
        int cnt = std::min(HALF, (int)nvme_cold_e.size() - i0);
        std::vector<NvmeReq> reqs;
        reqs.reserve((size_t)cnt * 3);
        for (int j = 0; j < cnt; ++j) {
          int gid = base_gid + nvme_cold_e[(size_t)(i0 + j)];
          uint8_t *dst = nvme_ring + (size_t)(half_idx * HALF + j) * TR_SLOT_BYTES;
          enqueue_expert_trellis_reqs(gid, dst, b_use_cached_fd || (decode_cache && exp_in_ubc_tier[(size_t)gid]), reqs);
        }
        double tn0 = now_ms();
        nvme_pool.read_batch(reqs);
        stats.ms_nvme += now_ms() - tn0;
      };
      std::thread wave0_reader;
      if (!nvme_cold_e.empty()) wave0_reader = std::thread([&]() { read_wave(0, 0); });

      double tm_b70 = now_ms();
      if (!b70_hot_e.empty()) {
        std::vector<std::pair<int, int>> hot_list;
        hot_list.reserve(b70_hot_e.size());
        for (int e : b70_hot_e) hot_list.push_back({exp_b70_slot[(size_t)(base_gid + e)], e});
        if (run_b70_experts(hot_list, true) != 0) { if (wave0_reader.joinable()) wave0_reader.join(); release_pf_workspace(); return -1; }
      }
      stats.ms_b70_moe += now_ms() - tm_b70;
      if (wave0_reader.joinable()) wave0_reader.join();

      if (!nvme_cold_e.empty()) {
        int n_waves = ((int)nvme_cold_e.size() + HALF - 1) / HALF;
        std::thread next_reader;
        for (int w = 0; w < n_waves; ++w) {
          int cur_half = w & 1, next_half = cur_half ^ 1;
          int i0 = w * HALF;
          int cnt = std::min(HALF, (int)nvme_cold_e.size() - i0);
          if (w + 1 < n_waves) {
            exl3m_k3_pf_wait_slot(metal, next_half, &stats.ms_metal_gpu);
            amx_pf.wait_tag(next_half);
            next_reader = std::thread([&, w, next_half]() { read_wave(w + 1, next_half); });
          }
          std::vector<const void *> m_ptrs; std::vector<uint32_t> m_gids;
          std::vector<int32_t> m_pu, m_pr; std::vector<float> m_pw;
          std::vector<Exl3AmxK3Pf::BatchJob> amx_jobs;
          for (int j = 0; j < cnt; ++j) {
            int e = nvme_cold_e[(size_t)(i0 + j)];
            int gid = base_gid + e;
            const uint8_t *trp = nvme_ring + (size_t)(cur_half * HALF + j) * TR_SLOT_BYTES;
            const auto &prs = exp_pairs[e];
            bool to_amx = ((int)(j * 100 / std::max(1, cnt)) < eff_amx_pct_b && (int)prs.size() >= 16);
            if (to_amx) {
              amx_jobs.push_back({host_scales + (size_t)gid * 18432ULL, trp, prs.data(), (int)prs.size()});
            } else {
              int32_t u = (int32_t)m_ptrs.size();
              m_ptrs.push_back(trp); m_gids.push_back((uint32_t)gid);
              for (const auto &pr : prs) { m_pu.push_back(u); m_pr.push_back((int32_t)pr.first); m_pw.push_back(pr.second); }
            }
          }
          if (!m_ptrs.empty()) {
            exl3m_k3_pf_submit_batch(metal, cur_half, (int)m_ptrs.size(), m_ptrs.data(), m_gids.data(),
                                     (int)m_pu.size(), m_pu.data(), m_pr.data(), m_pw.data());
          }
          if (!amx_jobs.empty()) { amx_pf.submit_async(x_host_f16, std::move(amx_jobs), cur_half); b_amx_ran = true; }
          if (do_warm_b) {
            for (int j = 0; j < cnt && warm_prot_b.size() < warm_cap_b; ++j) {
              int e = nvme_cold_e[(size_t)(i0 + j)];
              if (exp_pairs[e].size() < 2ULL) continue;
              int gid = base_gid + e;
              if (lru.contains(gid) >= 0) continue;
              bool hit = false;
              int sl = lru.lookup_or_evict(gid, hit, warm_prot_b, 1);
              if (!hit && sl >= 0 && std::find(warm_prot_b.begin(), warm_prot_b.end(), sl) == warm_prot_b.end()) {
                const uint8_t *trp = nvme_ring + (size_t)(cur_half * HALF + j) * TR_SLOT_BYTES;
                memcpy(lru.slot_raw(sl), trp, TR_SLOT_BYTES);
                lru.slot_skew[(size_t)sl] = 0u;
                warm_prot_b.push_back(sl);
              }
            }
          }
          if (next_reader.joinable()) next_reader.join();
        }
      }

      if (host_has_work) {
        double tw_m = now_ms();
        exl3m_k3_pf_wait_compute(metal, &stats.ms_metal_gpu);
        if (b_amx_ran) {
          amx_pf.wait();
          stats.ms_amx += amx_pf.last_ms;
          amx_pf.add_into(exl3m_k3_pf_y_ptr(metal), T);
        }
        exl3m_k3_pf_pack_out(metal, nullptr, use_x4 ? 1 : 0, &stats.ms_metal_gpu);
        stats.ms_metal += now_ms() - tw_m;
        if (use_x4) {
          double tu2 = now_ms();
          b70_h2d_fast_nowait(b70, pf_q4, exl3m_k3_pf_q4_ptr(metal), (size_t)T * XPORT4_BYTES);
          stats.ms_usb += now_ms() - tu2;
        }
      }

      for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
        int C = std::min(C_CHUNK, T - c0);
        if (host_has_work && !use_x4) {
          double tu2 = now_ms();
          b70_h2d_fast_nowait(b70, d_y_tmp, exl3m_k3_pf_y_ptr(metal) + (size_t)c0 * H_DIM, (size_t)C * H_DIM * 4ULL);
          stats.ms_usb += now_ms() - tu2;
        }
        b70_batch_begin(b70);
        if (host_has_work && use_x4) {
          uint64_t au[3] = {pf_q4 + (uint64_t)c0 * XPORT4_BYTES, pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL, (uint64_t)C};
          b70_batch_dispatch(b70, k_x4_unpack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, au, 3, 1);
        }
        uint64_t ap[8] = {pf_streams_bf16, pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL, d_y_tmp,
                          pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                          pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                          (uint64_t)c0, (uint64_t)C, (host_has_work && !use_x4) ? 1ULL : 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
        if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
      }
    } // end layer loop

    for (int r = 0; r < R; ++r) slots[slot_arr[r]].pos += lens_arr[r];

    // 3. Final Batched LM Head across all R last-token positions!
    b70_batch_begin(b70);
    for (int r = 0; r < R; ++r) {
      int last_idx = offs[r] + lens_arr[r] - 1;
      uint64_t ac[7] = {pf_streams_bf16, final_norm_va,
                        d_h_final_f16 + (uint64_t)r * H_DIM * 2ULL,
                        d_h_final_f32 + (uint64_t)r * H_DIM * 4ULL,
                        (uint64_t)last_idx, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_mhc_cont_bf, 1, 1, 1, 16, 1, 1, ac, 7, (r + 1 == R) ? 1 : 0);
    }
    emit_exl3(d_h_final_f16, lm_head, d_logits, false, R);
    {
      uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)R, (uint64_t)VOCAB};
      b70_batch_dispatch(b70, k_tk1, (uint32_t)(R * 64), 1, 1, 16, 1, 1, a1, 6, 1);
      uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)R};
      b70_batch_dispatch(b70, k_tk2, (uint32_t)R, 1, 1, 16, 1, 1, a2, 7, 1);
    }
    if (b70_batch_submit(b70, 15.0) < 0) { release_pf_workspace(); return -1; }

    int32_t ids_h[MAX_SLOTS * 32]; float vals_h[MAX_SLOTS * 32], lse_h[MAX_SLOTS];
    b70_d2h_fast(b70, d_tk_out_ids,  ids_h,  (size_t)R * 32 * 4);
    b70_d2h_fast(b70, d_tk_out_vals, vals_h, (size_t)R * 32 * 4);
    b70_d2h_fast(b70, d_tk_out_lse,  lse_h,  (size_t)R * 4);

    release_pf_workspace();
    if (T > 256) { exl3m_k3_pf_release_large(metal); amx_pf.release_large_y(); }
    stats.tokens_done += (uint64_t)T;
    stats.ms_total += now_ms() - t_pf0;

    for (int r = 0; r < R; ++r) {
      Top32Pkt pkt{};
      memcpy(pkt.ids,  ids_h  + r * 32, 32 * 4);
      memcpy(pkt.vals, vals_h + r * 32, 32 * 4);
      pkt.lse = lse_h[r];
      uint64_t rng = seeds[r] ? seeds[r] : (0x517cc1b727220a95ULL + (uint64_t)r);
      int ids[32]; float probs[32];
      int n = build_top32_dist(pkt, temps[r], top_ps[r], top_ks[r], ids, probs);
      out_first_toks[r] = sample_dist(ids, probs, n, rng);
    }
    return 0;
  }

  // Lossless Greedy & Stochastic MTP Speculative Decoding Stream on Slot 0!
  int generate_mtp_stream(int first_tok, int max_new, bool stop_on_eos,
                          float temperature, float top_p, int top_k, uint64_t seed,
                          int *out_ids, g53_tok_cb cb, void *cb_user)
  {
    if (max_new <= 0) return 0;
    active_kv_stride = max_ctx;
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    bool stochastic = (temperature > 0.0f);

    int n_out = 0;
    int cur_tok = first_tok;
    int dbg_cnt_m[MAX_DEC_M + 1] = {}, dbg_acc_m[MAX_DEC_M + 1] = {};
    double dbg_ms_m[MAX_DEC_M + 1] = {}, dbg_dft_ms = 0.0;
    int dbg_tot_dft = 0, dbg_tot_acc_dft = 0, dbg_dft_calls = 0;
    uint64_t oi0 = oracle_issued_tot, oh0 = oracle_hit_tot;
    int spec_consec_k0 = 0, spec_skip_rem = 0;
    slot0_history.push_back(cur_tok);
    if (out_ids) out_ids[n_out] = cur_tok;
    n_out++;
    if (cb) {
      int crc = cb(cur_tok, cb_user);
      if (crc == 1) return n_out;
      if (crc == 2) return n_out;
    }
    if (stop_on_eos && (cur_tok == EOS_ID_0 || cur_tok == EOS_ID_1 || cur_tok == EOS_ID_2)) return n_out;

    while (n_out < max_new) {
      // Lossless Speculative Decoding: MTP Layer 45 (when has_mtp), OR 100%-on-B70 Zero-USB Self-Spec + Unconditional N-gram!
      bool can_self_spec = (!has_mtp) && (!kda_multi_active) && (decode_tier_policy < 4) && (self_spec_k > 0 || (!stochastic && ngram_k > 0));
      bool can_spec = (has_mtp && ((mtp_k > 0) || (!stochastic && ngram_k > 0))) || can_self_spec;
      if (!can_spec || (max_new - n_out) == 1) {
        int sl = 0, ps = slots[0].pos, kb = 0;
        Top32Pkt pkt{};
        if (step_batch(1, &sl, &ps, &kb, &cur_tok, true, &pkt, nullptr, false, has_mtp) != 0) return -1;
        slots[0].pos++;
        int ids[32]; float probs[32];
        int n = build_top32_dist(pkt, temperature, top_p, top_k, ids, probs);
        cur_tok = sample_dist(ids, probs, n, rng);
        slot0_history.push_back(cur_tok);
        if (out_ids) out_ids[n_out] = cur_tok;
        n_out++;
        if (cb) {
          int crc = cb(cur_tok, cb_user);
          if (crc == 1 || crc == 2) break;
        }
        if (stop_on_eos && (cur_tok == EOS_ID_0 || cur_tok == EOS_ID_1 || cur_tok == EOS_ID_2)) break;
        continue;
      }

      int rem = max_new - n_out;
      int max_k_spec = has_mtp ? std::max(mtp_k, (!stochastic ? ngram_k : 0))
                               : std::max(self_spec_k, (!stochastic ? ngram_k : 0));
      int K_max = std::min(max_k_spec, std::min(MAX_DEC_M - 1, rem - 1));
      int pos0  = slots[0].pos;

      // 1. Hybrid N-Gram Prompt-Lookup (0.02 ms, 0 B VRAM, 100% lossless greedy!) + MTP Layer 45 OR 100%-On-B70 Self-Spec!
      double td0 = now_ms();
      int draft[MAX_DEC_M] = {0};
      int q_ids[MAX_DEC_M][32]; float q_probs[MAX_DEC_M][32]; int q_n[MAX_DEC_M] = {0};
      int in_tok = cur_tok;
      int K_kept = 0, draft_ran = 0, self_draft_ran = 0;
      bool ckpt_already_saved = false;

      // 1a. Fast longest-first 6..3-gram suffix lookup over recent slot0_history (greedy lossless!)
      int ng_cand[MAX_DEC_M] = {0};
      int ng_len = 0;
      if (!stochastic && ngram_k > 0 && slot0_history.size() >= 6) {
        int H = (int)slot0_history.size();
        int scan_lo = std::max(0, H - 16384);
        int ng_lim = std::min(ngram_k, K_max);
        for (int mlen = 6; mlen >= 3 && ng_len == 0; --mlen) {
          if (H < mlen + 2) continue;
          const int *pat = slot0_history.data() + (H - mlen);
          for (int j = H - mlen - 1; j >= scan_lo + mlen - 1; --j) {
            bool ok = true;
            for (int r = 0; r < mlen; ++r) {
              if (slot0_history[(size_t)(j - mlen + 1 + r)] != pat[r]) { ok = false; break; }
            }
            if (ok) {
              int avail = std::min(ng_lim, (H - mlen) - j);
              for (int k = 0; k < avail; ++k) ng_cand[ng_len++] = slot0_history[(size_t)(j + 1 + k)];
              break;
            }
          }
        }
      }

      // 1b. N-gram / MTP Layer 45 / 100%-On-B70 Zero-USB Self-Speculative Drafting + Overlapped M4 SSD Prefetch!
      if (ng_len > 0 && (!has_mtp || ngram_mtp_conf <= 0.0f)) {
        for (int k = 0; k < ng_len; ++k) draft[K_kept++] = ng_cand[k];
        if (has_mtp && mtp_k > 0) {
          advance_mtp_kv_accepted(&cur_tok, 1, pos0 - 1);
          draft_ran = 1;
        }
      } else if (!has_mtp && self_spec_k > 0 && spec_skip_rem > 0) {
        spec_skip_rem--;
      } else if (!has_mtp && self_spec_k > 0) {
        int K_lim = std::min(self_spec_k, K_max);
        ensure_kv_cap(pos0 + K_lim + 2);
        ckpt_save_slot0();
        ckpt_already_saved = true;

        // Sprint 22B: Precision-Stratified Zero-Pollution Oracle Prefetch Ring (Metal Chunk 5!)
        oracle_reset_plan();

        float cum_p = 1.0f;
        float first_tok_p = 1.0f;
        int32_t rt_log[42 * TOPK];
        for (int k = 0; k < K_lim; ++k) {
          Top32Pkt dpkt{};
          // Sprint 27+27B: self_spec_mode 3/4/5 = Tier-1+Tier-2 Hybrid (B70+RAM+OracleRing) with live layer-by-layer k=0 SSD prefetch!
          // self_spec_mode 6/7/8 = Adaptive Hybrid (k=0 B70+RAM RAW/RENORM/MASK8, k>=1 fast 18ms B70-only RAW/RENORM/MASK8)!
          // self_spec_mode 9     = Adaptive-2 Hybrid MASK-8 (k<=1 B70+RAM MASK-8, k>=2 fast 18ms B70-only MASK-8)!
          int hyb_tier = 0;
          if (self_spec_mode >= 3 && self_spec_mode <= 5)      hyb_tier = self_spec_mode + 1; // 4=RAW, 5=RENORM, 6=MASK8
          else if (self_spec_mode == 6 && k == 0)              hyb_tier = 4;
          else if (self_spec_mode == 7 && k == 0)              hyb_tier = 5;
          else if (self_spec_mode == 8 && k == 0)              hyb_tier = 6;
          else if (self_spec_mode == 9 && k <= 1)              hyb_tier = 6;
          if (hyb_tier > 0) {
            int d_sl = 0, d_ps = pos0 + k, d_kb = 0;
            if (step_batch(1, &d_sl, &d_ps, &d_kb, &in_tok, true, &dpkt, nullptr, false, false, hyb_tier, nullptr, k) != 0) {
              oracle_reap_wave(true, true); oracle_plan_valid = false;
              return -1;
            }
          } else {
            int b70_dm = (self_spec_mode == 8 || self_spec_mode == 9) ? 2
                       : ((self_spec_mode == 7) ? 1 : ((self_spec_mode == 6) ? 0 : self_spec_mode));
            if (self_draft_step_b70(in_tok, pos0 + k, b70_dm, dpkt, rt_log) != 0) {
              oracle_reap_wave(true, true); oracle_plan_valid = false;
              return -1;
            }
            // Push draft token's cold experts into precision-stratified queues (Tier 0/1 = 80-100%, Tier 2 = ~55%)!
            oracle_push_draft_rt(k, rt_log);
          }
          self_draft_ran = k + 1;
          draft_ran = k + 1;

          q_n[k] = build_top32_dist(dpkt, temperature, top_p, top_k, q_ids[k], q_probs[k]);
          int chosen = sample_dist(q_ids[k], q_probs[k], q_n[k], rng);
          float raw_p = 0.0f;
          for (int i = 0; i < 32; ++i) {
            if (dpkt.ids[i] == chosen) { raw_p = expf(dpkt.vals[i] - dpkt.lse); break; }
          }
          float tok_p = stochastic ? std::min(raw_p, lookup_prob(q_ids[k], q_probs[k], q_n[k], chosen)) : raw_p;
          if (k == 0) first_tok_p = tok_p;
          cum_p *= tok_p * self_spec_drift;
          float eff_conf = stochastic ? std::min(0.95f, self_spec_conf + 0.05f) : self_spec_conf;
          if (self_spec_conf > 0.0f && (tok_p < eff_conf || cum_p < self_spec_cum)) {
            break;
          }
          draft[K_kept++] = chosen;
          in_tok = chosen;
          if (k + 1 < K_lim && oracle_plan_valid) {
            // Sprint 26A: Free draft-time SSD drain (Queue 0 first, spill to Queue 1 if idle -> 100% free!)
            oracle_launch_wave(0, 41, self_spec_pf_batch, true, true);
          }
        }
        // Sprint 25C: Drop risky K=1 (M=2) batches on low-confidence prose boundaries (avoids 1.8x SSD cost on uncertain M=2!)
        if (K_kept == 1 && self_spec_k1_min > 0.0f && first_tok_p < self_spec_k1_min) {
          K_kept = 0;
        }
        if (K_kept == 0) {
          // Sprint 26A: On M=1 fallback, keep already-finished early-layer oracle_ring hits, cancel pending draft wave,
          // and disable drifted oracle verify so step_batch uses proven exact-hidden-state L+1 prefetch (495 -> ~455 ms)!
          oracle_reap_wave(true, true);
          oracle_plan_valid = false;
        } else if (oracle_plan_valid && !oracle_wave_active && oracle_verify_wave > 0) {
          // Keep SSD busy across ckpt_restore + Dense L0..2 + L3 attn with strict Queue-0 (95-100% precision) ONLY!
          int tw = std::min(2, std::max(1, oracle_verify_wave));
          oracle_launch_wave(0, 4, tw, false, true);
        }
        if (K_kept == 0) {
          spec_consec_k0++;
          if (spec_cooldown_lim > 0 && spec_consec_k0 >= 2) spec_skip_rem = spec_cooldown_lim;
        } else {
          spec_consec_k0 = 0;
        }
        if (self_draft_ran > 0) ckpt_restore_slot0();
      } else if (has_mtp && (mtp_k > 0 || ng_len > 0)) {
        bool ng_active = (!stochastic && ng_len > 0);
        float cum_p = 1.0f;
        for (int k = 0; k < K_max; ++k) {
          if (!ng_active && k >= mtp_k) break;
          Top32Pkt dpkt{};
          if (mtp_draft_step(in_tok, pos0 - 1 + k, dpkt) != 0) return -1;
          draft_ran = k + 1;
          q_n[k] = build_top32_dist(dpkt, temperature, top_p, top_k, q_ids[k], q_probs[k]);
          int chosen = sample_dist(q_ids[k], q_probs[k], q_n[k], rng);
          float raw_p = 0.0f;
          for (int i = 0; i < 32; ++i) {
            if (dpkt.ids[i] == chosen) { raw_p = expf(dpkt.vals[i] - dpkt.lse); break; }
          }
          float tok_p = stochastic ? std::min(raw_p, lookup_prob(q_ids[k], q_probs[k], q_n[k], chosen)) : raw_p;
          int accepted_tok = -1;
          if (ng_active && k < ng_len) {
            float ng_p = 0.0f;
            for (int i = 0; i < 32; ++i) {
              if (dpkt.ids[i] == ng_cand[k]) { ng_p = expf(dpkt.vals[i] - dpkt.lse); break; }
            }
            if (ng_p >= ngram_mtp_conf) {
              accepted_tok = ng_cand[k];
            } else {
              ng_active = false;
            }
          } else {
            ng_active = false;
          }
          if (accepted_tok < 0) {
            if (k >= mtp_k) break;
            cum_p *= tok_p;
            float eff_conf = stochastic ? std::min(0.95f, mtp_conf + mtp_stoch_boost) : mtp_conf;
            if (mtp_conf > 0.0f && (tok_p < eff_conf || cum_p < mtp_cum_conf)) {
              break; // Low confidence -> stop drafting here! (k=0 still cleanly synced MTP KV at pos0-1!)
            }
            accepted_tok = chosen;
          }
          draft[K_kept++] = accepted_tok;
          in_tok = accepted_tok;
          if (k == 0 && K_max > 1) {
            b70_batch_begin(b70);
            uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {mtp.dsa.tail_k, mtp.dsa.tail_k_ckpt, nt};
            uint64_t a2[3] = {mtp.dsa.tail_g, mtp.dsa.tail_g_ckpt, nt};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 0);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 0);
            b70_batch_submit_async(b70);
          }
        }
      }
      stats.ms_mtp_draft += now_ms() - td0;

      // 2. Save Slot-0 KDA checkpoint ONLY if K_kept > 0 and not already saved before self-spec drafting!
      int K_dft = K_kept;
      int M_ver = K_dft + 1;
      if (K_dft > 0 && !ckpt_already_saved) ckpt_save_slot0();

      // 3. Verify M_ver = K_dft + 1 tokens in ONE batched main-model pass!
      double tv0 = now_ms();
      int tok_v[MAX_DEC_M], sl_v[MAX_DEC_M], kb_v[MAX_DEC_M], ps_v[MAX_DEC_M];
      tok_v[0] = cur_tok;
      for (int k = 0; k < K_dft; ++k) tok_v[k + 1] = draft[k];
      for (int m = 0; m < M_ver; ++m) { sl_v[m] = 0; kb_v[m] = 0; ps_v[m] = pos0 + m; }
      Top32Pkt p_pkts[MAX_DEC_M];
      if (step_batch(M_ver, sl_v, ps_v, kb_v, tok_v, true, p_pkts, nullptr, K_dft > 0, has_mtp) != 0) return -1;
      double dt_v = now_ms() - tv0;
      stats.ms_mtp_verify += dt_v;
      dbg_dft_ms += (tv0 - td0);
      dbg_dft_calls += draft_ran;

      // 4. Exact greedy / rejection sampling acceptance
      int v_out[MAX_DEC_M] = {0};
      int n_acc = 0;
      if (stochastic) {
        bool rejected = false;
        for (int k = 0; k < K_dft; ++k) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[k], temperature, top_p, top_k, p_ids, p_probs);
          float px = lookup_prob(p_ids, p_probs, pn, draft[k]);
          float qx = lookup_prob(q_ids[k], q_probs[k], q_n[k], draft[k]);
          float acc_p = (qx > 1e-12f) ? std::min(1.0f, px / qx) : 0.0f;
          if (rand_u01(rng) < acc_p) {
            v_out[n_acc++] = draft[k];
          } else {
            int r_ids[32]; float r_probs[32]; float r_sum = 0.0f; int rn = 0;
            for (int i = 0; i < pn; ++i) {
              float qv = lookup_prob(q_ids[k], q_probs[k], q_n[k], p_ids[i]);
              float d  = p_probs[i] - qv;
              if (d > 0.0f) { r_ids[rn] = p_ids[i]; r_probs[rn] = d; r_sum += d; rn++; }
            }
            if (r_sum > 1e-9f) {
              float inv_r = 1.0f / r_sum;
              for (int i = 0; i < rn; ++i) r_probs[i] *= inv_r;
              v_out[n_acc++] = sample_dist(r_ids, r_probs, rn, rng);
            } else {
              v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
            }
            rejected = true;
            break;
          }
        }
        if (!rejected) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[K_dft], temperature, top_p, top_k, p_ids, p_probs);
          v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
        }
      } else {
        v_out[0] = p_pkts[0].ids[0];
        n_acc = 1;
        for (int k = 0; k < K_dft; ++k) {
          if (v_out[k] == draft[k]) {
            v_out[n_acc++] = p_pkts[k + 1].ids[0];
          } else break;
        }
      }

      bool hit_stop = false, soft_preempt = false;
      for (int j = 0; j < n_acc && n_out < max_new; ++j) {
        slot0_history.push_back(v_out[j]);
        if (out_ids) out_ids[n_out] = v_out[j];
        n_out++;
        if (cb) {
          int crc = cb(v_out[j], cb_user);
          if (crc == 1) { hit_stop = true; break; }
          if (crc == 2) { soft_preempt = true; }
        }
        if (stop_on_eos && (v_out[j] == EOS_ID_0 || v_out[j] == EOS_ID_1 || v_out[j] == EOS_ID_2)) {
          hit_stop = true; break;
        }
      }
      cur_tok = v_out[n_acc - 1];
      slots[0].pos = pos0 + n_acc;

      stats.tokens_done -= (uint64_t)(M_ver - n_acc);
      stats.mtp_steps++;
      stats.mtp_accepted += (uint64_t)n_acc;
      if (M_ver <= MAX_DEC_M) { dbg_cnt_m[M_ver]++; dbg_acc_m[M_ver] += n_acc; dbg_ms_m[M_ver] += dt_v; }
      dbg_tot_dft += K_dft;
      dbg_tot_acc_dft += (n_acc - 1);

      if (mtp_debug >= 2 && stats.mtp_steps < 12) {
        fprintf(stderr, "MTP_DBG mode=%d pos0=%d n_acc=%d/%d | draft=[", mtp_mode, pos0, n_acc, M_ver);
        for (int k = 0; k < K_dft; ++k) fprintf(stderr, "%s%d", k ? "," : "", draft[k]);
        fprintf(stderr, "] target=[");
        for (int m = 0; m < M_ver; ++m) fprintf(stderr, "%s%d", m ? "," : "", p_pkts[m].ids[0]);
        fprintf(stderr, "]\n");
      }

      // 5. Exact KDA + DSA-tail rollback + optional MTP KV sync for accepted tokens!
      double trb0 = now_ms();
      if (!hit_stop && n_out < max_new) {
        if (has_mtp) {
          // Restore MTP tail to post-k=0 checkpoint ONLY if k>=1 actually ran (draft_ran > 1)!
          if (draft_ran > 1) {
            b70_batch_begin(b70);
            uint64_t nt = (4ULL * 128ULL * 4ULL) / 16ULL;
            uint64_t a1[3] = {mtp.dsa.tail_k_ckpt, mtp.dsa.tail_k, nt};
            uint64_t a2[3] = {mtp.dsa.tail_g_ckpt, mtp.dsa.tail_g, nt};
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a1, 3, 1);
            b70_batch_dispatch(b70, k_copy, (uint32_t)((nt + 15) / 16), 1, 1, 16, 1, 1, a2, 3, 1);
            b70_batch_submit_async(b70);
          }
          if (n_acc > 1) {
            advance_mtp_kv_accepted(tok_v + 1, n_acc - 1, pos0);
          }
        }
        if (n_acc < M_ver) {
          ckpt_replay_slot0(n_acc, pos0, false);
        } else if (has_mtp && n_acc > 1) {
          b70_batch_begin(b70);
          uint64_t nh = (H_DIM * 4ULL) / 16ULL;
          uint64_t ac[3] = {d_mtp_prev_h + (uint64_t)(n_acc - 1) * H_DIM * 4ULL, d_mtp_prev_h, nh};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nh + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 1);
          b70_batch_submit_async(b70);
        }
      } else if (soft_preempt && n_acc < M_ver) {
        ckpt_replay_slot0(n_acc, pos0, has_mtp && (draft_ran > 1));
      }
      stats.ms_mtp_rollback += now_ms() - trb0;
      if (hit_stop || soft_preempt) break;
    }
    if (mtp_debug >= 1 && (dbg_tot_dft > 0 || dbg_cnt_m[1] > 0)) {
      uint64_t o_iss = oracle_issued_tot - oi0, o_hit = oracle_hit_tot - oh0;
      fprintf(stderr, "MTP_XRAY out=%d dft_calls=%d(%.1fms/call) dft_acc=%d/%d(%.1f%%) oracle=%llu/%llu(%.1f%%) lru=%zu/%d | ",
              n_out, dbg_dft_calls, dbg_dft_calls ? dbg_dft_ms / dbg_dft_calls : 0.0,
              dbg_tot_acc_dft, dbg_tot_dft, dbg_tot_dft ? 100.0 * dbg_tot_acc_dft / dbg_tot_dft : 0.0,
              (unsigned long long)o_hit, (unsigned long long)o_iss, o_iss ? 100.0 * (double)o_hit / (double)o_iss : 0.0,
              lru.key_to_slot.size(), lru.n_slots);
      for (int m = 1; m <= MAX_DEC_M; ++m) {
        if (dbg_cnt_m[m] > 0) {
          fprintf(stderr, "M%d:%dx(%.0fms,acc=%.2f,%.2ft/s) ", m, dbg_cnt_m[m],
                  dbg_ms_m[m] / dbg_cnt_m[m], (double)dbg_acc_m[m] / dbg_cnt_m[m],
                  dbg_ms_m[m] > 0 ? 1000.0 * dbg_acc_m[m] / dbg_ms_m[m] : 0.0);
        }
      }
      fprintf(stderr, "\n");
    }
    return n_out;
  }

  // Batched Multi-Slot Decode Step (M = 1..MAX_SLOTS concurrent requests!)
  int step_multi(int M, const int *slot_ids, const int *token_ids,
                 const float *temps, const float *top_ps, const int *top_ks,
                 uint64_t *rng_states, int *out_toks)
  {
    if (M < 1 || M > MAX_SLOTS) return -1;
    int pos_arr[MAX_SLOTS], kb_arr[MAX_SLOTS];
    bool all_s0 = true;
    for (int m = 0; m < M; ++m) {
      int sl = slot_ids[m];
      if (sl < 0 || sl >= MAX_SLOTS) return -1;
      pos_arr[m] = slots[sl].pos;
      kb_arr[m]  = slots[sl].kv_base;
      if (sl != 0 || kb_arr[m] != 0) all_s0 = false;
    }
    active_kv_stride = all_s0 ? max_ctx : ((max_ctx / MAX_SLOTS) & ~3);
    if (!all_s0) ensure_kda_multi_slots();
    else         ensure_kv_cap(slots[0].pos + 64);

    Top32Pkt pkts[MAX_SLOTS];
    if (step_batch(M, slot_ids, pos_arr, kb_arr, token_ids, true, pkts, nullptr, false, false) != 0) return -1;
    for (int m = 0; m < M; ++m) {
      slots[slot_ids[m]].pos++;
      float temp = temps  ? temps[m]  : 0.0f;
      float tp   = top_ps ? top_ps[m] : 0.95f;
      int   tk   = top_ks ? top_ks[m] : 20;
      uint64_t rng = (rng_states && rng_states[m]) ? rng_states[m] : (0x9e3779b97f4a7c15ULL ^ (uint64_t)(m + 1));
      int ids[32]; float probs[32];
      int n = build_top32_dist(pkts[m], temp, tp, tk, ids, probs);
      out_toks[m] = sample_dist(ids, probs, n, rng);
      if (rng_states) rng_states[m] = rng;
    }
    return 0;
  }

  // Sprint 23C: Multi-Slot Concurrent Self-Speculative Batching (C = 2..4 slots, M_tot <= 16 in ONE verify pass!)
  // Reads every shared cold expert ONCE across all C requests x (K+1) tokens + overlapped oracle prefetch!
  int step_multi_spec(int C, const int *slot_ids, const int *token_ids, const int *max_rem,
                      const float *temps, const float *top_ps, const int *top_ks,
                      uint64_t *rng_states, int *out_toks_16xC, int *out_n_acc)
  {
    if (C < 1 || C > MAX_SLOTS) return -1;
    if (C == 1 || multi_spec_k <= 0) {
      int single_out[MAX_SLOTS];
      if (step_multi(C, slot_ids, token_ids, temps, top_ps, top_ks, rng_states, single_out) != 0) return -1;
      for (int c = 0; c < C; ++c) { out_toks_16xC[c * MAX_DEC_M] = single_out[c]; out_n_acc[c] = 1; }
      return 0;
    }
    active_kv_stride = (max_ctx / MAX_SLOTS) & ~3;
    ensure_kda_multi_slots();

    int pos0[MAX_SLOTS], kb0[MAX_SLOTS];
    for (int c = 0; c < C; ++c) {
      int sl = slot_ids[c];
      if (sl < 0 || sl >= MAX_SLOTS) return -1;
      pos0[c] = slots[sl].pos;
      kb0[c]  = slots[sl].kv_base;
    }

    int k_cap_global = std::min(multi_spec_k, std::max(1, (MAX_DEC_M / C) - 1));
    if (k_cap_global <= 0) {
      int single_out[MAX_SLOTS];
      if (step_multi(C, slot_ids, token_ids, temps, top_ps, top_ks, rng_states, single_out) != 0) return -1;
      for (int c = 0; c < C; ++c) { out_toks_16xC[c * MAX_DEC_M] = single_out[c]; out_n_acc[c] = 1; }
      return 0;
    }

    double td0 = now_ms();
    ckpt_copy_multi(C, slot_ids, false);
    oracle_reset_plan();

    int draft[MAX_SLOTS][MAX_DEC_M] = {};
    int K_kept[MAX_SLOTS] = {};
    int q_ids[MAX_SLOTS][MAX_DEC_M][32];
    float q_probs[MAX_SLOTS][MAX_DEC_M][32];
    int q_n[MAX_SLOTS][MAX_DEC_M] = {};
    int tot_draft_ran = 0;

    // Sprint 24D + 26C: Dynamic-Budget Lockstep Batched Multi-Slot Drafting (packs up to M_tot=32 across uneven slot confidences!)
    int   k_lim_c[MAX_SLOTS] = {};
    int   in_tok_c[MAX_SLOTS] = {};
    float cum_p_c[MAX_SLOTS] = {};
    float first_p_c[MAX_SLOTS] = {};
    bool  alive_c[MAX_SLOTS] = {};
    uint64_t rng_c[MAX_SLOTS] = {};
    for (int c = 0; c < C; ++c) {
      int rem_c  = max_rem ? std::max(1, max_rem[c]) : MAX_DEC_M;
      int kv_rem = std::max(1, active_kv_stride - 2 - pos0[c]);
      k_lim_c[c]  = std::min(k_cap_global, std::min(rem_c - 1, kv_rem - 1));
      in_tok_c[c] = token_ids[c];
      cum_p_c[c]  = 1.0f;
      first_p_c[c] = 1.0f;
      alive_c[c]  = (k_lim_c[c] > 0);
      rng_c[c]    = (rng_states && rng_states[c]) ? rng_states[c] : (0x9e3779b97f4a7c15ULL ^ (uint64_t)(c + 1));
    }

    int M_budget_used = C;
    int32_t rt_batch[MAX_SLOTS * 42 * TOPK];
    for (int k = 0; k < k_cap_global && M_budget_used < MAX_DEC_M; ++k) {
      int act_idx[MAX_SLOTS], act_sl[MAX_SLOTS], act_kb[MAX_SLOTS], act_tk[MAX_SLOTS], act_ps[MAX_SLOTS];
      int na = 0;
      for (int c = 0; c < C; ++c) {
        if (alive_c[c] && k < k_lim_c[c]) {
          act_idx[na] = c;
          na++;
        }
      }
      if (na == 0) break;
      if (na == 1 && C >= 3 && k >= 5) break; // Sprint 26C: Don't stall 2-3 finished sibling slots for 1 un-amortized tail draft!
      int rem_b = MAX_DEC_M - M_budget_used;
      if (na > rem_b) {
        // Keep highest cumulative-confidence slots within MAX_DEC_M budget!
        std::sort(act_idx, act_idx + na, [&](int a, int b) { return cum_p_c[a] > cum_p_c[b]; });
        na = rem_b;
        std::sort(act_idx, act_idx + na);
      }
      for (int a = 0; a < na; ++a) {
        int c = act_idx[a];
        act_sl[a] = slot_ids[c];
        act_kb[a] = kb0[c];
        act_tk[a] = in_tok_c[c];
        act_ps[a] = pos0[c] + k;
      }
      Top32Pkt dpkts[MAX_SLOTS];
      int hyb_tier = 0;
      if (multi_spec_mode >= 3 && multi_spec_mode <= 5) hyb_tier = multi_spec_mode + 1;
      else if (multi_spec_mode == 6 && k == 0)          hyb_tier = 4;
      else if (multi_spec_mode == 7 && k == 0)          hyb_tier = 5;
      else if (multi_spec_mode == 8 && k == 0)          hyb_tier = 6;
      else if (multi_spec_mode == 9 && k <= 1)          hyb_tier = 6;
      if (hyb_tier > 0) {
        if (step_batch(na, act_sl, act_ps, act_kb, act_tk, true, dpkts, nullptr, false, false, hyb_tier, nullptr, k) != 0) {
          oracle_reap_wave(true, true); oracle_plan_valid = false;
          return -1;
        }
      } else {
        int b70_dm = (multi_spec_mode == 8 || multi_spec_mode == 9) ? 2
                   : ((multi_spec_mode == 7) ? 1 : ((multi_spec_mode == 6) ? 0 : multi_spec_mode));
        if (self_draft_step_multi_b70(na, act_sl, act_kb, act_tk, act_ps, b70_dm, dpkts, rt_batch) != 0) {
          oracle_reap_wave(true, true); oracle_plan_valid = false;
          return -1;
        }
      }
      tot_draft_ran += na;
      bool any_more = false;
      for (int a = 0; a < na; ++a) {
        int c = act_idx[a];
        if (hyb_tier == 0 && decode_tier_policy == 0) oracle_push_draft_rt(k, rt_batch + a * 42 * TOPK);
        float temp = temps  ? temps[c]  : 0.0f;
        float tp   = top_ps ? top_ps[c] : 0.95f;
        int   tk   = top_ks ? top_ks[c] : 20;
        bool stoch = (temp > 0.0f);
        q_n[c][k] = build_top32_dist(dpkts[a], temp, tp, tk, q_ids[c][k], q_probs[c][k]);
        int chosen = sample_dist(q_ids[c][k], q_probs[c][k], q_n[c][k], rng_c[c]);
        float raw_p = 0.0f;
        for (int i = 0; i < 32; ++i) {
          if (dpkts[a].ids[i] == chosen) { raw_p = expf(dpkts[a].vals[i] - dpkts[a].lse); break; }
        }
        float tok_p = stoch ? std::min(raw_p, lookup_prob(q_ids[c][k], q_probs[c][k], q_n[c][k], chosen)) : raw_p;
        if (k == 0) first_p_c[c] = tok_p;
        cum_p_c[c] *= tok_p * self_spec_drift;
        float eff_conf = stoch ? std::min(0.95f, multi_spec_conf + 0.05f) : multi_spec_conf;
        if (multi_spec_conf > 0.0f && (tok_p < eff_conf || cum_p_c[c] < multi_spec_cum)) {
          alive_c[c] = false;
          continue;
        }
        draft[c][K_kept[c]++] = chosen;
        in_tok_c[c] = chosen;
        M_budget_used++;
        if (k + 1 < k_lim_c[c]) any_more = true;
      }
      if (decode_tier_policy == 0 && any_more && M_budget_used < MAX_DEC_M && oracle_plan_valid) {
        oracle_launch_wave(0, 41, self_spec_pf_batch, true, true);
      }
    }
    int tot_kept_c = 0;
    for (int c = 0; c < C; ++c) {
      if (K_kept[c] == 1 && multi_spec_k1_min > 0.0f && first_p_c[c] < multi_spec_k1_min) K_kept[c] = 0;
      tot_kept_c += K_kept[c];
    }
    if (rng_states) {
      for (int c = 0; c < C; ++c) rng_states[c] = rng_c[c];
    }
    if (tot_kept_c == 0) {
      oracle_reap_wave(true, true);
      oracle_plan_valid = false;
    } else if (oracle_plan_valid && !oracle_wave_active && oracle_verify_wave > 0) {
      oracle_launch_wave(0, 4, std::min(2, std::max(1, oracle_verify_wave)), false, true);
    }
    if (tot_draft_ran > 0) ckpt_copy_multi(C, slot_ids, true);
    stats.ms_mtp_draft += now_ms() - td0;

    // Concatenate contiguous per-slot slices into ONE batched step_batch(M_tot <= 16)!
    int sl_v[MAX_DEC_M], ps_v[MAX_DEC_M], kb_v[MAX_DEC_M], tok_v[MAX_DEC_M];
    int row_off[MAX_SLOTS], M_c[MAX_SLOTS];
    int M_tot = 0;
    bool any_draft = false;
    for (int c = 0; c < C; ++c) {
      row_off[c] = M_tot;
      M_c[c] = K_kept[c] + 1;
      if (K_kept[c] > 0) any_draft = true;
      for (int j = 0; j < M_c[c]; ++j) {
        sl_v[M_tot]  = slot_ids[c];
        kb_v[M_tot]  = kb0[c];
        ps_v[M_tot]  = pos0[c] + j;
        tok_v[M_tot] = (j == 0) ? token_ids[c] : draft[c][j - 1];
        M_tot++;
      }
    }

    double tv0 = now_ms();
    Top32Pkt p_pkts[MAX_DEC_M];
    if (step_batch(M_tot, sl_v, ps_v, kb_v, tok_v, true, p_pkts, nullptr, any_draft, false) != 0) return -1;
    stats.ms_mtp_verify += now_ms() - tv0;

    int tot_acc = 0;
    double trb0 = now_ms();
    for (int c = 0; c < C; ++c) {
      float temp = temps  ? temps[c]  : 0.0f;
      float tp   = top_ps ? top_ps[c] : 0.95f;
      int   tk   = top_ks ? top_ks[c] : 20;
      bool stoch = (temp > 0.0f);
      uint64_t rng = (rng_states && rng_states[c]) ? rng_states[c] : (0x9e3779b97f4a7c15ULL ^ (uint64_t)(c + 1));
      int *v_out = out_toks_16xC + c * MAX_DEC_M;
      int n_acc = 0;
      int ro = row_off[c];
      if (stoch) {
        bool rejected = false;
        for (int k = 0; k < K_kept[c]; ++k) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[ro + k], temp, tp, tk, p_ids, p_probs);
          float px = lookup_prob(p_ids, p_probs, pn, draft[c][k]);
          float qx = lookup_prob(q_ids[c][k], q_probs[c][k], q_n[c][k], draft[c][k]);
          float acc_p = (qx > 1e-12f) ? std::min(1.0f, px / qx) : 0.0f;
          if (rand_u01(rng) < acc_p) {
            v_out[n_acc++] = draft[c][k];
          } else {
            int r_ids[32]; float r_probs[32]; float r_sum = 0.0f; int rn = 0;
            for (int i = 0; i < pn; ++i) {
              float qv = lookup_prob(q_ids[c][k], q_probs[c][k], q_n[c][k], p_ids[i]);
              float d  = p_probs[i] - qv;
              if (d > 0.0f) { r_ids[rn] = p_ids[i]; r_probs[rn] = d; r_sum += d; rn++; }
            }
            if (r_sum > 1e-9f) {
              float inv_r = 1.0f / r_sum;
              for (int i = 0; i < rn; ++i) r_probs[i] *= inv_r;
              v_out[n_acc++] = sample_dist(r_ids, r_probs, rn, rng);
            } else {
              v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
            }
            rejected = true;
            break;
          }
        }
        if (!rejected) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[ro + K_kept[c]], temp, tp, tk, p_ids, p_probs);
          v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
        }
      } else {
        v_out[0] = p_pkts[ro].ids[0];
        n_acc = 1;
        for (int k = 0; k < K_kept[c]; ++k) {
          if (v_out[k] == draft[c][k]) {
            v_out[n_acc++] = p_pkts[ro + k + 1].ids[0];
          } else break;
        }
      }
      if (rng_states) rng_states[c] = rng;
      out_n_acc[c] = n_acc;
      slots[slot_ids[c]].pos = pos0[c] + n_acc;
      tot_acc += n_acc;
      if (n_acc < M_c[c]) {
        ckpt_replay_slot_slice(slot_ids[c], ro, n_acc, pos0[c]);
      }
    }
    stats.ms_mtp_rollback += now_ms() - trb0;
    stats.tokens_done -= (uint64_t)(M_tot - tot_acc);
    stats.mtp_steps += (uint64_t)C;
    stats.mtp_accepted += (uint64_t)tot_acc;
    return 0;
  }

  // Exact Teacher-Forced Logprobs for `score_ref_panel.py`!
  // Evaluates positions `p = start_pos .. n_toks - 1` (exact FP32 log-softmax over all 154,880 tokens!)
  int teacher_force_logprobs(const int *token_ids, int n_toks, int start_pos,
                             const int *support_ids, int n_support,
                             int *out_top20_ids, float *out_top20_lp, float *out_sup_lp)
  {
    if (n_toks <= 0 || n_toks > pf_t_grp_max || start_pos < 0 || start_pos >= n_toks) return -1;
    active_kv_stride = max_ctx;
    release_session_lends(n_toks + 64, false);
    ensure_kv_cap(n_toks + 64);
    reset_slot(0, 0);
    if (prefill_layer_major(0, 0, token_ids, n_toks, false, nullptr, true) != 0) return -1;

    int n_pos = n_toks - start_pos;
    std::vector<float> logits_h(8ULL * VOCAB);
    for (int i0 = 0; i0 < n_pos; i0 += 8) {
      int B = std::min(8, n_pos - i0);
      b70_batch_begin(b70);
      uint64_t ac[7] = {pf_streams_bf16, final_norm_va, d_h_final_f16, d_h_final_f32,
                        (uint64_t)(start_pos + i0), (uint64_t)B, 0ULL};
      b70_batch_dispatch(b70, k_mhc_cont_bf, (uint32_t)B, 1, 1, 16, 1, 1, ac, 7, 1);
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, B);
      if (b70_batch_submit(b70, 30.0) < 0) return -1;
      b70_d2h_fast(b70, d_logits, logits_h.data(), (size_t)B * VOCAB * 4);

      for (int b = 0; b < B; ++b) {
        const float *row = logits_h.data() + (size_t)b * VOCAB;
        float mx = -1e30f;
        for (int v = 0; v < VOCAB; ++v) if (row[v] > mx) mx = row[v];
        double sexp = 0.0;
        for (int v = 0; v < VOCAB; ++v) sexp += exp((double)(row[v] - mx));
        float lse = mx + (float)log(sexp);

        // Top-20
        int best_i[20]; float best_v[20];
        for (int k = 0; k < 20; ++k) { best_i[k] = -1; best_v[k] = -1e30f; }
        for (int v = 0; v < VOCAB; ++v) {
          float lv = row[v];
          if (lv > best_v[19]) {
            int pos = 19;
            while (pos > 0 && lv > best_v[pos - 1]) {
              best_v[pos] = best_v[pos - 1];
              best_i[pos] = best_i[pos - 1];
              pos--;
            }
            best_v[pos] = lv;
            best_i[pos] = v;
          }
        }
        int row_idx = i0 + b;
        for (int k = 0; k < 20; ++k) {
          out_top20_ids[(size_t)row_idx * 20 + k] = best_i[k];
          out_top20_lp[(size_t)row_idx * 20 + k]  = best_v[k] - lse;
        }
        for (int s = 0; s < n_support; ++s) {
          int sid = support_ids[s];
          out_sup_lp[(size_t)row_idx * (size_t)n_support + s] =
              (sid >= 0 && sid < VOCAB) ? (row[sid] - lse) : -1e30f;
        }
      }
    }
    release_pf_workspace();
    return 0;
  }

  // Built-in 3-backend K=3 Expert Consistency Self-Test (B70 ESIMD vs M4 Metal vs M4 CPU BF16 SME!)
  int selftest_k3() {
    // Pick a real hot expert on B70 (slot 0 -> gid = prior[0]) and test all 3 backends on identical input!
    if (n_b70_experts < 1) return -1;
    int gid = (int)prior[0];
    int bsl = exp_b70_slot[(size_t)gid];
    fprintf(stderr, "glm53 selftest: testing K=3 expert gid=%d (b70_slot=%d) across B70 / Metal / SME...\n", gid, bsl);

    // Prepare random FP16 input x[4, 4096]
    std::vector<uint16_t> x_h(4 * H_DIM);
    uint64_t rng = 12345ULL;
    for (int i = 0; i < 4 * H_DIM; ++i) x_h[i] = f32_to_fp16((rand_u01(rng) - 0.5f) * 0.5f);

    // Load trellis into nvme_ring slot 0
    read_expert_trellis(gid, nvme_ring, false);

    // 1. B70 M=1 reference (row 0) — uses staging slot 0 if n_k3_experts == 0!
    if (bsl >= b70_k3_end) {
      bsl = 0;
      b70_h2d_fast(b70, b70_sc_pool, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
      b70_h2d_fast(b70, b70_tr_pool, nvme_ring, TR_SLOT_BYTES);
    }
    b70_h2d_fast(b70, d_x_norm, x_h.data(), 4 * H_DIM * 2ULL);
    std::vector<float> y_b70(H_DIM, 0.0f);
    {
      b70_batch_begin(b70);
      uint64_t nz = (H_DIM * 4ULL) / 16ULL;
      uint64_t az[2] = {d_y_shared, nz};
      b70_batch_dispatch(b70, k_zero, (uint32_t)((nz + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
      float w1 = 1.0f;
      uint64_t vs = b70_batch_reserve_ind(b70, &bsl, 4);
      uint64_t vw = b70_batch_reserve_ind(b70, &w1, 4);
      uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 1ULL};
      b70_batch_dispatch(b70, k_m1_had, 64, 1, 1, 16, 1, 1, a1, 5, 1);
      uint64_t a2[7] = {d_moe_xh_gu, b70_tr_pool, vs, d_moe_part_gu, 1ULL, 8ULL, 1000000ULL};
      b70_batch_dispatch(b70, e_moe_gu1, 32 * 2 * 8, 1, 1, 1, 1, 1, a2, 7, 1);
      uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 1ULL, 8ULL};
      b70_batch_dispatch(b70, k_m1_sw, 16, 1, 1, 16, 1, 1, a3, 6, 1);
      uint64_t a4[7] = {d_moe_xh_d, b70_tr_pool, vs, d_moe_part_d, 1ULL, 4ULL, 1000000ULL};
      b70_batch_dispatch(b70, e_moe_dn1, 64 * 4, 1, 1, 1, 1, 1, a4, 7, 1);
      uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_tmp, 1ULL, 4ULL};
      b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
      if (b70_batch_submit(b70, 10.0) < 0) return -2;
      b70_d2h_fast(b70, d_y_tmp, y_b70.data(), H_DIM * 4);
    }

    // 2. B70 MB=4 grouped check (row 0)
    std::vector<float> y_b70_g4(H_DIM, 0.0f);
    {
      b70_batch_begin(b70);
      uint64_t nz = (4ULL * H_DIM * 4ULL) / 16ULL;
      uint64_t az[2] = {d_y_shared, nz};
      b70_batch_dispatch(b70, k_zero, (uint32_t)((nz + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
      int gsl = bsl, gcn = 4, grw[4] = {0, 1, 2, 3}; float gws[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, 4, 1, &gsl, &gcn, grw, gws);
      if (b70_batch_submit(b70, 10.0) < 0) return -3;
      b70_d2h_fast(b70, d_y_shared, y_b70_g4.data(), H_DIM * 4);
    }

    // 2b. B70 Two-Stage Heavy MoE K=3 VNNI check (row 0)
    std::vector<float> y_b70_vnni(H_DIM, 0.0f);
    {
      b70_batch_begin(b70);
      uint64_t nz = (4ULL * H_DIM * 4ULL) / 16ULL;
      uint64_t az[2] = {d_y_shared, nz};
      b70_batch_dispatch(b70, k_zero, (uint32_t)((nz + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
      if (b70_batch_submit(b70, 10.0) < 0) return -3;
      std::vector<std::pair<uint32_t, float>> prs = {{0, 1.0f}, {1, 1.0f}, {2, 1.0f}, {3, 1.0f}};
      uint32_t wb = 0u; bool vo = false; int vc = 0;
      if (emit_b70_moe_heavy_vnni(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, bsl, prs, false, wb, vo, vc) != 0) return -3;
      if (vo && b70_batch_submit(b70, 10.0) < 0) return -3;
      b70_d2h_fast(b70, d_y_shared, y_b70_vnni.data(), H_DIM * 4);
    }

    // 3. M4 Metal prefill (fd32) check (row 0)
    std::vector<float> y_metal(4 * H_DIM, 0.0f);
    {
      exl3m_k3_pf_begin(metal, x_h.data(), 4, 0);
      exl3m_k3_pf_wait_begin(metal, nullptr);
      const void *ptrs[1] = {nvme_ring};
      uint32_t gids[1] = {(uint32_t)gid};
      int32_t pu[4] = {0, 0, 0, 0}, pr[4] = {0, 1, 2, 3}; float pw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      exl3m_k3_pf_submit_batch(metal, 0, 1, ptrs, gids, 4, pu, pr, pw);
      exl3m_k3_pf_finish(metal, y_metal.data(), 0, nullptr);
    }

    // 4. M4 Metal decode kernel checks (BOTH cnt==4 multi-token AND cnt==1 fast path via chunk 7 nvme_ring!)
    std::vector<float> y_mdec(4 * H_DIM, 0.0f);
    std::vector<float> y_mdec1(H_DIM, 0.0f);
    {
      uint32_t c7_sl = 7u * 256u; // nvme_ring slot 0 (always K=3, never touches RAM SLRU!)
      uint32_t sls[4] = {c7_sl, c7_sl, c7_sl, c7_sl};
      uint32_t exs[4] = {(uint32_t)gid,(uint32_t)gid,(uint32_t)gid,(uint32_t)gid};
      uint32_t rws[4] = {0, 1, 2, 3}; float ws[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      exl3m_k3_run(metal, x_h.data(), 4, 4, sls, exs, rws, ws, y_mdec.data(), nullptr);
      exl3m_k3_run(metal, x_h.data(), 1, 1, sls, exs, rws, ws, y_mdec1.data(), nullptr);
    }

    // 5. M4 CPU BF16 SME check (row 0)
    std::vector<float> y_amx(4 * H_DIM, 0.0f);
    {
      amx_pf.begin_layer(4);
      std::vector<std::pair<uint32_t, float>> prs = {{0, 1.0f}, {1, 1.0f}, {2, 1.0f}, {3, 1.0f}};
      std::vector<Exl3AmxK3Pf::BatchJob> jobs = {{host_scales + (size_t)gid * 18432ULL, nvme_ring, prs.data(), 4}};
      amx_pf.submit_async(x_h.data(), std::move(jobs), 0);
      amx_pf.wait();
      amx_pf.add_into(y_amx.data(), 4);
      amx_pf.release_large_y();
    }

    auto rel_err = [](const float *a, const float *b) {
      double num = 0.0, den = 0.0;
      for (int i = 0; i < H_DIM; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)a[i] * (double)a[i];
      }
      return sqrt(num / std::max(den, 1e-30));
    };
    double e_g4    = rel_err(y_b70.data(), y_b70_g4.data());
    double e_vnni  = rel_err(y_b70.data(), y_b70_vnni.data());
    double e_mpf   = rel_err(y_b70.data(), y_metal.data());
    double e_mdec  = rel_err(y_b70.data(), y_mdec.data());
    double e_mdec1 = rel_err(y_b70.data(), y_mdec1.data());
    double e_amx   = rel_err(y_b70.data(), y_amx.data());
    fprintf(stderr, "glm53 selftest: rel_err vs B70_M1 -> B70_MB4=%.2e  B70_VNNI=%.2e  Metal_PF=%.2e  Metal_DEC_C4=%.2e  Metal_DEC_C1=%.2e  CPU_SME=%.2e\n",
            e_g4, e_vnni, e_mpf, e_mdec, e_mdec1, e_amx);
    bool k3_ok = (e_g4 < 5e-3 && e_vnni < 5e-3 && e_mpf < 5e-3 && e_mdec < 5e-3 && e_mdec1 < 5e-3 && e_amx < 2e-2);

    // Sprint 30: Verify Q2 & Q1 on-GPU quantizers + M1/MB4 DPAS kernels against exact K=3 Metal reference!
    auto cos_sim = [](const float *a, const float *b) {
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (int i = 0; i < H_DIM; ++i) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
      return dot / sqrt(std::max(na * nb, 1e-30));
    };
    auto test_quant_tier = [&](const char *tag, int qsl, double min_cos) -> bool {
      int qgid = b70_slot_gid[(size_t)qsl];
      if (qgid < 0) return true;
      std::vector<float> y_qm1(H_DIM, 0.0f), y_qmb4(H_DIM, 0.0f), y_ref(H_DIM, 0.0f);
      // 1. Tiered M=1
      {
        b70_batch_begin(b70);
        uint64_t nz = (H_DIM * 4ULL) / 16ULL;
        uint64_t az[2] = {d_y_shared, nz};
        b70_batch_dispatch(b70, k_zero, (uint32_t)((nz + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
        float w1 = 1.0f;
        uint64_t vs = b70_batch_reserve_ind(b70, &qsl, 4);
        uint64_t vw = b70_batch_reserve_ind(b70, &w1, 4);
        uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 1ULL};
        b70_batch_dispatch(b70, k_m1_had, 64, 1, 1, 16, 1, 1, a1, 5, 1);
        emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 1, 8, 1);
        uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 1ULL, 8ULL};
        b70_batch_dispatch(b70, k_m1_sw, 16, 1, 1, 16, 1, 1, a3, 6, 1);
        emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, 1, 4, 1);
        uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_tmp, 1ULL, 4ULL};
        b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
        if (b70_batch_submit(b70, 10.0) < 0) return false;
        b70_d2h_fast(b70, d_y_tmp, y_qm1.data(), H_DIM * 4);
      }
      // 2. Tiered MB=4
      {
        b70_batch_begin(b70);
        uint64_t nz = (4ULL * H_DIM * 4ULL) / 16ULL;
        uint64_t az[2] = {d_y_shared, nz};
        b70_batch_dispatch(b70, k_zero, (uint32_t)((nz + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
        int gsl = qsl, gcn = 4, grw[4] = {0, 1, 2, 3}; float gws[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, 4, 1, &gsl, &gcn, grw, gws);
        if (b70_batch_submit(b70, 10.0) < 0) return false;
        b70_d2h_fast(b70, d_y_shared, y_qmb4.data(), H_DIM * 4);
      }
      // 3. Exact K=3 Metal reference on qgid (via chunk 7 nvme_ring slot 0!)
      read_expert_trellis(qgid, nvme_ring, false);
      {
        uint32_t sls[1] = {7u * 256u}, exs[1] = {(uint32_t)qgid}, rws[1] = {0}; float ws[1] = {1.0f};
        exl3m_k3_run(metal, x_h.data(), 1, 1, sls, exs, rws, ws, y_ref.data(), nullptr);
      }
      double e_m1_mb4 = rel_err(y_qm1.data(), y_qmb4.data());
      double c_ref    = cos_sim(y_qm1.data(), y_ref.data());
      fprintf(stderr, "glm53 selftest [%s slot=%d gid=%d]: M1_vs_MB4_rel=%.2e  cos_vs_exactK3=%.4f (min=%.2f)\n",
              tag, qsl, qgid, e_m1_mb4, c_ref, min_cos);
      return (e_m1_mb4 < 5e-3 && c_ref >= min_cos);
    };
    bool q2_ok = (n_q2_experts == 0) || (test_quant_tier("T1B_Q2_lo", b70_k3_end, 0.78) &&
                                         test_quant_tier("T1B_Q2_hi", b70_q2_end - 1, 0.78));
    bool q1_ok = (n_q1_experts == 0) || (test_quant_tier("T1C_Q1_lo", b70_q2_end, 0.45) &&
                                         test_quant_tier("T1C_Q1_hi", total_b70_slots - 1, 0.45));
    bool mq2_ok = true;
    if (ram_q2_mode && n_ram_slots > 0 && lru.slot_key[0] >= 0) {
      // Sprint 31A: Cross-verify M4 Metal Q2 across ALL 4 chunks (a0..a3) + multi-group sum + B70_Q2 bit-exactness!
      int test_sls[4] = {0, std::min(400, n_ram_slots - 1), std::min(800, n_ram_slots - 1), std::min(1200, n_ram_slots - 1)};
      std::vector<float> y_sum_ref(H_DIM, 0.0f);
      uint32_t mg_sl[4], mg_ex[4], mg_rw[4]; float mg_w[4]; int n_mg = 0;
      for (int ti = 0; ti < 4; ++ti) {
        int rsl = test_sls[ti];
        int rgid = lru.slot_key[(size_t)rsl];
        if (rgid < 0) continue;
        read_expert_trellis(rgid, nvme_ring, false);
        std::vector<float> y_rk3(H_DIM, 0.0f), y_rq2_c1(H_DIM, 0.0f), y_rq2_c2(2 * H_DIM, 0.0f), y_rq2_c4(4 * H_DIM, 0.0f);
        uint32_t k3_sl[1] = {7u * 256u}, k3_ex[1] = {(uint32_t)rgid}, k3_rw[1] = {0}; float k3_w[1] = {1.0f};
        exl3m_k3_run(metal, x_h.data(), 1, 1, k3_sl, k3_ex, k3_rw, k3_w, y_rk3.data(), nullptr);
        uint32_t q_sl[4] = {(uint32_t)rsl, (uint32_t)rsl, (uint32_t)rsl, (uint32_t)rsl};
        uint32_t q_ex[4] = {(uint32_t)rgid, (uint32_t)rgid, (uint32_t)rgid, (uint32_t)rgid};
        uint32_t q_rw[4] = {0, 1, 2, 3}; float q_w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        double gm1 = 0.0, gm2 = 0.0, gm4 = 0.0;
        exl3m_q2_submit_async(metal, x_h.data(), 1, 1, q_sl, q_ex, q_rw, q_w);
        exl3m_k3_wait(metal, y_rq2_c1.data(), &gm1);
        exl3m_q2_submit_async(metal, x_h.data(), 2, 2, q_sl, q_ex, q_rw, q_w);
        exl3m_k3_wait(metal, y_rq2_c2.data(), &gm2);
        exl3m_q2_submit_async(metal, x_h.data(), 4, 4, q_sl, q_ex, q_rw, q_w);
        exl3m_k3_wait(metal, y_rq2_c4.data(), &gm4);
        double e_c1_c2 = rel_err(y_rq2_c1.data(), y_rq2_c2.data());
        double e_c1_c4 = rel_err(y_rq2_c1.data(), y_rq2_c4.data());
        double c_mk3   = cos_sim(y_rq2_c1.data(), y_rk3.data());
        fprintf(stderr, "glm53 selftest [T2_Metal_Q2 slot=%d gid=%d]: C1_vs_C2_rel=%.2e  C1_vs_C4_rel=%.2e  cos_vs_exactK3=%.4f\n",
                rsl, rgid, e_c1_c2, e_c1_c4, c_mk3);
        if (!(e_c1_c2 < 5e-3 && e_c1_c4 < 5e-3 && c_mk3 >= 0.78)) mq2_ok = false;
        for (int i = 0; i < H_DIM; ++i) y_sum_ref[i] += 0.25f * y_rq2_c1[i];
        mg_sl[n_mg] = (uint32_t)rsl; mg_ex[n_mg] = (uint32_t)rgid; mg_rw[n_mg] = 0; mg_w[n_mg] = 0.25f; n_mg++;
      }
      if (n_mg == 4) {
        std::vector<float> y_mg(H_DIM, 0.0f);
        exl3m_q2_submit_async(metal, x_h.data(), 1, 4, mg_sl, mg_ex, mg_rw, mg_w);
        exl3m_k3_wait(metal, y_mg.data(), nullptr);
        double e_mg = rel_err(y_sum_ref.data(), y_mg.data());
        fprintf(stderr, "glm53 selftest [T2_Metal_Q2 4-chunk_multi_grp]: rel_err=%.2e\n", e_mg);
        if (!(e_mg < 5e-3)) mq2_ok = false;
      }
      // Cross-verify B70_Q2 vs Metal_Q2 on the EXACT same quantized expert (b70_k3_end)!
      if (n_q2_experts > 0 && b70_slot_gid[(size_t)b70_k3_end] >= 0) {
        int qgid = b70_slot_gid[(size_t)b70_k3_end];
        read_expert_trellis(qgid, nvme_ring, false);
        std::vector<uint8_t> save_s0(Q2_SLOT_BYTES);
        memcpy(save_s0.data(), lru.slot_raw(0), Q2_SLOT_BYTES);
        exl3m_quant_k3_to_q2(metal, nvme_ring, lru.slot_raw(0), 1);
        std::vector<float> y_b70q(H_DIM, 0.0f), y_metq(H_DIM, 0.0f);
        {
          b70_batch_begin(b70);
          int gsl = b70_k3_end; float gw = 1.0f;
          uint64_t vs = b70_batch_reserve_ind(b70, &gsl, 4);
          uint64_t vw = b70_batch_reserve_ind(b70, &gw,  4);
          uint64_t az[2] = {d_y_shared, (H_DIM * 4ULL) / 16ULL};
          b70_batch_dispatch(b70, k_zero, (uint32_t)(((H_DIM * 4ULL) / 16ULL + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
          uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 1ULL};
          b70_batch_dispatch(b70, k_m1_had, 64, 1, 1, 16, 1, 1, a1, 5, 1);
          emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 1, 8, 1);
          uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 1ULL, 8ULL};
          b70_batch_dispatch(b70, k_m1_sw, 16, 1, 1, 16, 1, 1, a3, 6, 1);
          emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, 1, 4, 1);
          uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_tmp, 1ULL, 4ULL};
          b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
          b70_batch_submit(b70, 10.0);
          b70_d2h_fast(b70, d_y_tmp, y_b70q.data(), H_DIM * 4);
        }
        uint32_t qsl[1] = {0}, qex[1] = {(uint32_t)qgid}, qrw[1] = {0}; float qw[1] = {1.0f};
        exl3m_q2_submit_async(metal, x_h.data(), 1, 1, qsl, qex, qrw, qw);
        exl3m_k3_wait(metal, y_metq.data(), nullptr);
        // Sprint 34C: Verify q2_collin_to_vnni byte-exact agreement with B70 T1B_Q2 VRAM!
        {
          std::vector<uint8_t> m_vnni(Q2_SLOT_BYTES), b_vnni(Q2_SLOT_BYTES);
          exl3m_q2_collin_to_vnni(metal, lru.slot_raw(0), m_vnni.data());
          b70_d2h_fast(b70, b70_q2_pool, b_vnni.data(), Q2_SLOT_BYTES);
          size_t n_diff = 0;
          for (size_t bi = 0; bi < Q2_SLOT_BYTES; ++bi) if (m_vnni[bi] != b_vnni[bi]) n_diff++;
          fprintf(stderr, "glm53 selftest [collin_to_vnni vs B70_Q2]: byte_diffs=%zu/%zu\n", n_diff, (size_t)Q2_SLOT_BYTES);
          if (n_diff > 0) mq2_ok = false;
        }
        memcpy(lru.slot_raw(0), save_s0.data(), Q2_SLOT_BYTES);
        double e_bm = rel_err(y_b70q.data(), y_metq.data());
        fprintf(stderr, "glm53 selftest [B70_Q2 vs Metal_Q2 gid=%d]: rel_err=%.2e\n", qgid, e_bm);
        if (!(e_bm < 1e-2)) mq2_ok = false;
        // Sprint 37E: Verify live dyn_promo L3-coherency! b70_k3_end (qgid) is HOT in B70 18 MiB L2/L3 right now;
        // overwrite it with slot-0 RAM expert (gid2) via CCS0 scales + BCS0 mega Q2 (dst=2 L3 WB) and verify CCS0 sees gid2!
        int gid2 = lru.slot_key[0];
        if (gid2 >= 0 && gid2 != qgid && b70_has_bcs(b70)) {
          std::vector<uint8_t> v_orig(Q2_SLOT_BYTES), v_new(Q2_SLOT_BYTES);
          b70_d2h_fast(b70, b70_q2_pool, v_orig.data(), Q2_SLOT_BYTES);
          exl3m_q2_collin_to_vnni(metal, lru.slot_raw(0), v_new.data());
          b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)b70_k3_end * SC_BYTES_PER_EXP,
                              host_scales + (size_t)gid2 * 18432ULL, SC_BYTES_PER_EXP);
          b70_bcs_h2d_nowait(b70, b70_q2_pool, v_new.data(), Q2_SLOT_BYTES, 0u, 1, nullptr);
          b70_bcs_wait(b70, 15.0);
          std::vector<float> y_b70_ov(H_DIM, 0.0f), y_met_ov(H_DIM, 0.0f);
          {
            b70_batch_begin(b70);
            int gsl = b70_k3_end; float gw = 1.0f;
            uint64_t vs = b70_batch_reserve_ind(b70, &gsl, 4);
            uint64_t vw = b70_batch_reserve_ind(b70, &gw,  4);
            uint64_t az[2] = {d_y_shared, (H_DIM * 4ULL) / 16ULL};
            b70_batch_dispatch(b70, k_zero, (uint32_t)(((H_DIM * 4ULL) / 16ULL + 15) / 16), 1, 1, 16, 1, 1, az, 2, 1);
            uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 1ULL};
            b70_batch_dispatch(b70, k_m1_had, 64, 1, 1, 16, 1, 1, a1, 5, 1);
            emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 1, 8, 1);
            uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 1ULL, 8ULL};
            b70_batch_dispatch(b70, k_m1_sw, 16, 1, 1, 16, 1, 1, a3, 6, 1);
            emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, 1, 4, 1);
            uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_tmp, 1ULL, 4ULL};
            b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
            b70_batch_submit(b70, 10.0);
            b70_d2h_fast(b70, d_y_tmp, y_b70_ov.data(), H_DIM * 4);
          }
          uint32_t qsl2[1] = {0}, qex2[1] = {(uint32_t)gid2}, qrw2[1] = {0}; float qw2[1] = {1.0f};
          exl3m_q2_submit_async(metal, x_h.data(), 1, 1, qsl2, qex2, qrw2, qw2);
          exl3m_k3_wait(metal, y_met_ov.data(), nullptr);
          double e_ov = rel_err(y_b70_ov.data(), y_met_ov.data());
          fprintf(stderr, "glm53 selftest [S37E BCS0_L3_COHERENT_PROMO %d->%d]: rel_err=%.2e\n", qgid, gid2, e_ov);
          if (!(e_ov < 1e-2)) mq2_ok = false;
          // Restore original qgid into b70_k3_end!
          b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)b70_k3_end * SC_BYTES_PER_EXP,
                              host_scales + (size_t)qgid * 18432ULL, SC_BYTES_PER_EXP);
          b70_bcs_h2d_nowait(b70, b70_q2_pool, v_orig.data(), Q2_SLOT_BYTES, 0u, 1, nullptr);
          b70_bcs_wait(b70, 15.0);
        }
      }
      // Warm benchmark: 8 distinct RAM Q2 experts at M=4 and M=1 (5 warmup iters -> true clocked M4 GPU speed!)
      uint32_t b_sl[32], b_ex[32], b_rw[32]; float b_w[32]; int nb = 0;
      uint32_t b1_sl[8], b1_ex[8], b1_rw[8]; float b1_w[8]; int nb1 = 0;
      for (int s = 0; s < std::min(8, n_ram_slots); ++s) {
        if (lru.slot_key[(size_t)s] < 0) continue;
        b1_sl[nb1] = (uint32_t)s; b1_ex[nb1] = (uint32_t)lru.slot_key[(size_t)s]; b1_rw[nb1] = 0u; b1_w[nb1] = 0.25f; nb1++;
        for (int m = 0; m < 4; ++m) {
          b_sl[nb] = (uint32_t)s; b_ex[nb] = (uint32_t)lru.slot_key[(size_t)s];
          b_rw[nb] = (uint32_t)m; b_w[nb]  = 0.25f; nb++;
        }
      }
      double gm8 = 0.0, gm1 = 0.0;
      std::vector<float> y_bench8(4 * H_DIM, 0.0f);
      if (nb >= 4) {
        for (int wi = 0; wi < 6; ++wi) {
          exl3m_q2_submit_async(metal, x_h.data(), 4, nb, b_sl, b_ex, b_rw, b_w);
          exl3m_k3_wait(metal, y_bench8.data(), &gm8);
        }
        for (int wi = 0; wi < 6; ++wi) {
          exl3m_q2_submit_async(metal, x_h.data(), 1, nb1, b1_sl, b1_ex, b1_rw, b1_w);
          exl3m_k3_wait(metal, y_bench8.data(), &gm1);
        }
      }
      double gbs_8 = (gm8 > 1e-6) ? ((nb / 4) * (double)Q2_TOTAL_BYTES / (gm8 * 1e6)) : 0.0;
      double gbs_1 = (gm1 > 1e-6) ? (nb1 * (double)Q2_TOTAL_BYTES / (gm1 * 1e6)) : 0.0;
      // Sprint 37D: Live M=3 mixed-count benchmark (1x c1 + 1x c2 + 1x c3 = 3 distinct Q2 experts!)
      double gm3m = 0.0;
      if (nb1 >= 3) {
        uint32_t m3_sl[6] = {b1_sl[0], b1_sl[1], b1_sl[1], b1_sl[2], b1_sl[2], b1_sl[2]};
        uint32_t m3_ex[6] = {b1_ex[0], b1_ex[1], b1_ex[1], b1_ex[2], b1_ex[2], b1_ex[2]};
        uint32_t m3_rw[6] = {0u, 0u, 1u, 0u, 1u, 2u};
        float    m3_w[6]  = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
        for (int wi = 0; wi < 6; ++wi) {
          exl3m_q2_submit_async(metal, x_h.data(), 3, 6, m3_sl, m3_ex, m3_rw, m3_w);
          exl3m_k3_wait(metal, y_bench8.data(), &gm3m);
        }
      }
      double gbs_3m = (gm3m > 1e-6) ? (3.0 * (double)Q2_TOTAL_BYTES / (gm3m * 1e6)) : 0.0;
      fprintf(stderr, "glm53 selftest [T2_Metal_Q2 bench]: 8exp_M4=%.3fms (%.1f GB/s!) | 8exp_M1=%.3fms (%.1f GB/s!) | 3exp_M3mix=%.3fms (%.1f GB/s!)\n",
              gm8, gbs_8, gm1, gbs_1, gm3m, gbs_3m);
    }
    return (k3_ok && q2_ok && q1_ok && mq2_ok) ? 0 : -10;
  }

  // Per-kernel micro-profiler for C=1024 prefill (exposes exact B70 attn/KDA/DSA/Shared/USB bottlenecks!)
  void profile_pf_breakdown() {
    const int C = C_CHUNK; // 1024
    setup_pf_workspace(C);
    // 1. Measure raw USB4 H2D & D2H bandwidth over 64 MiB (using permanent 72 MiB staging slots [0..7]!)
    {
      size_t nb = 64ULL << 20;
      std::vector<uint8_t> buf(nb, 0x5A);
      double t0 = now_ms();
      b70_h2d_fast(b70, b70_tr_pool, buf.data(), nb);
      double dt_h2d = now_ms() - t0;
      t0 = now_ms();
      b70_h2d_fast_nowait(b70, b70_tr_pool, buf.data(), nb);
      b70_batch_wait(b70, 10.0);
      double dt_h2d_nw = now_ms() - t0;
      t0 = now_ms();
      b70_d2h_fast(b70, b70_tr_pool, buf.data(), nb);
      double dt_d2h = now_ms() - t0;
      fprintf(stderr, "PROF_USB(64MiB): h2d=%.1f MB/s  h2d_nowait=%.1f MB/s  d2h=%.1f MB/s\n",
              (nb / 1e6) / (dt_h2d / 1e3), (nb / 1e6) / (dt_h2d_nw / 1e3), (nb / 1e6) / (dt_d2h / 1e3));
    }

    auto time_b = [&](const char *tag, auto fn) {
      b70_batch_begin(b70);
      fn();
      double t0 = now_ms();
      b70_batch_submit(b70, 60.0);
      double dt = now_ms() - t0;
      fprintf(stderr, "PROF_C1024 %-28s: %7.2f ms  (x91 chunks @93K: %5.2f s)\n", tag, dt, dt * 91.2 / 1000.0);
      return dt;
    };

    const LayerVA &Lk = layers[4]; // KDA + MoE
    const LayerVA &Ld = layers[3]; // DSA + MoE
    time_b("mhc_pre (bf2h+gemm+sink+coll)", [&]() {
      uint64_t a1[5] = {pf_streams_bf16, d_mhc_xf16, d_mhc_sq, 0ULL, (uint64_t)C};
      b70_batch_dispatch(b70, k_mhc_bf2h, (uint32_t)C, 1, 1, 16, 1, 1, a1, 5, 1);
      emit_f16_gemm(Lk.hc_attn.fn_f16, d_mhc_xf16, d_mhc_mixp, C, HC_DIM, 24, 0, 0, 1.0f, 8);
      uint64_t a2[9] = {d_mhc_mixp, d_mhc_sq, Lk.hc_attn.base, Lk.hc_attn.scale, d_mhc_pre, d_mhc_post, d_mhc_comb, (uint64_t)C, 8ULL};
      b70_batch_dispatch(b70, k_mhc_sink, (uint32_t)C, 1, 1, 16, 1, 1, a2, 9, 1);
      uint64_t a3[6] = {pf_streams_bf16, d_mhc_pre, Lk.input_ln, d_x_norm, 0ULL, (uint64_t)C};
      b70_batch_dispatch(b70, k_mhc_coll, (uint32_t)C, 1, 1, 16, 1, 1, a3, 6, 1);
    });
    time_b("mhc_post_apply_bf16 (vec4)", [&]() {
      uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, 0ULL, (uint64_t)C, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
    });
    time_b("KDA qkv_proj (K5 MB64)", [&]() { int sv = use_vnni_gemm; use_vnni_gemm = 0; emit_exl3(d_x_norm, Lk.kda.qkv_proj, d_qkv_raw, false, C); use_vnni_gemm = sv; });
    time_b("KDA qkv_proj (K5 VNNI32x32)", [&]() { int sv = use_vnni_gemm; int sl2 = vnni_l2_mb; use_vnni_gemm = 1; vnni_l2_mb = 0; emit_exl3(d_x_norm, Lk.kda.qkv_proj, d_qkv_raw, false, C, 0, 0, d_qkv_conv, 96ULL << 20); use_vnni_gemm = sv; vnni_l2_mb = sl2; });
    time_b("KDA qkv_proj (K5 VNNI L2=16M)", [&]() { int sv = use_vnni_gemm; int sl2 = vnni_l2_mb; use_vnni_gemm = 1; vnni_l2_mb = 16; emit_exl3(d_x_norm, Lk.kda.qkv_proj, d_qkv_raw, false, C, 0, 0, d_qkv_conv, 96ULL << 20); use_vnni_gemm = sv; vnni_l2_mb = sl2; });
    time_b("KDA f/g/b (OLD f32)", [&]() {
      uint64_t fa = d_kda_ab, ga = d_kda_ab + (uint64_t)C * 128ULL * 4ULL, br = d_kda_ab + (uint64_t)C * 256ULL * 4ULL;
      emit_f16_gemm(Lk.kda.f_a, d_x_norm, fa, C, H_DIM, 128, 0, 0, 1.0f, 1);
      emit_f16_gemm(Lk.kda.f_b, fa, d_kda_fg, C, 128, 8192, 1, 0, 1.0f, 1);
      emit_f16_gemm(Lk.kda.g_a, d_x_norm, ga, C, H_DIM, 128, 0, 0, 1.0f, 1);
      emit_f16_gemm(Lk.kda.g_b, ga, d_kda_g,  C, 128, 8192, 1, 0, 1.0f, 1);
      emit_f16_gemm(Lk.kda.b_proj, d_x_norm, br, C, H_DIM, 64, 0, 0, 1.0f, 1);
    });
    time_b("KDA f/g/b (NEW OutF16)", [&]() {
      uint64_t fa = d_kda_ab, ga = d_kda_ab + (uint64_t)C * 128ULL * 4ULL, br = d_kda_ab + (uint64_t)C * 256ULL * 4ULL;
      uint64_t afa[6] = {Lk.kda.f_a, d_x_norm, fa, (uint64_t)C, (uint64_t)H_DIM, 128ULL};
      uint64_t aga[6] = {Lk.kda.g_a, d_x_norm, ga, (uint64_t)C, (uint64_t)H_DIM, 128ULL};
      uint32_t g_fg = (uint32_t)((128 / 16) * ((C + 63) / 64));
      b70_batch_dispatch(b70, e_f16_64_out16, g_fg, 1, 1, 1, 1, 1, afa, 6, 0);
      b70_batch_dispatch(b70, e_f16_64_out16, g_fg, 1, 1, 1, 1, 1, aga, 6, 0);
      emit_f16_gemm(Lk.kda.b_proj, d_x_norm, br, C, H_DIM, 64, 0, 0, 1.0f, 1, 1);
      emit_f16_gemm(Lk.kda.f_b, fa, d_kda_fg, C, 128, 8192, 0, 0, 1.0f, 1, 0);
      emit_f16_gemm(Lk.kda.g_b, ga, d_kda_g,  C, 128, 8192, 0, 0, 1.0f, 1, 1);
    });
    time_b("KDA conv+ngb (OLD 2-kern)", [&]() {
      uint64_t br = d_kda_ab + (uint64_t)C * 256ULL * 4ULL, bt = d_kda_ab + (uint64_t)C * 384ULL * 4ULL;
      uint64_t ac[5] = {d_qkv_raw, Lk.kda.conv1d, Lk.kda.conv_pool, d_qkv_conv, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_conv_pf, 24576 / 16, 1, 1, 16, 1, 1, ac, 5, 1);
      uint64_t an[8] = {d_qkv_conv, d_kda_fg, br, Lk.kda.A_log, Lk.kda.dt_bias, d_kda_fg, bt, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_ngb, (uint32_t)(C * 64), 1, 1, 16, 1, 1, an, 8, 1);
    });
    time_b("KDA conv+ngb (NEW FUSED)", [&]() {
      uint64_t br = d_kda_ab + (uint64_t)C * 256ULL * 4ULL, bt = d_kda_ab + (uint64_t)C * 384ULL * 4ULL;
      uint64_t acng[11] = {d_qkv_raw, Lk.kda.conv1d, Lk.kda.conv_pool, d_kda_fg, br, Lk.kda.A_log, Lk.kda.dt_bias,
                           d_qkv_conv, d_kda_fg, bt, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_cng_pf, (uint32_t)(((C + 7) / 8) * 64), 1, 1, 16, 1, 1, acng, 11, 1);
      uint64_t asv[3] = {d_qkv_raw, Lk.kda.conv_pool, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_csave_pf, 24576 / 16, 1, 1, 16, 1, 1, asv, 3, 1);
    });
    time_b("KDA delta_pf (EsimdKda4)", [&]() {
      uint64_t bt = d_kda_ab + (uint64_t)C * 384ULL * 4ULL;
      uint64_t ad[6] = {d_qkv_conv, d_kda_fg, bt, Lk.kda.S_pool, d_kda_out, (uint64_t)C};
      b70_batch_dispatch(b70, e_kda_pf, 64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
    });
    time_b("KDA o_norm + o_proj (MB64)", [&]() {
      int sv = use_vnni_gemm; use_vnni_gemm = 0;
      uint64_t ao[5] = {d_kda_out, d_kda_g, Lk.kda.o_norm, d_kda_of16, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_onorm, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ao, 5, 1);
      emit_exl3(d_kda_of16, Lk.kda.o_proj, d_y_tmp, false, C);
      use_vnni_gemm = sv;
    });
    time_b("KDA o_norm + o_proj (VNNI)", [&]() {
      int sv = use_vnni_gemm; use_vnni_gemm = 1;
      uint64_t ao[5] = {d_kda_out, d_kda_g, Lk.kda.o_norm, d_kda_of16, (uint64_t)C};
      b70_batch_dispatch(b70, k_kda_onorm, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ao, 5, 1);
      emit_exl3(d_kda_of16, Lk.kda.o_proj, d_y_tmp, false, C, 0, 0, d_qkv_raw, 96ULL << 20);
      use_vnni_gemm = sv;
    });
    time_b("DSA full @pos=0 (dense)", [&]() {
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, C, true, 0, 0, 0, nullptr, nullptr, nullptr, 0, 0);
    });
    time_b("DSA full @pos=45000 (sparse)", [&]() {
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, C, true, 0, 45000, 0, nullptr, nullptr, nullptr, 0, 0);
    });
    time_b("DSA full @pos=92000 (sparse)", [&]() {
      emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, C, true, 0, 92000, 0, nullptr, nullptr, nullptr, 0, 0);
    });
    time_b("Shared Expert (MB64)", [&]() {
      int sv = use_vnni_gemm; use_vnni_gemm = 0;
      emit_exl3_swiglu_mlp(d_x_norm, Lk.mlp_gate, Lk.mlp_up, Lk.mlp_down, d_y_shared, C);
      use_vnni_gemm = sv;
    });
    time_b("Shared Expert (VNNI32x32)", [&]() {
      int sv = use_vnni_gemm; use_vnni_gemm = 1;
      emit_exl3_swiglu_mlp(d_x_norm, Lk.mlp_gate, Lk.mlp_up, Lk.mlp_down, d_y_shared, C, d_qkv_raw, 96ULL << 20);
      use_vnni_gemm = sv;
    });
    // Benchmark 1 heavy MoE expert with R=1024 tokens (in-bounds for PF_SMALL_T=1024!): OLD MB=64+CSR vs NEW K3 VNNI32x32!
    if (n_b70_experts > 0) {
      int bsl = N_STAGE_B70;
      std::vector<std::pair<uint32_t, float>> prs1k(1024);
      for (int i = 0; i < 1024; ++i) prs1k[i] = {(uint32_t)i, 0.25f};
      std::vector<int> gsl(16, bsl), gcn(16, 64), grw(1024); std::vector<float> gws(1024, 0.25f);
      for (int i = 0; i < 1024; ++i) grw[i] = i;
      time_b("MoE K3 R=1024 (OLD MB64+CSR)", [&]() {
        emit_b70_moe_grp_wave(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, 64, 16, gsl.data(), gcn.data(), grw.data(), gws.data());
      });
      {
        uint32_t wb = 0u; bool vo = false; int vc = 0;
        emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs1k, false, wb, vo, vc);
        if (vo) b70_batch_submit(b70, 30.0);
        double t0 = now_ms();
        for (int it = 0; it < 5; ++it) {
          vo = false; vc = 0; wb = 0u;
          emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs1k, false, wb, vo, vc);
          if (vo) b70_batch_submit(b70, 30.0);
        }
        double avg = (now_ms() - t0) / 5.0;
        fprintf(stderr, "PROF_C1024 %-28s: %7.2f ms  (%.2f ms / 1K tok)\n", "MoE K3 R=1024 (NEW VNNI32x32)", avg, avg / 1.024);
      }
      // Also benchmark R=4096 (2x B_MAX=2048 chunks reusing 1 single dequant!)
      std::vector<std::pair<uint32_t, float>> prs4k(4096);
      for (int i = 0; i < 4096; ++i) prs4k[i] = {(uint32_t)(i & 1023), 0.25f};
      {
        uint32_t wb = 0u; bool vo = false; int vc = 0;
        emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs4k, false, wb, vo, vc);
        if (vo) b70_batch_submit(b70, 30.0);
        double t0 = now_ms();
        for (int it = 0; it < 5; ++it) {
          vo = false; vc = 0; wb = 0u;
          emit_b70_moe_heavy_vnni(pf_x_norm, pf_y_acc, b70_sc_pool, b70_tr_pool, bsl, prs4k, false, wb, vo, vc);
          if (vo) b70_batch_submit(b70, 30.0);
        }
        double avg = (now_ms() - t0) / 5.0;
        fprintf(stderr, "PROF_C1024 %-28s: %7.2f ms  (%.2f ms / 1K tok)\n", "MoE K3 R=4096 (NEW VNNI32x32)", avg, avg / 4.096);
      }
    }
    time_b("Router (F16 4K->288 + top8)", [&]() {
      emit_f16_gemm(Lk.router_w, d_x_norm, d_rt_logits, C, H_DIM, N_EXPERT, 0, 0, 1.0f, 1);
      uint64_t art[5] = {d_rt_logits, Lk.router_b, pf_top_id, pf_top_w, (uint64_t)C};
      b70_batch_dispatch(b70, k_router, (uint32_t)C, 1, 1, 16, 1, 1, art, 5, 1);
    });
    time_b("xport4_pack + unpack", [&]() {
      uint64_t ax4[3] = {d_x_norm, pf_q4, (uint64_t)C};
      b70_batch_dispatch(b70, k_x4_pack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, ax4, 3, 1);
      uint64_t au[3] = {pf_q4, pf_y_acc, (uint64_t)C};
      b70_batch_dispatch(b70, k_x4_unpack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, au, 3, 1);
    });

    // 2. Detailed C=1024 DSA @pos=92000 sub-kernel breakdown
    {
      const DsaWeightsVA &D = Ld.dsa;
      uint64_t q_full_f16  = d_qkv_raw;
      uint64_t q_abs_f16   = d_qkv_raw  + (32ULL << 20);
      uint64_t o_lat_f16   = d_qkv_conv;
      uint64_t o_heads_f16 = d_qkv_conv + (64ULL << 20);
      constexpr int MLA_S = 128;
      int pf_pos_start = 92000;
      time_b("DSA92K 1.q_a+ln+q_b+W_uk", [&]() {
        emit_exl3(d_x_norm, D.q_a, d_dsa_qlora_f32, false, C);
        uint64_t an[6] = {d_dsa_qlora_f32, D.q_a_ln, d_dsa_qlora_f16, (uint64_t)C, 1536ULL, f32_u64(1e-5f)};
        b70_batch_dispatch(b70, k_rmsnorm, (uint32_t)C, 1, 1, 16, 1, 1, an, 6, 1);
        emit_exl3(d_dsa_qlora_f16, D.q_b, q_full_f16, true, C);
        uint64_t ah[6] = {D.W_uk_T, q_full_f16, q_abs_f16, (uint64_t)C, 256ULL, 512ULL};
        b70_batch_dispatch(b70, e_mla_hd, (uint32_t)(64 * 16 * ((C + 31) / 32)), 1, 1, 1, 1, 1, ah, 6, 1);
      });
      time_b("DSA92K 2.kv_a+store+kpool", [&]() {
        emit_exl3(d_x_norm, D.kv_a, d_dsa_kv_raw, false, C);
        std::vector<int> s0(C, 0), ps(C); for (int i = 0; i < C; ++i) ps[i] = pf_pos_start + i;
        uint64_t sva = b70_batch_reserve_ind(b70, s0.data(), (size_t)C * 4);
        uint64_t pva = b70_batch_reserve_ind(b70, ps.data(), (size_t)C * 4);
        uint64_t akv[8] = {d_dsa_kv_raw, D.kv_a_ln, D.kv_cache, D.kv_sc, sva, pva, (uint64_t)C, (uint64_t)max_ctx};
        b70_batch_dispatch(b70, k_mla_kv_q8, (uint32_t)C, 1, 1, 16, 1, 1, akv, 8, 1);
        emit_f16_gemm(D.wk, d_x_norm, d_dsa_idx_k, C, H_DIM, 128, 0, 0, 1.0f, 1);
        uint64_t akl[5] = {d_dsa_idx_k, D.k_norm_w, D.k_norm_b, d_dsa_idx_k, (uint64_t)C};
        b70_batch_dispatch(b70, k_idx_kln, (uint32_t)C, 1, 1, 16, 1, 1, akl, 5, 1);
        emit_f16_gemm(D.kpool_gate, d_x_norm, d_dsa_idx_g, C, H_DIM, 128, 0, 0, 1.0f, 1);
        uint64_t acp[8] = {d_dsa_idx_k, d_dsa_idx_g, D.tail_k, D.tail_g, D.kpool_ape, D.k_pool, (uint64_t)pf_pos_start, (uint64_t)C};
        b70_batch_dispatch(b70, k_kp_comp, (uint32_t)(C >> 2), 1, 1, 16, 1, 1, acp, 8, 1);
      });
      time_b("DSA92K 3.wq_b+fwht+w_proj", [&]() {
        emit_exl3(d_dsa_qlora_f16, D.wq_b, d_y_tmp, false, C);
        uint64_t aiq[3] = {d_y_tmp, d_dsa_idx_q, (uint64_t)C};
        b70_batch_dispatch(b70, k_idx_q, (uint32_t)(C * 32), 1, 1, 16, 1, 1, aiq, 3, 1);
        emit_f16_gemm(D.weights_proj, d_x_norm, d_dsa_idx_w, C, H_DIM, 32, 0, 0, 0.015625f, 1);
      });
      int max_pools = (pf_pos_start + C) >> 2;
      int sc_stride = (max_pools + 15) & ~15;
      time_b("DSA92K 4.idx_score32 (2x512)", [&]() {
        for (int g0 = 0; g0 < C; g0 += 512) {
          uint64_t ais[8] = {d_dsa_idx_q, d_dsa_idx_w, D.k_pool, d_kda_fg, 512ULL, (uint64_t)g0, (uint64_t)max_pools, (uint64_t)sc_stride};
          b70_batch_dispatch(b70, e_idx_sc32, (uint32_t)(((max_pools + 15) / 16) * (512 / 32)), 1, 1, 1, 1, 1, ais, 8, 1);
        }
      });
      time_b("DSA92K 5.top512_sel (2x512)", [&]() {
        std::vector<int> qpos(512); for (int i = 0; i < 512; ++i) qpos[i] = pf_pos_start + i;
        uint64_t qp_va = b70_batch_reserve_ind(b70, qpos.data(), 512ULL * 4ULL);
        for (int g0 = 0; g0 < C; g0 += 512) {
          uint64_t atop[7] = {d_kda_fg, qp_va, d_dsa_sel_idx, d_dsa_nsel, 512ULL, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_idx_top512, 512u, 1, 1, 16, 1, 1, atop, 7, 1);
        }
      });
      time_b("DSA92K 6.mla_sc_q8 (8x128)", [&]() {
        for (int m0 = 0; m0 < C; m0 += MLA_S) {
          uint64_t q_sl = q_abs_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
          uint64_t ams[11] = {q_sl, D.kv_cache, D.kv_sc, d_dsa_sel_idx, d_dsa_nsel, d_part0, (uint64_t)MLA_S, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, 0ULL};
          b70_batch_dispatch(b70, e_mla_sc_q8, (uint32_t)(((SEL_STRIDE + 15) / 16) * MLA_S), 1, 1, 1, 1, 1, ams, 11, 1);
        }
      });
      time_b("DSA92K 7.mla_sm    (8x128)", [&]() {
        for (int m0 = 0; m0 < C; m0 += MLA_S) {
          uint64_t asm_[5] = {d_part0, d_dsa_nsel, d_kda_fg, (uint64_t)MLA_S, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_mla_sm, (uint32_t)(MLA_S * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
        }
      });
      time_b("DSA92K 8.mla_vl_q8 (8x128)", [&]() {
        for (int m0 = 0; m0 < C; m0 += MLA_S) {
          uint64_t o_sl = o_lat_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
          uint64_t amv[10] = {d_kda_fg, D.kv_cache, D.kv_sc, d_dsa_sel_idx, d_dsa_nsel, o_sl, (uint64_t)MLA_S, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, 0ULL};
          b70_batch_dispatch(b70, e_mla_val_q8, (uint32_t)(32 * MLA_S), 1, 1, 1, 1, 1, amv, 10, 1);
        }
      });
      time_b("DSA92K 9.W_uv + o_proj", [&]() {
        uint64_t ao[6] = {D.W_uv, o_lat_f16, o_heads_f16, (uint64_t)C, 512ULL, 256ULL};
        b70_batch_dispatch(b70, e_mla_hd, (uint32_t)(64 * 8 * ((C + 31) / 32)), 1, 1, 1, 1, 1, ao, 6, 1);
        emit_exl3(o_heads_f16, D.o_proj, d_y_tmp, false, C);
      });
    }

    // 3. Detailed M=1 Decode B70 Attention Breakdown (avg over 10 loops inside ONE recorded batch -> pure GPU ms!)
    auto time_m1 = [&](const char *tag, int mult, auto fn) {
      b70_batch_begin(b70);
      for (int it = 0; it < 10; ++it) fn();
      double t0 = now_ms();
      b70_batch_submit(b70, 30.0);
      double dt = (now_ms() - t0) / 10.0;
      fprintf(stderr, "PROF_M1   %-28s: %6.3f ms/op  (x%2d/tok = %5.2f ms/t)\n", tag, dt, mult, dt * mult);
    };
    {
      int s0 = 0, p0 = 200, kb0 = 0;
      uint64_t fa = d_kda_ab, ga = d_kda_ab + (uint64_t)C_CHUNK * 128ULL * 4ULL;
      uint64_t br = d_kda_ab + (uint64_t)C_CHUNK * 256ULL * 4ULL, bt = d_kda_ab + (uint64_t)C_CHUNK * 384ULL * 4ULL;
      time_m1("mhc_pre (part+fin)", 90, [&]() {
        uint64_t a1[4] = {d_streams_f32, Lk.hc_attn.fn_f16, d_mhc_part, 1ULL};
        b70_batch_dispatch(b70, k_mhc_pre_part, 128, 1, 1, 16, 1, 1, a1, 4, 1);
        uint64_t a2[9] = {d_streams_f32, d_mhc_part, Lk.hc_attn.base, Lk.hc_attn.scale, Lk.input_ln, d_mhc_post, d_mhc_comb, d_x_norm, 1ULL};
        b70_batch_dispatch(b70, k_mhc_pre_fin, 1, 1, 1, 16, 1, 1, a2, 9, 1);
      });
      time_m1("mhc_post_f32", 90, [&]() {
        uint64_t ap[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_f32, 64, 1, 1, 16, 1, 1, ap, 7, 1);
      });
      time_m1("KDA qkv_proj (K5 M=1)", 34, [&]() { emit_exl3(d_x_norm, Lk.kda.qkv_proj, d_qkv_raw, false, 1); });
      time_m1("KDA f/g/b (5 F16 M=1)", 34, [&]() {
        uint64_t p0_ = d_part0, p1_ = d_part0 + 262144ULL, p2_ = d_part0 + 524288ULL;
        uint64_t a0[8] = {Lk.kda.f_a, d_x_norm, p0_, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), 32ULL};
        uint64_t a1[8] = {Lk.kda.g_a, d_x_norm, p1_, (uint64_t)H_DIM, 128ULL, 0ULL, f32_u64(1.0f), 32ULL};
        uint64_t a2[8] = {Lk.kda.b_proj, d_x_norm, p2_, (uint64_t)H_DIM, 64ULL, 0ULL, f32_u64(1.0f), 32ULL};
        b70_batch_dispatch(b70, e_f16_gemv1, 16 * 32, 1, 1, 1, 1, 1, a0, 8, 0);
        b70_batch_dispatch(b70, e_f16_gemv1, 16 * 32, 1, 1, 1, 1, 1, a1, 8, 0);
        b70_batch_dispatch(b70, e_f16_gemv1, 8 * 32,  1, 1, 1, 1, 1, a2, 8, 1);
        uint64_t r0[6] = {p0_, fa, 1ULL, 128ULL, 32ULL, f32_u64(1.0f)};
        uint64_t r1[6] = {p1_, ga, 1ULL, 128ULL, 32ULL, f32_u64(1.0f)};
        uint64_t r2[6] = {p2_, br, 1ULL, 64ULL,  32ULL, f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_f32_red, 8, 1, 1, 16, 1, 1, r0, 6, 0);
        b70_batch_dispatch(b70, k_f32_red, 8, 1, 1, 16, 1, 1, r1, 6, 0);
        b70_batch_dispatch(b70, k_f32_red, 4, 1, 1, 16, 1, 1, r2, 6, 1);
        emit_f16_gemm(Lk.kda.f_b, fa, d_kda_fg, 1, 128, 8192, 1, 0, 1.0f, 1, 0);
        emit_f16_gemm(Lk.kda.g_b, ga, d_kda_g,  1, 128, 8192, 1, 0, 1.0f, 1, 1);
      });
      time_m1("KDA conv+ngb (M=1)", 34, [&]() {
        uint64_t rsl = b70_batch_reserve_ind(b70, &s0, 4);
        uint64_t ac[6] = {d_qkv_raw, Lk.kda.conv1d, Lk.kda.conv_pool, rsl, d_qkv_conv, 1ULL};
        b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
        uint64_t an[8] = {d_qkv_conv, d_kda_fg, br, Lk.kda.A_log, Lk.kda.dt_bias, d_kda_fg, bt, 1ULL};
        b70_batch_dispatch(b70, k_kda_ngb, 64, 1, 1, 16, 1, 1, an, 8, 1);
      });
      time_m1("KDA delta OCL (M=1)", 34, [&]() {
        uint64_t rsl = b70_batch_reserve_ind(b70, &s0, 4);
        uint64_t ad[7] = {d_qkv_conv, d_kda_fg, bt, Lk.kda.S_pool, rsl, d_kda_out, 1ULL};
        b70_batch_dispatch(b70, k_kda_dec, 64 * 8, 1, 1, 16, 1, 1, ad, 7, 1);
      });
      time_m1("KDA delta ESIMD4 (M=1)", 34, [&]() {
        uint64_t ad[6] = {d_qkv_conv, d_kda_fg, bt, Lk.kda.S_pool, d_kda_out, 1ULL};
        b70_batch_dispatch(b70, e_kda_pf, 64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
      });
      time_m1("KDA o_norm+o_proj (M=1)", 34, [&]() {
        uint64_t ao[5] = {d_kda_out, d_kda_g, Lk.kda.o_norm, d_kda_of16, 1ULL};
        b70_batch_dispatch(b70, k_kda_onorm, 64, 1, 1, 16, 1, 1, ao, 5, 1);
        emit_exl3(d_kda_of16, Lk.kda.o_proj, d_y_tmp, false, 1);
      });
      time_m1("Router x2 (L + L+1)", 42, [&]() {
        emit_router_pair(Lk, layers[5], d_x_norm, 1);
      });
      time_m1("DSA full M=1 @pos=200", 11, [&]() {
        uint64_t rsl = b70_batch_reserve_ind(b70, &s0, 4);
        uint64_t rps = b70_batch_reserve_ind(b70, &p0, 4);
        emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0, &s0, &p0, &kb0, rsl, rps);
      });
      int p45 = 45000;
      time_m1("DSA full M=1 @pos=45000", 11, [&]() {
        uint64_t rsl = b70_batch_reserve_ind(b70, &s0, 4);
        uint64_t rps = b70_batch_reserve_ind(b70, &p45, 4);
        emit_dsa_attn(Ld.dsa, d_x_norm, d_y_tmp, 1, false, 0, 0, 0, &s0, &p45, &kb0, rsl, rps);
      });
    }
  }

  void profile_decode_breakdown() {
    static constexpr int KDA_LS[8] = {4, 5, 6, 8, 9, 10, 12, 13};
    static constexpr int DSA_LS[8] = {3, 7, 11, 15, 19, 23, 27, 31};
    auto time_cold = [&](const char *tag, int mult, int reps, auto fn) {
      b70_batch_begin(b70);
      for (int i = 0; i < reps; ++i) fn(i);
      b70_batch_submit(b70, 30.0); // warmup
      b70_batch_begin(b70);
      for (int i = 0; i < reps; ++i) fn(i);
      double t0 = now_ms();
      b70_batch_submit(b70, 30.0);
      double dt = (now_ms() - t0) / (double)reps;
      fprintf(stderr, "PROF_DEC %-30s: %6.3f ms/op  (x%2d = %5.2f ms)\n", tag, dt, mult, dt * mult);
      return dt;
    };

    int s4[4] = {0, 0, 0, 0}, p4[4] = {200, 201, 202, 203}, kb4[4] = {0, 0, 0, 0};
    fprintf(stderr, "\n=== COLD-DRAM B70 DECODE WATERFALL (M=1 vs M=4) ===\n");
    for (int M : {1, 4}) {
      char buf[64];
      fprintf(stderr, "--- M=%d (per-step total, /%d per token if 100%% acc) ---\n", M, M);
      double tot = 0.0;
      snprintf(buf, sizeof(buf), "M%d mhc_post_pre+pre_fin", M);
      tot += 90.0 * time_cold(buf, 90, 8, [&](int i) {
        const LayerVA &L = layers[KDA_LS[i]];
        uint64_t app[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M, 0ULL};
        b70_batch_dispatch(b70, k_mhc_post_pre, 128, (uint32_t)M, 1, 16, 1, 1, app, 9, 1);
        uint64_t a2[9]  = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln, d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
        b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
      });
      snprintf(buf, sizeof(buf), "M%d KDA qkv_proj (K5)", M);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_x_norm, layers[KDA_LS[i]].kda.qkv_proj, d_qkv_raw, false, M); });
      snprintf(buf, sizeof(buf), "M%d KDA delta ESIMD4 (S_pool)", M);
      time_cold(buf, 34, 8, [&](int i) {
        uint64_t bt = d_kda_ab + (uint64_t)C_CHUNK * 384ULL * 4ULL;
        uint64_t ad[6] = {d_qkv_conv, d_kda_fg, bt, layers[KDA_LS[i]].kda.S_pool, d_kda_out, (uint64_t)M};
        b70_batch_dispatch(b70, e_kda_pf, 64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
      });
      snprintf(buf, sizeof(buf), "M%d KDA o_proj (K5)", M);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_kda_of16, layers[KDA_LS[i]].kda.o_proj, d_y_tmp, false, M); });
      snprintf(buf, sizeof(buf), "M%d KDA FULL", M);
      tot += 34.0 * time_cold(buf, 34, 8, [&](int i) {
        uint64_t rsl = b70_batch_reserve_ind(b70, s4, (size_t)M * 4);
        emit_kda_attn(layers[KDA_LS[i]], d_x_norm, d_y_tmp, M, false, 0, rsl, false);
      });
      snprintf(buf, sizeof(buf), "M%d DSA W_uk_T + W_uv (mla_hd)", M);
      time_cold(buf, 11, 8, [&](int i) {
        const DsaWeightsVA &D = layers[DSA_LS[i]].dsa;
        uint64_t qf = d_qkv_raw, qa = d_qkv_raw + (32ULL << 20), ol = d_qkv_conv, oh = d_qkv_conv + (64ULL << 20);
        uint64_t ah[6] = {D.W_uk_T, qf, qa, (uint64_t)M, 256ULL, 512ULL};
        uint64_t ao[6] = {D.W_uv,   ol, oh, (uint64_t)M, 512ULL, 256ULL};
        b70_batch_dispatch(b70, e_mla_hd, (uint32_t)(64 * 16 * ((M + 31) / 32)), 1, 1, 1, 1, 1, ah, 6, 1);
        b70_batch_dispatch(b70, e_mla_hd, (uint32_t)(64 * 8  * ((M + 31) / 32)), 1, 1, 1, 1, 1, ao, 6, 1);
      });
      snprintf(buf, sizeof(buf), "M%d DSA FULL @pos=200", M);
      tot += 11.0 * time_cold(buf, 11, 8, [&](int i) {
        uint64_t rsl = b70_batch_reserve_ind(b70, s4, (size_t)M * 4);
        uint64_t rps = b70_batch_reserve_ind(b70, p4, (size_t)M * 4);
        emit_dsa_attn(layers[DSA_LS[i]].dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0, s4, p4, kb4, rsl, rps);
      });
      snprintf(buf, sizeof(buf), "M%d Dense MLP (FF=12288)", M);
      tot += 3.0 * time_cold(buf, 3, 3, [&](int i) {
        const LayerVA &L = layers[i];
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
      });
      snprintf(buf, sizeof(buf), "M%d Shared MLP (FF=2048)", M);
      tot += 42.0 * time_cold(buf, 42, 8, [&](int i) {
        const LayerVA &L = layers[KDA_LS[i]];
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_shared, M);
      });
      if (n_b70_experts >= 64) {
        if (M == 1) {
          time_cold("M1 Routed 8exp: had_gu", 42, 8, [&](int i) {
            int gsl[8]; for (int k = 0; k < 8; ++k) gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts);
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
            uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 8ULL};
            b70_batch_dispatch(b70, k_m1_had, 8u * 2u * 32u, 1, 1, 16, 1, 1, a1, 5, 1);
          });
          time_cold("M1 Routed 8exp: e_moe_gu1", 42, 8, [&](int i) {
            int gsl[8]; for (int k = 0; k < 8; ++k) gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts);
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
            emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 8, 8, 1);
          });
          time_cold("M1 Routed 8exp: k_m1_sw", 42, 8, [&](int i) {
            int gsl[8]; for (int k = 0; k < 8; ++k) gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts);
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
            uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 8ULL, 8ULL};
            b70_batch_dispatch(b70, k_m1_sw, 8u * 16u, 1, 1, 16, 1, 1, a3, 6, 1);
          });
          time_cold("M1 Routed 8exp: e_moe_dn1", 42, 8, [&](int i) {
            int gsl[8]; for (int k = 0; k < 8; ++k) gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts);
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
            emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, 8, 4, 1);
          });
          tot += 42.0 * time_cold("M1 Routed 8exp FULL", 42, 8, [&](int i) {
            int gsl[8]; float gw[8];
            for (int k = 0; k < 8; ++k) { gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts); gw[k] = 0.3125f; }
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
            uint64_t vw = b70_batch_reserve_ind(b70, gw,  32);
            uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, 8ULL};
            b70_batch_dispatch(b70, k_m1_had, 8u * 2u * 32u, 1, 1, 16, 1, 1, a1, 5, 1);
            emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 8, 8, 1);
            uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 8ULL, 8ULL};
            b70_batch_dispatch(b70, k_m1_sw, 8u * 16u, 1, 1, 16, 1, 1, a3, 6, 1);
            emit_b70_moe_m1_tiered(true, d_moe_xh_d, vs, d_moe_part_d, 8, 4, 1);
            uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_shared, 8ULL, 4ULL};
            b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
          });
        } else {
          // M=4 grouped MB4: test 16 unique experts (avg ~2 tokens/expert -> typical M=4 verify!)
          tot += 42.0 * time_cold("M4 Routed 16grp MB4 FULL", 42, 4, [&](int i) {
            int gsl[16], gcn[16], grw[64]; float gws[64];
            for (int g = 0; g < 16; ++g) {
              gsl[g] = N_STAGE_B70 + ((i * 16 + g) % n_b70_experts);
              gcn[g] = 2;
              grw[g * 4 + 0] = (g * 2) & 3; grw[g * 4 + 1] = (g * 2 + 1) & 3;
              grw[g * 4 + 2] = 0; grw[g * 4 + 3] = 0;
              gws[g * 4 + 0] = 0.3125f; gws[g * 4 + 1] = 0.3125f; gws[g * 4 + 2] = 0.0f; gws[g * 4 + 3] = 0.0f;
            }
            emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, 4, 16, gsl, gcn, grw, gws);
          });
        }
      }
      snprintf(buf, sizeof(buf), "M%d LM Head + Top32", M);
      tot += time_cold(buf, 1, 4, [&](int) {
        emit_exl3(d_h_final_f16, lm_head, d_logits, false, M);
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)M, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, (uint32_t)(M * 64), 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)M};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 16, 1, 1, a2, 7, 1);
      });
      fprintf(stderr, ">>> SUM M=%d = %.2f ms/step (%.2f tok/s at 100%% acc)\n", M, tot, 1000.0 * M / tot);
    }
    fprintf(stderr, "\n=== SPLIT-K P & SUB-OP SWEEP (COLD DRAM) ===\n");
    // 1. mhc_post_pre vs mhc_pre_fin split!
    time_cold("M1 mhc_post_pre ALONE", 90, 8, [&](int i) {
      const LayerVA &L = layers[KDA_LS[i]];
      uint64_t app[9] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, L.hc_ffn.fn_f16, d_mhc_part, 1ULL, 0ULL};
      b70_batch_dispatch(b70, k_mhc_post_pre, 128, 1, 1, 16, 1, 1, app, 9, 1);
    });
    time_cold("M1 mhc_pre_fin ALONE", 90, 8, [&](int i) {
      const LayerVA &L = layers[KDA_LS[i]];
      uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln, d_mhc_post, d_mhc_comb, d_x_norm, 1ULL};
      b70_batch_dispatch(b70, k_mhc_pre_fin, 1, 1, 1, 16, 1, 1, a2, 9, 1);
    });
    // 2. KDA qkv_proj & o_proj split-K sweep (M=1 & M=4)
    for (int P : {2, 4, 8, 16}) {
      char buf[64];
      snprintf(buf, sizeof(buf), "M1 KDA qkv_proj P=%d", P);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_x_norm, layers[KDA_LS[i]].kda.qkv_proj, d_qkv_raw, false, 1, 0, P); });
    }
    for (int P : {4, 8, 16, 32}) {
      char buf[64];
      snprintf(buf, sizeof(buf), "M1 KDA o_proj P=%d", P);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_kda_of16, layers[KDA_LS[i]].kda.o_proj, d_y_tmp, false, 1, 0, P); });
    }
    for (int P : {1, 2, 4, 8}) {
      char buf[64];
      snprintf(buf, sizeof(buf), "M4 KDA qkv_proj P=%d", P);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_x_norm, layers[KDA_LS[i]].kda.qkv_proj, d_qkv_raw, false, 4, 0, P); });
    }
    for (int P : {4, 8, 16, 32}) {
      char buf[64];
      snprintf(buf, sizeof(buf), "M4 KDA o_proj P=%d", P);
      time_cold(buf, 34, 8, [&](int i) { emit_exl3(d_kda_of16, layers[KDA_LS[i]].kda.o_proj, d_y_tmp, false, 4, 0, P); });
    }
    // 3. Shared MLP P sweep (M=1 & M=4)
    for (int P : {8, 16, 32}) {
      char buf[64];
      snprintf(buf, sizeof(buf), "M1 Shared Gate+Up P=%d", P);
      time_cold(buf, 42, 8, [&](int i) {
        const LayerVA &L = layers[KDA_LS[i]];
        uint64_t xh_up = d_xh_blk + (1ULL << 20);
        uint64_t ahg[6] = {d_x_norm, L.mlp_gate.suh, d_xh_blk, 1ULL, 4096ULL, 1ULL};
        uint64_t ahu[6] = {d_x_norm, L.mlp_up.suh,   xh_up,    1ULL, 4096ULL, 1ULL};
        b70_batch_dispatch(b70, e_had, 32, 1, 1, 1, 1, 1, ahg, 6, 0);
        b70_batch_dispatch(b70, e_had, 32, 1, 1, 1, 1, 1, ahu, 6, 1);
        uint64_t agg[6] = {d_xh_blk, L.mlp_gate.trellis, d_part0, 4096ULL, 2048ULL, (uint64_t)P};
        uint64_t agu[6] = {xh_up,    L.mlp_up.trellis,   d_part1, 4096ULL, 2048ULL, (uint64_t)P};
        b70_batch_dispatch(b70, e_gemv[L.mlp_gate.bits], (uint32_t)(32 * P), 1, 1, 1, 1, 1, agg, 6, 0);
        b70_batch_dispatch(b70, e_gemv[L.mlp_up.bits],   (uint32_t)(32 * P), 1, 1, 1, 1, 1, agu, 6, 1);
        uint64_t asw[11] = {d_part0, d_part1, L.mlp_gate.svh, L.mlp_up.svh, L.mlp_down.suh, d_xh_blk, 1ULL, 2048ULL, (uint64_t)P, 1ULL, 0ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, 16, 1, 1, 16, 1, 1, asw, 11, 1);
      });
    }
    // 4. M1 & M4 Routed MoE P sweep!
    if (n_b70_experts >= 64) {
      for (int P : {2, 4, 8}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "M1 Routed 8exp e_moe_gu1 P=%d", P);
        time_cold(buf, 42, 8, [&](int i) {
          int gsl[8]; for (int k = 0; k < 8; ++k) gsl[k] = N_STAGE_B70 + ((i * 8 + k) % n_b70_experts);
          uint64_t vs = b70_batch_reserve_ind(b70, gsl, 32);
          emit_b70_moe_m1_tiered(false, d_moe_xh_gu, vs, d_moe_part_gu, 8, P, 1);
        });
      }
      for (int P : {1, 2, 4}) {
        char buf[64];
        snprintf(buf, sizeof(buf), "M4 Routed 16grp gu4+dn4 P=%d", P);
        time_cold(buf, 42, 4, [&](int i) {
          int gsl[16], gcn[16];
          for (int g = 0; g < 16; ++g) { gsl[g] = N_STAGE_B70 + ((i * 16 + g) % n_b70_experts); gcn[g] = 2; }
          uint64_t vs = b70_batch_reserve_ind(b70, gsl, 64);
          uint64_t vc = b70_batch_reserve_ind(b70, gcn, 64);
          emit_b70_moe_mb4_tiered(false, d_moe_xh_gu, vs, vc, d_moe_part_gu, 16, P, 1);
          emit_b70_moe_mb4_tiered(true, d_moe_xh_d, vs, vc, d_moe_part_d, 16, P, 1);
        });
      }
    }
    if (has_mtp) {
      Top32Pkt mp{};
      mtp_draft_step(100, 10, mp);
      double t0 = now_ms();
      for (int i = 0; i < 10; ++i) mtp_draft_step(100 + i, 11 + i, mp);
      fprintf(stderr, ">>> MTP draft step (offload=%d): %.2f ms/call\n", mtp_offload, (now_ms() - t0) / 10.0);
    }
  }

  void destroy() {
    bg_filler.destroy();
    if (step_promo_bcs_pending && b70) { b70_bcs_wait(b70, 5.0); step_promo_bcs_pending = false; }
    nvme_pool.destroy();
    if (amx_inited) { amx_pf.destroy(); amx_inited = false; }
    if (metal) { exl3m_k3_destroy(metal); metal = nullptr; }
    if (mtp_arena && mtp_arena != MAP_FAILED) { munmap(mtp_arena, mtp_arena_bytes); mtp_arena = nullptr; }
    if (oracle_ring && oracle_ring != MAP_FAILED) { munmap(oracle_ring, oracle_ring_bytes); oracle_ring = nullptr; }
    if (nvme_ring && nvme_ring != MAP_FAILED) { munmap(nvme_ring, nvme_ring_bytes); nvme_ring = nullptr; }
    if (host_scales && host_scales != MAP_FAILED) { munmap(host_scales, host_scales_bytes); host_scales = nullptr; }
    lru.destroy();
    if (b70) { b70_close(b70); b70 = nullptr; }
    if (emb_fd >= 0) { close(emb_fd); emb_fd = -1; }
    for (int fd : decode_shard_fds) if (fd >= 0) close(fd);
    for (int fd : pf_shard_fds)     if (fd >= 0) close(fd);
    decode_shard_fds.clear();
    pf_shard_fds.clear();
  }
};

extern "C" {

Glm53Engine *g53_create(const char *manifest_path, const char *libusb_path,
                        int b70_experts, int ram_slots, int max_ctx) {
  auto *e = new Glm53Engine();
  if (!e->init(manifest_path, libusb_path, b70_experts, ram_slots, max_ctx)) {
    e->destroy(); delete e; return nullptr;
  }
  return e;
}

void g53_profile_pf_breakdown(Glm53Engine *e) { e->profile_pf_breakdown(); }
void g53_profile_decode_breakdown(Glm53Engine *e) { e->profile_decode_breakdown(); }
int  g53_selftest(Glm53Engine *e) { return e->selftest_k3(); }
void g53_slot_reset(Glm53Engine *e, int slot, int kv_base) { e->reset_slot(slot, kv_base); }

int g53_slot_prefill(Glm53Engine *e, int slot, int kv_base, const int *token_ids, int n_toks,
                     float temperature, float top_p, int top_k, uint64_t seed) {
  return e->slot_prefill(slot, kv_base, token_ids, n_toks, temperature, top_p, top_k, seed);
}

int g53_slots_prefill_multi(Glm53Engine *e, int R, const int *slot_arr, const int *kv_base_arr,
                            const int *all_toks, const int *lens_arr,
                            const float *temps, const float *top_ps, const int *top_ks,
                            const uint64_t *seeds, int *out_first_toks) {
  return e->slots_prefill_multi(R, slot_arr, kv_base_arr, all_toks, lens_arr,
                                temps, top_ps, top_ks, seeds, out_first_toks);
}

int g53_generate_mtp_stream(Glm53Engine *e, int first_tok, int max_new, int stop_on_eos,
                            float temperature, float top_p, int top_k, uint64_t seed,
                            int *out_ids, g53_tok_cb cb, void *cb_user) {
  return e->generate_mtp_stream(first_tok, max_new, stop_on_eos != 0,
                                temperature, top_p, top_k, seed, out_ids, cb, cb_user);
}

int g53_step_multi(Glm53Engine *e, int M, const int *slot_ids, const int *token_ids,
                   const float *temps, const float *top_ps, const int *top_ks,
                   uint64_t *rng_states, int *out_toks) {
  return e->step_multi(M, slot_ids, token_ids, temps, top_ps, top_ks, rng_states, out_toks);
}

int g53_step_multi_spec(Glm53Engine *e, int C, const int *slot_ids, const int *token_ids, const int *max_rem,
                        const float *temps, const float *top_ps, const int *top_ks,
                        uint64_t *rng_states, int *out_toks_16xC, int *out_n_acc) {
  return e->step_multi_spec(C, slot_ids, token_ids, max_rem, temps, top_ps, top_ks, rng_states, out_toks_16xC, out_n_acc);
}

int g53_teacher_force_logprobs(Glm53Engine *e, const int *token_ids, int n_toks, int start_pos,
                               const int *support_ids, int n_support,
                               int *out_top20_ids, float *out_top20_lp, float *out_sup_lp) {
  return e->teacher_force_logprobs(token_ids, n_toks, start_pos, support_ids, n_support,
                                   out_top20_ids, out_top20_lp, out_sup_lp);
}

int  g53_has_mtp(Glm53Engine *e)       { return e->has_mtp ? 1 : 0; }
int  g53_max_slots(Glm53Engine *e)     { (void)e; return Glm53Engine::MAX_SLOTS; }
void g53_set_mtp_k(Glm53Engine *e, int k) { e->mtp_k = std::clamp(k, 0, 7); }
void g53_set_mtp_mode(Glm53Engine *e, int m) { e->mtp_mode = m; }
void g53_set_ngram_k(Glm53Engine *e, int k) { e->ngram_k = std::clamp(k, 0, Glm53Engine::MAX_DEC_M - 1); }
void g53_set_ngram_mtp_conf(Glm53Engine *e, float c) { e->ngram_mtp_conf = c; }
void g53_set_spec_scratch(Glm53Engine *e, int v) { e->spec_scratch = v ? 1 : 0; }
void g53_set_split_miss_min(Glm53Engine *e, int v) { e->split_miss_min = std::clamp(v, 2, 64); }
void g53_set_promo_fix(Glm53Engine *e, int v) { e->promo_sync_fix = v ? 1 : 0; }
void g53_set_dec_nvme_thr(Glm53Engine *e, int nt) { e->dec_nvme_thr = std::clamp(nt, 1, 32); }
void g53_set_pf_knobs(Glm53Engine *e, int b70_pct, int amx_pct, int use_x4) {
  if (b70_pct >= 0) e->pf_b70_pct = std::clamp(b70_pct, 0, 80);
  if (amx_pct >= 0) e->pf_amx_pct = std::clamp(amx_pct, 0, 80);
  if (use_x4  >= 0) e->pf_use_x4  = use_x4;
}
void g53_set_decode_knobs(Glm53Engine *e, float mtp_conf, float mtp_cum_conf, int pf_ahead_max, int rec_kda) {
  if (mtp_conf >= 0.0f) e->mtp_conf = mtp_conf;
  if (mtp_cum_conf >= 0.0f) e->mtp_cum_conf = mtp_cum_conf;
  if (pf_ahead_max >= 0) e->pf_ahead_max = std::clamp(pf_ahead_max, 0, 16);
  if (rec_kda >= 0) e->use_rec_kda = rec_kda;
}
void g53_set_cache_knobs(Glm53Engine *e, int decode_cache, int dyn_promo, int short_pf_cache_max, int core_pct, int promo_hits) {
  if (decode_cache >= 0) {
    e->decode_cache = decode_cache ? 1 : 0;
    for (int fd : e->decode_shard_fds) if (fd >= 0) fcntl(fd, F_NOCACHE, e->decode_cache ? 0 : 1);
  }
  if (dyn_promo >= 0) e->dyn_promo = dyn_promo ? 1 : 0;
  if (short_pf_cache_max >= 0) e->short_pf_cache_max = short_pf_cache_max;
  if (core_pct >= 0) {
    int cp = std::clamp(core_pct, 0, 100);
    e->b70_core_end = Glm53Engine::N_STAGE_B70 + (e->n_b70_experts * cp) / 100;
    e->b70_clock_hand = std::max(e->b70_core_end, e->b70_active_end - 1);
  }
  if (promo_hits >= 1) e->promo_min_hits = promo_hits;
}
void g53_set_pf_scale_m(Glm53Engine *e, int v) { e->pf_scale_m = v ? 1 : 0; }
int  g53_restore_b70_step(Glm53Engine *e, int max_exps) { return e->restore_b70_step(max_exps); }
int  g53_pending_b70_restore(Glm53Engine *e) { return e->pending_b70_restore_count(); }
void g53_set_s9_knobs(Glm53Engine *e, int warm_ram_max, int warm_per_layer, int promo_chunk_mb, int defer_restore) {
  if (warm_ram_max   >= 0) e->pf_warm_ram_max   = warm_ram_max;
  if (warm_per_layer >= 0) e->pf_warm_per_layer = std::clamp(warm_per_layer, 0, 16);
  if (promo_chunk_mb >= 1) e->promo_chunk_hi_mb = std::clamp(promo_chunk_mb, 1, 9);
  if (defer_restore  >= 0) e->pf_defer_restore  = defer_restore ? 1 : 0;
}
void g53_set_self_spec_knobs(Glm53Engine *e, int spec_k, int spec_mode, float spec_conf, float spec_cum, int spec_pf, int spec_pfb) {
  if (spec_k    >= 0)    e->self_spec_k        = std::clamp(spec_k, 0, Glm53Engine::MAX_DEC_M - 1);
  if (spec_mode >= 0)    e->self_spec_mode     = std::clamp(spec_mode, 0, 9);
  if (spec_conf >= 0.0f) e->self_spec_conf     = spec_conf;
  if (spec_cum  >= 0.0f) e->self_spec_cum      = spec_cum;
  if (spec_pf   >= 0)    e->self_spec_prefetch = spec_pf ? 1 : 0;
  if (spec_pfb  >= 1)    e->self_spec_pf_batch = std::clamp(spec_pfb, 1, 64);
}
void g53_set_s22_knobs(Glm53Engine *e, int ubc_bypass_cold, int oracle_wave, int oracle_ahead) {
  if (ubc_bypass_cold >= 0) e->ubc_bypass_cold  = ubc_bypass_cold ? 1 : 0;
  if (oracle_wave     >= 1) e->oracle_pf_wave_n = std::clamp(oracle_wave, 1, 32);
  if (oracle_ahead    >= 1) e->oracle_pf_ahead  = std::clamp(oracle_ahead, 1, 42);
}
void g53_set_s22b_knobs(Glm53Engine *e, int nvme_split, int spec_cooldown) {
  if (nvme_split    >= 1) e->nvme_split        = std::clamp(nvme_split, 1, 9);
  if (spec_cooldown >= 0) e->spec_cooldown_lim = std::clamp(spec_cooldown, 0, 8);
}
void g53_set_ubc_split(Glm53Engine *e, int ubc_split) {
  if (ubc_split >= 1) e->ubc_split = std::clamp(ubc_split, 1, 8);
}
void g53_set_s25_knobs(Glm53Engine *e, float drift, float k1_min_p) {
  if (drift > 0.0f && drift <= 1.0f) e->self_spec_drift = drift;
  if (k1_min_p >= 0.0f) e->self_spec_k1_min = k1_min_p;
}
void g53_set_s26_knobs(Glm53Engine *e, int oracle_verify_wave, int oracle_hi_ml, int s26_multi_wave) {
  if (oracle_verify_wave >= 0) e->oracle_verify_wave = std::clamp(oracle_verify_wave, 0, 16);
  if (oracle_hi_ml       >= 0) e->oracle_hi_ml       = std::clamp(oracle_hi_ml, 0, 41);
  if (s26_multi_wave     >= 0) e->s26_multi_wave     = s26_multi_wave ? 1 : 0;
}
void g53_set_s28_knobs(Glm53Engine *e, int multi_k, int multi_mode, float multi_conf, float multi_cum, float multi_k1, float promo_hyst) {
  if (multi_k    >= 0)    e->multi_spec_k      = std::clamp(multi_k, 0, Glm53Engine::MAX_DEC_M - 1);
  if (multi_mode >= 0)    e->multi_spec_mode   = std::clamp(multi_mode, 0, 9);
  if (multi_conf >= 0.0f) e->multi_spec_conf   = multi_conf;
  if (multi_cum  >= 0.0f) e->multi_spec_cum    = multi_cum;
  if (multi_k1   >= 0.0f) e->multi_spec_k1_min = multi_k1;
  if (promo_hyst >= 1.0f) e->promo_hyst        = promo_hyst;
}
void g53_set_s29_knobs(Glm53Engine *e, int tier_policy, float renorm_cap, int use_ubc, int min_res_k) {
  if (tier_policy >= 0) {
    e->decode_tier_policy = std::clamp(tier_policy, 0, 9);
    if (e->decode_tier_policy == 0) e->bg_filler.pause_and_wait(true);
    if (e->decode_tier_policy == 9) { e->b70_hit_ema = 0.65f; e->p9_cruising = false; }
  }
  if (renorm_cap >= 1.0f) e->decode_renorm_cap = std::clamp(renorm_cap, 1.0f, 3.0f);
  if (use_ubc    >= 0)    e->decode_use_ubc    = std::clamp(use_ubc, 0, 2);
  if (min_res_k  >= 0)    e->decode_min_res_k  = std::clamp(min_res_k, 0, 8);
}
void g53_set_s32b_knobs(Glm53Engine *e, int min_res_bnd, float min_res_w, float min_res_wbnd, int bg_filler_mode) {
  if (min_res_bnd  >= -1)   e->decode_min_res_bnd  = std::clamp(min_res_bnd, -1, 8);
  if (min_res_w    >= 0.0f) e->decode_min_res_w    = std::clamp(min_res_w, 0.0f, 2.5f);
  if (min_res_wbnd >= -1.0f) e->decode_min_res_wbnd = std::clamp(min_res_wbnd, -1.0f, 2.5f);
  if (bg_filler_mode >= -1) e->bg_filler_mode      = std::clamp(bg_filler_mode, -1, 1);
}
void g53_set_p2_skip_metal_k(Glm53Engine *e, int k) {
  if (k >= 0) e->p2_skip_metal_k = std::clamp(k, 0, 8);
}
void g53_set_s33_knobs(Glm53Engine *e, int zero_usb_mode, int z_b70_dm, int decode_min_res_m0, float p2_skip_metal_w) {
  if (zero_usb_mode >= 0)     e->zero_usb_mode     = zero_usb_mode ? 1 : 0;
  if (z_b70_dm >= 0)          e->z_b70_dm          = std::clamp(z_b70_dm, 0, 3);
  if (decode_min_res_m0 >= 0) e->decode_min_res_m0 = std::clamp(decode_min_res_m0, 0, 3);
  if (p2_skip_metal_w >= 0.0f) e->p2_skip_metal_w  = std::clamp(p2_skip_metal_w, 0.0f, 2.5f);
}
void g53_set_s34_knobs(Glm53Engine *e, int dyn_promo, int q2_adm_per_step) {
  if (dyn_promo >= 0)       e->dyn_promo       = dyn_promo ? 1 : 0;
  if (q2_adm_per_step >= 0) e->q2_adm_per_step = std::clamp(q2_adm_per_step, 0, 32);
}
void g53_set_s35_knobs(Glm53Engine *e, float adaptive_z_thresh, float adaptive_z_hyst, int use_rec_hyb_b) {
  if (adaptive_z_thresh >= 0.0f) {
    e->adaptive_z_thresh = std::clamp(adaptive_z_thresh, 0.0f, 0.98f);
    if (e->adaptive_z_thresh <= 0.0f) e->adaptive_z_mask = 0ULL;
  }
  if (adaptive_z_hyst > 0.0f) e->adaptive_z_hyst = std::clamp(adaptive_z_hyst, 0.02f, 0.30f);
  if (use_rec_hyb_b >= 0)     e->use_rec_hyb_b   = use_rec_hyb_b ? 1 : 0;
}
void g53_set_s37_knobs(Glm53Engine *e, int moe_mb4_p, int sh_mb4_p, int p6_promo_kb) {
  bool chg = false;
  if (moe_mb4_p == 1 || moe_mb4_p == 2 || moe_mb4_p == 4) {
    if (e->moe_mb4_p != moe_mb4_p) { e->moe_mb4_p = moe_mb4_p; chg = true; }
  }
  if (sh_mb4_p == 4 || sh_mb4_p == 8 || sh_mb4_p == 16) {
    if (e->sh_mb4_p != sh_mb4_p) { e->sh_mb4_p = sh_mb4_p; chg = true; }
  }
  if (p6_promo_kb >= 0) e->p6_promo_kb = std::clamp(p6_promo_kb, 0, 8192);
  if (chg) {
    memset(e->rec_hyb_b, 0, sizeof(e->rec_hyb_b));
    memset(e->rec_z_kda, 0, sizeof(e->rec_z_kda));
  }
}
int  g53_adaptive_z_cnt(Glm53Engine *e) {
  return __builtin_popcountll(e->adaptive_z_mask);
}
int  g53_probe_self_draft_m1(Glm53Engine *e, int tok_id, int draft_mode,
                             int32_t *out_ids32, float *out_vals32, float *out_lse, int32_t *out_rt_42x8) {
  Top32Pkt pkt{};
  int rc = e->self_draft_step_b70(tok_id, e->slots[0].pos, draft_mode, pkt, out_rt_42x8);
  if (rc != 0) return rc;
  e->slots[0].pos++;
  if (out_ids32)  memcpy(out_ids32,  pkt.ids,  32 * sizeof(int32_t));
  if (out_vals32) memcpy(out_vals32, pkt.vals, 32 * sizeof(float));
  if (out_lse)    *out_lse = pkt.lse;
  return pkt.ids[0];
}
void g53_get_stats(Glm53Engine *e, Glm53Stats *out) { *out = e->stats; }
void g53_reset_stats(Glm53Engine *e)   {
  if (e->prof_hyb_layers >= 1000ULL && getenv("GLM53_PROF_MET")) {
    fprintf(stderr, "S36C_MET_PROF hyb=%llu rhb=%llu(%.1f%%) | sub=%.1fms b70b=%.1fms wait=%.1fms k3=%.1fms adm=%.1fms\n",
            (unsigned long long)e->prof_hyb_layers, (unsigned long long)e->prof_rhb_hits,
            100.0 * (double)e->prof_rhb_hits / (double)e->prof_hyb_layers,
            e->prof_met_sub, e->prof_met_b70b, e->prof_met_wait, e->prof_met_k3, e->prof_met_adm);
  }
  e->prof_met_sub = e->prof_met_b70b = e->prof_met_wait = e->prof_met_k3 = e->prof_met_adm = 0.0;
  e->prof_hyb_layers = e->prof_rhb_hits = 0ULL;
  e->stats = Glm53Stats{};
  e->b70_hit_ema = 0.65f;
  e->p9_cruising = false;
  for (int ml = 0; ml < 42; ++ml) { e->layer_b70_ema[ml] = 0.50f; e->layer_b70_steps[ml] = 0; }
  e->adaptive_z_mask = 0ULL;
}
int  g53_b70_experts(Glm53Engine *e)   { return e->n_b70_experts; }
int  g53_ram_slots(Glm53Engine *e)     { return e->n_ram_slots; }
int  g53_probe_step_m1(Glm53Engine *e, int tok_id, int draft_mode,
                       int32_t *out_ids32, float *out_vals32, float *out_lse, int32_t *out_rt_42x8) {
  int sl = 0, ps = e->slots[0].pos, kb = 0;
  Top32Pkt pkt{};
  int rc = e->step_batch(1, &sl, &ps, &kb, &tok_id, true, &pkt, nullptr, false, e->has_mtp, draft_mode, out_rt_42x8);
  if (rc != 0) return rc;
  e->slots[0].pos++;
  if (out_ids32)  memcpy(out_ids32,  pkt.ids,  32 * sizeof(int32_t));
  if (out_vals32) memcpy(out_vals32, pkt.vals, 32 * sizeof(float));
  if (out_lse)    *out_lse = pkt.lse;
  return pkt.ids[0];
}
int  g53_probe_mtp_step(Glm53Engine *e, int in_tok, int mpos,
                        int32_t *out_ids32, float *out_vals32, float *out_lse) {
  if (!e->has_mtp) return -1;
  Top32Pkt pkt{};
  int rc = e->mtp_draft_step(in_tok, mpos, pkt);
  if (rc != 0) return rc;
  if (out_ids32)  memcpy(out_ids32,  pkt.ids,  32 * sizeof(int32_t));
  if (out_vals32) memcpy(out_vals32, pkt.vals, 32 * sizeof(float));
  if (out_lse)    *out_lse = pkt.lse;
  return pkt.ids[0];
}
int  g53_probe_exp_tier(Glm53Engine *e, int gid) {
  if (gid < 0 || gid >= N_MAIN_EXP) return -1;
  if (e->exp_b70_slot[(size_t)gid] >= 0) return 0; // B70
  if (e->lru.contains(gid) >= 0) return 1;         // RAM
  return 2;                                        // NVMe
}
void g53_get_routing_counts(Glm53Engine *e, uint64_t *out12096) {
  memcpy(out12096, e->router_tot_counts.data(), N_MAIN_EXP * sizeof(uint64_t));
}
void g53_destroy(Glm53Engine *e) { if (e) { e->destroy(); delete e; } }

} // extern "C"
