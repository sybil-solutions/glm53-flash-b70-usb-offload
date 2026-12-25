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
int          exl3m_k3_wait(Exl3MetalK3 *ctx, float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k3_run(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                          int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                          const uint32_t *row_idx, const float *weights,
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
  // Runtime KV + KPool caches (partitioned across MAX_SLOTS via kv_base!)
  uint64_t kv_cache = 0; // [max_ctx, 512] int8 (Group-32 Q8_0!)
  uint64_t kv_sc    = 0; // [max_ctx, 16]  FP16 scales (Group-32 Q8_0!)
  uint64_t k_pool   = 0; // [max_ctx/4, 128] FP16
  uint64_t tail_k   = 0; // [MAX_SLOTS, 4, 128] FP32
  uint64_t tail_g   = 0; // [MAX_SLOTS, 4, 128] FP32
  // MTP checkpoint + replay buffers for Slot 0 tail
  uint64_t tail_k_ckpt = 0, tail_g_ckpt = 0;
  uint64_t replay_idx_k = 0, replay_idx_g = 0; // [8, 128] FP32 (exact DSA rollback for M=2..8!)
};

struct KdaWeightsVA {
  Exl3MatVA qkv_proj, o_proj;
  uint64_t f_a = 0, f_b = 0, g_a = 0, g_b = 0, b_proj = 0;
  uint64_t conv1d = 0, A_log = 0, dt_bias = 0, o_norm = 0;
  // Runtime states [MAX_SLOTS, ...]
  uint64_t conv_pool = 0; // [MAX_SLOTS, 24576, 3] FP16
  uint64_t S_pool    = 0; // [MAX_SLOTS, 64, 128, 128] FP32
  // MTP checkpoint + replay buffers for Slot 0
  uint64_t conv_ckpt = 0; // [24576, 3] FP16
  uint64_t S_ckpt    = 0; // [64, 128, 128] FP32
  uint64_t replay_qkv   = 0; // [8, 24576] FP32 (raw pre-conv!)
  uint64_t replay_decay = 0; // [8, 8192] FP32
  uint64_t replay_beta  = 0; // [8, 64] FP32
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
  uint8_t *arena = nullptr;
  size_t arena_bytes = 0;
  std::vector<int> slot_key;
  std::vector<uint16_t> slot_hits;
  std::vector<int> prev, next;
  int head = -1, tail = -1;
  std::unordered_map<int, int> key_to_slot;

  void init(int slots) {
    n_slots = slots;
    arena_bytes = (size_t)slots * TR_SLOT_BYTES;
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
    fprintf(stderr, "glm53: RAM SLRU %d slots (%.2f GiB), mlocked %.2f GiB\n",
            slots, arena_bytes / (1024.0*1024.0*1024.0), locked / (1024.0*1024.0*1024.0));
    slot_key.assign(slots, -1);
    slot_hits.assign(slots, 0);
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
    move_to_tail(s);
  }

  int lookup_or_evict(int gid, bool &hit, const std::vector<int> &protect_slots, uint16_t init_hits = 0, int prob_depth = -1) {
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
    uint16_t best_h = 65535;
    int s = tail, scanned = 0;
    while (s >= 0 && scanned < 64) {
      if (std::find(protect_slots.begin(), protect_slots.end(), s) == protect_slots.end()) {
        uint16_t h = (slot_key[s] < 0) ? 0 : slot_hits[s];
        if (h < best_h) { best_h = h; best_s = s; if (h == 0) break; }
        if (slot_key[s] >= 0 && slot_hits[s] > 0) slot_hits[s]--;
        scanned++;
      }
      s = prev[s];
    }
    if (best_s < 0) {
      best_s = tail;
      while (best_s >= 0 && std::find(protect_slots.begin(), protect_slots.end(), best_s) != protect_slots.end())
        best_s = prev[best_s];
      if (best_s < 0) best_s = tail;
    }
    if (slot_key[best_s] >= 0) key_to_slot.erase(slot_key[best_s]);
    slot_key[best_s] = gid;
    slot_hits[best_s] = init_hits;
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
};

struct Glm53Engine {
  static constexpr int MAX_SLOTS   = 4;
  static constexpr int C_CHUNK     = 1024; // sub-chunk size inside Layer-Major prefill
  static constexpr int PF_SMALL_T  = 1024; // permanent non-evicting small prefill workspace (59 MiB -> +6 hot B70 experts!)
  static constexpr int MLA_SLICE   = 128;  // micro-slice for DSA/MLA attention
  static constexpr int SEL_STRIDE  = 2064; // 2048 + 3 tail rounded to mult of 16!
  static constexpr int N_STAGE_B70  = 14;  // 2 x 7 ping-pong B70 staging slots [0..6] / [7..13] for BCS0 || CCS0!
  static constexpr int N_STAGE_BANK = 7;   // slots per ping-pong bank when BCS0 async copy engine is active
  static constexpr int NVME_RING_SLOTS = 48; // 48 x 9.0 MiB = 432 MiB triple-buffered NVMe ring (3 x 16 -> ZERO wnvmej stall!)
  static constexpr int PF_DEC_RING_SLOTS = 16; // nvme_ring[0..15] for decode L+1 prefetch
  static constexpr int MTP_RING_OFF      = 16; // nvme_ring[16..47] (32 slots = 288 MiB ZERO extra RAM!) for Zero-VRAM-Tax MTP Metal LRU
  static constexpr int MTP_RING_SLOTS    = 32;
  static constexpr int B70_GRP_BATCH   = 16; // groups per B70 MoE MB=64 wave (16 x 64 = 1024 rows)

  B70Ctx *b70 = nullptr;
  Exl3MetalK3 *metal = nullptr;
  Exl3AmxK3Pf amx_pf;
  bool amx_inited = false;
  RamLruK3 lru;

  std::vector<int> pf_shard_fds;     // F_NOCACHE=1 for prefill
  std::vector<int> decode_shard_fds; // F_NOCACHE=1 for decode (4.27 GB/s on APFS, zero UBC thrash!)
  int emb_fd = -1;                   // Dedicated F_NOCACHE=0 fd ONLY for embed_tokens!
  std::vector<std::string> shard_paths;
  std::unordered_map<std::string, TensorLoc> named;
  std::vector<ExpertDesc> experts;   // 12,096 main (+ 288 MTP = 12,384)
  std::vector<uint32_t> prior;       // 12,096 global expert indices

  // Permanent 425.2 MiB host/Metal scales pool for ALL 12,096 main experts!
  uint16_t *host_scales = nullptr;
  size_t host_scales_bytes = 0;

  // Double-buffered NVMe prefill ring (32 x 9.0 MiB = 288 MiB, page-aligned mmap!)
  // During decode, reused as a 32-slot circular prefetch victim cache (0 bytes extra RAM!)
  uint8_t *nvme_ring = nullptr;
  size_t nvme_ring_bytes = 0;
  int pf_ring_gid[NVME_RING_SLOTS];
  int pf_ring_head = 0;
  // Dedicated persistent M4-Metal MTP Layer 45 expert LRU (bound to Metal chunk 6 -> NEVER wiped by prefill!)
  uint8_t *mtp_arena = nullptr;
  size_t mtp_arena_bytes = 0;
  int mtp_ram_slots = 96; // 96 x 9 MiB = 864 MiB (covers ~80-90% of MTP picks in ~2.5 ms/draft!)
  std::vector<int> mtp_ring_eid;
  std::vector<uint64_t> mtp_ring_age;
  uint64_t mtp_ring_tick = 0;
  std::vector<int> slot0_history; // prompt + generated token history for zero-VRAM N-gram prompt-lookup drafting!

  // Persistent multi-threaded NVMe pread pool (sorts by (fd, off) for sequential SSD throughput!)
  struct NvmeReq { int fd; uint64_t off; void *dst; size_t len; };
  struct NvmePool {
    int n_threads = 16;
    int active_thr = 16;
    std::vector<std::thread> workers;
    std::mutex call_mtx, mtx;
    std::condition_variable cv, done_cv;
    bool stop = false;
    bool async_active = false;
    uint64_t gen = 0;
    int done_cnt = 0;
    std::atomic<int> next_idx{0};
    std::vector<NvmeReq> cur_reqs;

    void init(int nt = 16) {
      n_threads = std::max(1, nt);
      active_thr = n_threads;
      stop = false; async_active = false; gen = 0;
      for (int i = 0; i < n_threads; ++i) {
        workers.emplace_back([this, i]() {
          pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
          setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
          uint64_t seen = 0;
          for (;;) {
            int my_lim = 0;
            {
              std::unique_lock<std::mutex> lk(mtx);
              cv.wait(lk, [&]() { return gen != seen || stop; });
              if (stop) return;
              seen = gen;
              my_lim = active_thr;
            }
            if (i < my_lim) {
              const int N = (int)cur_reqs.size();
              for (;;) {
                int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= N) break;
                const NvmeReq &r = cur_reqs[(size_t)idx];
                read_file_exact(r.fd, r.dst, r.len, r.off);
              }
            }
            {
              std::lock_guard<std::mutex> lk(mtx);
              done_cnt++;
              if (done_cnt == n_threads) done_cv.notify_one();
            }
          }
        });
      }
    }

    void start_async(std::vector<NvmeReq> &reqs, int max_thr = 0) {
      if (reqs.empty()) return;
      if (reqs.size() > 1) {
        std::sort(reqs.begin(), reqs.end(), [](const NvmeReq &a, const NvmeReq &b) {
          return (a.fd != b.fd) ? (a.fd < b.fd) : (a.off < b.off);
        });
      }
      {
        std::lock_guard<std::mutex> lk(mtx);
        cur_reqs.swap(reqs);
        next_idx.store(0, std::memory_order_relaxed);
        active_thr = (max_thr > 0 && max_thr < n_threads) ? max_thr : n_threads;
        done_cnt = 0;
        async_active = true;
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

  // All 76 B70 kernels
  std::unordered_map<std::string, B70Kernel> K;
  B70Kernel *k_zero = nullptr, *k_copy = nullptr;
  B70Kernel *k_init_f32 = nullptr, *k_init_bf16 = nullptr;
  B70Kernel *k_x4_pack = nullptr, *k_x4_unpack = nullptr, *k_x4_unpack_idx = nullptr;
  B70Kernel *k_mhc_pre_part = nullptr, *k_mhc_pre_fin = nullptr, *k_mhc_post_f32 = nullptr, *k_mhc_cont_f32 = nullptr;
  B70Kernel *k_mhc_bf2h = nullptr, *k_mhc_sink = nullptr, *k_mhc_coll = nullptr, *k_mhc_post_bf = nullptr, *k_mhc_cont_bf = nullptr;
  B70Kernel *k_kda_conv_pf = nullptr, *k_kda_conv_m = nullptr, *k_kda_ngb = nullptr, *k_kda_cng_pf = nullptr, *k_kda_csave_pf = nullptr, *k_kda_dec = nullptr, *k_kda_onorm = nullptr;
  B70Kernel *k_rmsnorm = nullptr, *k_mla_kv = nullptr, *k_mla_kv_q8 = nullptr, *k_f32_red = nullptr;
  B70Kernel *k_idx_q = nullptr, *k_idx_kln = nullptr, *k_kp_comp = nullptr, *k_kp_tail = nullptr, *k_kp_upd = nullptr;
  B70Kernel *k_idx_top512 = nullptr, *k_mla_sm = nullptr;
  B70Kernel *k_swiglu_hadd = nullptr, *k_router = nullptr;
  B70Kernel *k_m1_had = nullptr, *k_m1_sw = nullptr, *k_m1_comb = nullptr;
  B70Kernel *k_grp_had = nullptr, *k_grp_sw = nullptr, *k_grp_dn = nullptr, *k_csr_acc = nullptr;
  B70Kernel *k_vnni_had = nullptr, *k_vnni_acc = nullptr;
  B70Kernel *k_mtp_eh = nullptr, *k_add_rms = nullptr;
  B70Kernel *k_tk1 = nullptr, *k_tk2 = nullptr, *k_pack_a = nullptr;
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
  B70Kernel *e_f16_32 = nullptr, *e_f16_64 = nullptr, *e_f16_64_out16 = nullptr, *e_f16_gemv1 = nullptr, *e_mla_hd = nullptr;
  B70Kernel *e_kda_pf = nullptr, *e_kda_pf8 = nullptr, *e_kda_ch16_prep = nullptr, *e_kda_ch16_dpas = nullptr;
  B70Kernel *e_idx_sc = nullptr, *e_idx_sc32 = nullptr;
  B70Kernel *e_mla_sc = nullptr, *e_mla_val = nullptr, *e_mla_sc_q8 = nullptr, *e_mla_val_q8 = nullptr, *e_mla_val_q8_32 = nullptr;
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
  int pf_lent_start  = -1;           // first lent tail slot during elastic T > 2048 prefill (restored on release!)
  std::vector<std::pair<int, int>> pending_b70_restore; // (bsl, gid) queued for idle background restore
  size_t pending_b70_restore_pos = 0;
  struct PromoState {
    int gid = -1;
    int ram_slot = -1;
    int b70_slot = -1;
    size_t bytes_sent = 0;
  } promo;
  std::vector<uint64_t> router_tot_counts;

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
  int pf_amx_pct     = 30;    // % of remaining cold experts routed to 6-worker split Apple M4 CPU BF16 SME (T >= 4096; S11D 707 tok/s winner!)
  double pf_b70_ms_kt = 1.35; // analytic model: B70 XMX ms per 1K token-experts (Two-Stage K3 VNNI32x32!)
  double pf_m4_ms_kt  = 10.6; // analytic model: M4 Metal+SME parallel ms per 1K token-experts (calibrated from S11C!)
  double pf_m4_ovh_ms = 1.5;  // per-expert M4 Metal/SME fixed overhead (tunable via GLM53_M4_OVH_MS)
  int pf_mhc_p        = 16;   // Sprint 14C: split-K P for fused EsimdMhcBf16PreMixSq (16 -> 1024 thr, 4x occ; capped at 8 if unfused!)
  int use_fused_mhc   = 1;    // Sprint 14C: 1 = fused EsimdMhcBf16PreMixSq (eliminates 550 GB d_mhc_xf16 VRAM roundtrip!)
  int use_mla_val32   = 1;    // Sprint 14D: 1 = EsimdMlaValueQ8Dpas32x32 (2x less KV dequant/VNNI ALU + 1 scale/tok!)
  int pf_mla_s        = 128;  // MLA prefill slice (128 verified optimal for full 4096-thread e_mla_val_q8 occupancy!)
  int pf_ram_b70     = 1;     // Sprint 11D: jointly stage heaviest RAM SLRU experts onto B70 via BCS0 during wave0 NVMe!
  int pf_overlap_d2h = 1;     // overlap pf_q4 D2H slices behind b70_attn chunks!
  int pf_bcs_d2h     = 1;     // Sprint 11A: 1 = hardware-concurrent BCS0 D2H (eliminates 5-way chunk splitting & 19K CCS0 PIPE_CONTROLs!)
  int pf_overlap_h2d = 1;     // Sprint 11C: 1 = cross-layer BCS0-overlapped h2dq4 inside Layer L+1's b70_attn (saves ~7s!)
  int vnni_l2_mb     = 16;    // Sprint 11C: cap VNNI dequant N-slice to 16 MiB (<18 MiB B70 L2) when occupancy >= 2048 threads!
  int pf_use_x4      = 1;     // 0=never, 1=auto (T>=2048), 2=always xport4 over USB4
  int use_kda_pf8    = 0;     // 0 = fast proven 2.04 ms EsimdKdaDeltaPrefill4 (2D-LSC + dot4); EsimdKda8 hung!
  int use_kda_ch16   = 0;     // Sprint 15A: optional Chunk-16 WY/XMX KDA (exact 98.51% top1, +3.6s L2 S traffic; opt-in!)
  int use_dpas32nt2  = 0;     // 1 = EsimdDpasK{4,5}MB32NT2 (32x32 tile), 0 = MB64 (64x16 tile)
  int use_vnni_gemm  = 1;     // Sprint 10D: 1 = Two-Stage EXL3 Dequant -> Pre-VNNI FP16 + Pure XMX 32x32 GEMM (M>=128)!
  int use_vnni_direct = 1;    // Sprint 16: 1 = Fold suh*H128 + H128*svh one-shot into pf_vnni_cache -> direct 2D-LSC XMX GEMM (0 e_had, 0 e_red!)
  int use_moe_vnni   = 1;     // Sprint 11B: 1 = Two-Stage K3 Dequant ONCE + Pure XMX 32x32 GEMM for heavy B70 MoE experts!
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
  int ngram_k        = 7;     // Sprint 12C: Hybrid MTP-gated N-gram prompt-lookup max draft tokens (0 = off, greedy lossless!)
  float ngram_mtp_conf = 0.20f; // Sprint 12C: min MTP prob to accept an N-gram token (0 = blind N-gram; >0 = MTP-verified N-gram!)
  int spec_scratch   = 1;     // Sprint 12C: 1 = load 1-off speculative row>=1 misses into nvme_ring[16..63] (chunk 7 -> 0 RamLruK3 eviction!)
  int ghost_admit    = 1;     // Sprint 14B: 1 = 2-hit W-TinyLFU ghost admission via chunk-7 scratch (+7.4-8.0% C=1, +4.3% C=4, 0 swap!)
  std::vector<uint8_t> ghost_hits;
  uint64_t ghost_decay_toks = 0;
  int split_miss_min = 8;     // Sprint 12H: exact sweet spot (full-QD on C=1 1..7 misses, 2/3:1/3 overlap on C=4 8..16 misses -> +20.9% C=4 & +13.2% C=1!)
  int promo_sync_fix = 1;     // Sprint 12F: 1 = overlap non-blocking BCS0 dyn_promo inside NVMe reads (0 ms exposed stall!)
  int dec_nvme_thr   = 16;    // Sprint 12C: configurable decode NVMe worker thread cap (tune XNU UBC contention!)
  int ubc_warm_n     = 500;   // Sprint 15B: startup UBC pre-warm count (deduplicated Tier-2.5 RAM: 4.39 GiB clean UBC, 0 swap!)
  int ubc_no_dup     = 1;     // Sprint 15B: 1 = route Tier-2.5 UBC hits 1-2 to chunk-7 scratch (zero RamLruK3 duplication!)
  int mtp_ubc_warm   = 1;     // Sprint 12D: 1 = pre-warm all 288 MTP experts into clean macOS UBC at startup (~1.1 s -> 12x faster mtp_draft!)
  std::vector<uint8_t> exp_in_ubc_tier; // 1 for Tier-2.5 UBC pre-warmed main experts (prefill hits UBC without polluting it!)
  int dyn_promo      = 1;     // dynamic exclusive CLOCK promotion from RAM SLRU -> B70 (protects top-35% universal prior!)
  int promo_min_hits = 3;     // Sprint 16B: min post-admission RAM SLRU hits before B70 promo (stops multi-req B70 prior decay!)
  int layer_prefetch = 1;     // Layer-Ahead Router Prefetch (L+1 router on L's x_norm -> async NVMe into nvme_ring!)
  int pf_ahead_max   = 1;     // surgical top-1 L+1 miss prefetch (proven +15.3% cold C=1 vs pf=2 on 2.23 GB/s SSD!)
  int pf_scale_m     = 0;     // keep surgical top-1 prefetch even at M>=3 (proven faster than pf=2 on 2.23 GB/s SSD!)
  float mtp_conf     = 0.85f; // Sprint 12C: NVMe-calibrated high-confidence adaptive MTP per-token prob threshold
  float mtp_cum_conf = 0.65f; // Sprint 12C: cumulative draft prob threshold
  float mtp_stoch_boost = 0.05f; // Sprint 15B: extra stochastic rejection threshold margin (prevents cold T=0.8 over-draft!)
  int use_rec_kda    = 1;     // pre-recorded static B70 batches for Dense/KDA/MTP ckpt!
  int decode_cache   = 1;     // Sprint 12H: 1 = F_NOCACHE=0 Tier-2.5 macOS UBC (2.53 tok/s C=1, 3.58 tok/s C=4, -7.65s C=4 TTFT, 0 MiB swap!)
  int short_pf_cache_max = 0; // keep cold short prefill F_NOCACHE=1 -> prevents UBC pollution & keeps C4 TTFT ~23.6 s!
  int pf_defer_restore   = 1; // 1 = return token 0 immediately after giant prefill, restore tail B70 in idle slices!
  int pf_warm_ram_max    = 0; // keep RAM SLRU protected from short-prompt prefill churn (UBC covers cold experts!)
  int pf_warm_per_layer  = 0;
  int promo_chunk_hi_mb  = 4; // hidden 4 MiB BCS0 dyn_promo chunk (~7 ms hidden behind NVMe misses; S10D cold A/B winner!)

  // Lazily pre-recorded static B70 batches for Slot-0 decode (M = 1..8, save_replay = 0/1, prev_has_cold = 0/1, pf_on = 0/1)
  B70Recorded rec_dense[9][2] = {};
  B70Recorded rec_kda_a[N_LAYERS][9][2][2][2] = {};
  B70Recorded rec_ckpt_save{};
  B70Recorded rec_ckpt_replay[9] = {};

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

  uint64_t upload_raw(const std::string &name, int large = 0) {
    std::vector<uint8_t> raw; uint32_t dt = 0;
    read_named_raw(name, raw, dt);
    B70Buf b = valloc(raw.size(), large || raw.size() >= (1ULL << 20));
    if (raw.size() >= 65536) {
      if (b70_h2d_fast(b70, b.va, raw.data(), raw.size()) != 0) { fprintf(stderr, "glm53: h2d failed %s\n", name.c_str()); exit(1); }
    } else {
      if (b70_vwrite(b70, b.vram, raw.data(), raw.size()) != 0) { fprintf(stderr, "glm53: vwrite failed %s\n", name.c_str()); exit(1); }
    }
    return b.va;
  }

  uint64_t upload_as_f16(const std::string &name, int large = 0) {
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
    B70Buf b = valloc(nb, large || nb >= (1ULL << 20));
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
    B70Buf b = valloc(nb, nb >= (1ULL << 20));
    if (nb >= 65536) b70_h2d_fast(b70, b.va, out.data(), nb);
    else             b70_vwrite(b70, b.vram, out.data(), nb);
    return b.va;
  }

  uint64_t upload_as_f32(const std::string &name) {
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
    size_t nb = out.size() * 4;
    B70Buf b = valloc(nb, nb >= (1ULL << 20));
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
    B70Buf b_uk = valloc(uk_T.size() * 2, 1);
    B70Buf b_uv = valloc(uv.size() * 2, 1);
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
    if (const char *s = getenv("GLM53_M4_MS_KT"))     pf_m4_ms_kt    = std::max(1.0, atof(s));
    if (const char *s = getenv("GLM53_M4_OVH_MS"))    pf_m4_ovh_ms   = std::max(0.0, atof(s));
    if (const char *s = getenv("GLM53_MHC_P"))        pf_mhc_p       = std::clamp(atoi(s), 1, 16);
    if (const char *s = getenv("GLM53_FUSED_MHC"))    use_fused_mhc  = atoi(s);
    if (const char *s = getenv("GLM53_MLA_VAL32"))    use_mla_val32  = atoi(s);
    if (const char *s = getenv("GLM53_MLA_S"))        pf_mla_s       = std::clamp(atoi(s), 16, 128);
    if (const char *s = getenv("GLM53_PF_OVERLAP_D2H")) pf_overlap_d2h = atoi(s);
    if (const char *s = getenv("GLM53_BCS_D2H"))      pf_bcs_d2h     = atoi(s);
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
    if (const char *s = getenv("GLM53_MOE_VNNI_MIN_R")) moe_vnni_min_r = std::max(32, atoi(s));
    if (const char *s = getenv("GLM53_SHARED_WHOLE_T")) use_shared_whole_t = atoi(s);
    if (const char *s = getenv("GLM53_DENSE_PRE_VNNI")) use_dense_pre_vnni = atoi(s);
    if (const char *s = getenv("GLM53_PROF_ATTN"))      prof_attn      = atoi(s);
    if (const char *s = getenv("GLM53_MTP_MODE"))      mtp_mode       = atoi(s);
    if (const char *s = getenv("GLM53_MTP_DEBUG"))     mtp_debug      = atoi(s);
    if (const char *s = getenv("GLM53_MTP_OFFLOAD"))   mtp_offload    = atoi(s);
    if (const char *s = getenv("GLM53_MTP_RAM_SLOTS")) mtp_ram_slots  = std::clamp(atoi(s), 16, 256);
    if (const char *s = getenv("GLM53_NGRAM_K"))       ngram_k        = std::clamp(atoi(s), 0, 7);
    if (const char *s = getenv("GLM53_NGRAM_MTP_CONF")) ngram_mtp_conf = (float)atof(s);
    if (const char *s = getenv("GLM53_SPEC_SCRATCH"))  spec_scratch   = atoi(s);
    if (const char *s = getenv("GLM53_GHOST_ADMIT"))   ghost_admit    = atoi(s);
    if (const char *s = getenv("GLM53_SPLIT_MISS_MIN")) split_miss_min = std::clamp(atoi(s), 2, 64);
    if (const char *s = getenv("GLM53_PROMO_FIX"))     promo_sync_fix = atoi(s);
    if (const char *s = getenv("GLM53_DEC_NVME_THR"))  dec_nvme_thr   = std::clamp(atoi(s), 1, 32);
    if (const char *s = getenv("GLM53_UBC_WARM_N"))    ubc_warm_n     = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_UBC_NO_DUP"))    ubc_no_dup     = atoi(s);
    if (const char *s = getenv("GLM53_MTP_UBC_WARM"))  mtp_ubc_warm   = atoi(s);
    if (const char *s = getenv("GLM53_DYN_PROMO"))     dyn_promo      = atoi(s);
    if (const char *s = getenv("GLM53_PROMO_HITS"))     promo_min_hits = std::max(1, atoi(s));
    if (const char *s = getenv("GLM53_LAYER_PREFETCH")) layer_prefetch = atoi(s);
    if (const char *s = getenv("GLM53_PF_AHEAD_MAX"))   pf_ahead_max   = std::clamp(atoi(s), 0, 16);
    if (const char *s = getenv("GLM53_PF_SCALE_M"))     pf_scale_m     = atoi(s);
    if (const char *s = getenv("GLM53_MTP_CONF"))       mtp_conf       = (float)atof(s);
    if (const char *s = getenv("GLM53_MTP_CUM_CONF"))   mtp_cum_conf   = (float)atof(s);
    if (const char *s = getenv("GLM53_MTP_STOCH_BOOST")) mtp_stoch_boost = (float)atof(s);
    if (const char *s = getenv("GLM53_REC_KDA"))        use_rec_kda    = atoi(s);
    if (const char *s = getenv("GLM53_DECODE_CACHE"))   decode_cache   = atoi(s);
    if (const char *s = getenv("GLM53_SHORT_PF_CACHE")) short_pf_cache_max = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_DEFER_RESTORE"))  pf_defer_restore   = atoi(s);
    if (const char *s = getenv("GLM53_PF_WARM_RAM"))    pf_warm_ram_max    = std::max(0, atoi(s));
    if (const char *s = getenv("GLM53_PF_WARM_PER_L"))  pf_warm_per_layer  = std::clamp(atoi(s), 0, 16);
    if (const char *s = getenv("GLM53_PROMO_CHUNK_MB")) promo_chunk_hi_mb  = std::clamp(atoi(s), 1, 9);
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
    for (uint32_t i = 0; i < n_shards; ++i) {
      uint32_t sl; rd(&sl, 4);
      shard_paths[i].assign((const char *)(mbuf.data() + p), sl); p += sl;
      int fd_pf = open(shard_paths[i].c_str(), O_RDONLY);
      int fd_dc = open(shard_paths[i].c_str(), O_RDONLY);
      if (fd_pf < 0 || fd_dc < 0) { fprintf(stderr, "glm53: cannot open %s\n", shard_paths[i].c_str()); return false; }
      fcntl(fd_pf, F_NOCACHE, 1);
      fcntl(fd_dc, F_NOCACHE, decode_cache ? 0 : 1); // 0 = Tier-2.5 macOS unified page cache; 1 = direct bypass!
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
    k_mhc_post_f32 = need_k("mhc_post_apply_f32"); k_mhc_cont_f32 = need_k("mhc_contract_norm_f32");
    k_mhc_bf2h = need_k("mhc_bf16_to_f16_sq"); k_mhc_sink = need_k("mhc_sinkhorn_from_mix");
    k_mhc_coll = need_k("mhc_collapse_norm_bf16"); k_mhc_post_bf = need_k("mhc_post_apply_bf16");
    k_mhc_cont_bf = need_k("mhc_contract_norm_bf16");
    k_kda_conv_pf = need_k("kda_conv_silu_pf"); k_kda_conv_m = need_k("kda_conv_silu_multi");
    k_kda_ngb = need_k("kda_norm_gate_beta"); k_kda_cng_pf = need_k("kda_conv_norm_gate_pf");
    k_kda_csave_pf = need_k("kda_conv_save_state_pf"); k_kda_dec = need_k("kda_delta_decode_multi");
    k_kda_onorm = need_k("kda_o_norm_sigmoid");
    k_rmsnorm = need_k("rmsnorm_f32_to_f16_batch"); k_mla_kv = need_k("mla_kv_norm_store");
    k_mla_kv_q8 = need_k("mla_kv_norm_store_q8"); k_f32_red = need_k("f32_reduce_splitk");
    k_idx_q = need_k("dsa_idx_q_fwht"); k_idx_kln = need_k("dsa_idx_k_layernorm");
    k_kp_comp = need_k("dsa_kpool_compress_pf"); k_kp_tail = need_k("dsa_kpool_save_tail_pf");
    k_kp_upd = need_k("dsa_kpool_update_multi");
    k_idx_top512 = need_k("dsa_idx_select_top512_expand"); k_mla_sm = need_k("mla_softmax_sparse");
    k_swiglu_hadd = need_k("swiglu_clamp_hadd_batch"); k_router = need_k("router_sigmoid_bias_top8");
    k_m1_had = need_k("moe_k3_had_gu_m1"); k_m1_sw = need_k("moe_k3_swiglu_hadd_m1"); k_m1_comb = need_k("moe_k3_combine_m1");
    k_grp_had = need_k("moe_k3_had_gu_grp"); k_grp_sw = need_k("moe_k3_swiglu_hadd_grp");
    k_grp_dn = need_k("moe_k3_down_fwht_grp"); k_csr_acc = need_k("moe_csr_accum");
    k_vnni_had = need_k("moe_vnni_had_gather"); k_vnni_acc = need_k("moe_vnni_down_accum");
    k_mtp_eh = need_k("mtp_eh_norm_cat"); k_add_rms = need_k("add_rmsnorm_f32_to_f16");
    k_tk1 = need_k("topk32_stage1_batch"); k_tk2 = need_k("topk32_stage2_batch");
    k_pack_a = need_k("pack_batch_a_d2h");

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
    e_f16_32 = need_k("EsimdF16Gemm2D32x32"); e_f16_64 = need_k("EsimdF16Gemm2D64x16");
    e_f16_64_out16 = need_k("EsimdF16Gemm2D64x16OutF16");
    e_f16_gemv1 = need_k("EsimdF16GemvM1"); e_mla_hd = need_k("EsimdMlaHeadGemm32x32");
    e_kda_pf = need_k("EsimdKdaDeltaPrefill4"); e_kda_pf8 = need_k("EsimdKdaDeltaPrefill8");
    e_kda_ch16_prep = need_k("EsimdKdaChunk16Prep"); e_kda_ch16_dpas = need_k("EsimdKdaChunk16Dpas");
    e_idx_sc = need_k("EsimdDsaIdxScoreDpas16x16"); e_idx_sc32 = need_k("EsimdDsaIdxScoreDpas32x16");
    e_mla_sc = need_k("EsimdMlaScoreDpas64x16"); e_mla_val = need_k("EsimdMlaValueDpas64x16");
    e_mla_sc_q8 = need_k("EsimdMlaScoreQ8Dpas64x16"); e_mla_val_q8 = need_k("EsimdMlaValueQ8Dpas16x64");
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
        // States for MAX_SLOTS + Slot-0 MTP checkpoint/replay
        L.kda.conv_pool    = valloc((uint64_t)MAX_SLOTS * 24576ULL * 3ULL * 2ULL, 0).va;
        L.kda.S_pool       = valloc((uint64_t)MAX_SLOTS * 64ULL * 16384ULL * 4ULL, 1).va;
        if (has_mtp) {
          L.kda.conv_ckpt    = valloc(24576ULL * 3ULL * 2ULL, 0).va;
          L.kda.S_ckpt       = valloc(64ULL * 16384ULL * 4ULL, 1).va;
          L.kda.replay_qkv   = valloc(8ULL * 24576ULL * 4ULL, 0).va;
          L.kda.replay_decay = valloc(8ULL * 8192ULL * 4ULL, 0).va;
          L.kda.replay_beta  = valloc(8ULL * 64ULL * 4ULL, 0).va;
        }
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
        L.dsa.kv_cache     = valloc((uint64_t)max_ctx * 512ULL, 1).va;
        L.dsa.kv_sc        = valloc((uint64_t)max_ctx * 16ULL * 2ULL, 1).va;
        L.dsa.k_pool       = valloc((uint64_t)(max_ctx / 4) * 128ULL * 2ULL, 1).va;
        L.dsa.tail_k       = valloc((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL, 0).va;
        L.dsa.tail_g       = valloc((uint64_t)MAX_SLOTS * 4ULL * 128ULL * 4ULL, 0).va;
        if (has_mtp) {
          L.dsa.tail_k_ckpt  = valloc(4ULL * 128ULL * 4ULL, 0).va;
          L.dsa.tail_g_ckpt  = valloc(4ULL * 128ULL * 4ULL, 0).va;
          L.dsa.replay_idx_k = valloc(8ULL * 128ULL * 4ULL, 0).va;
          L.dsa.replay_idx_g = valloc(8ULL * 128ULL * 4ULL, 0).va;
        }
      }

      if (!L.is_moe) {
        L.mlp_gate = load_exl3(lp + "mlp.gate_proj", H_DIM, FF_DENSE, 4);
        L.mlp_up   = load_exl3(lp + "mlp.up_proj",   H_DIM, FF_DENSE, 4);
        L.mlp_down = load_exl3(lp + "mlp.down_proj", FF_DENSE, H_DIM, 4);
      } else {
        L.moe_idx  = moe_c++;
        L.router_w = upload_as_f16(lp + "router_w");
        L.router_b = upload_as_f32(lp + "router_b");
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
        mtp.tr_pool = valloc((uint64_t)N_EXPERT * TR_SLOT_BYTES, 1).va;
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

    // 6. Allocate B70 Decode + Sub-Chunk + Layer-Major Prefill Workspaces
    d_emb_in       = valloc((uint64_t)C_CHUNK * H_DIM * 2ULL, 1).va;
    d_streams_f32  = valloc(8ULL * HC_DIM * 4ULL, 0).va;
    d_mhc_part     = valloc(8ULL * 128ULL * 25ULL * 4ULL, 0).va;
    d_mhc_pre      = valloc((uint64_t)C_CHUNK * 4ULL * 4ULL, 0).va;
    d_mhc_post     = valloc((uint64_t)C_CHUNK * 4ULL * 4ULL, 0).va;
    d_mhc_comb     = valloc((uint64_t)C_CHUNK * 16ULL * 4ULL, 0).va;
    d_mhc_sq       = valloc((uint64_t)C_CHUNK * 4ULL, 0).va;
    d_mhc_mixp     = valloc(8ULL * C_CHUNK * 24ULL * 4ULL, 0).va;
    d_x_norm       = valloc((uint64_t)C_CHUNK * H_DIM * 2ULL, 1).va;
    d_y_tmp        = valloc((uint64_t)C_CHUNK * H_DIM * 4ULL, 1).va;
    d_y_shared     = valloc((uint64_t)C_CHUNK * H_DIM * 4ULL, 1).va;
    d_y_cold       = valloc(8ULL * H_DIM * 4ULL, 0).va;
    d_xh_blk       = valloc((uint64_t)C_CHUNK * 16384ULL * 2ULL, 1).va;
    d_part0        = valloc(100ULL << 20, 1).va; // 100 MiB (covers C=1024 P=1 24576 AND M=8 P=8 lm_head 154880!)
    d_qkv_raw      = valloc((uint64_t)C_CHUNK * 24576ULL * 4ULL, 1).va;
    d_qkv_conv     = valloc((uint64_t)C_CHUNK * 24576ULL * 4ULL, 1).va;
    // Zero-risk scratch aliasing (reclaims 98 MiB = +11 permanent hot B70 experts!):
    //   d_part1 (50 MiB)          -> d_qkv_conv (96 MiB; never live during MLP/Shared!)
    //   d_mhc_xf16 (32 MiB)       -> d_qkv_raw  (96 MiB; mHC finishes before attn/MLP!)
    //   d_kda_fg + d_kda_g (64M)  -> contiguous 64 MiB (also backs DSA mla_p_f16 32.25 MiB!)
    //   d_dsa_idx_scores (16 MiB) -> d_kda_out  (32 MiB; KDA/DSA never overlap!)
    d_part1        = d_qkv_conv;
    d_mhc_xf16     = d_qkv_raw;
    d_kda_fg       = valloc((uint64_t)C_CHUNK * 8192ULL * 4ULL * 2ULL, 1).va;
    d_kda_g        = d_kda_fg + (uint64_t)C_CHUNK * 8192ULL * 4ULL;
    d_kda_ab       = valloc((uint64_t)C_CHUNK * 128ULL * 4ULL * 4ULL, 0).va; // 4 slots x [C, 128]
    d_kda_out      = valloc((uint64_t)C_CHUNK * 8192ULL * 4ULL, 1).va;
    d_kda_of16     = valloc((uint64_t)C_CHUNK * 8192ULL * 2ULL, 1).va;

    d_dsa_qlora_f32  = valloc((uint64_t)C_CHUNK * 1536ULL * 4ULL, 1).va;
    d_dsa_qlora_f16  = valloc((uint64_t)C_CHUNK * 1536ULL * 2ULL, 1).va;
    d_dsa_kv_raw     = valloc((uint64_t)C_CHUNK * 512ULL * 4ULL, 1).va;
    d_dsa_idx_q      = valloc((uint64_t)C_CHUNK * 4096ULL * 2ULL, 1).va;
    d_dsa_idx_k      = valloc((uint64_t)C_CHUNK * 128ULL * 4ULL, 0).va;
    d_dsa_idx_g      = valloc((uint64_t)C_CHUNK * 128ULL * 4ULL, 0).va;
    d_dsa_idx_w      = valloc((uint64_t)C_CHUNK * 32ULL * 4ULL, 0).va;
    d_dsa_idx_scores = d_kda_out;
    d_dsa_sel_idx    = d_kda_of16; // 16 MiB unused during DSA (holds up to 512 * 2064 * 4 = 4.23 MiB!)
    d_dsa_nsel       = valloc(512ULL * 4ULL, 0).va;
    d_dsa_qpos       = valloc(512ULL * 4ULL, 0).va;

    d_rt_logits   = valloc((uint64_t)C_CHUNK * N_EXPERT * 4ULL, 1).va;
    d_rt_top_id   = valloc((uint64_t)C_CHUNK * TOPK * 4ULL, 0).va;
    d_rt_top_w    = valloc((uint64_t)C_CHUNK * TOPK * 4ULL, 0).va;
    d_rt_next_id  = valloc((uint64_t)C_CHUNK * TOPK * 4ULL, 0).va;
    d_rt_next_w   = valloc((uint64_t)C_CHUNK * TOPK * 4ULL, 0).va;
    // Alias MoE scratch (68 MiB total) directly onto d_qkv_raw (96 MiB): KDA/DSA NEVER run during MoE!
    // Reclaims 68 MiB (+8 permanent hot B70 experts) with zero runtime overhead.
    {
      uint64_t ma = d_qkv_raw;
      uint64_t s_xh_gu   = (uint64_t)B70_GRP_BATCH * 2ULL * 64ULL * H_DIM * 2ULL;          // 16 MiB
      uint64_t s_part_gu = (uint64_t)std::max<size_t>(B70_GRP_BATCH * 2ULL * 64ULL * FF_MOE * 4ULL,
                                                      32ULL * 2ULL * 8ULL * 4ULL * FF_MOE * 4ULL); // 16 MiB
      uint64_t s_xh_d    = (uint64_t)B70_GRP_BATCH * 64ULL * FF_MOE * 2ULL;                 // 4 MiB
      uint64_t s_part_d  = (uint64_t)B70_GRP_BATCH * 64ULL * H_DIM * 4ULL;                  // 16 MiB
      uint64_t s_y_grp   = (uint64_t)B70_GRP_BATCH * 64ULL * H_DIM * 4ULL;                  // 16 MiB
      d_moe_xh_gu   = ma; ma += s_xh_gu;
      d_moe_part_gu = ma; ma += s_part_gu;
      d_moe_xh_d    = ma; ma += s_xh_d;
      d_moe_part_d  = ma; ma += s_part_d;
      d_moe_y_grp   = ma;
    }
    d_moe_meta    = valloc(4ULL << 20, 1).va;

    d_h_final_f16 = valloc(8ULL * H_DIM * 2ULL, 0).va;
    d_h_final_f32 = valloc(8ULL * H_DIM * 4ULL, 0).va;
    d_logits      = valloc(8ULL * VOCAB * 4ULL, 1).va;
    d_tk_s1_ids   = valloc(8ULL * 64ULL * 32ULL * 4ULL, 0).va;
    d_tk_s1_vals  = valloc(8ULL * 64ULL * 32ULL * 4ULL, 0).va;
    d_tk_s1_meta  = valloc(8ULL * 64ULL * 2ULL * 4ULL, 0).va;
    d_tk_out_ids  = valloc(8ULL * 32ULL * 4ULL, 0).va;
    d_tk_out_vals = valloc(8ULL * 32ULL * 4ULL, 0).va;
    d_tk_out_lse  = valloc(8ULL * 4ULL, 0).va;
    d_mtp_prev_h  = valloc(8ULL * H_DIM * 4ULL, 0).va;
    d_mtp_eh      = valloc(8ULL * 8192ULL * 2ULL, 0).va;
    d_mtp_res     = valloc(8ULL * H_DIM * 4ULL, 0).va;

    // Permanent Small Prefill Workspace (PF_SMALL_T = 2048 -> 0.12 GiB -> ZERO B70 eviction for normal prompts!)
    pf_small_streams_bf16 = valloc((uint64_t)PF_SMALL_T * HC_DIM * 2ULL, 1).va;
    pf_small_x_norm       = valloc((uint64_t)PF_SMALL_T * H_DIM * 2ULL, 1).va;
    pf_small_y_acc        = valloc((uint64_t)PF_SMALL_T * H_DIM * 4ULL, 1).va;
    pf_small_q4           = valloc((uint64_t)PF_SMALL_T * XPORT4_BYTES, 1).va;
    pf_small_top_id       = valloc((uint64_t)PF_SMALL_T * TOPK * 4ULL, 0).va;
    pf_small_top_w        = valloc((uint64_t)PF_SMALL_T * TOPK * 4ULL, 0).va;
    pf_small_mhc_pre      = valloc((uint64_t)PF_SMALL_T * 4ULL * 4ULL, 0).va;
    pf_small_mhc_post     = valloc((uint64_t)PF_SMALL_T * 4ULL * 4ULL, 0).va;
    pf_small_mhc_comb     = valloc((uint64_t)PF_SMALL_T * 16ULL * 4ULL, 0).va;

    pf_streams_bf16 = pf_small_streams_bf16;
    pf_x_norm       = pf_small_x_norm;
    pf_y_acc        = pf_small_y_acc;
    pf_q4           = pf_small_q4;
    pf_top_id       = pf_small_top_id;
    pf_top_w        = pf_small_top_w;
    pf_mhc_pre      = pf_small_mhc_pre;
    pf_mhc_post     = pf_small_mhc_post;
    pf_mhc_comb     = pf_small_mhc_comb;

    // 7. Fill ALL remaining B70 VRAM with Elastic Dynamic Expert Cache (+ N_STAGE_B70 staging at [0..7], >= 192 MiB reserve!)
    int dss, eus, maxt; uint64_t v_used, v_usable;
    b70_info(b70, &dss, &eus, &maxt, &v_used, &v_usable);
    uint64_t reserve = 192ULL << 20;
    uint64_t free_vram = (v_usable > v_used + reserve) ? (v_usable - v_used - reserve) : 0;
    uint64_t per_exp = SC_BYTES_PER_EXP + TR_SLOT_BYTES;
    int max_fit = (int)(free_vram / per_exp) - N_STAGE_B70;
    if (max_fit < 0) max_fit = 0;
    n_b70_experts = (req_b70_experts > 0) ? std::min(req_b70_experts, max_fit) : std::min(max_fit, N_MAIN_EXP);
    total_b70_slots = N_STAGE_B70 + n_b70_experts;
    b70_active_end  = total_b70_slots;
    b70_clock_hand  = N_STAGE_B70;
    fprintf(stderr, "glm53: B70 VRAM used=%.2f/%.2f GiB -> allocating %d elastic hot experts + %d staging slots (%.2f GiB)\n",
            v_used / (1024.0*1024.0*1024.0), v_usable / (1024.0*1024.0*1024.0),
            n_b70_experts, N_STAGE_B70,
            total_b70_slots * (double)per_exp / (1024.0*1024.0*1024.0));

    b70_sc_pool = valloc((uint64_t)total_b70_slots * SC_BYTES_PER_EXP, 1).va;
    b70_tr_pool = valloc((uint64_t)total_b70_slots * TR_SLOT_BYTES, 1).va;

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

    // 9. Populate B70 elastic hot slots [N_STAGE_B70 .. total_b70_slots - 1] with top prior experts!
    exp_b70_slot.assign(N_MAIN_EXP, -1);
    b70_slot_gid.assign(total_b70_slots, -1);
    b70_slot_ref.assign(total_b70_slots, 0);
    b70_core_end   = N_STAGE_B70 + (n_b70_experts * 35) / 100; // Sprint 16B: protect top-35% universal prior (~805-926 experts)
    b70_clock_hand = std::max(b70_core_end, b70_active_end - 1); // Start at COLDEST tail expert (#2303) and walk backward!
    router_tot_counts.assign(N_MAIN_EXP, 0);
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
      auto prep_wave = [&](int i0, int buf_idx, std::vector<NvmeReq> &reqs) {
        int wn = std::min(W_B, n_b70_experts - i0);
        reqs.clear();
        reqs.reserve((size_t)wn * 3);
        for (int j = 0; j < wn; ++j) {
          int gid = (int)prior[(size_t)(i0 + j)];
          int bsl = N_STAGE_B70 + i0 + j;
          exp_b70_slot[(size_t)gid] = bsl;
          b70_slot_gid[(size_t)bsl] = gid;
          int rank = i0 + j;
          uint8_t init_ref = (rank < (n_b70_experts * 35) / 100) ? 3u
                           : (rank < (n_b70_experts * 65) / 100) ? 2u
                           : (rank < (n_b70_experts * 85) / 100) ? 1u : 0u;
          b70_slot_ref[(size_t)bsl] = init_ref;
          memcpy(b70_sc_host.data() + (size_t)(i0 + j) * 18432ULL,
                 host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
          enqueue_expert_trellis_reqs(gid, wave_buf[buf_idx].data() + (size_t)j * TR_SLOT_BYTES, false, reqs);
        }
      };
      if (n_b70_experts > 0) {
        std::vector<NvmeReq> reqs;
        prep_wave(0, 0, reqs);
        nvme_pool.read_batch(reqs);
        for (int i0 = 0, w = 0; i0 < n_b70_experts; i0 += W_B, ++w) {
          int cur = w & 1, nxt = cur ^ 1;
          int wn = std::min(W_B, n_b70_experts - i0);
          bool has_nxt = (i0 + W_B < n_b70_experts);
          if (has_nxt) {
            prep_wave(i0 + W_B, nxt, reqs);
            nvme_pool.start_async(reqs);
          }
          if (b70_has_bcs(b70)) {
            int bsl0 = N_STAGE_B70 + i0;
            b70_bcs_h2d_nowait(b70, b70_tr_pool + (uint64_t)bsl0 * TR_SLOT_BYTES,
                               wave_buf[cur].data(), (size_t)wn * TR_SLOT_BYTES, 0, 1, nullptr);
          } else {
            for (int j = 0; j < wn; ++j) {
              int bsl = N_STAGE_B70 + i0 + j;
              b70_h2d_fast_nowait(b70, b70_tr_pool + (uint64_t)bsl * TR_SLOT_BYTES,
                                  wave_buf[cur].data() + (size_t)j * TR_SLOT_BYTES, TR_SLOT_BYTES);
            }
          }
          if (has_nxt) nvme_pool.wait_async();
        }
        if (b70_has_bcs(b70)) {
          b70_bcs_h2d_nowait(b70, b70_sc_pool + (uint64_t)N_STAGE_B70 * SC_BYTES_PER_EXP,
                             b70_sc_host.data(), b70_sc_host.size() * 2, 0, 1, nullptr);
          b70_bcs_wait(b70, 15.0);
        } else {
          b70_h2d_fast(b70, b70_sc_pool + (uint64_t)N_STAGE_B70 * SC_BYTES_PER_EXP,
                       b70_sc_host.data(), b70_sc_host.size() * 2);
        }
      }
      fprintf(stderr, "glm53: uploaded %d hot experts (%.2f GiB) to B70 in %.1f s\n",
              n_b70_experts, n_b70_experts * (double)TR_SLOT_BYTES / (1024.0*1024.0*1024.0), (now_ms() - th0) / 1000.0);
    }

    // 10. Allocate Mac mini RAM SLRU + Metal K=3 + NVMe prefill ring + Apple M4 CPU BF16 SME!
    n_ram_slots = (req_ram_slots > 0) ? req_ram_slots : 900;
    lru.init(n_ram_slots);
    metal = exl3m_k3_create(host_scales, host_scales_bytes, lru.arena, lru.arena_bytes, TR_SLOT_BYTES, 64, 8);
    if (!metal) { fprintf(stderr, "glm53: exl3m_k3_create failed!\n"); return false; }

    nvme_ring_bytes = (size_t)NVME_RING_SLOTS * TR_SLOT_BYTES;
    nvme_ring = (uint8_t *)mmap(nullptr, nvme_ring_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (nvme_ring == MAP_FAILED) { fprintf(stderr, "glm53: mmap nvme_ring failed!\n"); return false; }
    if (exl3m_k3_register_extra(metal, nvme_ring, nvme_ring_bytes) != 0) return false;
    if (exl3m_k3_bind_chunk(metal, 7, nvme_ring, nvme_ring_bytes) != 0) return false;
    if (has_mtp && mtp_offload) {
      mtp_arena_bytes = (size_t)mtp_ram_slots * TR_SLOT_BYTES;
      mtp_arena = (uint8_t *)mmap(nullptr, mtp_arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (mtp_arena == MAP_FAILED) { fprintf(stderr, "glm53: mmap mtp_arena failed!\n"); return false; }
      if (exl3m_k3_bind_chunk(metal, 6, mtp_arena, mtp_arena_bytes) != 0) return false;
      fprintf(stderr, "glm53: persistent MTP Metal LRU %d slots (%.2f GiB, chunk 6)\n",
              mtp_ram_slots, mtp_arena_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // Pre-warm RAM SLRU in REVERSE priority order (hottest RAM experts end up at MRU head!)
    {
      double tw0 = now_ms();
      int warm_n = std::min(n_ram_slots, N_MAIN_EXP - n_b70_experts);
      std::vector<NvmeReq> wreqs;
      wreqs.reserve((size_t)warm_n * 3);
      std::vector<int> dummy_prot;
      for (int k = warm_n - 1; k >= 0; --k) {
        int gid = (int)prior[(size_t)(n_b70_experts + k)];
        bool hit = false;
        int sl = lru.lookup_or_evict(gid, hit, dummy_prot, 2);
        enqueue_expert_trellis_reqs(gid, lru.arena + (size_t)sl * TR_SLOT_BYTES, false, wreqs);
      }
      nvme_pool.read_batch(wreqs);
      fprintf(stderr, "glm53: pre-warmed %d RAM SLRU slots (%.2f GiB) in %.1f s (%s)\n",
              warm_n, warm_n * (double)TR_SLOT_BYTES / (1024.0*1024.0*1024.0),
              (now_ms() - tw0) / 1000.0, exl3m_k3_device_name(metal));
      // Sprint 12D: Optional Tier-2.5 macOS UBC pre-warm (non-duplicated clean file-backed RAM!)
      exp_in_ubc_tier.assign(N_MAIN_EXP, 0);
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
        int u_start = n_b70_experts + warm_n;
        int u_cnt = std::min(ubc_warm_n, std::max(0, N_MAIN_EXP - u_start));
        // Reverse priority order so hottest Tier-2.5 experts sit at MRU head of macOS UBC!
        for (int i0 = u_cnt; i0 > 0; i0 -= NVME_RING_SLOTS) {
          int lo = std::max(0, i0 - NVME_RING_SLOTS);
          int wn = i0 - lo;
          std::vector<NvmeReq> ureqs;
          ureqs.reserve((size_t)wn * 3);
          for (int j = 0; j < wn; ++j) {
            int gid = (int)prior[(size_t)(u_start + i0 - 1 - j)];
            exp_in_ubc_tier[(size_t)gid] = 1;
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

    for (int s = 0; s < MAX_SLOTS; ++s) reset_slot(s, 0);

    b70_info(b70, &dss, &eus, &maxt, &v_used, &v_usable);
    fprintf(stderr, "glm53: READY in %.1f s! B70=%.2f/%.2f GiB (%d hot + %s), RAM=%d SLRU, T_grp=%d, max_ctx=%d\n",
            (now_ms() - t0) / 1000.0, v_used / (1024.0*1024.0*1024.0), v_usable / (1024.0*1024.0*1024.0),
            n_b70_experts, has_mtp ? (mtp_offload ? "MTP-M4" : "288 MTP-B70") : "0 MTP", n_ram_slots, pf_t_grp_max, max_ctx);
    return true;
  }

  // =========================================================================
  // Slot Reset (zeroes KDA conv/S & DSA tails for slot `slot`)
  // =========================================================================
  void reset_slot(int slot, int kv_base) {
    if (slot < 0 || slot >= MAX_SLOTS) return;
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
  void emit_exl3(uint64_t x_f16, const Exl3MatVA &W, uint64_t y_out, bool y_is_f16,
                 int M, uint64_t part_va = 0, int force_P = 0,
                 uint64_t w_vnni_va = 0, uint64_t w_vnni_bytes = 0,
                 uint64_t predeq_va = 0)
  {
    if (part_va == 0) part_va = d_part0;
    const int K = W.K_dim, N = W.N_dim, b = W.bits;
    if (M == 1) {
      int P = force_P ? force_P : ((N <= 2048) ? 8 : ((N <= 8192) ? 4 : 2));
      if (N == VOCAB) P = 4;
      uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ah, 6, 1);
      uint64_t ag[6] = {d_xh_blk, W.trellis, part_va, (uint64_t)K, (uint64_t)N, (uint64_t)P};
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((N / 64) * P), 1, 1, 1, 1, 1, ag, 6, 1);
      uint64_t ar[6] = {part_va, W.svh, y_out, 1ULL, (uint64_t)N, (uint64_t)P};
      b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(N / 128), 1, 1, 1, 1, 1, ar, 6, 1);
      return;
    }

    // Sprint 16: One-shot Folded Plain Pre-VNNI -> Direct 2D-LSC XMX 32x32 GEMM (ZERO e_had, ZERO e_red, ZERO part_va!)
    const bool can_dir = (use_vnni_direct && e_vnni_fold_n && e_vnni_fold_k && e_gemm_vnni_dir && e_gemm_vnni_dir16);
    if (predeq_va != 0 && use_vnni_gemm && can_dir && M >= 2 && force_P == 0 && ((K & 127) == 0) && ((N & 127) == 0)) {
      uint64_t agd[6] = {x_f16, predeq_va, y_out, (uint64_t)M, (uint64_t)K, (uint64_t)N};
      uint32_t gx = (uint32_t)((N / 32) * ((M + 31) / 32));
      b70_batch_dispatch(b70, y_is_f16 ? e_gemm_vnni_dir16 : e_gemm_vnni_dir, gx, 1, 1, 1, 1, 1, agd, 6, 1);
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
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((tot_nt / 2) * (Mp / 32)), 1, 1, 1, 1, 1, agm, 9, 1);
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
    } else if (M <= 8) {
      MB = 8; NT = 2; dk = e_dpas8[b];
    } else if (b == 4 || b == 5) {
      if (b == 5 && M <= 32) { MB = 32; NT = 1; dk = e_dpas32[5]; }
      else if (use_dpas32nt2 && ((N / 16) & 1) == 0 && e_dpas32nt2[b]) { MB = 32; NT = 2; dk = e_dpas32nt2[b]; }
      else                   { MB = 64; NT = 1; dk = e_dpas64[b]; }
    } else {
      MB = 8; NT = 2; dk = e_dpas8[b];
    }
    int Mp = ((M + MB - 1) / MB) * MB;
    int P = force_P ? force_P : ((M <= 8 && N <= 4096) ? 4 : ((M <= 8 && N <= 16384) ? 2 : 1));
    if (M <= 8 && N == VOCAB) P = 2;

    uint64_t ah[6] = {x_f16, W.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
    b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
    uint64_t ag[8] = {d_xh_blk, W.trellis, part_va, (uint64_t)M, (uint64_t)K, (uint64_t)N, (uint64_t)P, (uint64_t)Mp};
    uint32_t gx = (uint32_t)(((N / 16) / NT) * (Mp / MB) * P);
    b70_batch_dispatch(b70, dk, gx, 1, 1, 1, 1, 1, ag, 8, 1);
    uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N, (uint64_t)P};
    b70_batch_dispatch(b70, y_is_f16 ? e_red16 : e_red, (uint32_t)(M * (N / 128)), 1, 1, 1, 1, 1, ar, 6, 1);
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
        b70_batch_dispatch(b70, e_gemm_vnni_dir, g_gu, 1, 1, 1, 1, 1, agg, 6, 0);
        b70_batch_dispatch(b70, e_gemm_vnni_dir, g_gu, 1, 1, 1, 1, 1, agu, 6, 1);

        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, d_xh_blk,
                            (uint64_t)M, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);

        // Down folded on N-side (H128*svh): writes DIRECTLY to y_out_f32 -> ZERO e_red!
        uint64_t agd[9] = {d_xh_blk, pv_d, y_out_f32, (uint64_t)M, (uint64_t)FF, (uint64_t)K,
                           (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((K / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agd, 9, 1);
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
      int Pgu = (FF <= 2048) ? 8 : 4;
      int Pd  = 4;
      // Gate
      uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahg, 6, 1);
      uint64_t agg[6] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu};
      b70_batch_dispatch(b70, e_gemv[b], (uint32_t)((FF / 64) * Pgu), 1, 1, 1, 1, 1, agg, 6, 1);
      // Up
      uint64_t ahu[6] = {x_f16, Wu.suh, d_xh_blk, 1ULL, (uint64_t)K, 1ULL};
      b70_batch_dispatch(b70, e_had, (uint32_t)(K / 128), 1, 1, 1, 1, 1, ahu, 6, 1);
      uint64_t agu[6] = {d_xh_blk, Wu.trellis, d_part1, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu};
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

    int MB = (M <= 4) ? 4 : ((M <= 8) ? 8 : ((b == 5 && M <= 32) ? 32 : 64));
    int NT = (MB <= 8) ? 2 : 1;
    B70Kernel *dk = (MB == 4) ? e_dpas4[b] : ((MB == 8) ? e_dpas8[b] : ((MB == 32) ? e_dpas32[b] : e_dpas64[b]));
    if (MB == 64 && use_dpas32nt2 && (b == 4 || b == 5) && e_dpas32nt2[b]) {
      MB = 32; NT = 2; dk = e_dpas32nt2[b];
    }
    int Mp = ((M + MB - 1) / MB) * MB;
    int Pgu = (M <= 8) ? ((FF <= 2048) ? 4 : 2) : 1;
    int Pd  = (M <= 8) ? 4 : 1;

    uint64_t ahg[6] = {x_f16, Wg.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
    b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahg, 6, 1);
    uint64_t agg[8] = {d_xh_blk, Wg.trellis, d_part0, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
    b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agg, 8, 1);

    uint64_t ahu[6] = {x_f16, Wu.suh, d_xh_blk, (uint64_t)M, (uint64_t)K, (uint64_t)Mp};
    b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ahu, 6, 1);
    uint64_t agu[8] = {d_xh_blk, Wu.trellis, d_part1, (uint64_t)M, (uint64_t)K, (uint64_t)FF, (uint64_t)Pgu, (uint64_t)Mp};
    b70_batch_dispatch(b70, dk, (uint32_t)(((FF / 16) / NT) * (Mp / MB) * Pgu), 1, 1, 1, 1, 1, agu, 8, 1);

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
    if (M >= 2 && M <= 8 && act_mode == 0 && P == 1 && N <= 512 && K >= 1024 && (K & 31) == 0) {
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
    } else if (M <= 8) {
      int Ps = 16;
      uint64_t p0 = d_part0, p1 = d_part0 + 262144ULL;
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

  void emit_mhc_pre_bf16(const HcSiteVA &hc, uint64_t norm_w,
                         uint64_t dst_pre, uint64_t dst_post, uint64_t dst_comb, uint64_t dst_xn,
                         int c0, int C)
  {
    if (use_fused_mhc && e_mhc_pre) {
      int P = pf_mhc_p;
      uint64_t mix_va = d_mhc_xf16;
      uint64_t sqp_va = d_mhc_xf16 + (2ULL << 20);
      uint64_t af[7] = {pf_streams_bf16, hc.fn_f16, mix_va, sqp_va,
                        (uint64_t)c0, (uint64_t)C, (uint64_t)P};
      uint32_t gx = (uint32_t)(((C + 15) / 16) * P);
      b70_batch_dispatch(b70, e_mhc_pre, gx, 1, 1, 1, 1, 1, af, 7, 1);
      uint64_t ars[6] = {sqp_va, d_mhc_sq, (uint64_t)C, 1ULL, (uint64_t)P, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_f32_red, (uint32_t)((C + 15) / 16), 1, 1, 16, 1, 1, ars, 6, 1);
      uint64_t a2[9] = {mix_va, d_mhc_sq, hc.base, hc.scale,
                        dst_pre, dst_post, dst_comb, (uint64_t)C, (uint64_t)P};
      b70_batch_dispatch(b70, k_mhc_sink, (uint32_t)C, 1, 1, 16, 1, 1, a2, 9, 1);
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
    emit_exl3(x_norm_f16, Kda.qkv_proj, d_qkv_raw, false, M, 0, 0, d_qkv_conv, 96ULL << 20, pv_qkv);
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_kda_qkv += now_ms() - tp0; tp0 = now_ms(); b70_batch_begin(b70); }
    if (on_split && on_split(split_ud) != 0) return;
    uint64_t fa_va = d_kda_ab;
    uint64_t ga_va = d_kda_ab + (uint64_t)C_CHUNK * 128ULL * 4ULL;
    uint64_t br_va = d_kda_ab + (uint64_t)C_CHUNK * 256ULL * 4ULL;
    uint64_t bt_va = d_kda_ab + (uint64_t)C_CHUNK * 384ULL * 4ULL;

    // Issue independent f_a || g_a || b_proj concurrently (only 1 flush before f_b || g_b)!
    if (M <= 8) {
      int Ps = (M == 1) ? 32 : 16;
      uint64_t p0 = d_part0, p1 = d_part0 + 262144ULL, p2 = d_part0 + 524288ULL;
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
      emit_f16_gemm(Kda.f_b, fa_va, d_kda_fg, M, 128, 8192, 1, 0, 1.0f, 1, 0);
      emit_f16_gemm(Kda.g_b, ga_va, d_kda_g,  M, 128, 8192, 1, 0, 1.0f, 1, 1);
    } else {
      // Sprint 10C: Output f_a & g_a directly as FP16 (EsimdF16Gemm2D64x16OutF16) so f_b & g_b use fast 2D-LSC FP16!
      uint64_t afa[6] = {Kda.f_a, x_norm_f16, fa_va, (uint64_t)M, (uint64_t)H_DIM, 128ULL};
      uint64_t aga[6] = {Kda.g_a, x_norm_f16, ga_va, (uint64_t)M, (uint64_t)H_DIM, 128ULL};
      uint32_t g_fg = (uint32_t)((128 / 16) * ((M + 63) / 64));
      b70_batch_dispatch(b70, e_f16_64_out16, g_fg, 1, 1, 1, 1, 1, afa, 6, 0);
      b70_batch_dispatch(b70, e_f16_64_out16, g_fg, 1, 1, 1, 1, 1, aga, 6, 0);
      emit_f16_gemm(Kda.b_proj, x_norm_f16, br_va,    M, H_DIM, 64,   0, 0, 1.0f, 1, 1);
      emit_f16_gemm(Kda.f_b,    fa_va,      d_kda_fg, M, 128,   8192, 0, 0, 1.0f, 1, 0);
      emit_f16_gemm(Kda.g_b,    ga_va,      d_kda_g,  M, 128,   8192, 0, 0, 1.0f, 1, 1);
    }

    if (save_replay && Kda.replay_qkv) {
      uint64_t nq = ((uint64_t)M * 24576ULL * 4ULL) / 16ULL;
      uint64_t ac[3] = {d_qkv_raw, Kda.replay_qkv, nq};
      b70_batch_dispatch(b70, k_copy, (uint32_t)((nq + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 0);
    }

    if (is_prefill) {
      // Sprint 10C: Fused parallel conv1d + SiLU + Q/K L2-norm + SAFE_GATE decay + beta (ZERO intermediate round-trip!)
      uint64_t cs_va = Kda.conv_pool + (uint64_t)pf_slot * (24576ULL * 3ULL * 2ULL);
      uint64_t acng[11] = {d_qkv_raw, Kda.conv1d, cs_va, d_kda_fg, br_va, Kda.A_log, Kda.dt_bias,
                           d_qkv_conv, d_kda_fg, bt_va, (uint64_t)M};
      uint32_t g_cng = (uint32_t)(((M + 7) / 8) * 64);
      b70_batch_dispatch(b70, k_kda_cng_pf, g_cng, 1, 1, 16, 1, 1, acng, 11, 1);
      uint64_t asv[3] = {d_qkv_raw, cs_va, (uint64_t)M};
      b70_batch_dispatch(b70, k_kda_csave_pf, 24576 / 16, 1, 1, 16, 1, 1, asv, 3, 1);
    } else {
      uint64_t ac[6] = {d_qkv_raw, Kda.conv1d, Kda.conv_pool, slot_ids_va, d_qkv_conv, (uint64_t)M};
      b70_batch_dispatch(b70, k_kda_conv_m, 24576 / 16, 1, 1, 16, 1, 1, ac, 6, 1);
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
        else                           b70_batch_dispatch(b70, e_kda_pf,  64 * 32, 1, 1, 1, 1, 1, ad, 6, 1);
      }
    } else {
      uint64_t ad[7] = {d_qkv_conv, d_kda_fg, bt_va, Kda.S_pool, slot_ids_va, d_kda_out, (uint64_t)M};
      b70_batch_dispatch(b70, k_kda_dec, 64 * 8, 1, 1, 16, 1, 1, ad, 7, 1);
    }

    uint64_t ao[5] = {d_kda_out, d_kda_g, Kda.o_norm, d_kda_of16, (uint64_t)M};
    b70_batch_dispatch(b70, k_kda_onorm, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ao, 5, 1);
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
                     bool save_replay = false, uint64_t pv_base = 0)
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

    // 1. Q_a -> RMSNorm -> Q_b -> Absorb Q_abs = Q_b @ W_uk_T (d_kda_fg 64 MiB is free before step 5!)
    double tdp0 = prof_sub_active ? now_ms() : 0.0;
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

    // 4. Check if any query needs sparse DSA (> 512 complete pools, i.e., pos + 1 >= 2052)
    bool need_sparse = false;
    if (is_prefill) {
      need_sparse = (((pf_pos_start + M) >> 2) > 512);
    } else {
      for (int m = 0; m < M; ++m) if (((pos_ids_h[m] + 1) >> 2) > 512) need_sparse = true;
    }

    if (need_sparse) {
      // wq_b [1536 -> 4096] -> dsa_idx_q_fwht -> d_dsa_idx_q [M, 32, 128] FP16
      emit_exl3(d_dsa_qlora_f16, D.wq_b, d_y_tmp, false, M, 0, 0, d_kda_fg, 64ULL << 20, pv_wqb);
      uint64_t aiq[3] = {d_y_tmp, d_dsa_idx_q, (uint64_t)M};
      b70_batch_dispatch(b70, k_idx_q, (uint32_t)(M * 32), 1, 1, 16, 1, 1, aiq, 3, 1);
      // weights_proj [32, 4096] * (32^-0.5 * 128^-0.5 = 1/64 = 0.015625f)
      emit_f16_gemm(D.weights_proj, x_norm_f16, d_dsa_idx_w, M, H_DIM, 32, 0, 0, 0.015625f, 1);
    }
    if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_qkv += now_ms() - tdp0; tdp0 = now_ms(); b70_batch_begin(b70); }
    if (is_prefill && on_split && on_split(split_ud) != 0) return;

    // 5. MLA Attention (Absorbed Flash-MLA XMX DPAS Q8_0, 64 heads!)
    if (is_prefill) {
      uint64_t kv_base_va = D.kv_cache + (uint64_t)pf_kv_base * 512ULL;
      uint64_t sc_base_va = D.kv_sc    + (uint64_t)pf_kv_base * 16ULL * 2ULL;
      uint64_t kp_base_va = D.k_pool   + (uint64_t)(pf_kv_base / 4) * 128ULL * 2ULL;
      // Run DSA indexer score + top-512 selection in 512-token groups (4x GPU occupancy for top512_sel!)
      // using contiguous 64 MiB d_kda_fg (512 * 32768 * 4 B = 64 MiB), then reuse d_kda_fg for mla_p_f16 in 128-token slices!
      constexpr int MLA_IDX_S = 512;
      for (int g0 = 0; g0 < M; g0 += MLA_IDX_S) {
        int gs = std::min(MLA_IDX_S, M - g0);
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
            b70_batch_dispatch(b70, e_idx_sc32, gx, 1, 1, 1, 1, 1, ais, 8, 1);
          } else {
            uint32_t gx = (uint32_t)(((g_max_pools + 15) / 16) * ((gs + 15) / 16));
            b70_batch_dispatch(b70, e_idx_sc, gx, 1, 1, 1, 1, 1, ais, 8, 1);
          }
          uint64_t atop[7] = {d_kda_fg, qpg_va, d_dsa_sel_idx, d_dsa_nsel,
                              (uint64_t)gs, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_idx_top512, (uint32_t)gs, 1, 1, 16, 1, 1, atop, 7, 1);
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
          uint64_t ams[11] = {q_sl, kv_base_va, sc_base_va, sel_va, ns_va, mla_scores,
                              (uint64_t)ms, (uint64_t)max_sel, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
          b70_batch_dispatch(b70, e_mla_sc_q8, (uint32_t)(((max_sel + 15) / 16) * ms), 1, 1, 1, 1, 1, ams, 11, 1);
          uint64_t asm_[5] = {mla_scores, ns_va, mla_p_f16, (uint64_t)ms, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_mla_sm, (uint32_t)(ms * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
          uint64_t amv[10] = {mla_p_f16, kv_base_va, sc_base_va, sel_va, ns_va, o_sl,
                              (uint64_t)ms, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
          b70_batch_dispatch(b70, (use_mla_val32 && e_mla_val_q8_32) ? e_mla_val_q8_32 : e_mla_val_q8,
                             (uint32_t)(32 * ms), 1, 1, 1, 1, 1, amv, 10, 1);
        }
        if (prof_sub_active) { b70_batch_submit(b70, 60.0); pa_dsa_mla += now_ms() - tdp0; tdp0 = now_ms(); b70_batch_begin(b70); }
        if (g0 == 0 && on_split && on_split(split_ud) != 0) return;
      }
    } else {
      // Decode / multi-slot / MTP verify (M <= 8): handle per-row kv_base cleanly!
      int m0 = 0;
      while (m0 < M) {
        int kb = kv_bases_h[m0];
        int m1 = m0 + 1;
        while (m1 < M && kv_bases_h[m1] == kb) ++m1;
        int ms = m1 - m0;
        int max_pos = 0;
        int qpos[8], nsel[8];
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
          b70_batch_dispatch(b70, e_idx_sc, (uint32_t)((max_pools + 15) / 16), 1, 1, 1, 1, 1, ais, 8, 1);
          uint64_t atop[7] = {d_dsa_idx_scores, qp_va, d_dsa_sel_idx, d_dsa_nsel,
                              (uint64_t)ms, (uint64_t)sc_stride, (uint64_t)SEL_STRIDE};
          b70_batch_dispatch(b70, k_idx_top512, (uint32_t)ms, 1, 1, 16, 1, 1, atop, 7, 1);
        }
        uint64_t q_sl = q_abs_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
        uint64_t o_sl = o_lat_f16 + (uint64_t)m0 * (64ULL * 512ULL * 2ULL);
        int is_dense = slice_sparse ? 0 : 1;
        uint64_t ams[11] = {q_sl, kv_base_va, sc_base_va, d_dsa_sel_idx, ns_va, mla_scores,
                            (uint64_t)ms, (uint64_t)max_sel, (uint64_t)SEL_STRIDE, (uint64_t)SEL_STRIDE, (uint64_t)is_dense};
        b70_batch_dispatch(b70, e_mla_sc_q8, (uint32_t)(((max_sel + 15) / 16) * ms), 1, 1, 1, 1, 1, ams, 11, 1);
        uint64_t asm_[5] = {mla_scores, ns_va, mla_p_f16, (uint64_t)ms, (uint64_t)SEL_STRIDE};
        b70_batch_dispatch(b70, k_mla_sm, (uint32_t)(ms * 64), 1, 1, 16, 1, 1, asm_, 5, 1);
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
      b70_batch_dispatch(b70, e_mla_hd, gx, 1, 1, 1, 1, 1, ao, 6, 1);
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
    int Pgu = (MB == 4) ? 4 : 1;
    int Pd  = (MB == 4) ? 4 : 1;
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
    uint32_t gu_strips = (MB == 4) ? 64u : 128u; // MB=4 uses NT=2 (2048/32=64); MB=16/64 use NT=1 (2048/16=128)
    uint32_t dn_strips = (MB == 4) ? 128u : 256u; // MB=4 uses NT=2 (4096/32=128); MB=16/64 use NT=1 (4096/16=256)

    uint64_t agu[7] = {d_moe_xh_gu, tr_pool, va_sl, va_cn, d_moe_part_gu, (uint64_t)n_grps, (uint64_t)Pgu};
    b70_batch_dispatch(b70, k_gu, (uint32_t)(gu_strips * 2u * (uint32_t)n_grps * (uint32_t)Pgu), 1, 1, 1, 1, 1, agu, 7, 1);

    uint64_t asw[8] = {d_moe_part_gu, sc_pool, va_sl, va_cn, d_moe_xh_d, (uint64_t)n_grps, (uint64_t)Pgu, (uint64_t)MB};
    b70_batch_dispatch(b70, k_grp_sw, (uint32_t)(n_grps * 16), 1, 1, 16, 1, 1, asw, 8, 1);

    uint64_t adn[7] = {d_moe_xh_d, tr_pool, va_sl, va_cn, d_moe_part_d, (uint64_t)n_grps, (uint64_t)Pd};
    b70_batch_dispatch(b70, k_dn, (uint32_t)(dn_strips * (uint32_t)n_grps * (uint32_t)Pd), 1, 1, 1, 1, 1, adn, 7, 1);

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
      bool async_mode, uint32_t &wait_bcs_seq, bool &batch_open, int &in_chunks)
  {
    const int R = (int)prs.size();
    if (R <= 0) return 0;
    constexpr int B_MAX = 2048;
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
    const uint64_t gsvh = sc_base + 10240ULL * 2ULL;
    const uint64_t usvh = sc_base + 16384ULL * 2ULL;
    const uint64_t dsuh = sc_base + 0ULL;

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
      in_chunks = 0;
      if (async_mode) return (b70_batch_submit_async(b70) == 0) ? 0 : -1;
      return (b70_batch_submit(b70, 60.0) >= 0) ? 0 : -1;
    };

    // 1. Dequant gate, up, down ONCE into L2-hot VNNI FP16!
    ensure_open();
    {
      uint64_t adg[6] = {tr_g, W_g_va, (uint64_t)H_DIM, (uint64_t)FF_MOE, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((FF_MOE / 16) * (H_DIM / 64)), 1, 1, 1, 1, 1, adg, 6, 0);
      uint64_t adu[6] = {tr_u, W_u_va, (uint64_t)H_DIM, (uint64_t)FF_MOE, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((FF_MOE / 16) * (H_DIM / 64)), 1, 1, 1, 1, 1, adu, 6, 0);
      uint64_t add[6] = {tr_d, W_d_va, (uint64_t)FF_MOE, (uint64_t)H_DIM, 0ULL, (uint64_t)(H_DIM / 16)};
      b70_batch_dispatch(b70, e_deq_vnni[3], (uint32_t)((H_DIM / 16) * (FF_MOE / 64)), 1, 1, 1, 1, 1, add, 6, 1);
    }

    // 2. Process all R tokens in B_MAX=2048 chunks reusing the 3 dequanted matrices!
    int rows_buf[B_MAX];
    float ws_buf[B_MAX];
    for (int off = 0; off < R; off += B_MAX) {
      int B = std::min(B_MAX, R - off);
      int Mp = ((B + 31) / 32) * 32;
      for (int i = 0; i < B; ++i) {
        rows_buf[i] = (int)prs[(size_t)(off + i)].first;
        ws_buf[i]   = prs[(size_t)(off + i)].second;
      }
      ensure_open();
      uint64_t va_rw = b70_batch_reserve_ind(b70, rows_buf, (size_t)B * 4ULL);
      uint64_t va_ws = b70_batch_reserve_ind(b70, ws_buf,   (size_t)B * 4ULL);
      // Gather + Dual Hadamard (Gate & Up)
      uint64_t ah[8] = {x_in_f16, sc_pool, va_rw, xh_g_va, xh_u_va, (uint64_t)bsl, (uint64_t)B, (uint64_t)Mp};
      b70_batch_dispatch(b70, k_vnni_had, (uint32_t)(Mp * 32), 1, 1, 16, 1, 1, ah, 8, 1);
      // Pure XMX 32x32 Gate & Up GEMM (dispatched back-to-back, zero dep between gate & up!)
      uint64_t agg[9] = {xh_g_va, W_g_va, d_part0, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE,
                         (uint64_t)Mp, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF_MOE / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agg, 9, 0);
      uint64_t agu[9] = {xh_u_va, W_u_va, d_part1, (uint64_t)B, (uint64_t)H_DIM, (uint64_t)FF_MOE,
                         (uint64_t)Mp, 0ULL, (uint64_t)(FF_MOE / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((FF_MOE / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agu, 9, 1);
      // Clamped SwiGLU(10.0) + Down Hadamard -> xh_d_va[128, Mp, 16] (grid uses Mp so tail rows zero-padded!)
      uint64_t asw[11] = {d_part0, d_part1, gsvh, usvh, dsuh, xh_d_va,
                          (uint64_t)B, (uint64_t)FF_MOE, 1ULL, (uint64_t)Mp, 1ULL};
      b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF_MOE / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
      // Pure XMX 32x32 Down GEMM -> d_part0[B, 4096]
      uint64_t agd[9] = {xh_d_va, W_d_va, d_part0, (uint64_t)B, (uint64_t)FF_MOE, (uint64_t)H_DIM,
                         (uint64_t)Mp, 0ULL, (uint64_t)(H_DIM / 16)};
      b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((H_DIM / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agd, 9, 1);
      // FWHT128 + dsvh + Direct Weighted Scatter-Add (+= y_out_acc[rows[m]])!
      uint64_t aac[7] = {d_part0, sc_pool, va_rw, va_ws, y_out_acc, (uint64_t)bsl, (uint64_t)B};
      b70_batch_dispatch(b70, k_vnni_acc, (uint32_t)(B * 32), 1, 1, 16, 1, 1, aac, 7, 1);

      if (++in_chunks >= 8) { if (flush_now() != 0) return -1; }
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
        b70_batch_dispatch(b70, e_gemm_vnni_dir, g_gu, 1, 1, 1, 1, 1, agg, 6, 0);
        b70_batch_dispatch(b70, e_gemm_vnni_dir, g_gu, 1, 1, 1, 1, 1, agu, 6, 1);
        uint64_t asw[11] = {d_part0, d_part1, Wg.svh, Wu.svh, Wd.suh, xh_g_va,
                            (uint64_t)B, (uint64_t)FF, 1ULL, (uint64_t)Mp, 1ULL};
        b70_batch_dispatch(b70, k_swiglu_hadd, (uint32_t)(Mp * (FF / 128)), 1, 1, 16, 1, 1, asw, 11, 1);
        uint64_t agd[9] = {xh_g_va, W_d_va, ya_c, (uint64_t)B, (uint64_t)FF, (uint64_t)K,
                           (uint64_t)Mp, 0ULL, (uint64_t)(K / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((K / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agd, 9, 1);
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
      b70_active_end  = total_b70_slots;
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
    uint64_t tot = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9;
    int n_lent = (int)((tot + TR_SLOT_BYTES - 1ULL) / TR_SLOT_BYTES);
    if (n_lent > n_b70_experts) {
      fprintf(stderr, "glm53: elastic prefill T=%d needs %d slots > %d B70 slots!\n", T, n_lent, n_b70_experts);
      exit(1);
    }
    int lend_start = total_b70_slots - n_lent;
    for (int s = lend_start; s < total_b70_slots; ++s) {
      int g = b70_slot_gid[(size_t)s];
      if (g >= 0) {
        exp_b70_slot[(size_t)g] = -1;
        b70_slot_gid[(size_t)s] = -1;
        b70_slot_ref[(size_t)s] = 0;
      }
    }
    if (promo.gid >= 0) promo.gid = -1;
    pending_b70_restore.clear();
    pending_b70_restore_pos = 0;
    b70_active_end = lend_start;
    pf_lent_start  = lend_start;
    if (b70_clock_hand < b70_core_end || b70_clock_hand >= b70_active_end) {
      b70_clock_hand = std::max(b70_core_end, b70_active_end - 1);
    }

    uint64_t base = b70_tr_pool + (uint64_t)lend_start * TR_SLOT_BYTES;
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
    fprintf(stderr, "glm53: elastic prefill T=%d lent %d tail B70 slots (%.2f GiB), keeping %d hot B70 experts%s\n",
            T, n_lent, (double)n_lent * TR_SLOT_BYTES / (1024.0*1024.0*1024.0), b70_active_end - N_STAGE_B70,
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
          memcpy(sc_buf.data() + (i0 + j) * 18432ULL, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
          uint8_t *dst = nvme_ring + (size_t)(half_idx * HALF + (int)j) * TR_SLOT_BYTES;
          int rsl = lru.contains(gid);
          if (rsl >= 0) {
            memcpy(dst, lru.arena + (size_t)rsl * TR_SLOT_BYTES, TR_SLOT_BYTES);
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
        if (b70_has_bcs(b70)) {
          size_t j = 0;
          while (j < wn) {
            size_t j1 = j + 1;
            while (j1 < wn && batch[i0 + j1].first == batch[i0 + j1 - 1].first + 1) ++j1;
            int bsl0 = batch[i0 + j].first;
            b70_bcs_h2d_nowait(b70, b70_tr_pool + (uint64_t)bsl0 * TR_SLOT_BYTES,
                               nvme_ring + (size_t)(cur * HALF + (int)j) * TR_SLOT_BYTES,
                               (j1 - j) * TR_SLOT_BYTES, 0, 1, nullptr);
            j = j1;
          }
        } else {
          for (size_t j = 0; j < wn; ++j) {
            int bsl = batch[i0 + j].first;
            b70_h2d_fast_nowait(b70, b70_tr_pool + (uint64_t)bsl * TR_SLOT_BYTES,
                                nvme_ring + (size_t)(cur * HALF + (int)j) * TR_SLOT_BYTES, TR_SLOT_BYTES);
          }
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
    pf_streams_bf16 = pf_small_streams_bf16;
    pf_x_norm       = pf_small_x_norm;
    pf_y_acc        = pf_small_y_acc;
    pf_q4           = pf_small_q4;
    pf_top_id       = pf_small_top_id;
    pf_top_w        = pf_small_top_w;
    pf_mhc_pre      = pf_small_mhc_pre;
    pf_mhc_post     = pf_small_mhc_post;
    pf_mhc_comb     = pf_small_mhc_comb;
    b70_active_end  = total_b70_slots;

    int ls = pf_lent_start;
    pf_lent_start = -1;
    if (ls >= N_STAGE_B70 && ls < total_b70_slots && nvme_ring && !prior.empty()) {
      std::vector<std::pair<int, int>> todo; // (bsl, gid)
      todo.reserve((size_t)(total_b70_slots - ls));
      int p_cursor = ls - N_STAGE_B70;
      for (int s = ls; s < total_b70_slots; ++s) {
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
  // Decode / Multi-Slot / Spec-Verify Forward Pass (M = 1..8 tokens!)
  // =========================================================================
  int step_batch(int M, const int *slot_ids, const int *pos_ids, const int *kv_bases,
                 const int *token_ids, bool compute_logits,
                 Top32Pkt *top32_out, float *logits_out,
                 bool save_replay = false, bool save_h_for_mtp = false)
  {
    if (M < 1 || M > 8) return -1;
    double t_all = now_ms();

    // 1. Read M token embeddings [M, 4096] BF16 from cached emb_fd -> H2D nowait to d_emb_in -> init 4 streams FP32
    std::vector<uint16_t> emb_host((size_t)M * H_DIM);
    for (int m = 0; m < M; ++m) {
      int tid = std::clamp(token_ids[m], 0, VOCAB - 1);
      read_file_exact(emb_fd, emb_host.data() + (size_t)m * H_DIM,
                      H_DIM * 2ULL, emb_loc.offset + (uint64_t)tid * H_DIM * 2ULL);
    }
    b70_h2d_fast_nowait(b70, d_emb_in, emb_host.data(), emb_host.size() * 2);

    // Check if all M rows target Slot 0 -> unlocks Pre-Recorded static Dense & KDA VRAM batches (M=1..8)!
    bool all_slot0 = (M <= 8);
    for (int m = 0; m < M; ++m) if (slot_ids[m] != 0) all_slot0 = false;
    const int sr_i = save_replay ? 1 : 0;

    // 2. Layers 0..2 (Dense: 100% resident on B70 -> pre-recorded static batch on Slot 0!)
    bool batch_open = false;
    uint64_t sl_va = 0, ps_va = 0;
    if (all_slot0 && use_rec_kda) {
      B70Recorded &rd = rec_dense[M][sr_i];
      if (!rd.bb_va) {
        int s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        b70_batch_begin_record(b70);
        uint64_t ai[3] = {d_emb_in, d_streams_f32, (uint64_t)M};
        b70_batch_dispatch(b70, k_init_f32, (uint32_t)(M * 256), 1, 1, 16, 1, 1, ai, 3, 1);
        uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
        for (int l = 0; l < N_DENSE_L; ++l) {
          const LayerVA &L = layers[l];
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_attn.base, L.hc_attn.scale, L.input_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
          uint64_t ap[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap, 7, 1);
          uint64_t a3[4] = {d_streams_f32, L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a3, 4, 1);
          uint64_t a4[9] = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a4, 9, 1);
          emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap, 7, 1);
        }
        rd = b70_batch_end_record(b70, 0);
      }
      if (b70_submit_recorded_async(b70, &rd) != 0) return -1;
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
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_attn.base, L.hc_attn.scale, L.input_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
        }
        emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, (M == 1) ? slot_ids[0] : -1, sl_va, save_replay);
        {
          uint64_t ap[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap, 7, 1);
        }
        {
          uint64_t a1[4] = {d_streams_f32, L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
        }
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, M);
        {
          uint64_t ap[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap, 7, 1);
        }
      }
    }

    // 3. Layers 3..44 (MoE: 4-way overlap B70 || Metal || 16-thr NVMe || Surgical Prefetch || Hidden CLOCK Promo!)
    const size_t pack_bytes = (size_t)M * 8288ULL; // [top_id(M*32) | top_w(M*32) | next_id(M*32) | x_norm(M*8192)]
    std::vector<uint8_t>  pack_buf(pack_bytes);
    std::vector<uint16_t> x_host((size_t)M * H_DIM);
    std::vector<int32_t>  top_id_h((size_t)M * TOPK);
    std::vector<float>    top_w_h((size_t)M * TOPK);
    std::vector<int32_t>  next_id_h((size_t)M * TOPK);
    std::vector<float>    y_cold_h((size_t)M * H_DIM);
    std::vector<float>    y_miss_h((size_t)M * H_DIM);
    std::vector<int>      pf_gids;
    bool pf_running = false;
    bool need_prev_post = false;
    bool prev_has_cold = false;

    for (int l = N_DENSE_L; l < N_LAYERS; ++l) {
      const LayerVA &L = layers[l];
      const bool has_next_pf = (layer_prefetch && pf_ahead_max > 0 && (l + 1 < N_LAYERS));
      double ta0 = now_ms();

      if (all_slot0 && use_rec_kda && !L.is_dsa && !batch_open && need_prev_post) {
        // FAST PATH: Pre-recorded VRAM batch (fuses prev layer's k_mhc_post_f32 + Layer l KDA Batch A + pack_a + CQ!)
        // ZERO BB/IND USB upload, ZERO copy_u4 — ONE single 6-poke + 0xF2 USB submit!
        int hc_i = prev_has_cold ? 1 : 0;
        int pf_i = has_next_pf ? 1 : 0;
        B70Recorded &rk = rec_kda_a[l][M][sr_i][hc_i][pf_i];
        if (!rk.bb_va) {
          int s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          b70_batch_begin_record(b70);
          uint64_t rsl = b70_batch_reserve_ind(b70, s0, (size_t)M * 4);
          uint64_t yc_va = (M <= 8) ? b70_sram_va(1) : d_y_cold;
          uint64_t ap0[7] = {d_streams_f32, d_y_shared, yc_va, d_mhc_post, d_mhc_comb, (uint64_t)M, (uint64_t)hc_i};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_attn.base, L.hc_attn.scale, L.input_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, 0, rsl, save_replay);
          uint64_t ap1[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap1, 7, 1);
          uint64_t a3[4] = {d_streams_f32, L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a3, 4, 1);
          uint64_t a4[9] = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a4, 9, 1);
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
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, 1);
          rk = b70_batch_end_record(b70, 1);
        }
        need_prev_post = false;
        if (b70_submit_recorded_and_d2h(b70, &rk, pack_buf.data(), pack_bytes, 15.0) < 0) {
          if (pf_running) nvme_pool.wait_async();
          return -1;
        }
        stats.ms_b70_attn += now_ms() - ta0;
      } else {
        if (!batch_open) {
          b70_batch_begin(b70);
          sl_va = b70_batch_reserve_ind(b70, slot_ids, (size_t)M * 4);
          ps_va = b70_batch_reserve_ind(b70, pos_ids,  (size_t)M * 4);
          batch_open = true;
        }
        if (need_prev_post) {
          uint64_t ap0[7] = {d_streams_f32, d_y_shared, d_y_cold, d_mhc_post, d_mhc_comb,
                             (uint64_t)M, prev_has_cold ? 1ULL : 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap0, 7, 1);
          need_prev_post = false;
        }

        // 3a. Attention sublayer + mHC FFN pre + Router + Shared Expert + optional L+1 Router + Pack-to-SRAM!
        {
          uint64_t a1[4] = {d_streams_f32, L.hc_attn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_attn.base, L.hc_attn.scale, L.input_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
        }
        if (!L.is_dsa) {
          emit_kda_attn(L, d_x_norm, d_y_tmp, M, false, (M == 1) ? slot_ids[0] : -1, sl_va, save_replay);
        } else {
          emit_dsa_attn(L.dsa, d_x_norm, d_y_tmp, M, false, 0, 0, 0,
                        slot_ids, pos_ids, kv_bases, sl_va, ps_va, nullptr, nullptr, save_replay);
        }
        {
          uint64_t ap[7] = {d_streams_f32, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, k_mhc_post_f32, (uint32_t)(M * 64), 1, 1, 16, 1, 1, ap, 7, 1);
        }
        {
          uint64_t a1[4] = {d_streams_f32, L.hc_ffn.fn_f16, d_mhc_part, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_part, 128, (uint32_t)M, 1, 16, 1, 1, a1, 4, 1);
          uint64_t a2[9] = {d_streams_f32, d_mhc_part, L.hc_ffn.base, L.hc_ffn.scale, L.post_ln,
                            d_mhc_post, d_mhc_comb, d_x_norm, (uint64_t)M};
          b70_batch_dispatch(b70, k_mhc_pre_fin, (uint32_t)M, 1, 1, 16, 1, 1, a2, 9, 1);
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
          b70_batch_dispatch(b70, k_pack_a, gx_pk, 1, 1, 16, 1, 1, apk, 7, 1);
        }
        if (b70_batch_submit_and_d2h(b70, pack_buf.data(), pack_bytes, 15.0) < 0) {
          if (pf_running) nvme_pool.wait_async();
          return -1;
        }
        batch_open = false;
        stats.ms_b70_attn += now_ms() - ta0;
      }

      // Unpack packed Batch-A D2H payload (zero extra USB calls!)
      const size_t b_id = (size_t)M * TOPK * 4ULL;
      const size_t b_w  = (size_t)M * TOPK * 4ULL;
      const size_t b_nx = (size_t)M * TOPK * 4ULL;
      memcpy(top_id_h.data(),  pack_buf.data(),               b_id);
      memcpy(top_w_h.data(),   pack_buf.data() + b_id,        b_w);
      memcpy(next_id_h.data(), pack_buf.data() + b_id + b_w,  b_nx);
      memcpy(x_host.data(),    pack_buf.data() + b_id + b_w + b_nx, (size_t)M * H_DIM * 2ULL);

      // Join Layer-Ahead Prefetch from layer l-1 (already mostly/fully completed during Layer l Batch A!)
      if (pf_running) {
        double tn_pf = now_ms();
        nvme_pool.wait_async();
        stats.ms_nvme += now_ms() - tn_pf;
        pf_running = false;
      }

      // Partition M*8 picks into: B70 hot | RAM hits | NVMe misses
      struct Pick { int gid, b70_sl, ram_sl, row; float w; };
      std::vector<Pick> b70_picks, ram_picks, miss_picks;
      std::vector<int> prot_slots;
      if (promo.gid >= 0 && promo.ram_slot >= 0) prot_slots.push_back(promo.ram_slot);
      const int base_gid = L.moe_idx * N_EXPERT;
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < TOPK; ++k) {
          int e   = top_id_h[(size_t)m * TOPK + k];
          float w = top_w_h[(size_t)m * TOPK + k];
          int gid = base_gid + e;
          router_tot_counts[(size_t)gid]++;
          int bsl = exp_b70_slot[(size_t)gid];
          if (bsl >= 0) {
            if (b70_slot_ref[(size_t)bsl] < 3) b70_slot_ref[(size_t)bsl]++;
            b70_picks.push_back({gid, bsl, -1, m, w});
            stats.b70_hits++;
          } else {
            int rsl = lru.contains(gid);
            if (rsl >= 0) {
              bool dummy = true;
              lru.lookup_or_evict(gid, dummy, prot_slots);
              prot_slots.push_back(rsl);
              ram_picks.push_back({gid, -1, rsl, m, w});
              stats.ram_hits++;
            } else {
              miss_picks.push_back({gid, -1, -1, m, w});
              stats.nvme_misses++;
            }
          }
        }
      }

      // Anti-Thrashing SLRU admission for NVMe misses: 1-shot tail speculative misses (row >= 2, cnt == 1)
      // go to LRU tail (prob_depth = 0) so rejected draft tokens NEVER evict hot RAM experts!
      std::unordered_map<int, std::pair<int, int>> miss_info; // gid -> (min_row, count)
      for (const auto &pk : miss_picks) {
        auto it = miss_info.find(pk.gid);
        if (it == miss_info.end()) miss_info[pk.gid] = {pk.row, 1};
        else { it->second.first = std::min(it->second.first, pk.row); it->second.second++; }
      }
      std::unordered_map<int, int> miss_gid_to_slot;
      std::vector<std::pair<int, int>> miss_loads;   // (gid, metal_slot) needing real NVMe read
      std::vector<std::pair<int, int>> pf_copies;    // (pf_ring_idx, metal_slot) instant 0.13 ms RAM memcpy!
      int next_spec_scr = PF_DEC_RING_SLOTS;         // nvme_ring[16..63] = 48 zero-pollution scratch slots (Metal chunk 7!)
      auto slot_tr_ptr = [&](int msl) -> uint8_t * {
        return (msl >= 7 * 256)
            ? (nvme_ring + (size_t)(msl - 7 * 256) * TR_SLOT_BYTES)
            : (lru.arena + (size_t)msl * TR_SLOT_BYTES);
      };
      for (auto &pk : miss_picks) {
        auto it = miss_gid_to_slot.find(pk.gid);
        if (it == miss_gid_to_slot.end()) {
          auto mi = miss_info[pk.gid];
          int sl = -1;
          bool is_spec_1off = (spec_scratch && save_replay && M > 1 && mi.first >= 1 && mi.second == 1);
          bool is_ubc_nodup = (ubc_no_dup && decode_cache && exp_in_ubc_tier[(size_t)pk.gid] && ghost_hits[(size_t)pk.gid] < 2 && mi.second == 1);
          bool is_ghost_1st = (ghost_admit && ghost_hits[(size_t)pk.gid] == 0 && mi.second == 1);
          if ((is_spec_1off || is_ubc_nodup || is_ghost_1st) && next_spec_scr < NVME_RING_SLOTS) {
            // Zero-pollution chunk-7 scratch slot (ZERO RamLruK3 evictions, ZERO slot_hits decay!)
            sl = 7 * 256 + next_spec_scr++;
            if ((ghost_admit || ubc_no_dup) && !is_spec_1off && ghost_hits[(size_t)pk.gid] < 255) {
              ghost_hits[(size_t)pk.gid]++;
            }
          } else {
            int prob_d = (M > 1 && mi.first >= 2 && mi.second == 1) ? 0 : -1;
            // Sprint 16B: Admit to RamLruK3 with init_h=0 so newly-admitted experts earn >=promo_min_hits
            // real RAM hits before evicting universal B70 prior experts (stops 530-710 promos/req churn!)
            uint16_t init_h = 0;
            bool hit = false;
            sl = lru.lookup_or_evict(pk.gid, hit, prot_slots, init_h, prob_d);
            prot_slots.push_back(sl);
            if (ghost_admit && ghost_hits[(size_t)pk.gid] < 255) ghost_hits[(size_t)pk.gid]++;
          }
          miss_gid_to_slot[pk.gid] = sl;
          pk.ram_sl = sl;
          int pfi = -1;
          for (int i = 0; i < PF_DEC_RING_SLOTS; ++i) if (pf_ring_gid[i] == pk.gid) { pfi = i; break; }
          if (pfi >= 0) {
            pf_copies.push_back({pfi, sl});
            pf_ring_gid[pfi] = -1; // consumed
            stats.pf_hits++;
          } else {
            miss_loads.push_back({pk.gid, sl});
          }
        } else {
          pk.ram_sl = it->second;
        }
      }

      // OVERLAP 1: Launch M4 Metal async on RAM-hits IMMEDIATELY!
      double tm0 = now_ms();
      bool ram_submitted = !ram_picks.empty();
      if (ram_submitted) {
        std::vector<uint32_t> sls, exs, rws; std::vector<float> ws;
        for (const auto &pk : ram_picks) {
          sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid);
          rws.push_back((uint32_t)pk.row);    ws.push_back(pk.w);
        }
        exl3m_k3_submit_async(metal, x_host.data(), M, (int)ram_picks.size(),
                              sls.data(), exs.data(), rws.data(), ws.data());
      }

      // OVERLAP 2: Submit Shared Expert + B70 Hot Experts ASYNC (100% hidden behind NVMe + Metal!)
      {
        b70_batch_begin(b70);
        emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_shared, M);
        if (!b70_picks.empty()) {
          if (M == 1) {
            int ng = (int)b70_picks.size();
            int gsl[16]; float gw[16];
            for (int i = 0; i < ng; ++i) { gsl[i] = b70_picks[i].b70_sl; gw[i] = b70_picks[i].w; }
            uint64_t vs = b70_batch_reserve_ind(b70, gsl, (size_t)ng * 4);
            uint64_t vw = b70_batch_reserve_ind(b70, gw,  (size_t)ng * 4);
            int Pgu = 8, Pd = 4;
            uint64_t a1[5] = {d_x_norm, b70_sc_pool, vs, d_moe_xh_gu, (uint64_t)ng};
            b70_batch_dispatch(b70, k_m1_had, (uint32_t)(ng * 2 * 32), 1, 1, 16, 1, 1, a1, 5, 1);
            uint64_t a2[6] = {d_moe_xh_gu, b70_tr_pool, vs, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu};
            b70_batch_dispatch(b70, e_moe_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 6, 1);
            uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
            b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
            uint64_t a4[6] = {d_moe_xh_d, b70_tr_pool, vs, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd};
            b70_batch_dispatch(b70, e_moe_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 6, 1);
            uint64_t a5[8] = {d_moe_part_d, b70_sc_pool, vs, vw, d_y_shared, d_y_shared, (uint64_t)ng, (uint64_t)Pd};
            b70_batch_dispatch(b70, k_m1_comb, 32, 1, 1, 16, 1, 1, a5, 8, 1);
          } else {
            std::vector<int> g_slot, g_cnt, g_rows; std::vector<float> g_ws;
            for (const auto &pk : b70_picks) {
              int found = -1;
              for (int g = (int)g_slot.size() - 1; g >= 0; --g) {
                if (g_slot[(size_t)g] == pk.b70_sl && g_cnt[(size_t)g] < 4) { found = g; break; }
              }
              if (found < 0) {
                found = (int)g_slot.size();
                g_slot.push_back(pk.b70_sl);
                g_cnt.push_back(0);
                for (int k = 0; k < 4; ++k) { g_rows.push_back(0); g_ws.push_back(0.0f); }
              }
              int t = g_cnt[(size_t)found]++;
              g_rows[(size_t)found * 4 + t] = pk.row;
              g_ws[(size_t)found * 4 + t]   = pk.w;
            }
            for (int g0 = 0; g0 < (int)g_slot.size(); g0 += B70_GRP_BATCH) {
              int ng = std::min(B70_GRP_BATCH, (int)g_slot.size() - g0);
              emit_b70_moe_grp_wave(d_x_norm, d_y_shared, b70_sc_pool, b70_tr_pool, 4, ng,
                                    g_slot.data() + g0, g_cnt.data() + g0,
                                    g_rows.data() + g0 * 4, g_ws.data() + g0 * 4);
            }
          }
        }
        if (b70_batch_submit_async(b70) != 0) return -1;
      }

      // OVERLAP 3: Launch 16-thread F_NOCACHE=1 NVMe reads for unpredicted misses ASYNC!
      // When >= 4 misses, split into 2 waves so Metal computes wave A IN PARALLEL with NVMe reading wave B!
      double tn0 = now_ms();
      const bool split_miss = ((int)miss_loads.size() >= split_miss_min);
      const size_t miss_mid = split_miss ? std::min(miss_loads.size() - 1, (miss_loads.size() * 2 + 1) / 3) : miss_loads.size();
      std::vector<NvmeReq> miss_reqs_a, miss_reqs_b;
      if (!miss_loads.empty()) {
        miss_reqs_a.reserve(miss_mid * 3);
        for (size_t i = 0; i < miss_mid; ++i)
          enqueue_expert_trellis_reqs(miss_loads[i].first, slot_tr_ptr(miss_loads[i].second), true, miss_reqs_a);
        nvme_pool.start_async(miss_reqs_a, dec_nvme_thr);
      }

      // Copy prefetched hits from nvme_ring -> destination slot (~0.13 ms each, overlapped with NVMe + Metal + B70!)
      for (const auto &pc : pf_copies) {
        memcpy(slot_tr_ptr(pc.second),
               nvme_ring + (size_t)pc.first * TR_SLOT_BYTES, TR_SLOT_BYTES);
      }
      pf_gids.clear();

      // OVERLAP 4: Hardware-Concurrent Dynamic Exclusive B70 CLOCK Promotion!
      // Sprint 12B (promo_sync_fix=1): NEVER block between Wave A and Wave B NVMe launch or stall fast UBC-hit layers!
      int evict_ram_gid_after_metal = -1;
      bool promo_bcs_pending = false;
      const size_t min_promo_misses = 2ULL;
      auto run_dyn_promo = [&](bool allow_nowait_bcs) {
        if (!dyn_promo || n_b70_experts <= 0 || miss_loads.size() < min_promo_misses || (M >= 3 && !save_replay)) return;
        if (promo.gid < 0) {
          int empty_bsl = -1;
          for (int s = N_STAGE_B70; s < b70_active_end; ++s) {
            if (b70_slot_gid[(size_t)s] < 0) { empty_bsl = s; break; }
          }
          int min_hits = (empty_bsl >= 0) ? 1 : promo_min_hits;
          int best_gid = -1, best_rsl = -1, best_h = min_hits - 1;
          for (const auto &pk : ram_picks) {
            int h = (int)lru.slot_hits[(size_t)pk.ram_sl];
            if (h > best_h && exp_b70_slot[(size_t)pk.gid] < 0) {
              best_h = h; best_gid = pk.gid; best_rsl = pk.ram_sl;
            }
          }
          if (best_gid >= 0) {
            int target_bsl = empty_bsl;
            if (target_bsl < 0 && b70_active_end > b70_core_end) {
              int span = b70_active_end - b70_core_end;
              if (b70_clock_hand < b70_core_end || b70_clock_hand >= b70_active_end) b70_clock_hand = b70_active_end - 1;
              for (int step = 0; step < span * 4 && target_bsl < 0; ++step) {
                int s = b70_clock_hand;
                b70_clock_hand = (s > b70_core_end) ? (s - 1) : (b70_active_end - 1);
                bool in_use = false;
                for (const auto &bp : b70_picks) if (bp.b70_sl == s) { in_use = true; break; }
                if (in_use) continue;
                if (b70_slot_ref[(size_t)s] == 0) { target_bsl = s; break; }
                b70_slot_ref[(size_t)s]--;
              }
            }
            if (target_bsl >= 0) {
              int old_gid = b70_slot_gid[(size_t)target_bsl];
              if (old_gid >= 0) {
                exp_b70_slot[(size_t)old_gid] = -1;
                b70_slot_gid[(size_t)target_bsl] = -1;
                if (ghost_admit && ghost_hits[(size_t)old_gid] == 0) ghost_hits[(size_t)old_gid] = 1;
              }
              b70_slot_ref[(size_t)target_bsl] = 0;
              if (b70_has_bcs(b70)) {
                b70_bcs_h2d_nowait(b70, b70_sc_pool + (uint64_t)target_bsl * SC_BYTES_PER_EXP,
                                   host_scales + (size_t)best_gid * 18432ULL, SC_BYTES_PER_EXP, 0u, 0, nullptr);
              } else {
                b70_h2d_fast_nowait(b70, b70_sc_pool + (uint64_t)target_bsl * SC_BYTES_PER_EXP,
                                    host_scales + (size_t)best_gid * 18432ULL, SC_BYTES_PER_EXP);
              }
              promo = {best_gid, best_rsl, target_bsl, 0};
            }
          }
        }
        if (promo.gid >= 0) {
          size_t lo_mb = (size_t)std::max(1, promo_chunk_hi_mb / 2);
          size_t budget = (miss_loads.size() >= 4 ? (size_t)promo_chunk_hi_mb : lo_mb) << 20;
          size_t chunk = std::min(TR_SLOT_BYTES - promo.bytes_sent, budget);
          if (b70_has_bcs(b70)) {
            b70_bcs_h2d_nowait(b70,
                               b70_tr_pool + (uint64_t)promo.b70_slot * TR_SLOT_BYTES + promo.bytes_sent,
                               lru.arena   + (size_t)promo.ram_slot   * TR_SLOT_BYTES + promo.bytes_sent,
                               chunk, 0u, 1, nullptr);
            if (allow_nowait_bcs) promo_bcs_pending = true;
            else                  b70_bcs_wait(b70, 15.0);
          } else {
            b70_h2d_fast(b70,
                         b70_tr_pool + (uint64_t)promo.b70_slot * TR_SLOT_BYTES + promo.bytes_sent,
                         lru.arena   + (size_t)promo.ram_slot   * TR_SLOT_BYTES + promo.bytes_sent,
                         chunk);
          }
          promo.bytes_sent += chunk;
          if (promo.bytes_sent >= TR_SLOT_BYTES) {
            exp_b70_slot[(size_t)promo.gid]      = promo.b70_slot;
            b70_slot_gid[(size_t)promo.b70_slot] = promo.gid;
            b70_slot_ref[(size_t)promo.b70_slot] = 3;
            evict_ram_gid_after_metal = promo.gid;
            promo.gid = -1; promo.ram_slot = -1; promo.b70_slot = -1; promo.bytes_sent = 0;
            stats.b70_promos++;
          }
        }
      };

      if (!promo_sync_fix) run_dyn_promo(false);
      else if (!split_miss) run_dyn_promo(true); // Sprint 12F: overlap non-blocking BCS0 DMA directly inside full-QD NVMe batch!

      // Wait for wave A NVMe misses; if split_miss, IMMEDIATELY start wave B NVMe || wave A Metal!
      if (!miss_loads.empty()) nvme_pool.wait_async();
      double t_wa_ms = now_ms() - tn0;
      if (split_miss) {
        miss_reqs_b.reserve((miss_loads.size() - miss_mid) * 3);
        for (size_t i = miss_mid; i < miss_loads.size(); ++i)
          enqueue_expert_trellis_reqs(miss_loads[i].first, slot_tr_ptr(miss_loads[i].second), true, miss_reqs_b);
        nvme_pool.start_async(miss_reqs_b, dec_nvme_thr);
      }

      // Finish Metal RAM-hits
      memset(y_cold_h.data(), 0, (size_t)M * H_DIM * sizeof(float));
      if (ram_submitted) {
        double gms = 0.0;
        exl3m_k3_wait(metal, y_cold_h.data(), &gms);
        stats.ms_metal_gpu += gms;
      }

      if (split_miss) {
        // Partition miss_picks into wave A (ready now!) and wave B (still reading on NVMe!)
        std::vector<uint32_t> sl_a, ex_a, rw_a, sl_b, ex_b, rw_b;
        std::vector<float> ws_a, ws_b;
        for (const auto &pk : miss_picks) {
          bool in_b = false;
          for (size_t i = miss_mid; i < miss_loads.size(); ++i) {
            if (miss_loads[i].first == pk.gid) { in_b = true; break; }
          }
          if (in_b) {
            sl_b.push_back((uint32_t)pk.ram_sl); ex_b.push_back((uint32_t)pk.gid);
            rw_b.push_back((uint32_t)pk.row);    ws_b.push_back(pk.w);
          } else {
            sl_a.push_back((uint32_t)pk.ram_sl); ex_a.push_back((uint32_t)pk.gid);
            rw_a.push_back((uint32_t)pk.row);    ws_a.push_back(pk.w);
          }
        }
        bool a_sub = !sl_a.empty();
        if (a_sub) exl3m_k3_submit_async(metal, x_host.data(), M, (int)sl_a.size(), sl_a.data(), ex_a.data(), rw_a.data(), ws_a.data());
        // Sprint 12B: Run dyn_promo ONLY while Wave B NVMe || Wave A Metal are BOTH running, AND only if Wave A hit real SSD (>=2.5 ms)!
        if (promo_sync_fix && t_wa_ms >= 2.5) run_dyn_promo(true);
        nvme_pool.wait_async();
        stats.ms_nvme += now_ms() - tn0;

        // OVERLAP 5: Launch surgical Layer-Ahead Router Prefetch into 16-slot decode pf_ring!
        if (has_next_pf && pf_ahead_max > 0) {
          const int next_base_gid = (L.moe_idx + 1) * N_EXPERT;
          const int pf_lim = (pf_scale_m && M >= 3 && pf_ahead_max == 1) ? 2 : pf_ahead_max;
          const int max_pf_rows = std::min(M, 3);
          std::vector<NvmeReq> pf_reqs;
          pf_reqs.reserve((size_t)pf_lim * 3);
          int issued = 0;
          for (int m = 0; m < max_pf_rows && issued < pf_lim; ++m) {
            for (int k = 0; k < TOPK && issued < pf_lim; ++k) {
              int ne = next_id_h[(size_t)m * TOPK + k];
              if (ne < 0 || ne >= N_EXPERT) continue;
              int ngid = next_base_gid + ne;
              if (exp_b70_slot[(size_t)ngid] >= 0 || lru.contains(ngid) >= 0) continue;
              bool dup = false;
              for (int i = 0; i < PF_DEC_RING_SLOTS; ++i) if (pf_ring_gid[i] == ngid) { dup = true; break; }
              if (dup) continue;
              int ring_idx = pf_ring_head;
              pf_ring_head = (pf_ring_head + 1) % PF_DEC_RING_SLOTS;
              pf_ring_gid[ring_idx] = ngid;
              enqueue_expert_trellis_reqs(ngid, nvme_ring + (size_t)ring_idx * TR_SLOT_BYTES, true, pf_reqs);
              issued++;
            }
          }
          if (!pf_reqs.empty()) { nvme_pool.start_async(pf_reqs); pf_running = true; }
        }

        if (a_sub) {
          double gms = 0.0;
          exl3m_k3_wait(metal, y_miss_h.data(), &gms);
          stats.ms_metal_gpu += gms;
          for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
        }
        if (!sl_b.empty()) {
          double gms = 0.0;
          exl3m_k3_run(metal, x_host.data(), M, (int)sl_b.size(),
                       sl_b.data(), ex_b.data(), rw_b.data(), ws_b.data(), y_miss_h.data(), &gms);
          stats.ms_metal_gpu += gms;
          for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
        }
      } else {
        if (!miss_loads.empty()) stats.ms_nvme += now_ms() - tn0;

        // OVERLAP 5: Launch surgical Layer-Ahead Router Prefetch into 16-slot decode pf_ring!
        if (has_next_pf && pf_ahead_max > 0) {
          const int next_base_gid = (L.moe_idx + 1) * N_EXPERT;
          const int pf_lim = (pf_scale_m && M >= 3 && pf_ahead_max == 1) ? 2 : pf_ahead_max;
          const int max_pf_rows = std::min(M, 3);
          std::vector<NvmeReq> pf_reqs;
          pf_reqs.reserve((size_t)pf_lim * 3);
          int issued = 0;
          for (int m = 0; m < max_pf_rows && issued < pf_lim; ++m) {
            for (int k = 0; k < TOPK && issued < pf_lim; ++k) {
              int ne = next_id_h[(size_t)m * TOPK + k];
              if (ne < 0 || ne >= N_EXPERT) continue;
              int ngid = next_base_gid + ne;
              if (exp_b70_slot[(size_t)ngid] >= 0 || lru.contains(ngid) >= 0) continue;
              bool dup = false;
              for (int i = 0; i < PF_DEC_RING_SLOTS; ++i) if (pf_ring_gid[i] == ngid) { dup = true; break; }
              if (dup) continue;
              int ring_idx = pf_ring_head;
              pf_ring_head = (pf_ring_head + 1) % PF_DEC_RING_SLOTS;
              pf_ring_gid[ring_idx] = ngid;
              enqueue_expert_trellis_reqs(ngid, nvme_ring + (size_t)ring_idx * TR_SLOT_BYTES, true, pf_reqs);
              issued++;
            }
          }
          if (!pf_reqs.empty()) { nvme_pool.start_async(pf_reqs); pf_running = true; }
        }

        if (!miss_picks.empty()) {
          std::vector<uint32_t> sls, exs, rws; std::vector<float> ws;
          for (const auto &pk : miss_picks) {
            sls.push_back((uint32_t)pk.ram_sl); exs.push_back((uint32_t)pk.gid);
            rws.push_back((uint32_t)pk.row);    ws.push_back(pk.w);
          }
          double gms = 0.0;
          exl3m_k3_submit_async(metal, x_host.data(), M, (int)miss_picks.size(), sls.data(), exs.data(), rws.data(), ws.data());
          exl3m_k3_wait(metal, y_miss_h.data(), &gms);
          stats.ms_metal_gpu += gms;
          for (size_t i = 0; i < (size_t)M * H_DIM; ++i) y_cold_h[i] += y_miss_h[i];
        }
      }
      stats.ms_metal += now_ms() - tm0;
      if (promo_bcs_pending) { b70_bcs_wait(b70, 15.0); promo_bcs_pending = false; }
      if (evict_ram_gid_after_metal >= 0) lru.evict_gid(evict_ram_gid_after_metal);

      // Upload y_cold: direct 0.07 ms SRAM_VA_1 write when next layer is pre-recorded KDA (M<=8, 128 KiB <= 256 KiB SRAM!),
      // else b70_h2d_fast_nowait to VRAM d_y_cold (for dynamic DSA layers & final layer)!
      bool has_cold = (!ram_picks.empty() || !miss_picks.empty());
      if (has_cold) {
        double tu1 = now_ms();
        bool next_is_rec_kda = (all_slot0 && use_rec_kda && M <= 8 && (l + 1 < N_LAYERS) && !layers[l + 1].is_dsa);
        if (next_is_rec_kda) {
          b70_sram_write(b70, 16, y_cold_h.data(), (size_t)M * H_DIM * 4);
        } else {
          b70_h2d_fast_nowait(b70, d_y_cold, y_cold_h.data(), (size_t)M * H_DIM * 4);
        }
        stats.ms_usb += now_ms() - tu1;
      }
      need_prev_post = true;
      prev_has_cold = has_cold;
    }
    if (pf_running) { nvme_pool.wait_async(); pf_running = false; }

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
    if (compute_logits) {
      emit_exl3(d_h_final_f16, lm_head, d_logits, false, M);
      if (top32_out) {
        uint64_t a1[6] = {d_logits, d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, (uint64_t)M, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1, (uint32_t)(M * 64), 1, 1, 16, 1, 1, a1, 6, 1);
        uint64_t a2[7] = {d_tk_s1_ids, d_tk_s1_vals, d_tk_s1_meta, d_tk_out_ids, d_tk_out_vals, d_tk_out_lse, (uint64_t)M};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 16, 1, 1, a2, 7, 1);
      }
    }
    if (b70_batch_submit(b70, 15.0) < 0) return -1;

    if (compute_logits) {
      if (top32_out) {
        int32_t ids_h[8 * 32]; float vals_h[8 * 32], lse_h[8];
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
    stats.ms_lmhead += now_ms() - tl0;
    stats.tokens_done += (uint64_t)M;
    if (ghost_admit) {
      ghost_decay_toks += (uint64_t)M;
      if (ghost_decay_toks >= 512ULL) {
        ghost_decay_toks = 0;
        for (uint8_t &g : ghost_hits) g >>= 1;
      }
    }
    stats.ms_total += now_ms() - t_all;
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
    // Sprint 11C: Keep main USB4/BCS0 prefill thread at USER_INTERACTIVE (above M4 SME workers -> ZERO wb70 preemption!)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    double t_pf0 = now_ms();
    // Prefill owns nvme_ring for double-buffered waves -> invalidate decode circular prefetch tags!
    for (int i = 0; i < NVME_RING_SLOTS; ++i) pf_ring_gid[i] = -1;
    pf_ring_head = 0;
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
      std::vector<int32_t>  top_id_h((size_t)T * TOPK);
      std::vector<float>    top_w_h((size_t)T * TOPK);

      // Zero-overhead phase wall-clock profiler (printed once per giant prefill T >= 16384!)
      double pp_attn = 0, pp_d2h_top = 0, pp_bucket = 0, pp_d2h_q4 = 0, pp_pfbeg = 0;
      double pp_ramsub = 0, pp_b70hot = 0, pp_w0j = 0, pp_wsubm = 0, pp_wb70 = 0;
      double pp_wnvmej = 0, pp_wn_m = 0, pp_wn_a = 0, pp_wn_io = 0, pp_endw = 0, pp_h2dq4 = 0, pp_post = 0;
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
        const bool prof_this_l = (prof_attn != 0 && T >= 16384 && (l == 0 || l == 3 || l == 4));
        double pa_mhc1 = 0, pa_mhc2 = 0, pa_mlp = 0, pa_rt = 0, pa_d2h = 0;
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
        uint32_t bcs_prev_seq = 0u;
        size_t bcs_prev_off = 0, bcs_prev_len = 0;
        int unpacked_rows = 0;
        if (do_ov_d2h) {
          // Sprint 9C: Overlap Metal y_out zero (1.53 GB) + AMX y_out_bf16 zero (765 MB) + streaming pf_q4 unpack
          // 100% INSIDE the ~2.0 s b70_attn window while M4 CPU & GPU would otherwise be idle!
          exl3m_k3_pf_zero_y_async(metal, T);
          if (T >= 4096 && pf_amx_pct > 0) amx_pf.begin_layer_async(T);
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
        for (int c0 = 0; c0 < T; c0 += C_CHUNK) {
          int C = std::min(C_CHUNK, T - c0);
          // Sprint 11C: Apply deferred Layer (l-1) cold q4 unpack + mHC FFN post-apply for [c0..c0+H2D_GRP)!
          if (pend_h2d.active && (c0 % H2D_GRP) == 0) {
            int g = c0 / H2D_GRP;
            int off_g = pend_h2d.grp_off[(size_t)g];
            int len_g = pend_h2d.grp_off[(size_t)(g + 1)] - off_g;
            int c_span = std::min(H2D_GRP, T - c0);
            b70_batch_begin(b70);
            if (pend_h2d.grp_bcs_seq != 0u) {
              b70_batch_wait_bcs(b70, pend_h2d.grp_bcs_seq);
              pend_h2d.grp_bcs_seq = 0u;
            }
            if (len_g > 0) {
              uint64_t au[4] = {pf_q4 + (uint64_t)c0 * XPORT4_BYTES,
                                pend_h2d.idx_va + (uint64_t)off_g * 4ULL, pf_y_acc, (uint64_t)len_g};
              b70_batch_dispatch(b70, k_x4_unpack_idx, (uint32_t)(len_g * 128), 1, 1, 16, 1, 1, au, 4, 1);
            }
            uint64_t ap[8] = {pf_streams_bf16, pf_y_acc + (uint64_t)c0 * H_DIM * 4ULL, d_y_tmp,
                              pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL,
                              pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL,
                              (uint64_t)c0, (uint64_t)c_span, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(c_span * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
          }
          const bool split5 = (do_ov_d2h && !do_bcs_d2h && !d2h_q.empty());
          int (*cb_fn)(void *) = split5 ? +do_split_cb : nullptr;
          b70_batch_begin(b70);
          // Fat Batch 1: mHC attn pre + (KDA qkv_proj 7.55ms OR DSA q_a..wq_b 7.6ms!)
          double t_pa = prof_this_l ? now_ms() : 0.0;
          emit_mhc_pre_bf16(L.hc_attn, L.input_ln, d_mhc_pre, d_mhc_post, d_mhc_comb, d_x_norm, c0, C);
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
          // Fat Batch 4: mHC attn post + mHC FFN pre + Shared Expert (4.60 ms >> 2.0 ms D2H!)
          if (prof_this_l) t_pa = now_ms();
          {
            uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                              (uint64_t)c0, (uint64_t)C, 0ULL};
            b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
          }
          {
            const bool save_ffn_pf = (L.is_moe || defer_dense_mlp);
            uint64_t dst_pre  = save_ffn_pf ? (pf_mhc_pre  + (uint64_t)c0 * 4ULL * 4ULL)  : d_mhc_pre;
            uint64_t dst_post = save_ffn_pf ? (pf_mhc_post + (uint64_t)c0 * 4ULL * 4ULL)  : d_mhc_post;
            uint64_t dst_comb = save_ffn_pf ? (pf_mhc_comb + (uint64_t)c0 * 16ULL * 4ULL) : d_mhc_comb;
            uint64_t dst_xn   = save_ffn_pf ? (pf_x_norm   + (uint64_t)c0 * H_DIM * 2ULL) : d_x_norm;
            emit_mhc_pre_bf16(L.hc_ffn, L.post_ln, dst_pre, dst_post, dst_comb, dst_xn, c0, C);
          }
          if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mhc2 += now_ms() - t_pa; t_pa = now_ms(); b70_batch_begin(b70); }

          if (!L.is_moe) {
            if (!defer_dense_mlp) {
              emit_exl3_swiglu_mlp(d_x_norm, L.mlp_gate, L.mlp_up, L.mlp_down, d_y_tmp, C, d_qkv_raw, 96ULL << 20);
              uint64_t ap[8] = {pf_streams_bf16, d_y_tmp, d_y_tmp, d_mhc_post, d_mhc_comb,
                                (uint64_t)c0, (uint64_t)C, 0ULL};
              b70_batch_dispatch(b70, k_mhc_post_bf, (uint32_t)(C * 64), 1, 1, 16, 1, 1, ap, 8, 1);
            }
            if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_mlp += now_ms() - t_pa; }
            else if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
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
              b70_batch_dispatch(b70, k_x4_pack, (uint32_t)(C * 128), 1, 1, 16, 1, 1, ax4, 3, 0);
            }
            if (prof_this_l) { b70_batch_submit(b70, 60.0); pa_rt += now_ms() - t_pa; t_pa = now_ms(); b70_batch_begin(b70); }
            if (do_bcs_d2h) {
              if (b70_batch_submit_async(b70) != 0) { release_pf_workspace(); return -1; }
              uint32_t cur_seq = b70_ccs_seq(b70);
              if (bcs_prev_len > 0) {
                if (b70_bcs_d2h(b70, pf_q4 + bcs_prev_off, q4_host_base + bcs_prev_off, bcs_prev_len, bcs_prev_seq) != 0) {
                  release_pf_workspace(); return -1;
                }
                if (c0 - unpacked_rows >= 8192) {
                  exl3m_k3_pf_unpack_q4_slice(metal, unpacked_rows, c0 - unpacked_rows);
                  unpacked_rows = c0;
                }
              }
              bcs_prev_off = (size_t)c0 * XPORT4_BYTES;
              bcs_prev_len = (size_t)C  * XPORT4_BYTES;
              bcs_prev_seq = cur_seq;
              // Sprint 11C: Stream next group (g+1) of Layer (l-1)'s cold q4 in 4 tiny ~2.75 MiB slices via BCS0!
              if (pend_h2d.active) {
                int g = c0 / H2D_GRP;
                int k_in_g = (c0 % H2D_GRP) / C_CHUNK;
                if (g + 1 < pend_h2d.n_groups && k_in_g < 4) {
                  int off_n = pend_h2d.grp_off[(size_t)(g + 1)];
                  int len_n = pend_h2d.grp_off[(size_t)(g + 2)] - off_n;
                  int sl_s = (len_n * k_in_g) / 4;
                  int sl_e = (len_n * (k_in_g + 1)) / 4;
                  int sl_len = sl_e - sl_s;
                  if (sl_len > 0) {
                    uint32_t bseq = 0u;
                    if (b70_bcs_h2d_nowait(
                            b70,
                            pf_q4 + (uint64_t)((g + 1) * H2D_GRP + sl_s) * XPORT4_BYTES,
                            pend_h2d.q4_src + (size_t)(off_n + sl_s) * XPORT4_BYTES,
                            (size_t)sl_len * XPORT4_BYTES,
                            0u, 1, &bseq) != 0) { release_pf_workspace(); return -1; }
                    pend_h2d.grp_bcs_seq = bseq;
                  }
                }
              }
            } else {
              if (submit_sub() != 0) { release_pf_workspace(); return -1; }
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
        stats.ms_b70_attn += ta_dt;
        pp_attn += ta_dt;
        pend_h2d.active = false;
        if (!L.is_moe) continue;

        // 2b. MoE Routing & 4-Engine Overlapped Execution!
        double tu0 = now_ms();
        b70_d2h_fast(b70, pf_top_id, top_id_h.data(), (size_t)T * TOPK * 4);
        b70_d2h_fast(b70, pf_top_w,  top_w_h.data(),  (size_t)T * TOPK * 4);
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
          if (exp_b70_slot[(size_t)gid] >= 0) {
            b70_hot_e.push_back(e);
            stats.b70_hits += exp_pairs[e].size();
          } else if (lru.contains(gid) >= 0) {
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

        constexpr int N_BANKS = 3;                 // 3-bank triple-buffered ring (eliminates wnvmej Metal wait!)
        constexpr int HALF = NVME_RING_SLOTS / N_BANKS; // 16 slots per bank (3 x 16 = 48 slots!)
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
          bool want_skip_w0 = (!use_bcs_sched && n_waves >= 2 && (int)b70_hot_e.size() >= 8 && T >= pf_b70_min_t);
          int max_b70_waves = want_skip_w0 ? (n_waves - 1) : n_waves;
          int cap_pct = (n_cold * pf_b70_pct + 50) / 100;
          int max_k = (T >= pf_b70_min_t && pf_b70_pct > 0 && n_cold > 0)
              ? std::min({n_cold, max_b70_waves * max_b70_w, cap_pct}) : 0;
          int max_kr = (pf_ram_b70 && use_bcs_sched && T >= pf_b70_min_t && pf_b70_pct > 0)
              ? std::min<int>(n_ram_h, std::min<int>(HALF, 2 * N_STAGE_BANK)) : 0;

          int best_kr = 0, best_k = 0;
          double best_t = 1e30;
          double b70_hot_ms = (double)b70_hot_e.size() * 0.4 + (double)r_hot * (pf_b70_ms_kt * 1e-3);
          for (int kr = 0; kr <= max_kr; ++kr) {
            size_t r_rb70 = pref_ram[(size_t)kr];
            size_t r_rm4  = tot_ram_r - r_rb70;
            double ram_usb_ms = (kr > 0)
                ? std::max(0.0, (double)kr * 15.6 - (n_cold > 0 ? 35.0 : 0.0)) : 0.0;
            for (int k = 0; k <= max_k; ++k) {
              double b70_comp_ms = b70_hot_ms + (double)(r_rb70 + pref_r[(size_t)k]) * (pf_b70_ms_kt * 1e-3);
              double tb = use_bcs_sched
                  ? std::max(b70_comp_ms, ram_usb_ms + (double)k * 15.6)
                  : (b70_comp_ms + (double)k * 18.2);
              double tm = (double)((n_ram_h - kr) + (n_cold - k)) * pf_m4_ovh_ms
                        + (double)(r_rm4 + (tot_cold_r - pref_r[(size_t)k])) * (pf_m4_ms_kt * 1e-3);
              double mx = (tb > tm) ? tb : tm;
              if (mx < best_t) { best_t = mx; best_kr = kr; best_k = k; }
            }
          }
          ram_b70_e.assign(ram_hit_e.begin(), ram_hit_e.begin() + best_kr);
          ram_m4_e.assign(ram_hit_e.begin() + best_kr, ram_hit_e.end());

          bool skip_w0 = (want_skip_w0 && best_k > 0 && (n_cold - best_k) >= HALF);
          int w_start = skip_w0 ? 1 : 0;
          // Sprint 8E/10B: LPT wave balancing for BOTH b70_pool AND m4_pool!
          std::vector<double> b70_load((size_t)n_waves, 0.0);
          std::vector<double> m4_load((size_t)n_waves, 0.0);
          if (skip_w0) m4_load[0] = (double)(tot_ram_r - pref_ram[(size_t)best_kr]) * 0.5;
          for (int i = 0; i < best_k; ++i) {
            int e = nvme_cold_e[(size_t)i];
            int best_w = -1;
            double best_l = 1e30;
            for (int w = w_start; w < n_waves; ++w) {
              if ((int)wave_b70[(size_t)w].size() < max_b70_w && b70_load[(size_t)w] < best_l) {
                best_l = b70_load[(size_t)w];
                best_w = w;
              }
            }
            wave_b70[(size_t)best_w].push_back(e);
            b70_load[(size_t)best_w] += (use_bcs_sched ? 15.6 : 18.2) + (double)exp_pairs[e].size() * (pf_b70_ms_kt * 1e-3);
          }
          for (int i = best_k; i < n_cold; ++i) {
            int e = nvme_cold_e[(size_t)i];
            int best_w = -1;
            double best_l = 1e30;
            for (int w = 0; w < n_waves; ++w) {
              if ((int)(wave_b70[(size_t)w].size() + wave_m4[(size_t)w].size()) < HALF && m4_load[(size_t)w] < best_l) {
                best_l = m4_load[(size_t)w];
                best_w = w;
              }
            }
            wave_m4[(size_t)best_w].push_back(e);
            m4_load[(size_t)best_w] += (double)exp_pairs[e].size() + 150.0;
          }
          if (l == N_DENSE_L && T >= 16384) {
            fprintf(stderr, "glm53: pf_sched L%d T=%d hot=%zu(%.0fK) ram=%d(%.0fK->B70:%d/%.0fK) cold=%d -> B70=%d(%.1f%% tok) M4=%d est=%.0fms\n",
                    l, T, b70_hot_e.size(), r_hot / 1000.0, n_ram_h, tot_ram_r / 1000.0,
                    best_kr, pref_ram[(size_t)best_kr] / 1000.0,
                    n_cold, best_k, tot_cold_r ? 100.0 * pref_r[(size_t)best_k] / (double)tot_cold_r : 0.0,
                    n_cold - best_k, best_t);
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
            if (bcs_prev_len > 0) {
              if (b70_bcs_d2h(b70, pf_q4 + bcs_prev_off, q4_host_base + bcs_prev_off, bcs_prev_len, bcs_prev_seq) != 0) {
                release_pf_workspace(); return -1;
              }
              bcs_prev_len = 0;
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
        const bool do_warm_ram = (T <= pf_warm_ram_max && pf_warm_per_layer > 0 && !nvme_cold_e.empty());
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
            const uint8_t *trp = lru.arena + (size_t)sl * TR_SLOT_BYTES;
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
            // Dedicated tbl_slot=3 for ram_hit_e (serializes behind pf_begin_cb on Metal queue with ZERO CPU wait!)
            exl3m_k3_pf_submit_batch(metal, 3, (int)m_ptrs.size(), m_ptrs.data(), m_gids.data(),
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
          int v_chunks = 0;
          std::vector<int> g64_sl, g64_cn, g64_rw; std::vector<float> g64_ws;
          std::vector<int> g16_sl, g16_cn, g16_rw; std::vector<float> g16_ws;
          const bool can_vnni = (use_moe_vnni && e_deq_vnni[3] && e_gemm_vnni && k_vnni_had && k_vnni_acc);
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
          double d_sh = now_ms() - tsh0;
          stats.ms_b70_moe += d_sh;
          pp_b70hot += d_sh;
        }

        const bool hot_deferred = (!b70_hot_e.empty() && !nvme_cold_e.empty() && wave_b70[0].empty());
        uint32_t ccs_bank_seq[2] = {0u, 0u};
        // Sprint 11D + 13B: Upload top heavy RAM SLRU experts (<= 14) via BCS0 IN PARALLEL with Shared Expert + wave0!
        if (!ram_b70_e.empty()) {
          double trb0 = now_ms();
          alignas(64) uint8_t rb_sc[N_STAGE_BANK * SC_BYTES_PER_EXP];
          uint8_t *rb_tr = nvme_ring + (size_t)(2 * HALF) * TR_SLOT_BYTES;
          int nr = (int)ram_b70_e.size();
          if (nr <= N_STAGE_BANK) {
            std::vector<std::pair<int, int>> rb_list; rb_list.reserve((size_t)nr);
            for (int k = 0; k < nr; ++k) {
              int e = ram_b70_e[(size_t)k];
              int gid = base_gid + e;
              int rsl = lru.contains(gid);
              memcpy(rb_sc + (size_t)k * SC_BYTES_PER_EXP, host_scales + (size_t)gid * 18432ULL, SC_BYTES_PER_EXP);
              memcpy(rb_tr + (size_t)k * TR_SLOT_BYTES, lru.arena + (size_t)rsl * TR_SLOT_BYTES, TR_SLOT_BYTES);
              rb_list.push_back({N_STAGE_BANK + k, e});
            }
            uint32_t bseq = 0u;
            int brc = b70_bcs_h2d_pair_nowait(
                b70,
                b70_sc_pool + (uint64_t)N_STAGE_BANK * SC_BYTES_PER_EXP, rb_sc, (size_t)nr * SC_BYTES_PER_EXP,
                b70_tr_pool + (uint64_t)N_STAGE_BANK * TR_SLOT_BYTES, rb_tr, (size_t)nr * TR_SLOT_BYTES,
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
                memcpy(rb_tr + (size_t)k * TR_SLOT_BYTES, lru.arena + (size_t)rsl * TR_SLOT_BYTES, TR_SLOT_BYTES);
                rb_list.push_back({slot0 + k, e});
              }
              uint32_t bseq = 0u;
              int brc = b70_bcs_h2d_pair_nowait(
                  b70,
                  b70_sc_pool + (uint64_t)slot0 * SC_BYTES_PER_EXP, rb_sc, (size_t)cnt * SC_BYTES_PER_EXP,
                  b70_tr_pool + (uint64_t)slot0 * TR_SLOT_BYTES, rb_tr, (size_t)cnt * TR_SLOT_BYTES,
                  0u, &bseq);
              if (brc != 0 || run_b70_experts(rb_list, true, bseq) != 0) {
                if (wave0_reader.joinable()) wave0_reader.join();
                release_pf_workspace(); return -1;
              }
              ccs_bank_seq[bk] = b70_ccs_seq(b70);
            }
          }
          double d_rb = now_ms() - trb0;
          stats.ms_b70_moe += d_rb;
          pp_wb70 += d_rb;
        }
        if (!hot_deferred && !b70_hot_e.empty()) {
          double tm_b70 = now_ms();
          std::vector<std::pair<int, int>> hot_list;
          hot_list.reserve(b70_hot_e.size());
          for (int e : b70_hot_e) hot_list.push_back({exp_b70_slot[(size_t)(base_gid + e)], e});
          if (run_b70_experts(hot_list, true) != 0) { if (wave0_reader.joinable()) wave0_reader.join(); return -1; }
          double d_hot = now_ms() - tm_b70;
          stats.ms_b70_moe += d_hot;
          pp_b70hot += d_hot;
        }
        double tw0j = now_ms();
        if (wave0_reader.joinable()) wave0_reader.join();
        pp_w0j += now_ms() - tw0j;

        // Stream NVMe cold experts in TRIPLE-buffered 16-expert heavy+light waves (3 banks of nvme_ring)!
        // Bank (w+1)%3 was last used by Wave w-2 (already finished on Metal+AMX -> ZERO wnvmej Metal stall!)
        std::vector<int> pf_evict_ram_gids;
        if (!nvme_cold_e.empty()) {
          std::thread next_reader;
          alignas(64) uint8_t sc_pack[N_STAGE_B70 * SC_BYTES_PER_EXP];
          const bool use_bcs_wave = (b70_has_bcs(b70) != 0);
          int bcs_pb = 0;
          // Sprint 12J: Empty-Slot Idle-BCS0 B70 Refill (0.00s extra TTFT; hidden behind ~65 ms/wave NVMe!):
          //   After a 93.4K giant prefill leaves ~524 lent tail slots empty (pf_defer_restore=1), immediately refill
          //   ALL empty B70 slots with the next short prompt's hottest cold experts BEFORE Token 1 (zero eviction!).
          int n_empty_b70 = 0;
          if (T >= 8 && T <= 512 && dyn_promo && n_b70_experts > 0 && use_bcs_wave) {
            for (int s = N_STAGE_B70; s < b70_active_end; ++s) if (b70_slot_gid[(size_t)s] < 0) n_empty_b70++;
          }
          const bool do_pf_b70_fill = (n_empty_b70 > 0);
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

            // 1. Submit wave_m4[w] to 8-core split M4 SME and M4 Metal IMMEDIATELY (zero wait on next_bank!)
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

            // 2. Spawn background next_reader: waits for next_bank (Wave w-2 -> already done!) THEN reads Wave w+1!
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

            // Short-prompt RAM SLRU warm-insert (0 extra SSD IO, overlapped with Metal + next_reader!):
            // Keep up to pf_warm_per_layer hottest cold experts from this prompt in RAM SLRU for Token 1+ decode!
            if (do_warm_ram && warm_prot.size() < warm_cap) {
              const size_t min_r = (T <= 48) ? 1ULL : 2ULL;
              for (int j = 0; j < nm && warm_prot.size() < warm_cap; ++j) {
                int e = wm[(size_t)j];
                if (exp_pairs[e].size() < min_r) continue;
                int gid = base_gid + e;
                if (lru.contains(gid) >= 0) continue;
                bool hit = false;
                int sl = lru.lookup_or_evict(gid, hit, warm_prot, 1);
                if (!hit && sl >= 0 && std::find(warm_prot.begin(), warm_prot.end(), sl) == warm_prot.end()) {
                  const uint8_t *trp = nvme_ring + (size_t)(cur_bank * HALF + nb + j) * TR_SLOT_BYTES;
                  memcpy(lru.arena + (size_t)sl * TR_SLOT_BYTES, trp, TR_SLOT_BYTES);
                  warm_prot.push_back(sl);
                }
              }
            }

            // 3. On Wave 0 (when hot_deferred), run b70_hot_e IN PARALLEL with Wave 0 M4 + Wave 1 NVMe!
            //    On Waves 1..N-1 (nb > 0), run ONE-SHOT CONTIGUOUS WAVE BURST H2D + async XMX!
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
                // Sprint 10B: True hardware-concurrent BCS0 MEGA H2D (~600 MB/s) into ping-pong bank pb
                // while CCS0 computes wave w-1 on bank (pb^1)! Zero host wait, zero compute stall!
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
                if (brc != 0 || run_b70_experts(st_list, true, bcs_w_seq) != 0) {
                  if (next_reader.joinable()) next_reader.join();
                  release_pf_workspace();
                  return -1;
                }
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
              double d_wb = now_ms() - tb_st;
              stats.ms_b70_moe += d_wb;
              pp_wb70 += d_wb;
            }

            // Sprint 13A Smart Empty-Slot Idle-BCS0 B70 Refill (0.00s extra TTFT; hidden behind next_reader NVMe!):
            // 1) First promote ram_hit_e (already top-3184 ranked AND hit on this prompt -> 0 NVMe, high reuse!)
            // 2) Then cold wm experts ONLY if exp_pairs[e].size() >= 2 (no 1-hit junk!)
            // Use b70_slot_ref = 1 so decode dyn_promo rapidly replaces any non-repeating expert!
            if (do_pf_b70_fill && nb == 0 && pf_b70_filled < layer_fill_cap && (w + 1 < n_waves || n_empty_b70 > 0)) {
              const int wave_cap = (w + 1 < n_waves) ? 3 : 1;
              int w_done = 0;
              auto promote_empty_b70 = [&](int gid, const uint8_t *trp, bool from_ram) -> bool {
                if (exp_b70_slot[(size_t)gid] >= 0 || n_empty_b70 <= 0) return false;
                int target_bsl = -1;
                for (int s = N_STAGE_B70; s < b70_active_end; ++s) {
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
                if (rsl >= 0) promote_empty_b70(gid, lru.arena + (size_t)rsl * TR_SLOT_BYTES, true);
              }
              for (int j = 0; j < nm && w_done < wave_cap && pf_b70_filled < layer_fill_cap; ++j) {
                int e = wm[(size_t)j];
                if (exp_pairs[e].size() < 2) continue;
                int gid = base_gid + e;
                const uint8_t *trp = nvme_ring + (size_t)(cur_bank * HALF + j) * TR_SLOT_BYTES;
                promote_empty_b70(gid, trp, false);
              }
            }

            // 4. Join prefetch reader for wave w+1
            double tnj0 = now_ms();
            if (next_reader.joinable()) next_reader.join();
            stats.ms_metal_gpu += next_mgpu;
            pp_wnvmej += now_ms() - tnj0;
            pp_wn_m += wn_dm; pp_wn_a += wn_da; pp_wn_io += wn_dio;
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
          for (int egid : pf_evict_ram_gids) lru.evict_gid(egid);
          if (amx_ran_layer) {
            amx_pf.wait();
            stats.ms_amx += amx_pf.last_ms;
          }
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
                exl3m_k3_pf_pack_idx_q4(metal, h_tidx.data(), nt, amx_p, amx_b, &stats.ms_metal_gpu);
                memcpy(nvme_ring, exl3m_k3_pf_q4_ptr(metal), (size_t)nt * XPORT4_BYTES);
                double d_ew0 = now_ms() - tw_m;
                stats.ms_metal += d_ew0; pp_endw += d_ew0;

                int n_grps = (T + H2D_GRP - 1) / H2D_GRP;
                pend_h2d.grp_off.assign((size_t)n_grps + 1, 0);
                int p_idx = 0;
                for (int g = 0; g < n_grps; ++g) {
                  int lim = std::min(T, (g + 1) * H2D_GRP);
                  while (p_idx < nt && (int)h_tidx[(size_t)p_idx] < lim) p_idx++;
                  pend_h2d.grp_off[(size_t)(g + 1)] = p_idx;
                }
                double tu_g0 = now_ms();
                size_t idx_bytes = ((size_t)nt * 4ULL + 255ULL) & ~255ULL;
                if (h_tidx.size() * 4ULL < idx_bytes) h_tidx.resize(idx_bytes / 4ULL, 0u);
                uint32_t bseq_g0 = 0u;
                if (b70_bcs_h2d_nowait(b70, d_moe_meta, h_tidx.data(), idx_bytes, 0u, 0, &bseq_g0) != 0) {
                  release_pf_workspace(); return -1;
                }
                int len0 = pend_h2d.grp_off[1];
                if (len0 > 0) {
                  if (b70_bcs_h2d_nowait(b70, pf_q4, nvme_ring, (size_t)len0 * XPORT4_BYTES, 0u, 1, &bseq_g0) != 0) {
                    release_pf_workspace(); return -1;
                  }
                }
                double d_g0 = now_ms() - tu_g0;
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
                "glm53: PREFILL_PROF T=%d (s): attn=%.2f d2h_top=%.2f bucket=%.2f d2h_q4=%.2f pfbeg=%.2f "
                "ramsub=%.2f b70hot=%.2f w0j=%.2f wsubm=%.2f wb70=%.2f wnvmej=%.2f(m=%.2f,a=%.2f,io=%.2f) endw=%.2f h2dq4=%.2f(t=%.1f%%) post=%.2f\n",
                T, pp_attn/1e3, pp_d2h_top/1e3, pp_bucket/1e3, pp_d2h_q4/1e3, pp_pfbeg/1e3,
                pp_ramsub/1e3, pp_b70hot/1e3, pp_w0j/1e3, pp_wsubm/1e3, pp_wb70/1e3,
                pp_wnvmej/1e3, pp_wn_m/1e3, pp_wn_a/1e3, pp_wn_io/1e3, pp_endw/1e3, pp_h2dq4/1e3,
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
        b70_batch_dispatch(b70, e_gemm_vnni_dir, (uint32_t)((N / 32) * ((C + 31) / 32)), 1, 1, 1, 1, 1, agd, 6, 1);
      } else if (eh_predeq && C >= 32) {
        int K = mtp.eh_proj.K_dim, N = mtp.eh_proj.N_dim;
        int Mp = ((C + 31) / 32) * 32;
        uint64_t ah[6] = {d_kda_of16, mtp.eh_proj.suh, d_xh_blk, (uint64_t)C, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
        uint64_t agm[9] = {d_xh_blk, w_eh_va, d_part0, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                           (uint64_t)Mp, 0ULL, (uint64_t)(N / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((N / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agm, 9, 1);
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
        b70_batch_dispatch(b70, e_gemm_vnni_dir, (uint32_t)((N / 32) * ((C + 31) / 32)), 1, 1, 1, 1, 1, agd, 6, 1);
      } else if (kv_predeq && C >= 32) {
        int K = mtp.dsa.kv_a.K_dim, N = mtp.dsa.kv_a.N_dim;
        int Mp = ((C + 31) / 32) * 32;
        uint64_t ah[6] = {d_x_norm, mtp.dsa.kv_a.suh, d_xh_blk, (uint64_t)C, (uint64_t)K, (uint64_t)Mp};
        b70_batch_dispatch(b70, e_had, (uint32_t)(Mp * (K / 128)), 1, 1, 1, 1, 1, ah, 6, 1);
        uint64_t agm[9] = {d_xh_blk, w_kv_va, d_part0, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                           (uint64_t)Mp, 0ULL, (uint64_t)(N / 16)};
        b70_batch_dispatch(b70, e_gemm_vnni, (uint32_t)((N / 32) * (Mp / 32)), 1, 1, 1, 1, 1, agm, 9, 1);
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
                                    mtp_arena + (size_t)victim * TR_SLOT_BYTES,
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
        uint64_t a2[6] = {d_moe_xh_gu, mtp.tr_pool, d_rt_top_id, d_moe_part_gu, (uint64_t)ng, (uint64_t)Pgu};
        b70_batch_dispatch(b70, e_moe_gu1, (uint32_t)(32 * 2 * ng * Pgu), 1, 1, 1, 1, 1, a2, 6, 1);
        uint64_t a3[6] = {d_moe_part_gu, mtp.sc_pool, d_rt_top_id, d_moe_xh_d, (uint64_t)ng, (uint64_t)Pgu};
        b70_batch_dispatch(b70, k_m1_sw, (uint32_t)(ng * 16), 1, 1, 16, 1, 1, a3, 6, 1);
        uint64_t a4[6] = {d_moe_xh_d, mtp.tr_pool, d_rt_top_id, d_moe_part_d, (uint64_t)ng, (uint64_t)Pd};
        b70_batch_dispatch(b70, e_moe_dn1, (uint32_t)(64 * ng * Pd), 1, 1, 1, 1, 1, a4, 6, 1);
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
    }
    if (b70_batch_submit(b70, 15.0) < 0) return -1;

    b70_d2h_fast(b70, d_tk_out_ids,  out_pkt.ids,  32 * 4);
    b70_d2h_fast(b70, d_tk_out_vals, out_pkt.vals, 32 * 4);
    b70_d2h_fast(b70, d_tk_out_lse,  &out_pkt.lse, 4);
    return 0;
  }

  // Exact Slot-0 KDA + DSA-tail checkpoint save / restore+replay for lossless MTP rollback!
  void ckpt_save_slot0() {
    if (use_rec_kda) {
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

  // Restore Slot-0 KDA + DSA tail checkpoint & replay exact `n_acc` accepted tokens (100% bit-exact up to 128K!)
  void replay_dsa_tails_slot0(int n_acc, int pos0) {
    if (n_acc <= 0) return;
    int s0[8] = {0}, ps[8] = {0};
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
    if (use_rec_kda && !also_restore_mtp_tail && n_acc >= 1 && n_acc <= 8) {
      B70Recorded &rr = rec_ckpt_replay[n_acc];
      if (!rr.bb_va) {
        int s0_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
        if (n_acc > 1) {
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
    int s0_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
    if (slot == 0 && kv_base == 0) active_kv_stride = max_ctx;
    else                           active_kv_stride = (max_ctx / MAX_SLOTS) & ~3;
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
        if (exp_b70_slot[(size_t)gid] >= 0) {
          b70_hot_e.push_back(e);
          stats.b70_hits += exp_pairs[e].size();
        } else if (lru.contains(gid) >= 0) {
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

      const bool do_warm_b = (T <= pf_warm_ram_max && pf_warm_per_layer > 0 && !nvme_cold_e.empty());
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
          const uint8_t *trp = lru.arena + (size_t)rsl * TR_SLOT_BYTES;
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
                memcpy(lru.arena + (size_t)sl * TR_SLOT_BYTES, trp, TR_SLOT_BYTES);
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
    int dbg_cnt_m[9] = {}, dbg_acc_m[9] = {};
    double dbg_ms_m[9] = {}, dbg_dft_ms = 0.0;
    int dbg_tot_dft = 0, dbg_tot_acc_dft = 0, dbg_dft_calls = 0;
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
      // Plain autoregressive fallback if !has_mtp, (mtp_k == 0 && (stochastic || ngram_k == 0)), or only 1 token left
      bool can_spec = has_mtp && ((mtp_k > 0) || (!stochastic && ngram_k > 0));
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
      int max_k_spec = std::max(mtp_k, (!stochastic ? ngram_k : 0));
      int K_max = std::min(max_k_spec, std::min(7, rem - 1));
      int pos0  = slots[0].pos;

      // 1. Hybrid N-Gram Prompt-Lookup (0.02 ms, 0 B VRAM, 100% lossless greedy!) + Adaptive MTP Layer 45!
      double td0 = now_ms();
      int draft[8] = {0};
      int q_ids[8][32]; float q_probs[8][32]; int q_n[8] = {0};
      int in_tok = cur_tok;
      int K_kept = 0, draft_ran = 0;

      // 1a. Fast longest-first 6..3-gram suffix lookup over recent slot0_history (greedy lossless!)
      int ng_cand[8] = {0};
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

      // 1b. Unified MTP-Gated N-gram + High-Confidence Adaptive MTP Layer 45!
      //     When ngram_mtp_conf > 0, MTP Layer 45 (~2.5 ms on persistent M4 arena) verifies each N-gram token,
      //     instantly truncating wrong N-gram suffixes (saving ~250 ms/token of wasted NVMe reads!) and seamlessly
      //     continuing with high-confidence MTP when N-gram diverges!
      if (ng_len > 0 && (!has_mtp || ngram_mtp_conf <= 0.0f)) {
        for (int k = 0; k < ng_len; ++k) draft[K_kept++] = ng_cand[k];
        if (has_mtp && mtp_k > 0) {
          advance_mtp_kv_accepted(&cur_tok, 1, pos0 - 1);
          draft_ran = 1;
        }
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

      // 2. Save Slot-0 KDA checkpoint ONLY if K_kept > 0 (when K_kept==0, M_ver==1 needs ZERO ckpt/rollback!)
      int K_dft = K_kept;
      int M_ver = K_dft + 1;
      if (K_dft > 0) ckpt_save_slot0();

      // 3. Verify M_ver = K_dft + 1 tokens in ONE batched main-model pass!
      double tv0 = now_ms();
      int tok_v[8], sl_v[8], kb_v[8], ps_v[8];
      tok_v[0] = cur_tok;
      for (int k = 0; k < K_dft; ++k) tok_v[k + 1] = draft[k];
      for (int m = 0; m < M_ver; ++m) { sl_v[m] = 0; kb_v[m] = 0; ps_v[m] = pos0 + m; }
      Top32Pkt p_pkts[8];
      if (step_batch(M_ver, sl_v, ps_v, kb_v, tok_v, true, p_pkts, nullptr, K_dft > 0, true) != 0) return -1;
      double dt_v = now_ms() - tv0;
      stats.ms_mtp_verify += dt_v;
      dbg_dft_ms += (tv0 - td0);
      dbg_dft_calls += draft_ran;

      // 4. Exact greedy / rejection sampling acceptance
      int v_out[8] = {0};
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
      if (M_ver <= 8) { dbg_cnt_m[M_ver]++; dbg_acc_m[M_ver] += n_acc; dbg_ms_m[M_ver] += dt_v; }
      dbg_tot_dft += K_dft;
      dbg_tot_acc_dft += (n_acc - 1);

      if (mtp_debug >= 2 && stats.mtp_steps < 12) {
        fprintf(stderr, "MTP_DBG mode=%d pos0=%d n_acc=%d/%d | draft=[", mtp_mode, pos0, n_acc, M_ver);
        for (int k = 0; k < K_dft; ++k) fprintf(stderr, "%s%d", k ? "," : "", draft[k]);
        fprintf(stderr, "] target=[");
        for (int m = 0; m < M_ver; ++m) fprintf(stderr, "%s%d", m ? "," : "", p_pkts[m].ids[0]);
        fprintf(stderr, "]\n");
      }

      // 5. Exact KDA rollback + MTP KV sync for accepted tokens!
      double trb0 = now_ms();
      if (!hit_stop && n_out < max_new) {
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
        if (n_acc < M_ver) {
          ckpt_replay_slot0(n_acc, pos0, false);
        } else if (n_acc > 1) {
          b70_batch_begin(b70);
          uint64_t nh = (H_DIM * 4ULL) / 16ULL;
          uint64_t ac[3] = {d_mtp_prev_h + (uint64_t)(n_acc - 1) * H_DIM * 4ULL, d_mtp_prev_h, nh};
          b70_batch_dispatch(b70, k_copy, (uint32_t)((nh + 15) / 16), 1, 1, 16, 1, 1, ac, 3, 1);
          b70_batch_submit_async(b70);
        }
      } else if (soft_preempt && n_acc < M_ver) {
        ckpt_replay_slot0(n_acc, pos0, draft_ran > 1);
      }
      stats.ms_mtp_rollback += now_ms() - trb0;
      if (hit_stop || soft_preempt) break;
    }
    if (mtp_debug >= 1 && (dbg_tot_dft > 0 || dbg_cnt_m[1] > 0)) {
      fprintf(stderr, "MTP_XRAY out=%d dft_calls=%d(%.1fms/call) dft_acc=%d/%d(%.1f%%) | ",
              n_out, dbg_dft_calls, dbg_dft_calls ? dbg_dft_ms / dbg_dft_calls : 0.0,
              dbg_tot_acc_dft, dbg_tot_dft, dbg_tot_dft ? 100.0 * dbg_tot_acc_dft / dbg_tot_dft : 0.0);
      for (int m = 1; m <= 8; ++m) {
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

  // Exact Teacher-Forced Logprobs for `score_ref_panel.py`!
  // Evaluates positions `p = start_pos .. n_toks - 1` (exact FP32 log-softmax over all 154,880 tokens!)
  int teacher_force_logprobs(const int *token_ids, int n_toks, int start_pos,
                             const int *support_ids, int n_support,
                             int *out_top20_ids, float *out_top20_lp, float *out_sup_lp)
  {
    if (n_toks <= 0 || n_toks > pf_t_grp_max || start_pos < 0 || start_pos >= n_toks) return -1;
    active_kv_stride = max_ctx;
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

    // 1. B70 M=1 reference (row 0)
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
      uint64_t a2[6] = {d_moe_xh_gu, b70_tr_pool, vs, d_moe_part_gu, 1ULL, 8ULL};
      b70_batch_dispatch(b70, e_moe_gu1, 32 * 2 * 8, 1, 1, 1, 1, 1, a2, 6, 1);
      uint64_t a3[6] = {d_moe_part_gu, b70_sc_pool, vs, d_moe_xh_d, 1ULL, 8ULL};
      b70_batch_dispatch(b70, k_m1_sw, 16, 1, 1, 16, 1, 1, a3, 6, 1);
      uint64_t a4[6] = {d_moe_xh_d, b70_tr_pool, vs, d_moe_part_d, 1ULL, 4ULL};
      b70_batch_dispatch(b70, e_moe_dn1, 64 * 4, 1, 1, 1, 1, 1, a4, 6, 1);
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

    // 4. M4 Metal decode kernel checks (BOTH cnt==4 multi-token AND cnt==1 fast path!)
    std::vector<float> y_mdec(4 * H_DIM, 0.0f);
    std::vector<float> y_mdec1(H_DIM, 0.0f);
    {
      int tmp_sl = n_ram_slots - 1;
      std::vector<uint8_t> save_tr(TR_SLOT_BYTES);
      memcpy(save_tr.data(), lru.arena + (size_t)tmp_sl * TR_SLOT_BYTES, TR_SLOT_BYTES);
      memcpy(lru.arena + (size_t)tmp_sl * TR_SLOT_BYTES, nvme_ring, TR_SLOT_BYTES);
      uint32_t sls[4] = {(uint32_t)tmp_sl,(uint32_t)tmp_sl,(uint32_t)tmp_sl,(uint32_t)tmp_sl};
      uint32_t exs[4] = {(uint32_t)gid,(uint32_t)gid,(uint32_t)gid,(uint32_t)gid};
      uint32_t rws[4] = {0, 1, 2, 3}; float ws[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      exl3m_k3_run(metal, x_h.data(), 4, 4, sls, exs, rws, ws, y_mdec.data(), nullptr);
      exl3m_k3_run(metal, x_h.data(), 1, 1, sls, exs, rws, ws, y_mdec1.data(), nullptr);
      memcpy(lru.arena + (size_t)tmp_sl * TR_SLOT_BYTES, save_tr.data(), TR_SLOT_BYTES);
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
    return (e_g4 < 5e-3 && e_vnni < 5e-3 && e_mpf < 5e-3 && e_mdec < 5e-3 && e_mdec1 < 5e-3 && e_amx < 2e-2) ? 0 : -10;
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

  void destroy() {
    nvme_pool.destroy();
    if (amx_inited) { amx_pf.destroy(); amx_inited = false; }
    if (metal) { exl3m_k3_destroy(metal); metal = nullptr; }
    if (mtp_arena && mtp_arena != MAP_FAILED) { munmap(mtp_arena, mtp_arena_bytes); mtp_arena = nullptr; }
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
void g53_set_ngram_k(Glm53Engine *e, int k) { e->ngram_k = std::clamp(k, 0, 7); }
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
void g53_get_stats(Glm53Engine *e, Glm53Stats *out) { *out = e->stats; }
void g53_reset_stats(Glm53Engine *e)   { e->stats = Glm53Stats{}; }
int  g53_b70_experts(Glm53Engine *e)   { return e->n_b70_experts; }
int  g53_ram_slots(Glm53Engine *e)     { return e->n_ram_slots; }
void g53_get_routing_counts(Glm53Engine *e, uint64_t *out12096) {
  memcpy(out12096, e->router_tot_counts.data(), N_MAIN_EXP * sizeof(uint64_t));
}
void g53_destroy(Glm53Engine *e) { if (e) { e->destroy(); delete e; } }

} // extern "C"
