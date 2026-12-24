// exl3_metal_k3.mm - Native Apple M4 Metal EXL3 K=3 MUL1 MoE cold-expert engine for GLM-5.3-Flash!
// H=4096, FF=2048, K=3 MUL1 (96 B / 24 u32 per 16x16 tile), exact swiglu_limit=10.0 clamp.
// Architecture:
//   - Permanent 425.2 MiB scales buffer (12,096 experts x 36,864 B) wrapped via NoCopy MTLBuffer.
//   - RAM SLRU arena of 9.000 MiB contiguous trellis slots (down|gate|up) in <= 2.25 GiB NoCopy chunks.
//   - Grouped decode kernels (cnt=1..4 tokens sharing an expert) + high-throughput fused-decode
//     simdgroup_matrix prefill kernels (fd32 + fd64) + xport4 pack/unpack (128 groups x 18 B = 2304 B/row).

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <unistd.h>
#include <time.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>

static const char *kMetalSourceK3 = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint H  = 4096u;
constant uint FF = 2048u;

// Separate permanent scale pool layout per expert (36,864 bytes = 18,432 halfs, matches b70_glm53_kernels.cl!)
constant ulong SC_SLOT_HALFS = 18432ul;
constant ulong SC_DSUH = 0ul;
constant ulong SC_DSVH = 2048ul;
constant ulong SC_GSUH = 6144ul;
constant ulong SC_GSVH = 10240ul;
constant ulong SC_USUH = 12288ul;
constant ulong SC_USVH = 16384ul;

// Contiguous 9.000 MiB trellis slot byte offsets (down | gate | up, each 3,145,728 B)
constant ulong O_DTR = 0ul;
constant ulong O_GTR = 3145728ul;
constant ulong O_UTR = 6291456ul;

constant float R_SCALE  = 0.08838834764831845f;
constant float INV      = 0.08838834764831845f;
constant float SWIGLU_L = 10.0f;
constant float C1       = 0.00676727294921875f;
constant float C2       = -10.3828125f;

constant half CB_A = as_type<half>((ushort)0x1EEE);
constant half CB_B = as_type<half>((ushort)0xC931);

inline half cb_mul1_h(uint s) {
  uint x = s * 0x83DCD12Du;
  uchar4 c = as_type<uchar4>(x);
  ushort b = ushort(c.x) + ushort(c.y) + ushort(c.z) + ushort(c.w);
  return fma(as_type<half>((ushort)(b | 0x6400u)), CB_A, CB_B);
}

inline float4 fwht128_sg32(float4 v, uint lane) {
  float4 t;
  t.x = v.x + v.y; t.y = v.x - v.y;
  t.z = v.z + v.w; t.w = v.z - v.w;
  v = t;
  t.x = v.x + v.z; t.y = v.y + v.w;
  t.z = v.x - v.z; t.w = v.y - v.w;
  v = t;
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 o;
    o.x = simd_shuffle_xor(v.x, (ushort)bit);
    o.y = simd_shuffle_xor(v.y, (ushort)bit);
    o.z = simd_shuffle_xor(v.z, (ushort)bit);
    o.w = simd_shuffle_xor(v.w, (ushort)bit);
    v = (lane & bit) ? (o - v) : (v + o);
  }
  return v;
}

struct ColdGroup {
  uint  slot_idx; // RAM SLRU trellis slot index
  uint  exp_idx;  // Global expert index (0..12095) into permanent scales_buf
  uint  cnt;      // 1..8 tokens sharing this expert
  uint  _pad;
  uint  rows[8];
  float ws[8];
};

struct DispatchParams {
  uint  n_grps;
  uint  m_rows;
  ulong slot_stride; // 9,437,184 bytes
  uint  chunk_slots; // 256 slots per chunk (= 2.25 GiB < 8.88 GiB Metal limit!)
  uint  n_c1;        // grps[0..n_c1-1] have cnt==1; grps[n_c1..n_grps-1] have cnt>=2!
};

inline device const uint8_t *slot_trellis(
    uint slot_idx, constant DispatchParams &dp,
    device const uint8_t *a0, device const uint8_t *a1, device const uint8_t *a2, device const uint8_t *a3,
    device const uint8_t *a4, device const uint8_t *a5, device const uint8_t *a6, device const uint8_t *a7)
{
  uint ci = slot_idx / dp.chunk_slots;
  uint li = slot_idx - ci * dp.chunk_slots;
  device const uint8_t *base = (ci == 0) ? a0 : (ci == 1) ? a1 : (ci == 2) ? a2 : (ci == 3) ? a3 :
                               (ci == 4) ? a4 : (ci == 5) ? a5 : (ci == 6) ? a6 : a7;
  return base + (ulong)li * dp.slot_stride;
}

// =================================================================================================
// DECODE GROUPED K=3 MUL1 KERNELS (1..8 tokens sharing each cold expert in RAM SLRU!)
// Optimized for Apple M4 AGX: 4-simdgroup (128-thr) 384-byte cache-line coalesced tiles,
// half-precision cb_mul1_h decode + half2 input loads + specialized cnt==1 low-register fast path,
// and compact split-K (P_gu=4, P_dn=2 -> 2x less partial traffic)!
// =================================================================================================

// Stage 1: Grouped Hadamard Input
// Grid: (32, 2, n_grps), TG: (32, 1, 1)
kernel void k3_had_gu(
    device const half *x_in             [[buffer(0)]],
    device const half *scales_pool      [[buffer(1)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device half *xh_gu                  [[buffer(4)]], // [n_grps, 2, 8, 4096]
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint is_up = tg.y;
  uint g = tg.z;
  ColdGroup cg = grps[g];
  device const half *suh = scales_pool + (ulong)cg.exp_idx * SC_SLOT_HALFS + (is_up ? SC_USUH : SC_GSUH);
  uint base = blk * 128u + lid * 4u;
  half4 sh = *(device const half4 *)(suh + base);
  ulong gbase = (ulong)(g * 2u + is_up) * 8ul;
  for (uint t = 0u; t < cg.cnt; ++t) {
    half4 xh = *(device const half4 *)(x_in + (ulong)cg.rows[t] * H + base);
    float4 v = fwht128_sg32(float4(xh * sh), lid) * R_SCALE;
    *(device half4 *)(xh_gu + (gbase + t) * H + base) = half4(v);
  }
}

// Stage 2a: Ultra-Fast cnt==1 Gate+Up Split-K K=3 GEMV (tg32 + 2 adjacent tile_n/SG -> +35% M4 speed!)
// Grid: (64, 2, n_c1 * 4), TG: (32, 1, 1)  [2 adjacent tile_n per SG; K/16=256 -> P=4 x 64 tk/pid]
kernel void k3_gu_splitk_c1(
    device const half *xh_gu            [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_gu               [[buffer(4)]], // [n_grps, 2, 4, 8, 2048]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tn0    = tg.x * 2u;
  uint is_up  = tg.y;
  uint g      = tg.z >> 2;
  uint pid    = tg.z & 3u;
  ColdGroup cg = grps[g];
  device const uint8_t *trb = slot_trellis(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(trb + (is_up ? O_UTR : O_GTR));
  device const half *xh0 = xh_gu + (ulong)(g * 2u + is_up) * 8ul * H;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort i_hi = ushort((tm == 0u) ? ((3u * c_lo + 23u) % 24u) : ((tm == 1u) ? (3u * c_lo) : (3u * c_lo + 1u)));
  ushort i_lo = ushort((tm == 0u) ? (3u * c_lo) : ((tm == 1u) ? (3u * c_lo + 1u) : (3u * c_lo + 2u)));
  uint sh = ((tm + 1u) & 3u) * 8u;

  uint tk0 = pid * 64u;
  uint tk1 = tk0 + 64u;
  float acc0 = 0.0f, acc1 = 0.0f, bcc0 = 0.0f, bcc1 = 0.0f;

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const half *xp = xh0 + (tk << 4);
    half2 x01 = *(device const half2 *)(xp + rb);
    half2 x89 = *(device const half2 *)(xp + rb + 8u);
    device const uint *tp0 = trellis + ((ulong)(tk * 128u + tn0) * 24ul);
    uint raw0 = (lid < 24u) ? tp0[lid] : 0u;
    uint raw1 = (lid < 24u) ? tp0[24u + lid] : 0u;
    {
      uint hi_w = simd_shuffle(raw0, i_hi), lo_w = simd_shuffle(raw0, i_lo);
      uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
      uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);
      half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
      half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
      half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
      half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
      half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
      half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
      half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
      half w19 = cb_mul1_h(v_lo & 0xFFFFu);
      acc0 += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      acc1 += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
    {
      uint hi_w = simd_shuffle(raw1, i_hi), lo_w = simd_shuffle(raw1, i_lo);
      uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
      uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);
      half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
      half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
      half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
      half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
      half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
      half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
      half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
      half w19 = cb_mul1_h(v_lo & 0xFFFFu);
      bcc0 += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      bcc1 += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2);
  bcc0 += simd_shuffle_xor(bcc0, 1); bcc0 += simd_shuffle_xor(bcc0, 2);
  bcc1 += simd_shuffle_xor(bcc1, 1); bcc1 += simd_shuffle_xor(bcc1, 2);
  if (tm == 0u) {
    ulong ob = ((ulong)(g * 2u + is_up) * 4ul + (ulong)pid) * 8ul * FF + tn0 * 16u;
    part_gu[ob + c_lo]        = acc0;
    part_gu[ob + 8u + c_lo]   = acc1;
    part_gu[ob + 16u + c_lo]  = bcc0;
    part_gu[ob + 24u + c_lo]  = bcc1;
  }
}

// Stage 2b: Multi-Token (cnt=2..8) Gate+Up Split-K K=3 GEMM (tg32 for max M4 occupancy!)
// Grid: (128, 2, n_cm * 4), TG: (32, 1, 1)
kernel void k3_gu_splitk_cm(
    device const half *xh_gu            [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_gu               [[buffer(4)]], // [n_grps, 2, 4, 8, 2048]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tile_n = tg.x;
  uint is_up  = tg.y;
  uint g      = dp.n_c1 + (tg.z >> 2);
  uint pid    = tg.z & 3u;
  ColdGroup cg = grps[g];
  uint cnt = cg.cnt;
  device const uint8_t *trb = slot_trellis(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(trb + (is_up ? O_UTR : O_GTR));
  device const half *xh0 = xh_gu + (ulong)(g * 2u + is_up) * 8ul * H;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort i_hi = ushort((tm == 0u) ? ((3u * c_lo + 23u) % 24u) : ((tm == 1u) ? (3u * c_lo) : (3u * c_lo + 1u)));
  ushort i_lo = ushort((tm == 0u) ? (3u * c_lo) : ((tm == 1u) ? (3u * c_lo + 1u) : (3u * c_lo + 2u)));
  uint sh = ((tm + 1u) & 3u) * 8u;

  uint tk0 = pid * 64u;
  uint tk1 = tk0 + 64u;
  float a0_arr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1_arr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const uint *tp = trellis + ((ulong)(tk * 128u + tile_n) * 24ul);
    uint raw  = (lid < 24u) ? tp[lid] : 0u;
    uint hi_w = simd_shuffle(raw, i_hi);
    uint lo_w = simd_shuffle(raw, i_lo);
    uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
    uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);

    half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
    half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
    half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
    half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
    half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
    half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
    half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
    half w19 = cb_mul1_h(v_lo & 0xFFFFu);

    device const half *xbase = xh0 + (tk << 4);
    for (uint t = 0u; t < cnt; ++t) {
      device const half *xp = xbase + (ulong)t * H;
      half2 x01 = *(device const half2 *)(xp + rb);
      half2 x89 = *(device const half2 *)(xp + rb + 8u);
      a0_arr[t] += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      a1_arr[t] += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
  }
  ulong pbase = ((ulong)(g * 2u + is_up) * 4ul + (ulong)pid) * 8ul;
  for (uint t = 0u; t < cnt; ++t) {
    float v0 = a0_arr[t]; v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
    float v1 = a1_arr[t]; v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
    if (tm == 0u) {
      ulong ob = (pbase + (ulong)t) * FF + tile_n * 16u;
      part_gu[ob + c_lo]      = v0;
      part_gu[ob + 8u + c_lo] = v1;
    }
  }
}

// Stage 3: Grouped SwiGLU (EXACT swiglu_limit=10.0 clamp!) + Down Hadamard
// Grid: (16, n_grps, 1), TG: (32, 1, 1)
kernel void k3_swiglu_hadd(
    device const float *part_gu         [[buffer(0)]],
    device const half *scales_pool      [[buffer(1)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device half *xh_d                   [[buffer(4)]], // [n_grps, 8, 2048]
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint g   = tg.y;
  ColdGroup cg = grps[g];
  device const half *sc = scales_pool + (ulong)cg.exp_idx * SC_SLOT_HALFS;
  uint obase = blk * 128u + lid * 4u;
  float4 gsvh = float4(*(device const half4 *)(sc + SC_GSVH + obase));
  float4 usvh = float4(*(device const half4 *)(sc + SC_USVH + obase));
  half4  dsuh = *(device const half4 *)(sc + SC_DSUH + obase);

  for (uint t = 0u; t < cg.cnt; ++t) {
    float4 ga = float4(0.0f), ua = float4(0.0f);
    for (uint p = 0; p < 4u; ++p) {
      ga += *(device const float4 *)(part_gu + (((ulong)(g * 2u + 0u) * 4ul + p) * 8ul + t) * FF + obase);
      ua += *(device const float4 *)(part_gu + (((ulong)(g * 2u + 1u) * 4ul + p) * 8ul + t) * FF + obase);
    }
    float4 gv = fwht128_sg32(ga, lid) * INV * gsvh;
    float4 uv = fwht128_sg32(ua, lid) * INV * usvh;
    gv = min(gv, float4(SWIGLU_L));
    uv = clamp(uv, float4(-SWIGLU_L), float4(SWIGLU_L));
    half4  z  = half4((gv / (float4(1.0f) + exp(-gv))) * uv);
    float4 dh = fwht128_sg32(float4(z * dsuh), lid) * R_SCALE;
    *(device half4 *)(xh_d + ((ulong)g * 8ul + t) * FF + obase) = half4(dh);
  }
}

// Stage 4a: Ultra-Fast cnt==1 Down Split-K K=3 GEMV (tg32 + 2 adjacent tile_n/SG -> +35% M4 speed!)
// Grid: (128, n_c1 * 2, 1), TG: (32, 1, 1)  [2 adjacent tile_n per SG; FF/16=128 -> P=2 x 64 tk/pid]
kernel void k3_down_splitk_c1(
    device const half *xh_d             [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_d                [[buffer(4)]], // [n_grps, 2, 8, 4096]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tn0    = tg.x * 2u;
  uint g      = tg.y >> 1;
  uint pid    = tg.y & 1u;
  ColdGroup cg = grps[g];
  device const uint8_t *trb = slot_trellis(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(trb + O_DTR);
  device const half *xh0 = xh_d + (ulong)g * 8ul * FF;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort i_hi = ushort((tm == 0u) ? ((3u * c_lo + 23u) % 24u) : ((tm == 1u) ? (3u * c_lo) : (3u * c_lo + 1u)));
  ushort i_lo = ushort((tm == 0u) ? (3u * c_lo) : ((tm == 1u) ? (3u * c_lo + 1u) : (3u * c_lo + 2u)));
  uint sh = ((tm + 1u) & 3u) * 8u;

  uint tk0 = pid * 64u;
  uint tk1 = tk0 + 64u;
  float acc0 = 0.0f, acc1 = 0.0f, bcc0 = 0.0f, bcc1 = 0.0f;

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const half *xp = xh0 + (tk << 4);
    half2 x01 = *(device const half2 *)(xp + rb);
    half2 x89 = *(device const half2 *)(xp + rb + 8u);
    device const uint *tp0 = trellis + ((ulong)(tk * 256u + tn0) * 24ul);
    uint raw0 = (lid < 24u) ? tp0[lid] : 0u;
    uint raw1 = (lid < 24u) ? tp0[24u + lid] : 0u;
    {
      uint hi_w = simd_shuffle(raw0, i_hi), lo_w = simd_shuffle(raw0, i_lo);
      uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
      uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);
      half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
      half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
      half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
      half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
      half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
      half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
      half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
      half w19 = cb_mul1_h(v_lo & 0xFFFFu);
      acc0 += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      acc1 += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
    {
      uint hi_w = simd_shuffle(raw1, i_hi), lo_w = simd_shuffle(raw1, i_lo);
      uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
      uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);
      half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
      half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
      half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
      half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
      half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
      half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
      half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
      half w19 = cb_mul1_h(v_lo & 0xFFFFu);
      bcc0 += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      bcc1 += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2);
  bcc0 += simd_shuffle_xor(bcc0, 1); bcc0 += simd_shuffle_xor(bcc0, 2);
  bcc1 += simd_shuffle_xor(bcc1, 1); bcc1 += simd_shuffle_xor(bcc1, 2);
  if (tm == 0u) {
    ulong ob = ((ulong)g * 2ul + (ulong)pid) * 8ul * H + tn0 * 16u;
    part_d[ob + c_lo]        = acc0;
    part_d[ob + 8u + c_lo]   = acc1;
    part_d[ob + 16u + c_lo]  = bcc0;
    part_d[ob + 24u + c_lo]  = bcc1;
  }
}

// Stage 4b: Multi-Token (cnt=2..8) Down Split-K K=3 GEMM (tg32 for max M4 occupancy!)
// Grid: (256, n_cm * 2, 1), TG: (32, 1, 1)
kernel void k3_down_splitk_cm(
    device const half *xh_d             [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_d                [[buffer(4)]], // [n_grps, 2, 8, 4096]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tile_n = tg.x;
  uint g      = dp.n_c1 + (tg.y >> 1);
  uint pid    = tg.y & 1u;
  ColdGroup cg = grps[g];
  uint cnt = cg.cnt;
  device const uint8_t *trb = slot_trellis(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(trb + O_DTR);
  device const half *xh0 = xh_d + (ulong)g * 8ul * FF;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort i_hi = ushort((tm == 0u) ? ((3u * c_lo + 23u) % 24u) : ((tm == 1u) ? (3u * c_lo) : (3u * c_lo + 1u)));
  ushort i_lo = ushort((tm == 0u) ? (3u * c_lo) : ((tm == 1u) ? (3u * c_lo + 1u) : (3u * c_lo + 2u)));
  uint sh = ((tm + 1u) & 3u) * 8u;

  uint tk0 = pid * 64u;
  uint tk1 = tk0 + 64u;
  float a0_arr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1_arr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const uint *tp = trellis + ((ulong)(tk * 256u + tile_n) * 24ul);
    uint raw  = (lid < 24u) ? tp[lid] : 0u;
    uint hi_w = simd_shuffle(raw, i_hi);
    uint lo_w = simd_shuffle(raw, i_lo);
    uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
    uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);

    half w00 = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
    half w01 = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
    half w08 = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
    half w09 = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
    half w10 = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
    half w11 = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
    half w18 = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
    half w19 = cb_mul1_h(v_lo & 0xFFFFu);

    device const half *xbase = xh0 + (tk << 4);
    for (uint t = 0u; t < cnt; ++t) {
      device const half *xp = xbase + (ulong)t * FF;
      half2 x01 = *(device const half2 *)(xp + rb);
      half2 x89 = *(device const half2 *)(xp + rb + 8u);
      a0_arr[t] += float(fma(w00, x01.x, fma(w01, x01.y, fma(w08, x89.x, w09 * x89.y))));
      a1_arr[t] += float(fma(w10, x01.x, fma(w11, x01.y, fma(w18, x89.x, w19 * x89.y))));
    }
  }
  ulong pbase = ((ulong)g * 2ul + (ulong)pid) * 8ul;
  for (uint t = 0u; t < cnt; ++t) {
    float v0 = a0_arr[t]; v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
    float v1 = a1_arr[t]; v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
    if (tm == 0u) {
      ulong ob = (pbase + (ulong)t) * H + tile_n * 16u;
      part_d[ob + c_lo]      = v0;
      part_d[ob + 8u + c_lo] = v1;
    }
  }
}

// Stage 5: Grouped Reduce Down -> FWHT128 * down_svh * weight -> deterministic sum into y_out[row, 4096]!
// Grid: (32, m_rows, 1), TG: (32, 1, 1)
kernel void k3_down_combine(
    device const float *part_d          [[buffer(0)]],
    device const half *scales_pool      [[buffer(1)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *y_out                 [[buffer(4)]], // [m_rows, 4096]
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint row = tg.y;
  uint obase = blk * 128u + lid * 4u;
  float4 total = float4(0.0f);
  for (uint g = 0u; g < dp.n_grps; ++g) {
    ColdGroup cg = grps[g];
    for (uint t = 0u; t < cg.cnt; ++t) {
      if (cg.rows[t] != row) continue;
      device const half *dsvh = scales_pool + (ulong)cg.exp_idx * SC_SLOT_HALFS + SC_DSVH + obase;
      float4 acc = *(device const float4 *)(part_d + (((ulong)g * 2ul + 0ul) * 8ul + t) * H + obase)
                 + *(device const float4 *)(part_d + (((ulong)g * 2ul + 1ul) * 8ul + t) * H + obase);
      float4 y = fwht128_sg32(acc, lid) * INV * float4(*(device const half4 *)dsvh);
      total += y * cg.ws[t];
    }
  }
  *(device float4 *)(y_out + (ulong)row * H + obase) = total;
}

// Keep-awake kernel: keeps Apple M4 AGX GPU clocked up across inter-layer gaps!
kernel void m4_keepawake_ping(
    device uint *out           [[buffer(0)]],
    constant uint &iters       [[buffer(1)]],
    uint gid                   [[thread_position_in_grid]])
{
  uint x = gid + 1u;
  for (uint i = 0u; i < iters; ++i) x = x * 1664525u + 1013904223u;
  if (gid < 16u) out[gid] = x;
}

// =================================================================================================
// HIGH-THROUGHPUT K=3 FUSED-DECODE SIMDGROUP_MATRIX PREFILL KERNELS (Apple M4!)
// =================================================================================================
inline void decode8_k3_h(const device uint *tp, uint lane, ushort i_hi, ushort i_lo, uint sh, thread half *v) {
  uint raw  = (lane < 24u) ? tp[lane] : 0u;
  uint hi_w = simd_shuffle(raw, i_hi);
  uint lo_w = simd_shuffle(raw, i_lo);
  uint v_lo = (sh == 0u) ? lo_w : ((hi_w << (32u - sh)) | (lo_w >> sh));
  uint v_hi = (sh == 0u) ? hi_w : (hi_w >> sh);
  v[0] = cb_mul1_h(((v_hi << 11) | (v_lo >> 21)) & 0xFFFFu);
  v[1] = cb_mul1_h(((v_hi << 14) | (v_lo >> 18)) & 0xFFFFu);
  v[2] = cb_mul1_h((v_lo >> 15) & 0xFFFFu);
  v[3] = cb_mul1_h((v_lo >> 12) & 0xFFFFu);
  v[4] = cb_mul1_h((v_lo >> 9)  & 0xFFFFu);
  v[5] = cb_mul1_h((v_lo >> 6)  & 0xFFFFu);
  v[6] = cb_mul1_h((v_lo >> 3)  & 0xFFFFu);
  v[7] = cb_mul1_h(v_lo & 0xFFFFu);
}

struct PfUnit {
  device const uchar *tr; // 9.000 MiB trellis base
  device const half  *sc; // 18,432-half scale base
  uint row0;
  uint nrows;
};
struct PfParams { uint nrows; uint cap; uint pad0; uint pad1; };
struct PfTile   { uint u; uint r0; uint nv; uint pad; };
struct PfCp     { uint pr; float w; };

// xport4 unpack (EXACT match with b70_glm53_kernels.cl: 128 groups x 18 B = 2304 B/row!)
// Layout per group: bytes 0..1 = half scale; bytes 2..17 = 16 bytes packing adjacent pairs (2*k, 2*k+1)
// Grid: (128, n_tok, 1), TG: (32, 1, 1)
kernel void pf_unpack_q4_to_h(
    device const uchar *q4_in  [[buffer(0)]],
    device half        *x_out  [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint grp = tg.x;
  uint tok = tg.y;
  device const uchar *gptr = q4_in + ((ulong)tok * 128ul + (ulong)grp) * 18ul;
  half sc = *(device const half *)gptr;
  uchar pk = gptr[2u + (lid >> 1)];
  int q = int((lid & 1u) ? (pk >> 4) : (pk & 15u)) - 8;
  x_out[(ulong)tok * H + grp * 32u + lid] = half(float(q) * float(sc));
}

// xport4 pack: [n_tok, 4096] fp32 -> [n_tok, 2304] (EXACT match with b70_glm53_kernels.cl xport4_unpack_add_f32!)
// Grid: (128, n_tok, 1), TG: (32, 1, 1)
kernel void pf_pack_f32_to_q4(
    device const float *y_in   [[buffer(0)]],
    device uchar       *q4_out [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint grp = tg.x;
  uint tok = tg.y;
  float v = y_in[(ulong)tok * H + grp * 32u + lid];
  float amax = simd_max(fabs(v));
  half sc = (amax > 1e-12f) ? half(amax / 7.0f) : half(0.0f);
  float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
  uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint q_odd = simd_shuffle_xor(q, ushort(1u));
  device uchar *gptr = q4_out + ((ulong)tok * 128ul + (ulong)grp) * 18ul;
  if (lid == 0u) *(device half *)gptr = sc;
  if ((lid & 1u) == 0u) gptr[2u + (lid >> 1)] = uchar((q & 15u) | ((q_odd & 15u) << 4));
}

// Fused (y_metal_f32 + y_amx_bf16) -> xport4 pack: eliminates 128 GB/93K of redundant CPU add_into traffic!
// Grid: (128, n_tok, 1), TG: (32, 1, 1)
kernel void pf_pack_add_bf16_to_q4(
    device const float  *y_in   [[buffer(0)]],
    device const ushort *y_amx  [[buffer(1)]],
    device uchar        *q4_out [[buffer(2)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint grp = tg.x;
  uint tok = tg.y;
  ulong idx = (ulong)tok * H + grp * 32u + lid;
  float v = y_in[idx] + as_type<float>((uint)y_amx[idx] << 16);
  float amax = simd_max(fabs(v));
  half sc = (amax > 1e-12f) ? half(amax / 7.0f) : half(0.0f);
  float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
  uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint q_odd = simd_shuffle_xor(q, ushort(1u));
  device uchar *gptr = q4_out + ((ulong)tok * 128ul + (ulong)grp) * 18ul;
  if (lid == 0u) *(device half *)gptr = sc;
  if ((lid & 1u) == 0u) gptr[2u + (lid >> 1)] = uchar((q & 15u) | ((q_odd & 15u) << 4));
}

// Compact Touched-Only Fused Pack: packs ONLY touched rows tok = tok_idx[i] (optionally + y_amx_bf16) -> q4_out[i]!
// Grid: (128, n_touched, 1), TG: (32, 1, 1)
kernel void pf_pack_idx_to_q4(
    device const float  *y_in    [[buffer(0)]],
    device const ushort *y_amx   [[buffer(1)]],
    device const uint   *tok_idx [[buffer(2)]],
    device uchar        *q4_out  [[buffer(3)]],
    constant uint       &has_amx [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint grp = tg.x;
  uint i   = tg.y;
  uint tok = tok_idx[i];
  ulong idx = (ulong)tok * H + grp * 32u + lid;
  float v = y_in[idx];
  if (has_amx) v += as_type<float>((uint)y_amx[idx] << 16);
  float amax = simd_max(fabs(v));
  half sc = (amax > 1e-12f) ? half(amax / 7.0f) : half(0.0f);
  float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
  uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint q_odd = simd_shuffle_xor(q, ushort(1u));
  device uchar *gptr = q4_out + ((ulong)i * 128ul + (ulong)grp) * 18ul;
  if (lid == 0u) *(device half *)gptr = sc;
  if ((lid & 1u) == 0u) gptr[2u + (lid >> 1)] = uchar((q & 15u) | ((q_odd & 15u) << 4));
}
kernel void pf_rot_in_h(
    device const half   *x           [[buffer(0)]],
    device const PfUnit *units       [[buffer(1)]],
    device const uint   *unit_of_row [[buffer(2)]],
    device const int    *src_row     [[buffer(3)]],
    device half         *A           [[buffer(4)]],
    constant PfParams   &p           [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, pr = tg.y, proj = tg.z, base = blk * 128u + lid * 4u;
  half4 a = *(device const half4 *)(x + (ulong)src_row[pr] * H + base);
  half4 s = *(device const half4 *)(units[unit_of_row[pr]].sc + (proj ? SC_USUH : SC_GSUH) + base);
  float4 v = fwht128_sg32(float4(a * s), lid) * R_SCALE;
  *(device half4 *)(A + ((ulong)proj * p.cap + pr) * H + base) = half4(v);
}

template <uint NA, uint NR>
inline void pf_mma_k32_h(thread simdgroup_float8x8 (&acc)[NR][4], threadgroup const half *Ar, threadgroup const half *Bc) {
  for (uint kk = 0; kk < 32u; kk += 8u) {
    simdgroup_half8x8 a, b0, b1, b2, b3;
    simdgroup_load(b0, Bc + kk * 64u, 64);
    simdgroup_load(b1, Bc + kk * 64u + 8u, 64);
    simdgroup_load(b2, Bc + kk * 64u + 16u, 64);
    simdgroup_load(b3, Bc + kk * 64u + 24u, 64);
    for (uint q = 0; q < NA; q++) {
      simdgroup_load(a, Ar + (q * 8u) * 32u + kk, 32);
      simdgroup_multiply_accumulate(acc[q][0], a, b0, acc[q][0]);
      simdgroup_multiply_accumulate(acc[q][1], a, b1, acc[q][1]);
      simdgroup_multiply_accumulate(acc[q][2], a, b2, acc[q][2]);
      simdgroup_multiply_accumulate(acc[q][3], a, b3, acc[q][3]);
    }
  }
}

template <uint K, uint N>
inline void gemm_body_k3_fd(device const half *A, device const uchar *trb, device float *C,
                            uint r0, uint nv, uint n0, uint t, uint sg,
                            threadgroup half *As, threadgroup half *Bs, threadgroup float *Cs) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u;
  simdgroup_float8x8 acc[2][4];
  for (uint a = 0; a < 2; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 2, apart = t & 3u;
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const ushort i_hi = ushort((dq == 0u) ? ((3u * dc + 23u) % 24u) : ((dq == 1u) ? (3u * dc) : (3u * dc + 1u)));
  const ushort i_lo = ushort((dq == 0u) ? (3u * dc) : ((dq == 1u) ? (3u * dc + 1u) : (3u * dc + 2u)));
  const uint sh = ((dq + 1u) & 3u) * 8u;
  const uint na = nv > sgm * 16u ? min(2u, (nv - sgm * 16u + 7u) / 8u) : 0u;
  const device uint *tr = (const device uint *)trb;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    *(threadgroup half4 *)(As + arow * 32u + apart * 8u)      = *(device const half4 *)(A + (ulong)(r0 + arow) * K + k0 + apart * 8u);
    *(threadgroup half4 *)(As + arow * 32u + apart * 8u + 4u) = *(device const half4 *)(A + (ulong)(r0 + arow) * K + k0 + apart * 8u + 4u);
    for (uint h = 0; h < 2u; h++) {
      half v[8];
      decode8_k3_h(tr + ((ulong)((k0 >> 4) + h) * NT + ((n0 >> 4) + sg)) * 24ul, lane, i_hi, i_lo, sh, v);
      threadgroup half *dst = Bs + (h * 16u) * 64u + sg * 16u + dc;
      dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
      dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
      dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
      dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup const half *Ar = As + (sgm * 16u) * 32u;
      threadgroup const half *Bc = Bs + sgn * 32u;
      switch (na) {
        case 1: pf_mma_k32_h<1, 2>(acc, Ar, Bc); break;
        case 2: pf_mma_k32_h<2, 2>(acc, Ar, Bc); break;
        default: break;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint a = 0; a < 2; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], Cs + (sgm * 16u + a * 8u) * 64u + sgn * 32u + b * 8u, 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 32u * 16u; e += 128u) {
    uint r = e >> 4, c4 = e & 15u;
    if (r < nv) *(device float4 *)(C + (ulong)(r0 + r) * N + n0 + c4 * 4u) = *(threadgroup float4 *)(Cs + r * 64u + c4 * 4u);
  }
}

template <uint K, uint N>
inline void gemm_body_k3_fd64(device const half *A, device const uchar *trb, device float *C,
                              uint r0, uint nv, uint n0, uint t, uint sg,
                              threadgroup half *As0, threadgroup half *Bs0, threadgroup float *Cs) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u;
  simdgroup_float8x8 acc[4][4];
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 2, apart = t & 3u;
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const ushort i_hi = ushort((dq == 0u) ? ((3u * dc + 23u) % 24u) : ((dq == 1u) ? (3u * dc) : (3u * dc + 1u)));
  const ushort i_lo = ushort((dq == 0u) ? (3u * dc) : ((dq == 1u) ? (3u * dc + 1u) : (3u * dc + 2u)));
  const uint sh = ((dq + 1u) & 3u) * 8u;
  const uint na = nv > sgm * 32u ? min(4u, (nv - sgm * 32u + 7u) / 8u) : 0u;
  const device uint *tr = (const device uint *)trb;
  // Double-buffered As[2] + Bs[2] inside the EXACT same 16 KiB TGM[64*64] -> 2x fewer threadgroup_barriers!
  threadgroup half *As_p[2] = { As0, As0 + 64u * 32u };
  threadgroup half *Bs_p[2] = { Bs0, Bs0 + 32u * 64u };
  auto load_tile = [&](uint k0, uint bi) {
    threadgroup half *As = As_p[bi];
    threadgroup half *Bs = Bs_p[bi];
    for (uint hh = 0; hh < 2u; hh++) {
      const uint ar = arow + hh * 32u;
      *(threadgroup half4 *)(As + ar * 32u + apart * 8u)      = *(device const half4 *)(A + (ulong)(r0 + ar) * K + k0 + apart * 8u);
      *(threadgroup half4 *)(As + ar * 32u + apart * 8u + 4u) = *(device const half4 *)(A + (ulong)(r0 + ar) * K + k0 + apart * 8u + 4u);
    }
    for (uint h = 0; h < 2u; h++) {
      half v[8];
      decode8_k3_h(tr + ((ulong)((k0 >> 4) + h) * NT + ((n0 >> 4) + sg)) * 24ul, lane, i_hi, i_lo, sh, v);
      threadgroup half *dst = Bs + (h * 16u) * 64u + sg * 16u + dc;
      dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
      dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
      dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
      dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
    }
  };
  load_tile(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    uint cur = (k0 >> 5) & 1u;
    if (k0 + 32u < K) load_tile(k0 + 32u, cur ^ 1u);
    {
      threadgroup const half *Ar = As_p[cur] + (sgm * 32u) * 32u;
      threadgroup const half *Bc = Bs_p[cur] + sgn * 32u;
      switch (na) {
        case 1: pf_mma_k32_h<1, 4>(acc, Ar, Bc); break;
        case 2: pf_mma_k32_h<2, 4>(acc, Ar, Bc); break;
        case 3: pf_mma_k32_h<3, 4>(acc, Ar, Bc); break;
        case 4: pf_mma_k32_h<4, 4>(acc, Ar, Bc); break;
        default: break;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], Cs + (sgm * 32u + a * 8u) * 64u + sgn * 32u + b * 8u, 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 64u * 16u; e += 128u) {
    uint r = e >> 4, c4 = e & 15u;
    if (r < nv) *(device float4 *)(C + (ulong)(r0 + r) * N + n0 + c4 * 4u) = *(threadgroup float4 *)(Cs + r * 64u + c4 * 4u);
  }
}

// 128x64 Double-Buffered 8-SG (256-thr) Fused-Decode K=3 GEMM (full 128-row tiles only -> direct simdgroup_store!):
// 2x LESS K=3 decode ALU per FLOP (1 tile/SG instead of 2), 2x fewer weight reads, 2x fewer barriers, ZERO Cs staging!
template <uint K, uint N>
inline void gemm_body_k3_fd128(device const half *A, device const uchar *trb, device float *C,
                               uint r0, uint n0, uint t, uint sg,
                               threadgroup half *As0, threadgroup half *Bs0) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u; // sgm in 0..3 (128 rows), sgn in 0..1 (64 cols)
  simdgroup_float8x8 acc[4][4];
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 1, apart = t & 1u; // 256 threads -> 128 rows x 2 halves of 16 halfs!
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const uint dh = sg >> 2, dtn = sg & 3u;   // 8 SGs -> 2 k-halves x 4 n-tiles (1 tile per SG!)
  const ushort i_hi = ushort((dq == 0u) ? ((3u * dc + 23u) % 24u) : ((dq == 1u) ? (3u * dc) : (3u * dc + 1u)));
  const ushort i_lo = ushort((dq == 0u) ? (3u * dc) : ((dq == 1u) ? (3u * dc + 1u) : (3u * dc + 2u)));
  const uint sh = ((dq + 1u) & 3u) * 8u;
  const device uint *tr = (const device uint *)trb;
  threadgroup half *As_p[2] = { As0, As0 + 128u * 32u };
  threadgroup half *Bs_p[2] = { Bs0, Bs0 + 32u * 64u };
  auto load_tile = [&](uint k0, uint bi) {
    threadgroup half *As = As_p[bi];
    threadgroup half *Bs = Bs_p[bi];
    device const half *ap = A + (ulong)(r0 + arow) * K + k0 + apart * 16u;
    threadgroup half  *ad = As + arow * 32u + apart * 16u;
    *(threadgroup half4 *)(ad + 0u)  = *(device const half4 *)(ap + 0u);
    *(threadgroup half4 *)(ad + 4u)  = *(device const half4 *)(ap + 4u);
    *(threadgroup half4 *)(ad + 8u)  = *(device const half4 *)(ap + 8u);
    *(threadgroup half4 *)(ad + 12u) = *(device const half4 *)(ap + 12u);
    half v[8];
    decode8_k3_h(tr + ((ulong)((k0 >> 4) + dh) * NT + ((n0 >> 4) + dtn)) * 24ul, lane, i_hi, i_lo, sh, v);
    threadgroup half *dst = Bs + (dh * 16u) * 64u + dtn * 16u + dc;
    dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
    dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
    dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
    dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
  };
  load_tile(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    uint cur = (k0 >> 5) & 1u;
    if (k0 + 32u < K) load_tile(k0 + 32u, cur ^ 1u);
    pf_mma_k32_h<4, 4>(acc, As_p[cur] + (sgm * 32u) * 32u, Bs_p[cur] + sgn * 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], C + (ulong)(r0 + sgm * 32u + a * 8u) * N + n0 + sgn * 32u + b * 8u, N);
}

// Single-buffered 12 KiB variant of fd128 (fits 2 TGs/core in M4 32 KiB TG mem -> A/B testable via GLM53_METAL_FD128_SB=1!)
template <uint K, uint N>
inline void gemm_body_k3_fd128_sb(device const half *A, device const uchar *trb, device float *C,
                                  uint r0, uint n0, uint t, uint sg,
                                  threadgroup half *As, threadgroup half *Bs) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u;
  simdgroup_float8x8 acc[4][4];
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 1, apart = t & 1u;
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const uint dh = sg >> 2, dtn = sg & 3u;
  const ushort i_hi = ushort((dq == 0u) ? ((3u * dc + 23u) % 24u) : ((dq == 1u) ? (3u * dc) : (3u * dc + 1u)));
  const ushort i_lo = ushort((dq == 0u) ? (3u * dc) : ((dq == 1u) ? (3u * dc + 1u) : (3u * dc + 2u)));
  const uint sh = ((dq + 1u) & 3u) * 8u;
  const device uint *tr = (const device uint *)trb;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    device const half *ap = A + (ulong)(r0 + arow) * K + k0 + apart * 16u;
    threadgroup half  *ad = As + arow * 32u + apart * 16u;
    *(threadgroup half4 *)(ad + 0u)  = *(device const half4 *)(ap + 0u);
    *(threadgroup half4 *)(ad + 4u)  = *(device const half4 *)(ap + 4u);
    *(threadgroup half4 *)(ad + 8u)  = *(device const half4 *)(ap + 8u);
    *(threadgroup half4 *)(ad + 12u) = *(device const half4 *)(ap + 12u);
    half v[8];
    decode8_k3_h(tr + ((ulong)((k0 >> 4) + dh) * NT + ((n0 >> 4) + dtn)) * 24ul, lane, i_hi, i_lo, sh, v);
    threadgroup half *dst = Bs + (dh * 16u) * 64u + dtn * 16u + dc;
    dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
    dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
    dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
    dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pf_mma_k32_h<4, 4>(acc, As + (sgm * 32u) * 32u, Bs + sgn * 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], C + (ulong)(r0 + sgm * 32u + a * 8u) * N + n0 + sgn * 32u + b * 8u, N);
}

kernel void pf_gemm_gu_fd(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[32 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 32 * 32;
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k3_fd<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].tr + (proj ? O_UTR : O_GTR),
                         C + (ulong)proj * p.cap * FF, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_gu_fd64(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[64 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 2 * 64 * 32;
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k3_fd64<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].tr + (proj ? O_UTR : O_GTR),
                           C + (ulong)proj * p.cap * FF, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_gu_fd128(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup half As[2 * 128 * 32];
  threadgroup half Bs[2 * 32 * 64];
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k3_fd128<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].tr + (proj ? O_UTR : O_GTR),
                            C + (ulong)proj * p.cap * FF, T.r0, tg.x * 64u, t, sg, As, Bs);
}

kernel void pf_gemm_gu_fd128_sb(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup half As[128 * 32];
  threadgroup half Bs[32 * 64];
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k3_fd128_sb<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].tr + (proj ? O_UTR : O_GTR),
                               C + (ulong)proj * p.cap * FF, T.r0, tg.x * 64u, t, sg, As, Bs);
}

kernel void pf_gemm_d_fd(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[32 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 32 * 32;
  const PfTile T = tiles[tg.y];
  gemm_body_k3_fd<FF, H>(A, units[T.u].tr + O_DTR, C, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_d_fd64(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[64 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 2 * 64 * 32;
  const PfTile T = tiles[tg.y];
  gemm_body_k3_fd64<FF, H>(A, units[T.u].tr + O_DTR, C, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_d_fd128(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup half As[2 * 128 * 32];
  threadgroup half Bs[2 * 32 * 64];
  const PfTile T = tiles[tg.y];
  gemm_body_k3_fd128<FF, H>(A, units[T.u].tr + O_DTR, C, T.r0, tg.x * 64u, t, sg, As, Bs);
}

kernel void pf_gemm_d_fd128_sb(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup half As[128 * 32];
  threadgroup half Bs[32 * 64];
  const PfTile T = tiles[tg.y];
  gemm_body_k3_fd128_sb<FF, H>(A, units[T.u].tr + O_DTR, C, T.r0, tg.x * 64u, t, sg, As, Bs);
}

// Grid: (16, R, 1), TG 32 (EXACT swiglu_limit=10.0 clamp!)
kernel void pf_mid(
    device const PfUnit *units       [[buffer(0)]],
    device const uint   *unit_of_row [[buffer(1)]],
    device const float  *Cgu         [[buffer(2)]],
    device half         *Z           [[buffer(3)]],
    constant PfParams   &p           [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, pr = tg.y, base = blk * 128u + lid * 4u;
  device const half *sc = units[unit_of_row[pr]].sc;
  float4 cg = *(device const float4 *)(Cgu + (ulong)pr * FF + base);
  float4 cu = *(device const float4 *)(Cgu + ((ulong)p.cap + pr) * FF + base);
  float4 vg = fwht128_sg32(cg, lid) * INV * float4(*(device const half4 *)(sc + SC_GSVH + base));
  float4 vu = fwht128_sg32(cu, lid) * INV * float4(*(device const half4 *)(sc + SC_USVH + base));
  vg = min(vg, float4(SWIGLU_L));
  vu = clamp(vu, float4(-SWIGLU_L), float4(SWIGLU_L));
  half4  z  = half4((vg / (float4(1.0f) + exp(-vg))) * vu);
  half4  ds = *(device const half4 *)(sc + SC_DSUH + base);
  float4 v  = fwht128_sg32(float4(z * ds), lid) * R_SCALE;
  *(device half4 *)(Z + (ulong)pr * FF + base) = half4(v);
}

// Grid: (32, nt, 1), TG 32
kernel void pf_comb(
    device const PfUnit *units       [[buffer(0)]],
    device const uint   *unit_of_row [[buffer(1)]],
    device const float  *Yd          [[buffer(2)]],
    device const uint   *touched     [[buffer(3)]],
    device const uint   *tptr        [[buffer(4)]],
    device const PfCp   *cps         [[buffer(5)]],
    device float        *y           [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, ti = tg.y, base = blk * 128u + lid * 4u;
  float4 acc = float4(0.0f);
  for (uint c = tptr[ti]; c < tptr[ti + 1]; c++) {
    PfCp cp = cps[c];
    float4 yd = *(device const float4 *)(Yd + (ulong)cp.pr * H + base);
    float4 dsv = float4(*(device const half4 *)(units[unit_of_row[cp.pr]].sc + SC_DSVH + base));
    acc += cp.w * (fwht128_sg32(yd, lid) * INV * dsv);
  }
  device float4 *yp = (device float4 *)(y + (ulong)touched[ti] * H + base);
  *yp = *yp + acc;
}
)MSL";

struct ColdGroup {
  uint32_t slot_idx;
  uint32_t exp_idx;
  uint32_t cnt;
  uint32_t _pad;
  uint32_t rows[8];
  float    ws[8];
};

struct DispatchParams {
  uint32_t n_grps;
  uint32_t m_rows;
  uint64_t slot_stride;
  uint32_t chunk_slots;
  uint32_t n_c1;
};

struct PfUnitH   { uint64_t tr; uint64_t sc; uint32_t row0, nrows; };
struct PfParamsH { uint32_t nrows, cap, p0, p1; };
struct PfTileH   { uint32_t u, r0, nv, pad; };
struct PfCpH     { uint32_t pr; float w; };
struct ExtraPiece { uintptr_t base, end; id<MTLBuffer> buf; };

struct Exl3MetalK3 {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLCommandQueue> ka_queue;
  id<MTLComputePipelineState> p_had_gu, p_gu_sk_c1, p_gu_sk_cm, p_swiglu, p_dn_sk_c1, p_dn_sk_cm, p_dn_comb, p_ka;
  id<MTLComputePipelineState> p_pf_unq4, p_pf_pkq4, p_pf_pkq4_bf16, p_pf_pkq4_idx, p_pf_rot, p_pf_gu32, p_pf_gu64, p_pf_gu128, p_pf_mid, p_pf_d32, p_pf_d64, p_pf_d128, p_pf_comb;

  id<MTLBuffer> scales_buf;
  uintptr_t scales_base, scales_end;

  id<MTLBuffer> arena_bufs[8];
  uintptr_t arena_base[8], arena_end[8];
  std::vector<ExtraPiece> extra_pieces;
  id<MTLBuffer> ka_buf;
  int n_chunks;
  uint32_t chunk_slots;
  uint64_t slot_stride;
  uint32_t max_jobs, max_rows;
  id<MTLBuffer> x_buf, jobs_buf, xh_gu_buf, part_gu_buf, xh_d_buf, part_d_buf, y_buf;

  // Streaming Prefill Scratch (allocated lazily!)
  id<MTLBuffer> pf_x_h, pf_y, pf_q4;
  size_t pf_n_tok_cap = 0;
  int pf_cur_ntok = 0;
  id<MTLBuffer> pf_A, pf_C, pf_Z, pf_Yd;
  size_t pf_row_cap = 0;
  id<MTLBuffer> pf_tbl[4];
  size_t pf_tbl_cap[4] = {0, 0, 0, 0};
  id<MTLCommandBuffer> pf_begin_cb = nil;
  id<MTLCommandBuffer> pf_cb[4] = {nil, nil, nil, nil};
  id<MTLCommandBuffer> pf_pack_cb[2] = {nil, nil};
  std::vector<int32_t> pf_row_slot;
  id<MTLBuffer> pf_amx_bf16 = nil;
  uintptr_t pf_amx_ptr = 0;
  size_t pf_amx_bytes = 0;
  id<MTLBuffer> pf_idx_buf = nil;
  size_t pf_idx_cap = 0;

  id<MTLCommandBuffer> inflight_cb;
  int inflight_m;

  std::atomic<bool> ka_stop{false};
  std::atomic<bool> ka_pause{false};
  std::atomic<int64_t> ka_last_ns{0};
  std::thread ka_thread;
};

static inline int64_t mono_ns_k3() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

extern "C" {

Exl3MetalK3 *exl3m_k3_create(void *scales_ptr, size_t scales_bytes,
                             void *arena_ptr, size_t arena_bytes, size_t slot_stride,
                             int max_jobs, int max_rows) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "exl3m_k3: no Metal device\n"); return nullptr; }
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = YES;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSourceK3] options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "exl3m_k3: MSL compile failed: %s\n", [[err localizedDescription] UTF8String]);
      return nullptr;
    }
    auto mk = [&](const char *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) { fprintf(stderr, "exl3m_k3: missing fn %s\n", name); return nil; }
      NSError *e = nil;
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!ps) fprintf(stderr, "exl3m_k3: pso %s failed: %s\n", name, [[e localizedDescription] UTF8String]);
      return ps;
    };
    Exl3MetalK3 *ctx = new Exl3MetalK3();
    ctx->device = dev;
    ctx->queue = [dev newCommandQueue];
    ctx->ka_queue = [dev newCommandQueue];
    ctx->inflight_cb = nil;
    ctx->inflight_m = 0;
    ctx->p_had_gu   = mk("k3_had_gu");
    ctx->p_gu_sk_c1 = mk("k3_gu_splitk_c1");
    ctx->p_gu_sk_cm = mk("k3_gu_splitk_cm");
    ctx->p_swiglu   = mk("k3_swiglu_hadd");
    ctx->p_dn_sk_c1 = mk("k3_down_splitk_c1");
    ctx->p_dn_sk_cm = mk("k3_down_splitk_cm");
    ctx->p_dn_comb  = mk("k3_down_combine");
    ctx->p_ka       = mk("m4_keepawake_ping");
    const char *sb_env = getenv("GLM53_METAL_FD128_SB");
    int use_fd128_sb = (sb_env && atoi(sb_env) != 0) ? 1 : 0;
    ctx->p_pf_unq4  = mk("pf_unpack_q4_to_h");
    ctx->p_pf_pkq4  = mk("pf_pack_f32_to_q4");
    ctx->p_pf_pkq4_bf16 = mk("pf_pack_add_bf16_to_q4");
    ctx->p_pf_pkq4_idx  = mk("pf_pack_idx_to_q4");
    ctx->p_pf_rot   = mk("pf_rot_in_h");
    ctx->p_pf_gu32  = mk("pf_gemm_gu_fd");
    ctx->p_pf_gu64  = mk("pf_gemm_gu_fd64");
    ctx->p_pf_gu128 = mk(use_fd128_sb ? "pf_gemm_gu_fd128_sb" : "pf_gemm_gu_fd128");
    ctx->p_pf_mid   = mk("pf_mid");
    ctx->p_pf_d32   = mk("pf_gemm_d_fd");
    ctx->p_pf_d64   = mk("pf_gemm_d_fd64");
    ctx->p_pf_d128  = mk(use_fd128_sb ? "pf_gemm_d_fd128_sb" : "pf_gemm_d_fd128");
    ctx->p_pf_comb  = mk("pf_comb");
    if (!ctx->p_had_gu || !ctx->p_gu_sk_c1 || !ctx->p_gu_sk_cm || !ctx->p_swiglu ||
        !ctx->p_dn_sk_c1 || !ctx->p_dn_sk_cm || !ctx->p_dn_comb || !ctx->p_ka ||
        !ctx->p_pf_unq4 || !ctx->p_pf_pkq4 || !ctx->p_pf_pkq4_bf16 || !ctx->p_pf_pkq4_idx || !ctx->p_pf_rot || !ctx->p_pf_gu32 || !ctx->p_pf_gu64 || !ctx->p_pf_gu128 ||
        !ctx->p_pf_mid || !ctx->p_pf_d32 || !ctx->p_pf_d64 || !ctx->p_pf_d128 || !ctx->p_pf_comb) {
      delete ctx; return nullptr;
    }

    // Wrap permanent 425 MiB scales pool (page-aligned!)
    ctx->scales_buf = [dev newBufferWithBytesNoCopy:scales_ptr length:scales_bytes
                                            options:MTLResourceStorageModeShared deallocator:nil];
    if (!ctx->scales_buf) {
      fprintf(stderr, "exl3m_k3: scales_buf NoCopy failed (%zu B)\n", scales_bytes);
      delete ctx; return nullptr;
    }
    ctx->scales_base = (uintptr_t)scales_ptr;
    ctx->scales_end  = (uintptr_t)scales_ptr + scales_bytes;

    // Wrap host page-aligned trellis arena in <= 2.25 GiB MTLBuffer chunks (256 x 9 MiB)
    uint32_t total_slots = (uint32_t)(arena_bytes / slot_stride);
    uint32_t cslots = 256u;
    ctx->chunk_slots = cslots;
    ctx->n_chunks = (int)((total_slots + cslots - 1u) / cslots);
    if (ctx->n_chunks < 1 || ctx->n_chunks > 8) {
      fprintf(stderr, "exl3m_k3: bad n_chunks=%d\n", ctx->n_chunks);
      delete ctx; return nullptr;
    }
    for (int ci = 0; ci < 8; ++ci) {
      if (ci < ctx->n_chunks) {
        size_t s0 = (size_t)ci * cslots;
        size_t cnt = (s0 + cslots <= total_slots) ? cslots : (total_slots - s0);
        uint8_t *ptr = (uint8_t *)arena_ptr + s0 * slot_stride;
        size_t len = cnt * slot_stride;
        ctx->arena_bufs[ci] = [dev newBufferWithBytesNoCopy:ptr length:len
                                                    options:MTLResourceStorageModeShared deallocator:nil];
        if (!ctx->arena_bufs[ci]) {
          fprintf(stderr, "exl3m_k3: arena NoCopy failed chunk %d (%zu B)\n", ci, len);
          delete ctx; return nullptr;
        }
        ctx->arena_base[ci] = (uintptr_t)ptr;
        ctx->arena_end[ci]  = (uintptr_t)ptr + len;
      } else {
        ctx->arena_bufs[ci] = ctx->arena_bufs[0];
        ctx->arena_base[ci] = 0;
        ctx->arena_end[ci]  = 0;
      }
    }
    ctx->slot_stride = slot_stride;
    uint32_t max_grps = (max_jobs < 64) ? 64u : (uint32_t)max_jobs;
    ctx->max_jobs = max_grps;
    ctx->max_rows = max_rows;
    ctx->x_buf       = [dev newBufferWithLength:(size_t)max_rows * 4096 * 2 options:MTLResourceStorageModeShared];
    ctx->jobs_buf    = [dev newBufferWithLength:(size_t)max_grps * sizeof(ColdGroup) options:MTLResourceStorageModeShared];
    ctx->xh_gu_buf   = [dev newBufferWithLength:(size_t)max_grps * 2 * 8 * 4096 * 2 options:MTLResourceStorageModePrivate];
    ctx->part_gu_buf = [dev newBufferWithLength:(size_t)max_grps * 2 * 4 * 8 * 2048 * 4 options:MTLResourceStorageModePrivate];
    ctx->xh_d_buf    = [dev newBufferWithLength:(size_t)max_grps * 8 * 2048 * 2 options:MTLResourceStorageModePrivate];
    ctx->part_d_buf  = [dev newBufferWithLength:(size_t)max_grps * 2 * 8 * 4096 * 4 options:MTLResourceStorageModePrivate];
    ctx->y_buf       = [dev newBufferWithLength:(size_t)max_rows * 4096 * 4 options:MTLResourceStorageModeShared];
    ctx->ka_buf      = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    const char *ka_env = getenv("B70_METAL_KEEPAWAKE");
    int ka_on = (ka_env && ka_env[0] == '0') ? 0 : 1;
    if (ka_on) {
      ctx->ka_stop.store(false);
      ctx->ka_pause.store(false);
      ctx->ka_last_ns.store(0);
      ctx->ka_thread = std::thread([ctx]() {
        uint32_t iters = 8000u;
        while (!ctx->ka_stop.load(std::memory_order_relaxed)) {
          int64_t last = ctx->ka_last_ns.load(std::memory_order_relaxed);
          int64_t now  = mono_ns_k3();
          if (last > 0 && (now - last) < 100000000LL) {
            if (!ctx->ka_pause.load(std::memory_order_relaxed)) {
              @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->ka_queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_ka];
                [enc setBuffer:ctx->ka_buf offset:0 atIndex:0];
                [enc setBytes:&iters length:4 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(80, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
              }
            }
            usleep(250);
          } else {
            usleep(5000);
          }
        }
      });
    }
    return ctx;
  }
}

const char *exl3m_k3_device_name(Exl3MetalK3 *ctx) {
  return [[ctx->device name] UTF8String];
}

int exl3m_k3_submit_async(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                          int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                          const uint32_t *row_idx, const float *weights) {
  if (n_jobs == 0) {
    ctx->inflight_cb = nil;
    ctx->inflight_m = m_rows;
    return 0;
  }
  if (n_jobs > 256 || m_rows > (int)ctx->max_rows) return -1;
  ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    memcpy([ctx->x_buf contents], x_fp16, (size_t)m_rows * 4096 * 2);
    ColdGroup tmp_grps[64];
    uint32_t n_grps = 0;
    for (int i = 0; i < n_jobs; ++i) {
      uint32_t sl = slot_idx[i];
      uint32_t ex = exp_idx[i];
      int found = -1;
      for (int g = (int)n_grps - 1; g >= 0; --g) {
        if (tmp_grps[g].slot_idx == sl && tmp_grps[g].exp_idx == ex && tmp_grps[g].cnt < 8u) { found = g; break; }
      }
      if (found < 0) {
        if (n_grps >= ctx->max_jobs || n_grps >= 64u) return -1;
        found = (int)n_grps++;
        memset(&tmp_grps[found], 0, sizeof(ColdGroup));
        tmp_grps[found].slot_idx = sl;
        tmp_grps[found].exp_idx  = ex;
      }
      uint32_t t = tmp_grps[found].cnt++;
      tmp_grps[found].rows[t] = row_idx[i];
      tmp_grps[found].ws[t]   = weights[i];
    }
    // Partition into [0..n_c1-1] (cnt==1 low-register fast path) and [n_c1..n_grps-1] (cnt>=2 multi-token path)
    ColdGroup *grps = (ColdGroup *)[ctx->jobs_buf contents];
    uint32_t n_c1 = 0, cm_pos = n_grps;
    for (uint32_t g = 0; g < n_grps; ++g) {
      if (tmp_grps[g].cnt == 1u) grps[n_c1++] = tmp_grps[g];
      else                       grps[--cm_pos] = tmp_grps[g];
    }
    uint32_t n_cm = n_grps - n_c1;
    DispatchParams dp = {n_grps, (uint32_t)m_rows, ctx->slot_stride, ctx->chunk_slots, n_c1};
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setBuffer:ctx->scales_buf offset:0 atIndex:1];
    for (int ci = 0; ci < 8; ++ci) [enc setBuffer:ctx->arena_bufs[ci] offset:0 atIndex:(5 + ci)];

    [enc setComputePipelineState:ctx->p_had_gu];
    [enc setBuffer:ctx->x_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->xh_gu_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 2, n_grps) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (n_c1 > 0u) {
      [enc setComputePipelineState:ctx->p_gu_sk_c1];
      [enc setBuffer:ctx->xh_gu_buf offset:0 atIndex:0];
      [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
      [enc setBytes:&dp length:sizeof(dp) atIndex:3];
      [enc setBuffer:ctx->part_gu_buf offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(64, 2, n_c1 * 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (n_cm > 0u) {
      [enc setComputePipelineState:ctx->p_gu_sk_cm];
      [enc setBuffer:ctx->xh_gu_buf offset:0 atIndex:0];
      [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
      [enc setBytes:&dp length:sizeof(dp) atIndex:3];
      [enc setBuffer:ctx->part_gu_buf offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(128, 2, n_cm * 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc setComputePipelineState:ctx->p_swiglu];
    [enc setBuffer:ctx->part_gu_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->xh_d_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(16, n_grps, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (n_c1 > 0u) {
      [enc setComputePipelineState:ctx->p_dn_sk_c1];
      [enc setBuffer:ctx->xh_d_buf offset:0 atIndex:0];
      [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
      [enc setBytes:&dp length:sizeof(dp) atIndex:3];
      [enc setBuffer:ctx->part_d_buf offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(128, n_c1 * 2u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (n_cm > 0u) {
      [enc setComputePipelineState:ctx->p_dn_sk_cm];
      [enc setBuffer:ctx->xh_d_buf offset:0 atIndex:0];
      [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
      [enc setBytes:&dp length:sizeof(dp) atIndex:3];
      [enc setBuffer:ctx->part_d_buf offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(256, n_cm * 2u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc setComputePipelineState:ctx->p_dn_comb];
    [enc setBuffer:ctx->part_d_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->y_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    ctx->inflight_cb = cb;
    ctx->inflight_m = m_rows;
    return 0;
  }
}

int exl3m_k3_wait(Exl3MetalK3 *ctx, float *y_out_fp32, double *gpu_ms_out) {
  if (!ctx->inflight_cb) {
    if (ctx->inflight_m > 0) memset(y_out_fp32, 0, (size_t)ctx->inflight_m * 4096 * sizeof(float));
    if (gpu_ms_out) *gpu_ms_out = 0.0;
    return 0;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = ctx->inflight_cb;
    ctx->inflight_cb = nil;
    [cb waitUntilCompleted];
    ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (cb.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "exl3m_k3: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
      return -2;
    }
    if (gpu_ms_out) *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    memcpy(y_out_fp32, [ctx->y_buf contents], (size_t)ctx->inflight_m * 4096 * sizeof(float));
    return 0;
  }
}

int exl3m_k3_run(Exl3MetalK3 *ctx, const uint16_t *x_fp16, int m_rows,
                 int n_jobs, const uint32_t *slot_idx, const uint32_t *exp_idx,
                 const uint32_t *row_idx, const float *weights,
                 float *y_out_fp32, double *gpu_ms_out) {
  int rc = exl3m_k3_submit_async(ctx, x_fp16, m_rows, n_jobs, slot_idx, exp_idx, row_idx, weights);
  if (rc != 0) return rc;
  return exl3m_k3_wait(ctx, y_out_fp32, gpu_ms_out);
}

void exl3m_k3_destroy(Exl3MetalK3 *ctx) {
  if (!ctx) return;
  ctx->ka_stop.store(true, std::memory_order_relaxed);
  if (ctx->ka_thread.joinable()) ctx->ka_thread.join();
  @autoreleasepool {
    ctx->inflight_cb = nil;
    ctx->pf_begin_cb = nil;
    for (int s = 0; s < 4; ++s) ctx->pf_cb[s] = nil;
    for (int s = 0; s < 2; ++s) ctx->pf_pack_cb[s] = nil;
    ctx->pf_amx_bf16 = nil;
    ctx->pf_amx_ptr = 0;
    ctx->pf_amx_bytes = 0;
    ctx->pf_idx_buf = nil;
    ctx->pf_idx_cap = 0;
    delete ctx;
  }
}

// =================================================================================================
// Streaming K=3 Fused-Decode simdgroup_matrix Prefill API
// =================================================================================================
int exl3m_k3_register_extra(Exl3MetalK3 *ctx, void *base, size_t len) {
  @autoreleasepool {
    id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:base length:len
                                                      options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) { fprintf(stderr, "exl3m_k3: register_extra failed (%zu bytes)\n", len); return -1; }
    ctx->extra_pieces.push_back({(uintptr_t)base, (uintptr_t)base + len, buf});
    return 0;
  }
}

int exl3m_k3_bind_chunk(Exl3MetalK3 *ctx, int chunk_idx, void *base, size_t len) {
  if (!ctx || chunk_idx < ctx->n_chunks || chunk_idx >= 8 || !base || len == 0) return -1;
  @autoreleasepool {
    id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:base length:len
                                                      options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) { fprintf(stderr, "exl3m_k3: bind_chunk %d failed (%zu bytes)\n", chunk_idx, len); return -1; }
    ctx->arena_bufs[chunk_idx] = buf;
    ctx->arena_base[chunk_idx] = (uintptr_t)base;
    ctx->arena_end[chunk_idx]  = (uintptr_t)base + len;
    return 0;
  }
}

static bool resolve_tr_addr(Exl3MetalK3 *ctx, const void *ptr, uint64_t &gpu_addr, id<MTLBuffer> __strong &buf_out) {
  uintptr_t a = (uintptr_t)ptr;
  for (int ci = 0; ci < ctx->n_chunks; ++ci) {
    if (a >= ctx->arena_base[ci] && a + 9437184ULL <= ctx->arena_end[ci]) {
      gpu_addr = ctx->arena_bufs[ci].gpuAddress + (a - ctx->arena_base[ci]);
      buf_out = ctx->arena_bufs[ci];
      return true;
    }
  }
  for (auto &ep : ctx->extra_pieces) {
    if (a >= ep.base && a + 9437184ULL <= ep.end) {
      gpu_addr = ep.buf.gpuAddress + (a - ep.base);
      buf_out = ep.buf;
      return true;
    }
  }
  return false;
}

int exl3m_k3_pf_ensure_cap(Exl3MetalK3 *ctx, int n_tok) {
  if (n_tok < 1 || n_tok > 131072) return -1;
  @autoreleasepool {
    if ((size_t)n_tok > ctx->pf_n_tok_cap) {
      size_t cap = std::max<size_t>((size_t)n_tok, 256);
      ctx->pf_x_h = [ctx->device newBufferWithLength:cap * 4096ULL * 2ULL options:MTLResourceStorageModeShared];
      ctx->pf_y   = [ctx->device newBufferWithLength:cap * 4096ULL * 4ULL options:MTLResourceStorageModeShared];
      ctx->pf_q4  = [ctx->device newBufferWithLength:cap * 2304ULL        options:MTLResourceStorageModeShared];
      if (!ctx->pf_x_h || !ctx->pf_y || !ctx->pf_q4) return -2;
      ctx->pf_n_tok_cap = cap;
    }
    size_t want_rcap = std::min<size_t>(4160, std::max<size_t>(256, (size_t)n_tok * 8ULL + 64ULL));
    if (ctx->pf_row_cap < want_rcap) {
      ctx->pf_A  = [ctx->device newBufferWithLength:2ULL * want_rcap * 4096ULL * 2ULL options:MTLResourceStorageModePrivate];
      ctx->pf_C  = [ctx->device newBufferWithLength:2ULL * want_rcap * 2048ULL * 4ULL options:MTLResourceStorageModePrivate];
      ctx->pf_Z  = [ctx->device newBufferWithLength:want_rcap * 2048ULL * 2ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_Yd = [ctx->device newBufferWithLength:want_rcap * 4096ULL * 4ULL       options:MTLResourceStorageModePrivate];
      if (!ctx->pf_A || !ctx->pf_C || !ctx->pf_Z || !ctx->pf_Yd) return -3;
      ctx->pf_row_cap = want_rcap;
    }
    return 0;
  }
}

void *exl3m_k3_pf_q4_ptr(Exl3MetalK3 *ctx) {
  return ctx->pf_q4 ? [ctx->pf_q4 contents] : nullptr;
}

int exl3m_k3_pf_zero_y_async(Exl3MetalK3 *ctx, int n_tok) {
  if (n_tok < 1 || n_tok > 131072) return -1;
  ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    int erc = exl3m_k3_pf_ensure_cap(ctx, n_tok);
    if (erc != 0) return erc;
    ctx->pf_cur_ntok = n_tok;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:ctx->pf_y range:NSMakeRange(0, (size_t)n_tok * 4096ULL * 4ULL) value:0];
    [bl endEncoding];
    [cb commit];
    ctx->pf_begin_cb = cb;
    return 0;
  }
}

int exl3m_k3_pf_unpack_q4_slice(Exl3MetalK3 *ctx, int row_start, int n_rows) {
  if (n_rows <= 0) return 0;
  if (row_start < 0 || row_start + n_rows > ctx->pf_cur_ntok) return -1;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:ctx->p_pf_unq4];
    [en setBuffer:ctx->pf_q4  offset:(NSUInteger)row_start * 2304ULL atIndex:0];
    [en setBuffer:ctx->pf_x_h offset:(NSUInteger)row_start * 8192ULL atIndex:1];
    [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)n_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [en endEncoding];
    [cb commit];
    ctx->pf_begin_cb = cb;
    return 0;
  }
}

int exl3m_k3_pf_begin(Exl3MetalK3 *ctx, const void *x_in, int n_tok, int is_q4) {
  if (n_tok < 1 || n_tok > 131072) return -1;
  ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    int erc = exl3m_k3_pf_ensure_cap(ctx, n_tok);
    if (erc != 0) return erc;
    ctx->pf_cur_ntok = n_tok;
    if (x_in) {
      if (is_q4) { if (x_in != [ctx->pf_q4 contents]) memcpy([ctx->pf_q4 contents], x_in, (size_t)n_tok * 2304ULL); }
      else       { if (x_in != [ctx->pf_x_h contents]) memcpy([ctx->pf_x_h contents], x_in, (size_t)n_tok * 4096ULL * 2ULL); }
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:ctx->pf_y range:NSMakeRange(0, (size_t)n_tok * 4096ULL * 4ULL) value:0];
    [bl endEncoding];
    if (is_q4) {
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:ctx->p_pf_unq4];
      [en setBuffer:ctx->pf_q4  offset:0 atIndex:0];
      [en setBuffer:ctx->pf_x_h offset:0 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [en endEncoding];
    }
    [cb commit];
    ctx->pf_begin_cb = cb;
    return 0;
  }
}

int exl3m_k3_pf_wait_begin(Exl3MetalK3 *ctx, double *gpu_ms_out) {
  @autoreleasepool {
    if (ctx->pf_begin_cb) {
      id<MTLCommandBuffer> cb = ctx->pf_begin_cb; ctx->pf_begin_cb = nil;
      [cb waitUntilCompleted];
      if (gpu_ms_out) *gpu_ms_out += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return 0;
  }
}

const uint16_t *exl3m_k3_pf_x_ptr(Exl3MetalK3 *ctx) {
  return (const uint16_t *)[ctx->pf_x_h contents];
}

float *exl3m_k3_pf_y_ptr(Exl3MetalK3 *ctx) {
  return (float *)[ctx->pf_y contents];
}

void exl3m_k3_pf_release_large(Exl3MetalK3 *ctx) {
  @autoreleasepool {
    if (ctx->pf_n_tok_cap > 2048) {
      ctx->pf_x_h = nil; ctx->pf_y = nil; ctx->pf_q4 = nil;
      ctx->pf_n_tok_cap = 0;
    }
    if (ctx->pf_row_cap > 512) {
      ctx->pf_A = nil; ctx->pf_C = nil; ctx->pf_Z = nil; ctx->pf_Yd = nil;
      ctx->pf_row_cap = 0;
    }
    ctx->pf_amx_bf16 = nil;
    ctx->pf_amx_ptr = 0;
    ctx->pf_amx_bytes = 0;
    if (ctx->pf_idx_cap > 4096) { ctx->pf_idx_buf = nil; ctx->pf_idx_cap = 0; }
  }
}

int exl3m_k3_pf_wait_slot(Exl3MetalK3 *ctx, int tbl_slot, double *gpu_ms_out) {
  if (tbl_slot < 0 || tbl_slot > 3) return -1;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = ctx->pf_cb[tbl_slot];
    if (!cb) return 0;
    ctx->pf_cb[tbl_slot] = nil;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "exl3m_k3_pf: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
      return -2;
    }
    if (gpu_ms_out) *gpu_ms_out += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    return 0;
  }
}

int exl3m_k3_pf_submit_batch(Exl3MetalK3 *ctx, int tbl_slot, int n_units,
                             const void *const *unit_tr_ptrs, const uint32_t *unit_exp_idx,
                             int n_pairs, const int32_t *pair_u, const int32_t *pair_row, const float *pair_w) {
  if (tbl_slot < 0 || tbl_slot > 3 || n_units <= 0 || n_pairs <= 0) return 0;
  ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    if (ctx->pf_cb[tbl_slot]) {
      id<MTLCommandBuffer> prev = ctx->pf_cb[tbl_slot];
      ctx->pf_cb[tbl_slot] = nil;
      [prev waitUntilCompleted];
    }
    const int n_tok = ctx->pf_cur_ntok;
    std::vector<uint32_t> ucnt((size_t)n_units + 1, 0);
    for (int p = 0; p < n_pairs; ++p) ucnt[(size_t)pair_u[p] + 1]++;
    for (int u = 0; u < n_units; ++u) ucnt[(size_t)u + 1] += ucnt[(size_t)u];
    std::vector<uint32_t> order((size_t)n_pairs);
    {
      std::vector<uint32_t> fill(ucnt.begin(), ucnt.end() - 1);
      for (int p = 0; p < n_pairs; ++p) order[fill[(size_t)pair_u[p]]++] = (uint32_t)p;
    }
    std::vector<int> active_u;
    active_u.reserve(n_units);
    for (int u = 0; u < n_units; ++u) if (ucnt[u + 1] > ucnt[u]) active_u.push_back(u);
    if (active_u.empty()) return 0;

    std::vector<uint64_t> u_tr_addr(active_u.size());
    std::vector<uint64_t> u_sc_addr(active_u.size());
    std::vector<id<MTLBuffer>> used_bufs;
    used_bufs.push_back(ctx->scales_buf);
    for (size_t i = 0; i < active_u.size(); ++i) {
      int u = active_u[i];
      id<MTLBuffer> b = nil;
      if (!resolve_tr_addr(ctx, unit_tr_ptrs[u], u_tr_addr[i], b)) {
        fprintf(stderr, "exl3m_k3_pf: unregistered trellis ptr %p (u=%d)\n", unit_tr_ptrs[u], u);
        return -3;
      }
      u_sc_addr[i] = ctx->scales_buf.gpuAddress + (uint64_t)unit_exp_idx[u] * 36864ULL;
      bool dup = false;
      for (auto &x : used_bufs) if (x == b) { dup = true; break; }
      if (!dup) used_bufs.push_back(b);
    }

    // Partition active units into super-chunks strictly <= CHUNK_ROWS (4096 rows -> Metal Private scratch
    // stays strictly <= 211 MiB FOREVER, even when skewed 93.4K prompts route 40,000+ tokens to 1 expert!).
    constexpr uint32_t CHUNK_ROWS = 4096u;
    struct UnitSlice { size_t ai; uint32_t off; uint32_t nr; };
    std::vector<UnitSlice> slices;
    slices.reserve(active_u.size() + 16);
    for (size_t i = 0; i < active_u.size(); ++i) {
      uint32_t tot_nr = ucnt[active_u[i] + 1] - ucnt[active_u[i]];
      for (uint32_t off = 0; off < tot_nr; off += CHUNK_ROWS) {
        slices.push_back({i, off, std::min<uint32_t>(CHUNK_ROWS, tot_nr - off)});
      }
    }
    struct Sup { size_t s0, s1; uint32_t rows; };
    std::vector<Sup> sups;
    {
      size_t s0 = 0; uint32_t rows = 0;
      for (size_t s = 0; s < slices.size(); ++s) {
        if (s > s0 && rows + slices[s].nr > CHUNK_ROWS) { sups.push_back({s0, s, rows}); s0 = s; rows = 0; }
        rows += slices[s].nr;
      }
      sups.push_back({s0, slices.size(), rows});
    }
    uint32_t max_rows = 0;
    size_t tbl_need = 4096;
    for (auto &sp : sups) {
      max_rows = std::max(max_rows, sp.rows);
      size_t G = sp.s1 - sp.s0, R = sp.rows;
      tbl_need += 4096 + G * sizeof(PfUnitH) + R * 8 + (R / 32 + G + 2) * 48 + R * 16 + (size_t)n_tok * 4;
    }
    if (max_rows + 64 > ctx->pf_row_cap) {
      size_t rcap = max_rows + 64;
      ctx->pf_A  = [ctx->device newBufferWithLength:2ULL * rcap * 4096ULL * 2ULL options:MTLResourceStorageModePrivate];
      ctx->pf_C  = [ctx->device newBufferWithLength:2ULL * rcap * 2048ULL * 4ULL options:MTLResourceStorageModePrivate];
      ctx->pf_Z  = [ctx->device newBufferWithLength:rcap * 2048ULL * 2ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_Yd = [ctx->device newBufferWithLength:rcap * 4096ULL * 4ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_row_cap = rcap;
    }
    if (tbl_need > ctx->pf_tbl_cap[tbl_slot]) {
      size_t ncap = std::max(tbl_need, ctx->pf_tbl_cap[tbl_slot] + ctx->pf_tbl_cap[tbl_slot] / 2);
      ctx->pf_tbl[tbl_slot] = [ctx->device newBufferWithLength:(ncap + 255) & ~(size_t)255 options:MTLResourceStorageModeShared];
      ctx->pf_tbl_cap[tbl_slot] = ncap;
    }

    char *tbl = (char *)[ctx->pf_tbl[tbl_slot] contents];
    size_t toff = 0;
    auto take = [&](size_t n) { toff = (toff + 255) & ~(size_t)255; size_t o = toff; toff += n; return o; };
    if (ctx->pf_row_slot.size() < (size_t)n_tok) ctx->pf_row_slot.assign((size_t)n_tok, -1);
    auto &row_slot = ctx->pf_row_slot;

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    for (auto &b : used_bufs) [en useResource:b usage:MTLResourceUsageRead];
    const MTLSize tg32  = MTLSizeMake(32, 1, 1);
    const MTLSize tg128 = MTLSizeMake(128, 1, 1);
    const MTLSize tg256 = MTLSizeMake(256, 1, 1);

    for (auto &sp : sups) {
      const size_t G = sp.s1 - sp.s0;
      const uint32_t R = sp.rows;
      size_t o_units = take(G * sizeof(PfUnitH));
      size_t o_uor   = take((size_t)R * 4);
      size_t o_src   = take((size_t)R * 4);
      size_t ntiles_max = (size_t)R / 32 + G + 2;
      size_t o_t32   = take(ntiles_max * sizeof(PfTileH));
      size_t o_t64   = take(ntiles_max * sizeof(PfTileH));
      size_t o_t128  = take(ntiles_max * sizeof(PfTileH));

      PfUnitH *U    = (PfUnitH *)(tbl + o_units);
      uint32_t *uor = (uint32_t *)(tbl + o_uor);
      int32_t *src  = (int32_t *)(tbl + o_src);
      PfTileH *t32  = (PfTileH *)(tbl + o_t32);
      PfTileH *t64  = (PfTileH *)(tbl + o_t64);
      PfTileH *t128 = (PfTileH *)(tbl + o_t128);
      uint32_t n32 = 0, n64 = 0, n128 = 0, pr = 0;
      std::vector<float> pw(R);
      std::vector<uint32_t> prow(R);

      for (size_t g = 0; g < G; ++g) {
        const UnitSlice &sl = slices[sp.s0 + g];
        int u = active_u[sl.ai];
        uint32_t nr = sl.nr;
        U[g] = { u_tr_addr[sl.ai], u_sc_addr[sl.ai], pr, nr };
        for (uint32_t i = 0; i < nr; ++i, ++pr) {
          uint32_t p = order[ucnt[u] + sl.off + i];
          uor[pr] = (uint32_t)g;
          src[pr] = pair_row[p];
          pw[pr]  = pair_w[p];
          prow[pr] = (uint32_t)pair_row[p];
        }
        uint32_t r = 0;
        while (r < nr) {
          uint32_t rem = nr - r;
          if (rem >= 128)     { t128[n128++] = {(uint32_t)g, U[g].row0 + r, 128u, 0}; r += 128; }
          else if (rem > 32)  { t64[n64++]   = {(uint32_t)g, U[g].row0 + r, std::min<uint32_t>(64, rem), 0}; r += 64; }
          else                { t32[n32++]   = {(uint32_t)g, U[g].row0 + r, rem, 0}; r += 32; }
        }
      }

      PfParamsH pp = { R, (uint32_t)ctx->pf_row_cap, 0, 0 };
      [en setComputePipelineState:ctx->p_pf_rot];
      [en setBuffer:ctx->pf_x_h offset:0 atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:1];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor   atIndex:2];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_src   atIndex:3];
      [en setBuffer:ctx->pf_A offset:0 atIndex:4];
      [en setBytes:&pp length:sizeof(pp) atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake(32, R, 2) threadsPerThreadgroup:tg32];

      if (n32) {
        [en setComputePipelineState:ctx->p_pf_gu32];
        [en setBuffer:ctx->pf_A offset:0 atIndex:0];
        [en setBuffer:ctx->pf_C offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t32 atIndex:2];
        [en setBytes:&pp length:sizeof(pp) atIndex:3];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(32, n32, 2) threadsPerThreadgroup:tg128];
      }
      if (n64) {
        [en setComputePipelineState:ctx->p_pf_gu64];
        [en setBuffer:ctx->pf_A offset:0 atIndex:0];
        [en setBuffer:ctx->pf_C offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t64 atIndex:2];
        [en setBytes:&pp length:sizeof(pp) atIndex:3];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(32, n64, 2) threadsPerThreadgroup:tg128];
      }
      if (n128) {
        [en setComputePipelineState:ctx->p_pf_gu128];
        [en setBuffer:ctx->pf_A offset:0 atIndex:0];
        [en setBuffer:ctx->pf_C offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t128 atIndex:2];
        [en setBytes:&pp length:sizeof(pp) atIndex:3];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(32, n128, 2) threadsPerThreadgroup:tg256];
      }

      [en setComputePipelineState:ctx->p_pf_mid];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor   atIndex:1];
      [en setBuffer:ctx->pf_C offset:0 atIndex:2];
      [en setBuffer:ctx->pf_Z offset:0 atIndex:3];
      [en setBytes:&pp length:sizeof(pp) atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake(16, R, 1) threadsPerThreadgroup:tg32];

      if (n32) {
        [en setComputePipelineState:ctx->p_pf_d32];
        [en setBuffer:ctx->pf_Z offset:0 atIndex:0];
        [en setBuffer:ctx->pf_Yd offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t32 atIndex:2];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(64, n32, 1) threadsPerThreadgroup:tg128];
      }
      if (n64) {
        [en setComputePipelineState:ctx->p_pf_d64];
        [en setBuffer:ctx->pf_Z offset:0 atIndex:0];
        [en setBuffer:ctx->pf_Yd offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t64 atIndex:2];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(64, n64, 1) threadsPerThreadgroup:tg128];
      }
      if (n128) {
        [en setComputePipelineState:ctx->p_pf_d128];
        [en setBuffer:ctx->pf_Z offset:0 atIndex:0];
        [en setBuffer:ctx->pf_Yd offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t128 atIndex:2];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(64, n128, 1) threadsPerThreadgroup:tg256];
      }

      size_t o_touched = take((size_t)R * 4);
      size_t o_tptr    = take(((size_t)R + 1) * 4);
      size_t o_cps     = take((size_t)R * sizeof(PfCpH));
      uint32_t *touched = (uint32_t *)(tbl + o_touched);
      uint32_t *tptr    = (uint32_t *)(tbl + o_tptr);
      PfCpH *cps        = (PfCpH *)(tbl + o_cps);
      uint32_t nt = 0;
      for (uint32_t i = 0; i < R; ++i) {
        int32_t &rs = row_slot[prow[i]];
        if (rs < 0) { rs = (int32_t)nt; touched[nt++] = prow[i]; }
      }
      std::vector<uint32_t> cnt(nt + 1, 0);
      for (uint32_t i = 0; i < R; ++i) cnt[(size_t)row_slot[prow[i]] + 1]++;
      for (uint32_t i = 0; i < nt; ++i) cnt[i + 1] += cnt[i];
      memcpy(tptr, cnt.data(), ((size_t)nt + 1) * 4);
      {
        std::vector<uint32_t> fill(cnt.begin(), cnt.end() - 1);
        for (uint32_t i = 0; i < R; ++i) cps[fill[(size_t)row_slot[prow[i]]]++] = { i, pw[i] };
      }
      for (uint32_t i = 0; i < nt; ++i) row_slot[touched[i]] = -1;

      [en setComputePipelineState:ctx->p_pf_comb];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units   atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor     atIndex:1];
      [en setBuffer:ctx->pf_Yd offset:0 atIndex:2];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_touched atIndex:3];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_tptr    atIndex:4];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_cps     atIndex:5];
      [en setBuffer:ctx->pf_y offset:0 atIndex:6];
      if (nt) [en dispatchThreadgroups:MTLSizeMake(32, nt, 1) threadsPerThreadgroup:tg32];
    }

    [en endEncoding];
    [cb commit];
    ctx->pf_cb[tbl_slot] = cb;
    return 0;
  }
}

int exl3m_k3_pf_wait_compute(Exl3MetalK3 *ctx, double *gpu_ms_out) {
  @autoreleasepool {
    double gms = 0.0;
    if (ctx->pf_begin_cb) {
      id<MTLCommandBuffer> cb = ctx->pf_begin_cb; ctx->pf_begin_cb = nil;
      [cb waitUntilCompleted];
      gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    for (int s = 0; s < 4; ++s) {
      if (ctx->pf_cb[s]) {
        id<MTLCommandBuffer> cb = ctx->pf_cb[s]; ctx->pf_cb[s] = nil;
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          fprintf(stderr, "exl3m_k3_pf_wait_compute: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
          return -2;
        }
        gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
    }
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k3_pf_pack_out(Exl3MetalK3 *ctx, void *y_out, int is_q4, double *gpu_ms_out) {
  @autoreleasepool {
    double gms = 0.0;
    const int n_tok = ctx->pf_cur_ntok;
    if (is_q4) {
      id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:ctx->p_pf_pkq4];
      [en setBuffer:ctx->pf_y  offset:0 atIndex:0];
      [en setBuffer:ctx->pf_q4 offset:0 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [en endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      if (y_out && y_out != [ctx->pf_q4 contents]) memcpy(y_out, [ctx->pf_q4 contents], (size_t)n_tok * 2304ULL);
    } else {
      if (y_out && y_out != [ctx->pf_y contents]) memcpy(y_out, [ctx->pf_y contents], (size_t)n_tok * 4096ULL * 4ULL);
    }
    ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k3_pf_pack_add_bf16(Exl3MetalK3 *ctx, void *amx_bf16, size_t amx_bytes, double *gpu_ms_out) {
  if (!amx_bf16 || amx_bytes == 0) return exl3m_k3_pf_pack_out(ctx, nullptr, 1, gpu_ms_out);
  @autoreleasepool {
    if (ctx->pf_amx_ptr != (uintptr_t)amx_bf16 || ctx->pf_amx_bytes != amx_bytes) {
      ctx->pf_amx_bf16 = [ctx->device newBufferWithBytesNoCopy:amx_bf16 length:amx_bytes
                                                       options:MTLResourceStorageModeShared deallocator:nil];
      if (!ctx->pf_amx_bf16) {
        fprintf(stderr, "exl3m_k3_pf_pack_add_bf16: NoCopy wrap failed (%zu B)\n", amx_bytes);
        return -1;
      }
      ctx->pf_amx_ptr = (uintptr_t)amx_bf16;
      ctx->pf_amx_bytes = amx_bytes;
    }
    const int n_tok = ctx->pf_cur_ntok;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:ctx->p_pf_pkq4_bf16];
    [en setBuffer:ctx->pf_y        offset:0 atIndex:0];
    [en setBuffer:ctx->pf_amx_bf16 offset:0 atIndex:1];
    [en setBuffer:ctx->pf_q4       offset:0 atIndex:2];
    [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [en endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double gms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k3_pf_pack_idx_q4(Exl3MetalK3 *ctx, const uint32_t *tok_idx, int n_touched,
                            void *amx_bf16, size_t amx_bytes, double *gpu_ms_out) {
  if (n_touched <= 0) {
    ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    return 0;
  }
  @autoreleasepool {
    if ((size_t)n_touched > ctx->pf_idx_cap) {
      size_t ncap = std::max<size_t>((size_t)n_touched, 4096);
      ctx->pf_idx_buf = [ctx->device newBufferWithLength:ncap * 4ULL options:MTLResourceStorageModeShared];
      if (!ctx->pf_idx_buf) return -1;
      ctx->pf_idx_cap = ncap;
    }
    memcpy([ctx->pf_idx_buf contents], tok_idx, (size_t)n_touched * 4ULL);
    uint32_t has_amx = (amx_bf16 && amx_bytes > 0) ? 1u : 0u;
    if (has_amx && (ctx->pf_amx_ptr != (uintptr_t)amx_bf16 || ctx->pf_amx_bytes != amx_bytes)) {
      ctx->pf_amx_bf16 = [ctx->device newBufferWithBytesNoCopy:amx_bf16 length:amx_bytes
                                                       options:MTLResourceStorageModeShared deallocator:nil];
      if (!ctx->pf_amx_bf16) return -2;
      ctx->pf_amx_ptr = (uintptr_t)amx_bf16;
      ctx->pf_amx_bytes = amx_bytes;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:ctx->p_pf_pkq4_idx];
    [en setBuffer:ctx->pf_y                                     offset:0 atIndex:0];
    [en setBuffer:(has_amx ? ctx->pf_amx_bf16 : ctx->pf_y)      offset:0 atIndex:1];
    [en setBuffer:ctx->pf_idx_buf                               offset:0 atIndex:2];
    [en setBuffer:ctx->pf_q4                                    offset:0 atIndex:3];
    [en setBytes:&has_amx length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)n_touched, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [en endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double gms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k3_pf_pack_idx_slice_async(Exl3MetalK3 *ctx, const uint32_t *tok_idx_full, int n_touched_full,
                                     int slice_off, int slice_len,
                                     void *amx_bf16, size_t amx_bytes, int cb_slot) {
  if (cb_slot < 0 || cb_slot > 1 || slice_len <= 0) return -1;
  @autoreleasepool {
    if (ctx->pf_pack_cb[cb_slot]) {
      id<MTLCommandBuffer> prev = ctx->pf_pack_cb[cb_slot];
      ctx->pf_pack_cb[cb_slot] = nil;
      [prev waitUntilCompleted];
    }
    if (slice_off == 0) {
      if ((size_t)n_touched_full > ctx->pf_idx_cap) {
        size_t ncap = std::max<size_t>((size_t)n_touched_full, 4096);
        ctx->pf_idx_buf = [ctx->device newBufferWithLength:ncap * 4ULL options:MTLResourceStorageModeShared];
        if (!ctx->pf_idx_buf) return -1;
        ctx->pf_idx_cap = ncap;
      }
      memcpy([ctx->pf_idx_buf contents], tok_idx_full, (size_t)n_touched_full * 4ULL);
    }
    uint32_t has_amx = (amx_bf16 && amx_bytes > 0) ? 1u : 0u;
    if (has_amx && (ctx->pf_amx_ptr != (uintptr_t)amx_bf16 || ctx->pf_amx_bytes != amx_bytes)) {
      ctx->pf_amx_bf16 = [ctx->device newBufferWithBytesNoCopy:amx_bf16 length:amx_bytes
                                                       options:MTLResourceStorageModeShared deallocator:nil];
      if (!ctx->pf_amx_bf16) return -2;
      ctx->pf_amx_ptr = (uintptr_t)amx_bf16;
      ctx->pf_amx_bytes = amx_bytes;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:ctx->p_pf_pkq4_idx];
    [en setBuffer:ctx->pf_y                                     offset:0 atIndex:0];
    [en setBuffer:(has_amx ? ctx->pf_amx_bf16 : ctx->pf_y)      offset:0 atIndex:1];
    [en setBuffer:ctx->pf_idx_buf                               offset:(NSUInteger)slice_off * 4ULL atIndex:2];
    [en setBuffer:ctx->pf_q4                                    offset:(NSUInteger)slice_off * 2304ULL atIndex:3];
    [en setBytes:&has_amx length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(128, (NSUInteger)slice_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [en endEncoding];
    [cb commit];
    ctx->pf_pack_cb[cb_slot] = cb;
    return 0;
  }
}

int exl3m_k3_pf_wait_pack_slice(Exl3MetalK3 *ctx, int cb_slot, int is_last, double *gpu_ms_out) {
  if (cb_slot < 0 || cb_slot > 1) return -1;
  @autoreleasepool {
    if (ctx->pf_pack_cb[cb_slot]) {
      id<MTLCommandBuffer> cb = ctx->pf_pack_cb[cb_slot];
      ctx->pf_pack_cb[cb_slot] = nil;
      [cb waitUntilCompleted];
      if (gpu_ms_out) *gpu_ms_out += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    if (is_last) {
      ctx->ka_last_ns.store(mono_ns_k3(), std::memory_order_relaxed);
      ctx->ka_pause.store(false, std::memory_order_relaxed);
    }
    return 0;
  }
}

int exl3m_k3_pf_finish(Exl3MetalK3 *ctx, void *y_out, int is_q4, double *gpu_ms_out) {
  int rc = exl3m_k3_pf_wait_compute(ctx, gpu_ms_out);
  if (rc != 0) return rc;
  return exl3m_k3_pf_pack_out(ctx, y_out, is_q4, gpu_ms_out);
}

} // extern "C"
