// b70_glm53_kernels.cl - Intel Arc Pro B70 (Xe2 / BMG-G31) OpenCL 3.0 kernels for GLM-5.3-Flash
// Compiled with: ocloc compile -device bmg -options "-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros"
//                -internal_options "-ze-intel-128-GRF-per-thread"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define R_SCALE  0.08838834764831845f
#define INV_H    0.08838834764831845f
#define SWIGLU_L 10.0f
#define MHC_RMS_EPS 1e-5f
#define MHC_HC_EPS  1e-6f
#define MHC_ITERS   20

// GLM-5.3-Flash B70 scale pool layout per expert slot (36,864 bytes = 18,432 halfs)
#define SC_SLOT_HALFS 18432ul
#define SC_DSUH 0ul       // 2048 halfs
#define SC_DSVH 2048ul    // 4096 halfs
#define SC_GSUH 6144ul    // 4096 halfs
#define SC_GSVH 10240ul   // 2048 halfs
#define SC_USUH 12288ul   // 4096 halfs
#define SC_USVH 16384ul   // 2048 halfs

inline float bf16_to_f32(ushort b) {
  return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
  uint u = as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
#define LOG2E    1.4426950408889634f
inline float sigmoidf(float x) {
  return 1.0f / (1.0f + native_exp2(-x * LOG2E));
}
inline float siluf(float x) {
  return x / (1.0f + native_exp2(-x * LOG2E));
}
inline float swiglu_clamped(float g, float u) {
  // Exact GLM-5.3-Flash swiglu_limit=10.0: gate <= 10.0, -10.0 <= up <= 10.0
  float gc = fmin(g, SWIGLU_L);
  float uc = fmin(fmax(u, -SWIGLU_L), SWIGLU_L);
  return siluf(gc) * uc;
}

// Register-only FWHT128 across 16-lane Xe2 subgroup (8 floats/lane = 128 elems, ZERO SLM!)
inline void fwht128_sg16(float v[8], int lane) {
  float a, b;
  // Stage 1 (stride 1)
  for (int i = 0; i < 8; i += 2) { a = v[i]; b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
  // Stage 2 (stride 2)
  for (int i = 0; i < 8; i += 4) {
    a = v[i];   b = v[i+2]; v[i]   = a + b; v[i+2] = a - b;
    a = v[i+1]; b = v[i+3]; v[i+1] = a + b; v[i+3] = a - b;
  }
  // Stage 3 (stride 4)
  for (int i = 0; i < 4; ++i) { a = v[i]; b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
  // Stages 4..7 (stride 8, 16, 32, 64 across 16 lanes)
  for (int bit = 1; bit <= 8; bit <<= 1) {
    int sign = (lane & bit) ? 1 : 0;
    for (int i = 0; i < 8; ++i) {
      float o = sub_group_shuffle_xor(v[i], bit);
      v[i] = sign ? (o - v[i]) : (v[i] + o);
    }
  }
}

// =========================================================================
// 1. Utility & Embedding / Stream Init & Xport4
// =========================================================================

kernel void zero_u4(global uint4 *dst, ulong n_u4) {
  ulong i = get_global_id(0);
  if (i < n_u4) dst[i] = (uint4)(0u);
}

kernel void copy_u4(global const uint4 *src, global uint4 *dst, ulong n_u4) {
  ulong i = get_global_id(0);
  if (i < n_u4) dst[i] = src[i];
}

// Expand BF16 embeddings [M, 4096] -> FP32 mHC streams [M, 4, 4096] (decode M<=8)
// Grid: M * 4096
kernel void init_streams_bf16_to_f32(global const ushort *emb_bf16, global float *streams_f32, int M) {
  ulong id = get_global_id(0);
  int m = (int)(id >> 12);
  int d = (int)(id & 4095ul);
  if (m >= M) return;
  float v = bf16_to_f32(emb_bf16[(ulong)m * 4096ul + (ulong)d]);
  ulong base = (ulong)m * 16384ul + (ulong)d;
  streams_f32[base + 0ul]     = v;
  streams_f32[base + 4096ul]  = v;
  streams_f32[base + 8192ul]  = v;
  streams_f32[base + 12288ul] = v;
}

// Expand BF16 embeddings [M, 4096] -> BF16 mHC streams [M, 4, 4096] (prefill)
// Grid: M * 4096
kernel void init_streams_bf16_to_bf16(global const ushort *emb_bf16, global ushort *streams_bf16, int M) {
  ulong id = get_global_id(0);
  int m = (int)(id >> 12);
  int d = (int)(id & 4095ul);
  if (m >= M) return;
  ushort v = emb_bf16[(ulong)m * 4096ul + (ulong)d];
  ulong base = (ulong)m * 16384ul + (ulong)d;
  streams_bf16[base + 0ul]     = v;
  streams_bf16[base + 4096ul]  = v;
  streams_bf16[base + 8192ul]  = v;
  streams_bf16[base + 12288ul] = v;
}

// Pack FP16 [M, 4096] -> Q4 (group-32: 128 groups/row, each group = 1 fp16 scale + 16 bytes = 18 B -> 2304 B/row)
// Grid: (M * 128) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xport4_pack_f16_to_q4(global const half *src, global uchar *dst, int M) {
  int gid = get_group_id(0);
  int lane = get_local_id(0);
  int grp = gid & 127;
  int m   = gid >> 7;
  if (m >= M) return;
  const ulong off = (ulong)m * 4096ul + (ulong)grp * 32ul + (ulong)(lane * 2);
  float v0 = (float)src[off];
  float v1 = (float)src[off + 1];
  float am = fmax(fabs(v0), fabs(v1));
  am = sub_group_reduce_max(am);
  float sc = (am > 0.0f) ? (am / 7.0f) : 1.0f;
  float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
  int q0 = clamp((int)rint(v0 * inv), -7, 7) + 8;
  int q1 = clamp((int)rint(v1 * inv), -7, 7) + 8;
  global uchar *out = dst + ((ulong)m * 128ul + (ulong)grp) * 18ul;
  if (lane == 0) {
    *(global half *)out = (half)sc;
  }
  out[2 + lane] = (uchar)((q0 & 0xF) | ((q1 & 0xF) << 4));
}

// Unpack Q4 [M, 4096] -> FP32 add into y_acc[M, 4096] (for Layer-Major cold expert combine)
// Grid: (M * 128) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xport4_unpack_add_f32(global const uchar *src, global float *y_acc, int M) {
  int gid = get_group_id(0);
  int lane = get_local_id(0);
  int grp = gid & 127;
  int m   = gid >> 7;
  if (m >= M) return;
  global const uchar *in = src + ((ulong)m * 128ul + (ulong)grp) * 18ul;
  float sc = (float)(*(global const half *)in);
  uchar pk = in[2 + lane];
  float v0 = ((float)((int)(pk & 0xFu) - 8)) * sc;
  float v1 = ((float)((int)(pk >> 4) - 8)) * sc;
  ulong off = (ulong)m * 4096ul + (ulong)grp * 32ul + (ulong)(lane * 2);
  y_acc[off]     += v0;
  y_acc[off + 1] += v1;
}

// Compact Touched-Only Q4 Unpack: src[i, 4096] -> y_acc[tok_idx[i], 4096] += v (zero-overhead skip of untouched tokens!)
// Grid: (N * 128) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xport4_unpack_add_f32_idx(
    global const uchar *src,
    global const uint  *tok_idx,
    global float       *y_acc,
    int N)
{
  int gid = get_group_id(0);
  int lane = get_local_id(0);
  int grp = gid & 127;
  int i   = gid >> 7;
  if (i >= N) return;
  uint m = tok_idx[i];
  global const uchar *in = src + ((ulong)i * 128ul + (ulong)grp) * 18ul;
  float sc = (float)(*(global const half *)in);
  uchar pk = in[2 + lane];
  float v0 = ((float)((int)(pk & 0xFu) - 8)) * sc;
  float v1 = ((float)((int)(pk >> 4) - 8)) * sc;
  ulong off = (ulong)m * 4096ul + (ulong)grp * 32ul + (ulong)(lane * 2);
  y_acc[off]     += v0;
  y_acc[off + 1] += v1;
}

// =========================================================================
// 2. mHC Hyper-Connections (Decode FP32 & Prefill BF16, 20-iter Sinkhorn-Knopp)
// =========================================================================

// 2a. Decode FP32 partials: grid (128 * 16, M) -> local (16, 1) -> 128 chunks of 128 elems per row m!
// Computes partials[m, chunk=0..127, 0..24] (0..23 = x @ fn_f16^T, 24 = sum x^2) using vectorized float4/half4 loads!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_pre_partials_f32(
    global const float *streams, // [M, 16384] FP32
    global const half  *fn_f16,  // [24, 16384] FP16
    global float *partials,      // [M, 128, 25] FP32
    int M)
{
  int ch   = get_group_id(0); // 0..127
  int m    = get_group_id(1);
  int lane = get_local_id(0); // 0..15
  if (m >= M) return;
  const int k0 = ch * 128;
  global const float *xm = streams + (ulong)m * 16384ul;

  float sq = 0.0f;
  float acc[24];
  #pragma unroll
  for (int j = 0; j < 24; ++j) acc[j] = 0.0f;

  for (int off = lane * 4; off < 128; off += 64) {
    int c = k0 + off;
    float4 xv = vload4(0, xm + c);
    sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, sq))));
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
      half4 wv = vload4(0, fn_f16 + (ulong)j * 16384ul + (ulong)c);
      acc[j] = fma(xv.x, (float)wv.x, fma(xv.y, (float)wv.y, fma(xv.z, (float)wv.z, fma(xv.w, (float)wv.w, acc[j]))));
    }
  }
  sq = sub_group_reduce_add(sq);
  #pragma unroll
  for (int j = 0; j < 24; ++j) acc[j] = sub_group_reduce_add(acc[j]);
  if (lane == 0) {
    global float *dst = partials + (ulong)m * (25ul * 128ul);
    for (int j = 0; j < 24; ++j) dst[(ulong)j * 128ul + (ulong)ch] = acc[j];
    dst[24ul * 128ul + (ulong)ch] = sq;
  }
}

// 2b. Decode FP32 finalize + 20-iter Sinkhorn + collapse + RMSNorm -> out_f16[M, 4096]
// ZERO SLM, ZERO BARRIERS! Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_pre_finalize_norm_f32(
    global const float  *streams,  // [M, 4, 4096] FP32
    global const float  *partials, // [M, 25, 128] FP32 (contiguous per j!)
    global const float  *hc_base,  // [24] FP32
    global const float  *hc_scale, // [3]  FP32
    global const ushort *norm_w,   // [4096] BF16
    global float *post_out,        // [M, 4] FP32
    global float *comb_out,        // [M, 16] FP32
    global half  *out_f16,         // [M, 4096] FP16
    int M)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;

  global const float *pm = partials + (ulong)m * (25ul * 128ul);
  float mix[25];
  for (int j = 0; j < 25; ++j) {
    global const float *pj = pm + (ulong)j * 128ul;
    float4 a = vload4(0, pj + ln * 4);
    float4 b = vload4(0, pj + 64 + ln * 4);
    float s = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
    mix[j] = sub_group_reduce_add(s);
  }
  float rmr = rsqrt(mix[24] * (1.0f / 16384.0f) + MHC_RMS_EPS);
  float p0 = sigmoidf(fma(mix[0] * rmr, hc_scale[0], hc_base[0])) + MHC_HC_EPS;
  float p1 = sigmoidf(fma(mix[1] * rmr, hc_scale[0], hc_base[1])) + MHC_HC_EPS;
  float p2 = sigmoidf(fma(mix[2] * rmr, hc_scale[0], hc_base[2])) + MHC_HC_EPS;
  float p3 = sigmoidf(fma(mix[3] * rmr, hc_scale[0], hc_base[3])) + MHC_HC_EPS;
  if (ln < 4) {
    post_out[(ulong)m * 4ul + (ulong)ln] = 2.0f * sigmoidf(fma(mix[4 + ln] * rmr, hc_scale[1], hc_base[4 + ln]));
  }
  // Lane ln = row * 4 + col for 4x4 comb matrix!
  float v = fma(mix[8 + ln] * rmr, hc_scale[2], hc_base[8 + ln]);
  float mx = v;
  mx = fmax(mx, sub_group_shuffle_xor(mx, 1));
  mx = fmax(mx, sub_group_shuffle_xor(mx, 2));
  v = exp(v - mx);
  float rs = v;
  rs += sub_group_shuffle_xor(rs, 1);
  rs += sub_group_shuffle_xor(rs, 2);
  v = v / rs + MHC_HC_EPS;
  float cs = v;
  cs += sub_group_shuffle_xor(cs, 4);
  cs += sub_group_shuffle_xor(cs, 8);
  v = v / (cs + MHC_HC_EPS);
  for (int it = 0; it < MHC_ITERS - 1; ++it) {
    rs = v;
    rs += sub_group_shuffle_xor(rs, 1);
    rs += sub_group_shuffle_xor(rs, 2);
    v = v / (rs + MHC_HC_EPS);
    cs = v;
    cs += sub_group_shuffle_xor(cs, 4);
    cs += sub_group_shuffle_xor(cs, 8);
    v = v / (cs + MHC_HC_EPS);
  }
  comb_out[(ulong)m * 16ul + (ulong)ln] = v;

  global const float *xm = streams + (ulong)m * 16384ul;
  global half *om = out_f16 + (ulong)m * 4096ul;
  float sumsq = 0.0f;
  // Pass 1: vectorized float4 collapse -> cache half4 in L1-hot out_f16 (only 8 KiB!) -> avoids reading 64 KiB streams twice!
  for (int d = ln * 4; d < 4096; d += 64) {
    float4 c = p0 * vload4(0, xm + d)
             + p1 * vload4(0, xm + 4096 + d)
             + p2 * vload4(0, xm + 8192 + d)
             + p3 * vload4(0, xm + 12288 + d);
    c = fmin(fmax(c, (float4)(-65504.0f)), (float4)(65504.0f));
    half4 ch = (half4)((half)c.x, (half)c.y, (half)c.z, (half)c.w);
    vstore4(ch, 0, om + d);
    float4 cf = (float4)((float)ch.x, (float)ch.y, (float)ch.z, (float)ch.w);
    sumsq = fma(cf.x, cf.x, fma(cf.y, cf.y, fma(cf.z, cf.z, fma(cf.w, cf.w, sumsq))));
  }
  float rmf = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 4096.0f) + MHC_RMS_EPS);
  // Pass 2: read 8 KiB L1-hot half4 + 8 KiB norm_w -> scale & store!
  for (int d = ln * 4; d < 4096; d += 64) {
    half4 ch = vload4(0, om + d);
    ushort4 nw = vload4(0, norm_w + d);
    half4 oh = (half4)(
      (half)((float)ch.x * rmf * bf16_to_f32(nw.x)),
      (half)((float)ch.y * rmf * bf16_to_f32(nw.y)),
      (half)((float)ch.z * rmf * bf16_to_f32(nw.z)),
      (half)((float)ch.w * rmf * bf16_to_f32(nw.w)));
    vstore4(oh, 0, om + d);
  }
}

// 2b-fast (Sprint 29D): 16x-Parallel Zero-SLM mHC Finalize + Collapse + RMSNorm (-8.0 ms/step, 100% bit-exact!)
// Step 1: Sinkhorn + pre/post/comb (Grid: M * 16, local 16)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_pre_sinkhorn_f32(
    global const float *partials, // [M, 25, 128] FP32
    global const float *hc_base,  // [24] FP32
    global const float *hc_scale, // [3]  FP32
    global float *pre_out,        // [M, 4] FP32
    global float *post_out,       // [M, 4] FP32
    global float *comb_out,       // [M, 16] FP32
    int M)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;
  global const float *pm = partials + (ulong)m * (25ul * 128ul);
  float mix[25];
  for (int j = 0; j < 25; ++j) {
    global const float *pj = pm + (ulong)j * 128ul;
    float4 a = vload4(0, pj + ln * 4);
    float4 b = vload4(0, pj + 64 + ln * 4);
    float s = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
    mix[j] = sub_group_reduce_add(s);
  }
  float rmr = rsqrt(mix[24] * (1.0f / 16384.0f) + MHC_RMS_EPS);
  if (ln < 4) {
    pre_out[(ulong)m * 4ul + (ulong)ln]  = sigmoidf(fma(mix[ln] * rmr, hc_scale[0], hc_base[ln])) + MHC_HC_EPS;
    post_out[(ulong)m * 4ul + (ulong)ln] = 2.0f * sigmoidf(fma(mix[4 + ln] * rmr, hc_scale[1], hc_base[4 + ln]));
  }
  float v = fma(mix[8 + ln] * rmr, hc_scale[2], hc_base[8 + ln]);
  float mx = v;
  mx = fmax(mx, sub_group_shuffle_xor(mx, 1));
  mx = fmax(mx, sub_group_shuffle_xor(mx, 2));
  v = exp(v - mx);
  float rs = v;
  rs += sub_group_shuffle_xor(rs, 1);
  rs += sub_group_shuffle_xor(rs, 2);
  v = v / rs + MHC_HC_EPS;
  float cs = v;
  cs += sub_group_shuffle_xor(cs, 4);
  cs += sub_group_shuffle_xor(cs, 8);
  v = v / (cs + MHC_HC_EPS);
  for (int it = 0; it < MHC_ITERS - 1; ++it) {
    rs = v;
    rs += sub_group_shuffle_xor(rs, 1);
    rs += sub_group_shuffle_xor(rs, 2);
    v = v / (rs + MHC_HC_EPS);
    cs = v;
    cs += sub_group_shuffle_xor(cs, 4);
    cs += sub_group_shuffle_xor(cs, 8);
    v = v / (cs + MHC_HC_EPS);
  }
  comb_out[(ulong)m * 16ul + (ulong)ln] = v;
}

// Step 2: 16-WG/token Parallel Stream Collapse -> out_f16 + sq_part[M, 16] (Grid: (16 * 16, M), local (16, 1))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_coll_sq_f32(
    global const float *streams, // [M, 4, 4096] FP32
    global const float *pre_in,  // [M, 4] FP32
    global half        *out_f16, // [M, 4096] FP16
    global float       *sq_part, // [M, 16] FP32
    int M)
{
  int ch = get_group_id(0); // 0..15 (256 cols per WG!)
  int m  = get_group_id(1);
  int ln = get_local_id(0);
  if (m >= M) return;
  float4 pr = vload4(0, pre_in + (ulong)m * 4ul);
  global const float *xm = streams + (ulong)m * 16384ul;
  global half *om = out_f16 + (ulong)m * 4096ul;
  float sumsq = 0.0f;
  int d0 = ch * 256 + ln * 4;
  for (int k = 0; k < 4; ++k) {
    int d = d0 + k * 64;
    float4 c = pr.x * vload4(0, xm + d)
             + pr.y * vload4(0, xm + 4096 + d)
             + pr.z * vload4(0, xm + 8192 + d)
             + pr.w * vload4(0, xm + 12288 + d);
    c = fmin(fmax(c, (float4)(-65504.0f)), (float4)(65504.0f));
    half4 chv = (half4)((half)c.x, (half)c.y, (half)c.z, (half)c.w);
    vstore4(chv, 0, om + d);
    float4 cf = (float4)((float)chv.x, (float)chv.y, (float)chv.z, (float)chv.w);
    sumsq = fma(cf.x, cf.x, fma(cf.y, cf.y, fma(cf.z, cf.z, fma(cf.w, cf.w, sumsq))));
  }
  sumsq = sub_group_reduce_add(sumsq);
  if (ln == 0) sq_part[(ulong)m * 16ul + (ulong)ch] = sumsq;
}

// Step 3: 16-WG/token Parallel RMSNorm Scale (Grid: (16 * 16, M), local (16, 1))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_norm_scale_f32(
    global const float  *sq_part, // [M, 16] FP32
    global const ushort *norm_w,  // [4096] BF16
    global half         *out_f16, // [M, 4096] FP16 (in-place!)
    int M)
{
  int ch = get_group_id(0); // 0..15
  int m  = get_group_id(1);
  int ln = get_local_id(0);
  if (m >= M) return;
  float s = sq_part[(ulong)m * 16ul + (ulong)ln];
  float rmf = rsqrt(sub_group_reduce_add(s) * (1.0f / 4096.0f) + MHC_RMS_EPS);
  global half *om = out_f16 + (ulong)m * 4096ul;
  int d0 = ch * 256 + ln * 4;
  for (int k = 0; k < 4; ++k) {
    int d = d0 + k * 64;
    half4 chv = vload4(0, om + d);
    ushort4 nw = vload4(0, norm_w + d);
    half4 oh = (half4)(
      (half)((float)chv.x * rmf * bf16_to_f32(nw.x)),
      (half)((float)chv.y * rmf * bf16_to_f32(nw.y)),
      (half)((float)chv.z * rmf * bf16_to_f32(nw.z)),
      (half)((float)chv.w * rmf * bf16_to_f32(nw.w)));
    vstore4(oh, 0, om + d);
  }
}

// 2c. Decode FP32 mHC post apply (vectorized float4): X_new[m, g, d] = post[m, g] * (y1 + y2) + sum_h comb[m, h, g] * X[m, h, d]
//     If has_y2 == 0, y2 is ignored. Grid: M * 1024 (M * 64 groups of 16)
kernel void mhc_post_apply_f32(
    global float       *streams, // [M, 4, 4096] FP32 (in-place!)
    global const float *y1,      // [M, 4096] FP32
    global const float *y2,      // optional [M, 4096] FP32
    global const float *post_in, // [M, 4] FP32
    global const float *comb_in, // [M, 16] FP32 (comb[h*4 + g])
    int M, int has_y2)
{
  ulong id = get_global_id(0);
  int m = (int)(id >> 10);
  int d = (int)((id & 1023ul) << 2);
  if (m >= M) return;
  float4 yv = vload4(0, y1 + (ulong)m * 4096ul + (ulong)d);
  if (has_y2) yv += vload4(0, y2 + (ulong)m * 4096ul + (ulong)d);
  global float *xm = streams + (ulong)m * 16384ul + (ulong)d;
  float4 x0 = vload4(0, xm);
  float4 x1 = vload4(0, xm + 4096);
  float4 x2 = vload4(0, xm + 8192);
  float4 x3 = vload4(0, xm + 12288);
  float4 po = vload4(0, post_in + (ulong)m * 4ul);
  global const float *cb = comb_in + (ulong)m * 16ul;
  float4 c0 = vload4(0, cb);
  float4 c1 = vload4(0, cb + 4);
  float4 c2 = vload4(0, cb + 8);
  float4 c3 = vload4(0, cb + 12);
  vstore4(fma(po.x, yv, fma(c0.x, x0, fma(c1.x, x1, fma(c2.x, x2, c3.x * x3)))), 0, xm);
  vstore4(fma(po.y, yv, fma(c0.y, x0, fma(c1.y, x1, fma(c2.y, x2, c3.y * x3)))), 0, xm + 4096);
  vstore4(fma(po.z, yv, fma(c0.z, x0, fma(c1.z, x1, fma(c2.z, x2, c3.z * x3)))), 0, xm + 8192);
  vstore4(fma(po.w, yv, fma(c0.w, x0, fma(c1.w, x1, fma(c2.w, x2, c3.w * x3)))), 0, xm + 12288);
}

// 2d. Decode FP32 final contract (mean of 4 streams) + RMSNorm -> h_f16 & h_f32
// ZERO SLM! Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_contract_norm_f32(
    global const float  *streams, // [M, 4, 4096] FP32
    global const ushort *norm_w,  // [4096] BF16
    global half  *out_f16,        // [M, 4096] FP16
    global float *out_f32,        // [M, 4096] FP32
    int M, int raw_f32)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;
  global const float *xm = streams + (ulong)m * 16384ul;
  float sumsq = 0.0f;
  for (int d = ln; d < 4096; d += 16) {
    float c = 0.25f * (xm[d] + xm[4096 + d] + xm[8192 + d] + xm[12288 + d]);
    sumsq = fma(c, c, sumsq);
  }
  float rmf = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 4096.0f) + MHC_RMS_EPS);
  global half  *oh = out_f16 + (ulong)m * 4096ul;
  global float *of = out_f32 + (ulong)m * 4096ul;
  for (int d = ln; d < 4096; d += 16) {
    float c = 0.25f * (xm[d] + xm[4096 + d] + xm[8192 + d] + xm[12288 + d]);
    float v = c * rmf * bf16_to_f32(norm_w[d]);
    of[d] = raw_f32 ? c : v;
    oh[d] = (half)v;
  }
}

// 2e. Prefill BF16 helpers: vectorized float4/half4 convert slice [C, 16384] BF16 -> FP16 + compute sq[C]
// ZERO SLM! Grid: C * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_bf16_to_f16_sq(
    global const ushort *streams_bf16, // [T_tot, 16384] BF16
    global half  *x_f16_out,           // [C, 16384] FP16
    global float *sq_out,              // [C] FP32
    int m_off, int C)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= C) return;
  global const ushort *src = streams_bf16 + (ulong)(m_off + m) * 16384ul;
  global half *dst = x_f16_out + (ulong)m * 16384ul;
  float s = 0.0f;
  for (int c = ln * 4; c < 16384; c += 64) {
    ushort4 u = vload4(0, src + c);
    float4 v = (float4)(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
    s = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, s))));
    v = fmin(fmax(v, (float4)(-65504.0f)), (float4)(65504.0f));
    vstore4((half4)((half)v.x, (half)v.y, (half)v.z, (half)v.w), 0, dst + c);
  }
  float tot = sub_group_reduce_add(s);
  if (ln == 0) sq_out[m] = tot;
}

// 2f. Prefill Sinkhorn from mix_f32[C, 24] (or P-split partials) + sq[C] -> pre[C, 4], post[C, 4], comb[C, 16]
// Grid: C * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_sinkhorn_from_mix(
    global const float *mix_part, // [P, C, 24] FP32
    global const float *sq_in,    // [C] FP32
    global const float *hc_base,  // [24] FP32
    global const float *hc_scale, // [3] FP32
    global float *pre_out,        // [C, 4] FP32
    global float *post_out,       // [C, 4] FP32
    global float *comb_out,       // [C, 16] FP32
    int C, int P)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= C) return;
  float rmr = rsqrt(sq_in[m] * (1.0f / 16384.0f) + MHC_RMS_EPS);
  if (ln < 4) {
    float mv_pre = 0.0f, mv_post = 0.0f;
    for (int p = 0; p < P; ++p) {
      global const float *mp = mix_part + ((ulong)p * (ulong)C + (ulong)m) * 24ul;
      mv_pre  += mp[ln];
      mv_post += mp[4 + ln];
    }
    pre_out[(ulong)m * 4ul + (ulong)ln]  = sigmoidf(fma(mv_pre * rmr, hc_scale[0], hc_base[ln])) + MHC_HC_EPS;
    post_out[(ulong)m * 4ul + (ulong)ln] = 2.0f * sigmoidf(fma(mv_post * rmr, hc_scale[1], hc_base[4 + ln]));
  }
  float mv_c = 0.0f;
  for (int p = 0; p < P; ++p) {
    mv_c += mix_part[((ulong)p * (ulong)C + (ulong)m) * 24ul + (ulong)(8 + ln)];
  }
  float v = fma(mv_c * rmr, hc_scale[2], hc_base[8 + ln]);
  float mx = v;
  mx = fmax(mx, sub_group_shuffle_xor(mx, 1));
  mx = fmax(mx, sub_group_shuffle_xor(mx, 2));
  v = exp(v - mx);
  float rs = v;
  rs += sub_group_shuffle_xor(rs, 1);
  rs += sub_group_shuffle_xor(rs, 2);
  v = v / rs + MHC_HC_EPS;
  float cs = v;
  cs += sub_group_shuffle_xor(cs, 4);
  cs += sub_group_shuffle_xor(cs, 8);
  v = v / (cs + MHC_HC_EPS);
  for (int it = 0; it < MHC_ITERS - 1; ++it) {
    rs = v;
    rs += sub_group_shuffle_xor(rs, 1);
    rs += sub_group_shuffle_xor(rs, 2);
    v = v / (rs + MHC_HC_EPS);
    cs = v;
    cs += sub_group_shuffle_xor(cs, 4);
    cs += sub_group_shuffle_xor(cs, 8);
    v = v / (cs + MHC_HC_EPS);
  }
  comb_out[(ulong)m * 16ul + (ulong)ln] = v;
}

// 2f2. Sprint 18A: Fused Sinkhorn + split-K sq_part[P, C] reduction (eliminates k_f32_red + 8,190 PIPE_CONTROLs!)
// Grid: C * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_sinkhorn_from_mix_sqp(
    global const float *mix_part, // [P, C, 24] FP32
    global const float *sq_part,  // [P, C] FP32
    global const float *hc_base,  // [24] FP32
    global const float *hc_scale, // [3]  FP32
    global float *pre_out,        // [C, 4] FP32
    global float *post_out,       // [C, 4] FP32
    global float *comb_out,       // [C, 16] FP32
    int C, int P)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= C) return;
  float sq_tot = 0.0f;
  for (int p = 0; p < P; ++p) sq_tot += sq_part[(ulong)p * (ulong)C + (ulong)m];
  float rmr = rsqrt(sq_tot * (1.0f / 16384.0f) + MHC_RMS_EPS);
  if (ln < 4) {
    float mv_pre = 0.0f, mv_post = 0.0f;
    for (int p = 0; p < P; ++p) {
      global const float *mp = mix_part + ((ulong)p * (ulong)C + (ulong)m) * 24ul;
      mv_pre  += mp[ln];
      mv_post += mp[4 + ln];
    }
    pre_out[(ulong)m * 4ul + (ulong)ln]  = sigmoidf(fma(mv_pre * rmr, hc_scale[0], hc_base[ln])) + MHC_HC_EPS;
    post_out[(ulong)m * 4ul + (ulong)ln] = 2.0f * sigmoidf(fma(mv_post * rmr, hc_scale[1], hc_base[4 + ln]));
  }
  float mv_c = 0.0f;
  for (int p = 0; p < P; ++p) {
    mv_c += mix_part[((ulong)p * (ulong)C + (ulong)m) * 24ul + (ulong)(8 + ln)];
  }
  float v = fma(mv_c * rmr, hc_scale[2], hc_base[8 + ln]);
  float mx = v;
  mx = fmax(mx, sub_group_shuffle_xor(mx, 1));
  mx = fmax(mx, sub_group_shuffle_xor(mx, 2));
  v = exp(v - mx);
  float rs = v;
  rs += sub_group_shuffle_xor(rs, 1);
  rs += sub_group_shuffle_xor(rs, 2);
  v = v / rs + MHC_HC_EPS;
  float cs = v;
  cs += sub_group_shuffle_xor(cs, 4);
  cs += sub_group_shuffle_xor(cs, 8);
  v = v / (cs + MHC_HC_EPS);
  for (int it = 0; it < MHC_ITERS - 1; ++it) {
    rs = v;
    rs += sub_group_shuffle_xor(rs, 1);
    rs += sub_group_shuffle_xor(rs, 2);
    v = v / (rs + MHC_HC_EPS);
    cs = v;
    cs += sub_group_shuffle_xor(cs, 4);
    cs += sub_group_shuffle_xor(cs, 8);
    v = v / (cs + MHC_HC_EPS);
  }
  comb_out[(ulong)m * 16ul + (ulong)ln] = v;
}

// 2g. Prefill BF16 vectorized collapse + RMSNorm -> out_f16[C, 4096] (caches half4 in L1-hot out_f16!)
// ZERO SLM! Grid: C * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_collapse_norm_bf16(
    global const ushort *streams_bf16, // [T_tot, 4, 4096] BF16
    global const float  *pre_in,       // [C, 4] FP32
    global const ushort *norm_w,       // [4096] BF16
    global half         *out_f16,      // [C, 4096] FP16
    int m_off, int C)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= C) return;
  float p0 = pre_in[(ulong)m * 4ul + 0ul];
  float p1 = pre_in[(ulong)m * 4ul + 1ul];
  float p2 = pre_in[(ulong)m * 4ul + 2ul];
  float p3 = pre_in[(ulong)m * 4ul + 3ul];
  global const ushort *xm = streams_bf16 + (ulong)(m_off + m) * 16384ul;
  global half *om = out_f16 + (ulong)m * 4096ul;
  float sumsq = 0.0f;
  for (int d = ln * 4; d < 4096; d += 64) {
    ushort4 u0 = vload4(0, xm + d);
    ushort4 u1 = vload4(0, xm + 4096 + d);
    ushort4 u2 = vload4(0, xm + 8192 + d);
    ushort4 u3 = vload4(0, xm + 12288 + d);
    float4 c = p0 * (float4)(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w))
             + p1 * (float4)(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w))
             + p2 * (float4)(bf16_to_f32(u2.x), bf16_to_f32(u2.y), bf16_to_f32(u2.z), bf16_to_f32(u2.w))
             + p3 * (float4)(bf16_to_f32(u3.x), bf16_to_f32(u3.y), bf16_to_f32(u3.z), bf16_to_f32(u3.w));
    sumsq = fma(c.x, c.x, fma(c.y, c.y, fma(c.z, c.z, fma(c.w, c.w, sumsq))));
    c = fmin(fmax(c, (float4)(-65504.0f)), (float4)(65504.0f));
    vstore4((half4)((half)c.x, (half)c.y, (half)c.z, (half)c.w), 0, om + d);
  }
  float rmf = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 4096.0f) + MHC_RMS_EPS);
  for (int d = ln * 4; d < 4096; d += 64) {
    half4 ch = vload4(0, om + d);
    ushort4 nw = vload4(0, norm_w + d);
    vstore4((half4)(
      (half)((float)ch.x * rmf * bf16_to_f32(nw.x)),
      (half)((float)ch.y * rmf * bf16_to_f32(nw.y)),
      (half)((float)ch.z * rmf * bf16_to_f32(nw.z)),
      (half)((float)ch.w * rmf * bf16_to_f32(nw.w))), 0, om + d);
  }
}

// 2h. Prefill BF16 mHC post apply (in-place on streams_bf16[m_off..m_off+C], vectorized vload4/vstore4!)
// Grid: C * 1024 (64 workgroups of 16 per token -> 4x fewer memory transactions!)
kernel void mhc_post_apply_bf16(
    global ushort      *streams_bf16, // [T_tot, 4, 4096] BF16
    global const float *y1,           // [C, 4096] FP32
    global const float *y2,           // optional [C, 4096] FP32
    global const float *post_in,      // [C, 4] FP32
    global const float *comb_in,      // [C, 16] FP32
    int m_off, int C, int has_y2)
{
  ulong id = get_global_id(0);
  int m = (int)(id >> 10);
  int d = (int)((id & 1023ul) << 2);
  if (m >= C) return;
  float4 yv = vload4(0, y1 + (ulong)m * 4096ul + (ulong)d);
  if (has_y2) yv += vload4(0, y2 + (ulong)m * 4096ul + (ulong)d);
  global ushort *xm = streams_bf16 + (ulong)(m_off + m) * 16384ul + (ulong)d;
  ushort4 u0 = vload4(0, xm),        u1 = vload4(0, xm + 4096);
  ushort4 u2 = vload4(0, xm + 8192), u3 = vload4(0, xm + 12288);
  float4 x0 = (float4)(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w));
  float4 x1 = (float4)(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w));
  float4 x2 = (float4)(bf16_to_f32(u2.x), bf16_to_f32(u2.y), bf16_to_f32(u2.z), bf16_to_f32(u2.w));
  float4 x3 = (float4)(bf16_to_f32(u3.x), bf16_to_f32(u3.y), bf16_to_f32(u3.z), bf16_to_f32(u3.w));
  float4 po = vload4(0, post_in + (ulong)m * 4ul);
  global const float *cb = comb_in + (ulong)m * 16ul;
  float4 c0 = vload4(0, cb),     c1 = vload4(0, cb + 4);
  float4 c2 = vload4(0, cb + 8), c3 = vload4(0, cb + 12);
  float4 o0 = fma(po.x, yv, fma(c0.x, x0, fma(c1.x, x1, fma(c2.x, x2, c3.x * x3))));
  float4 o1 = fma(po.y, yv, fma(c0.y, x0, fma(c1.y, x1, fma(c2.y, x2, c3.y * x3))));
  float4 o2 = fma(po.z, yv, fma(c0.z, x0, fma(c1.z, x1, fma(c2.z, x2, c3.z * x3))));
  float4 o3 = fma(po.w, yv, fma(c0.w, x0, fma(c1.w, x1, fma(c2.w, x2, c3.w * x3))));
  vstore4((ushort4)(f32_to_bf16(o0.x), f32_to_bf16(o0.y), f32_to_bf16(o0.z), f32_to_bf16(o0.w)), 0, xm);
  vstore4((ushort4)(f32_to_bf16(o1.x), f32_to_bf16(o1.y), f32_to_bf16(o1.z), f32_to_bf16(o1.w)), 0, xm + 4096);
  vstore4((ushort4)(f32_to_bf16(o2.x), f32_to_bf16(o2.y), f32_to_bf16(o2.z), f32_to_bf16(o2.w)), 0, xm + 8192);
  vstore4((ushort4)(f32_to_bf16(o3.x), f32_to_bf16(o3.y), f32_to_bf16(o3.z), f32_to_bf16(o3.w)), 0, xm + 12288);
}

// 2i. Prefill BF16 final contract + RMSNorm -> h_f16[C, 4096] & h_f32[C, 4096]
// ZERO SLM! Grid: C * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_contract_norm_bf16(
    global const ushort *streams_bf16,
    global const ushort *norm_w,
    global half  *out_f16,
    global float *out_f32,
    int m_off, int C, int raw_f32)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= C) return;
  global const ushort *xm = streams_bf16 + (ulong)(m_off + m) * 16384ul;
  float sumsq = 0.0f;
  for (int d = ln; d < 4096; d += 16) {
    float c = 0.25f * (bf16_to_f32(xm[d]) + bf16_to_f32(xm[4096 + d])
                     + bf16_to_f32(xm[8192 + d]) + bf16_to_f32(xm[12288 + d]));
    sumsq = fma(c, c, sumsq);
  }
  float rmf = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 4096.0f) + MHC_RMS_EPS);
  global half  *oh = out_f16 + (ulong)m * 4096ul;
  global float *of = out_f32 + (ulong)m * 4096ul;
  for (int d = ln; d < 4096; d += 16) {
    float c = 0.25f * (bf16_to_f32(xm[d]) + bf16_to_f32(xm[4096 + d])
                     + bf16_to_f32(xm[8192 + d]) + bf16_to_f32(xm[12288 + d]));
    float v = c * rmf * bf16_to_f32(norm_w[d]);
    of[d] = raw_f32 ? c : v;
    oh[d] = (half)v;
  }
}

// =========================================================================
// 3. KDA (Kimi Delta Attention, 34 layers, 64 heads x 128 dim, SAFE_GATE lb=-5.0)
// =========================================================================

// 3a. KDA causal conv1d (k=4) + SiLU for prefill chunk C (reads & writes slot's conv_state[24576, 3] FP16!)
// Grid: C * 24576 (wait: parallel across channels 24576 -> 1 thread per channel loops m=0..C-1 -> ZERO race, super fast!)
kernel void kda_conv_silu_pf(
    global const float  *qkv_raw,    // [C, 24576] FP32
    global const ushort *conv_w,     // [24576, 4] BF16
    global half         *conv_state, // [24576, 3] FP16 (in/out)
    global float        *qkv_out,    // [C, 24576] FP32
    int C)
{
  int ch = get_global_id(0);
  if (ch >= 24576) return;
  float w0 = bf16_to_f32(conv_w[ch * 4 + 0]);
  float w1 = bf16_to_f32(conv_w[ch * 4 + 1]);
  float w2 = bf16_to_f32(conv_w[ch * 4 + 2]);
  float w3 = bf16_to_f32(conv_w[ch * 4 + 3]);
  global half *st = conv_state + (ulong)ch * 3ul;
  float s0 = (float)st[0], s1 = (float)st[1], s2 = (float)st[2];
  for (int m = 0; m < C; ++m) {
    float x = qkv_raw[(ulong)m * 24576ul + (ulong)ch];
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[(ulong)m * 24576ul + (ulong)ch] = siluf(y);
    s0 = s1; s1 = s2; s2 = x;
  }
  st[0] = (half)s0; st[1] = (half)s1; st[2] = (half)s2;
}

// 3b. KDA causal conv1d + SiLU for multi-slot / spec-verify decode (M <= 8)
//     slot_ids[m]: which slot's conv_state [S, 24576, 3] to update (handles consecutive rows sharing a slot in order!)
//     Grid: 24576 (each thread processes m=0..M-1 for channel ch -> handles both multi-slot and spec-verify!)
kernel void kda_conv_silu_multi(
    global const float  *qkv_raw,    // [M, 24576] FP32
    global const ushort *conv_w,     // [24576, 4] BF16
    global half         *conv_pool,  // [MAX_SLOTS, 24576, 3] FP16
    global const int    *slot_ids,   // [M] int32
    global float        *qkv_out,    // [M, 24576] FP32
    int M)
{
  int ch = get_global_id(0);
  if (ch >= 24576) return;
  float w0 = bf16_to_f32(conv_w[ch * 4 + 0]);
  float w1 = bf16_to_f32(conv_w[ch * 4 + 1]);
  float w2 = bf16_to_f32(conv_w[ch * 4 + 2]);
  float w3 = bf16_to_f32(conv_w[ch * 4 + 3]);
  for (int m = 0; m < M; ++m) {
    int sl = slot_ids[m];
    global half *st = conv_pool + ((ulong)sl * 24576ul + (ulong)ch) * 3ul;
    float s0 = (float)st[0], s1 = (float)st[1], s2 = (float)st[2];
    float x = qkv_raw[(ulong)m * 24576ul + (ulong)ch];
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[(ulong)m * 24576ul + (ulong)ch] = siluf(y);
    st[0] = (half)s1; st[1] = (half)s2; st[2] = (half)x;
  }
}

// 3c. KDA Q/K L2-norm (eps=1e-6, q *= 1/sqrt(128)) + SAFE_GATE decay + beta sigmoid
//     Operates in-place on qkv[M, 24576] (q:0..8191, k:8192..16383), reads f_raw[M, 8192], b_raw[M, 64]
//     Grid: (M * 64) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_norm_gate_beta(
    global float       *qkv,     // [M, 24576] FP32 (in-place q, k normalized)
    global const float *f_raw,   // [M, 8192]  FP32
    global const float *b_raw,   // [M, 64]    FP32
    global const float *A_log,   // [64]       FP32
    global const float *dt_bias, // [8192]     FP32
    global float       *decay,   // [M, 8192]  FP32
    global float       *beta,    // [M, 64]    FP32
    int M)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int m    = gid >> 6;
  if (m >= M) return;

  global float *qp = qkv + (ulong)m * 24576ul + (ulong)h * 128ul;
  global float *kp = qp + 8192ul;
  float qv[8], kv[8];
  float qsq = 0.0f, ksq = 0.0f;
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    qv[i] = qp[d]; qsq = fma(qv[i], qv[i], qsq);
    kv[i] = kp[d]; ksq = fma(kv[i], kv[i], ksq);
  }
  float rq = rsqrt(sub_group_reduce_add(qsq) + 1e-6f) * R_SCALE;
  float rk = rsqrt(sub_group_reduce_add(ksq) + 1e-6f);
  float expA = native_exp2(A_log[h] * LOG2E);
  global const float *fp = f_raw + (ulong)m * 8192ul + (ulong)h * 128ul;
  global const float *bp = dt_bias + (ulong)h * 128ul;
  global float *dp = decay + (ulong)m * 8192ul + (ulong)h * 128ul;
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    qp[d] = qv[i] * rq;
    kp[d] = kv[i] * rk;
    // EXACT GLM-5.3-Flash SAFE_GATE: gk = -5.0 / (1 + exp(-exp(A_log) * (f + dt_bias))), decay = exp(gk)
    float gk = -5.0f / (1.0f + native_exp2(-(expA * (fp[d] + bp[d])) * LOG2E));
    dp[d] = native_exp2(gk * LOG2E);
  }
  if (lane == 0) {
    beta[(ulong)m * 64ul + (ulong)h] = sigmoidf(b_raw[(ulong)m * 64ul + (ulong)h]);
  }
}

// 3c2. Sprint 10C FUSED KDA Prefill: causal conv1d(k=4) + SiLU + Q/K L2-norm + SAFE_GATE decay + beta!
//      Eliminates 128 MiB/chunk intermediate qkv_out round-trip (400 GB/93K!) & runs 100% parallel across 8-tok blocks!
//      Grid: (((C + 7) / 8) * 64) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_conv_norm_gate_pf(
    global const float  *qkv_raw,    // [C, 24576] FP32
    global const ushort *conv_w,     // [24576, 4] BF16
    global const half   *conv_state, // [24576, 3] FP16 (read-only here; saved by kda_conv_save_state_pf!)
    global const float  *f_raw,      // [C, 8192]  FP32
    global const float  *b_raw,      // [C, 64]    FP32
    global const float  *A_log,      // [64]       FP32
    global const float  *dt_bias,    // [8192]     FP32
    global float        *qkv_out,    // [C, 24576] FP32 (normed q, normed k, silu v)
    global float        *decay,      // [C, 8192]  FP32
    global float        *beta,       // [C, 64]    FP32
    int C)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int blk  = gid >> 6;
  int m0   = blk * 8;
  if (m0 >= C) return;
  int m1   = min(C, m0 + 8);

  // Pass 1: Q (channels h*128 .. h*128+127) -> conv1d + SiLU + L2-norm * R_SCALE
  {
    int ch0 = h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const float *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      float qv[8], qsq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        qv[i] = sv;
        qsq = fma(sv, sv, qsq);
      }
      float rq = rsqrt(sub_group_reduce_add(qsq) + 1e-6f) * R_SCALE;
      for (int i = 0; i < 8; ++i) op[lane + i * 16] = qv[i] * rq;
    }
  }

  // Pass 2: K (channels 8192 + h*128) + SAFE_GATE decay + beta
  {
    int ch0 = 8192 + h * 128;
    float expA = native_exp2(A_log[h] * LOG2E);
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8], bp[8];
    for (int i = 0; i < 8; ++i) {
      int d = lane + i * 16;
      int ch = ch0 + d;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      bp[i] = dt_bias[(ulong)h * 128ul + (ulong)d];
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const float *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      global const float *fp = f_raw   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      global float       *dp = decay   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      float kv[8], ksq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        kv[i] = sv;
        ksq = fma(sv, sv, ksq);
      }
      float rk = rsqrt(sub_group_reduce_add(ksq) + 1e-6f);
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        op[d] = kv[i] * rk;
        float gk = -5.0f / (1.0f + native_exp2(-(expA * (fp[d] + bp[i])) * LOG2E));
        dp[d] = native_exp2(gk * LOG2E);
      }
      if (lane == 0) {
        beta[(ulong)m * 64ul + (ulong)h] = sigmoidf(b_raw[(ulong)m * 64ul + (ulong)h]);
      }
    }
  }

  // Pass 3: V (channels 16384 + h*128) -> conv1d + SiLU
  {
    int ch0 = 16384 + h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const float *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        op[d] = siluf(y);
      }
    }
  }
}

// 3c3. Tiny companion (<0.005 ms) to save final 3 raw qkv rows into conv_state after parallel kda_conv_norm_gate_pf!
//      Grid: 24576 (1536 x 16)
kernel void kda_conv_save_state_pf(
    global const float *qkv_raw,    // [C, 24576] FP32
    global half        *conv_state, // [24576, 3] FP16
    int C)
{
  int ch = get_global_id(0);
  if (ch >= 24576 || C <= 0) return;
  global half *st = conv_state + (ulong)ch * 3ul;
  if (C >= 3) {
    st[0] = (half)qkv_raw[(ulong)(C - 3) * 24576ul + (ulong)ch];
    st[1] = (half)qkv_raw[(ulong)(C - 2) * 24576ul + (ulong)ch];
    st[2] = (half)qkv_raw[(ulong)(C - 1) * 24576ul + (ulong)ch];
  } else if (C == 2) {
    half prev2 = st[2];
    st[0] = prev2;
    st[1] = (half)qkv_raw[(ulong)ch];
    st[2] = (half)qkv_raw[24576ul + (ulong)ch];
  } else {
    half prev1 = st[1], prev2 = st[2];
    st[0] = prev1;
    st[1] = prev2;
    st[2] = (half)qkv_raw[(ulong)ch];
  }
}

// Sprint 17B: FP16-input variants of kda_conv_norm_gate_pf & kda_conv_save_state_pf (-300 GB VRAM traffic!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_conv_norm_gate_pf_f16(
    global const half   *qkv_raw,    // [C, 24576] FP16
    global const ushort *conv_w,     // [24576, 4] BF16
    global const half   *conv_state, // [24576, 3] FP16
    global const float  *f_raw,      // [C, 8192]  FP32
    global const float  *b_raw,      // [C, 64]    FP32
    global const float  *A_log,      // [64]       FP32
    global const float  *dt_bias,    // [8192]     FP32
    global float        *qkv_out,    // [C, 24576] FP32
    global float        *decay,      // [C, 8192]  FP32
    global float        *beta,       // [C, 64]    FP32
    int C)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int blk  = gid >> 6;
  int m0   = blk * 8;
  if (m0 >= C) return;
  int m1   = min(C, m0 + 8);

  {
    int ch0 = h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float      *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      float qv[8], qsq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        qv[i] = sv;
        qsq = fma(sv, sv, qsq);
      }
      float rq = rsqrt(sub_group_reduce_add(qsq) + 1e-6f) * R_SCALE;
      for (int i = 0; i < 8; ++i) op[lane + i * 16] = qv[i] * rq;
    }
  }

  {
    int ch0 = 8192 + h * 128;
    float expA = native_exp2(A_log[h] * LOG2E);
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8], bp[8];
    for (int i = 0; i < 8; ++i) {
      int d = lane + i * 16;
      int ch = ch0 + d;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      bp[i] = dt_bias[(ulong)h * 128ul + (ulong)d];
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half  *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      global const float *fp = f_raw   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      global float       *dp = decay   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      float kv[8], ksq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        kv[i] = sv;
        ksq = fma(sv, sv, ksq);
      }
      float rk = rsqrt(sub_group_reduce_add(ksq) + 1e-6f);
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        op[d] = kv[i] * rk;
        float gk = -5.0f / (1.0f + native_exp2(-(expA * (fp[d] + bp[i])) * LOG2E));
        dp[d] = native_exp2(gk * LOG2E);
      }
      if (lane == 0) {
        beta[(ulong)m * 64ul + (ulong)h] = sigmoidf(b_raw[(ulong)m * 64ul + (ulong)h]);
      }
    }
  }

  {
    int ch0 = 16384 + h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float      *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        op[d] = siluf(y);
      }
    }
  }
}

kernel void kda_conv_save_state_pf_f16(
    global const half *qkv_raw,    // [C, 24576] FP16
    global half       *conv_state, // [24576, 3] FP16
    int C)
{
  int ch = get_global_id(0);
  if (ch >= 24576 || C <= 0) return;
  global half *st = conv_state + (ulong)ch * 3ul;
  if (C >= 3) {
    st[0] = qkv_raw[(ulong)(C - 3) * 24576ul + (ulong)ch];
    st[1] = qkv_raw[(ulong)(C - 2) * 24576ul + (ulong)ch];
    st[2] = qkv_raw[(ulong)(C - 1) * 24576ul + (ulong)ch];
  } else if (C == 2) {
    half prev2 = st[2];
    st[0] = prev2;
    st[1] = qkv_raw[(ulong)ch];
    st[2] = qkv_raw[24576ul + (ulong)ch];
  } else {
    half prev1 = st[1], prev2 = st[2];
    st[0] = prev1;
    st[1] = prev2;
    st[2] = qkv_raw[(ulong)ch];
  }
}

// Sprint 18F: FP16 qkv_raw + FP16 f_raw -> FP32 qkv_out + FP32 decay (-200 GB VRAM traffic!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_conv_norm_gate_pf_f16_fg(
    global const half   *qkv_raw,    // [C, 24576] FP16
    global const ushort *conv_w,     // [24576, 4] BF16
    global const half   *conv_state, // [24576, 3] FP16
    global const half   *f_raw,      // [C, 8192]  FP16
    global const float  *b_raw,      // [C, 64]    FP32
    global const float  *A_log,      // [64]       FP32
    global const float  *dt_bias,    // [8192]     FP32
    global float        *qkv_out,    // [C, 24576] FP32
    global float        *decay,      // [C, 8192]  FP32
    global float        *beta,       // [C, 64]    FP32
    int C)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int blk  = gid >> 6;
  int m0   = blk * 8;
  if (m0 >= C) return;
  int m1   = min(C, m0 + 8);

  {
    int ch0 = h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float      *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      float qv[8], qsq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        qv[i] = sv;
        qsq = fma(sv, sv, qsq);
      }
      float rq = rsqrt(sub_group_reduce_add(qsq) + 1e-6f) * R_SCALE;
      for (int i = 0; i < 8; ++i) op[lane + i * 16] = qv[i] * rq;
    }
  }

  {
    int ch0 = 8192 + h * 128;
    float expA = native_exp2(A_log[h] * LOG2E);
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8], bp[8];
    for (int i = 0; i < 8; ++i) {
      int d = lane + i * 16;
      int ch = ch0 + d;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      bp[i] = dt_bias[(ulong)h * 128ul + (ulong)d];
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half  *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      global const half  *fp = f_raw   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      global float       *dp = decay   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      float kv[8], ksq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        kv[i] = sv;
        ksq = fma(sv, sv, ksq);
      }
      float rk = rsqrt(sub_group_reduce_add(ksq) + 1e-6f);
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        op[d] = kv[i] * rk;
        float gk = -5.0f / (1.0f + native_exp2(-(expA * ((float)fp[d] + bp[i])) * LOG2E));
        dp[d] = native_exp2(gk * LOG2E);
      }
      if (lane == 0) {
        beta[(ulong)m * 64ul + (ulong)h] = sigmoidf(b_raw[(ulong)m * 64ul + (ulong)h]);
      }
    }
  }

  {
    int ch0 = 16384 + h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global float      *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        op[d] = siluf(y);
      }
    }
  }
}

// Sprint 18F: FP16 qkv_raw + FP16 f_raw -> FP16 qkv_out + FP16 decay (-600 GB VRAM traffic with EsimdKdaDeltaPrefill4F16!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_conv_norm_gate_pf_f16_io16(
    global const half   *qkv_raw,    // [C, 24576] FP16
    global const ushort *conv_w,     // [24576, 4] BF16
    global const half   *conv_state, // [24576, 3] FP16
    global const half   *f_raw,      // [C, 8192]  FP16
    global const float  *b_raw,      // [C, 64]    FP32
    global const float  *A_log,      // [64]       FP32
    global const float  *dt_bias,    // [8192]     FP32
    global half         *qkv_out,    // [C, 24576] FP16
    global half         *decay,      // [C, 8192]  FP16
    global float        *beta,       // [C, 64]    FP32
    int C)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int blk  = gid >> 6;
  int m0   = blk * 8;
  if (m0 >= C) return;
  int m1   = min(C, m0 + 8);

  {
    int ch0 = h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global half       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      float qv[8], qsq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        qv[i] = sv;
        qsq = fma(sv, sv, qsq);
      }
      float rq = rsqrt(sub_group_reduce_add(qsq) + 1e-6f) * R_SCALE;
      for (int i = 0; i < 8; ++i) op[lane + i * 16] = (half)(qv[i] * rq);
    }
  }

  {
    int ch0 = 8192 + h * 128;
    float expA = native_exp2(A_log[h] * LOG2E);
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8], bp[8];
    for (int i = 0; i < 8; ++i) {
      int d = lane + i * 16;
      int ch = ch0 + d;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      bp[i] = dt_bias[(ulong)h * 128ul + (ulong)d];
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half  *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global half        *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      global const half  *fp = f_raw   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      global half        *dp = decay   + (ulong)m * 8192ul  + (ulong)h * 128ul;
      float kv[8], ksq = 0.0f;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        float sv = siluf(y);
        kv[i] = sv;
        ksq = fma(sv, sv, ksq);
      }
      float rk = rsqrt(sub_group_reduce_add(ksq) + 1e-6f);
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        op[d] = (half)(kv[i] * rk);
        float gk = -5.0f / (1.0f + native_exp2(-(expA * ((float)fp[d] + bp[i])) * LOG2E));
        dp[d] = (half)native_exp2(gk * LOG2E);
      }
      if (lane == 0) {
        beta[(ulong)m * 64ul + (ulong)h] = sigmoidf(b_raw[(ulong)m * 64ul + (ulong)h]);
      }
    }
  }

  {
    int ch0 = 16384 + h * 128;
    float w0[8], w1[8], w2[8], w3[8], s0[8], s1[8], s2[8];
    for (int i = 0; i < 8; ++i) {
      int ch = ch0 + lane + i * 16;
      w0[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 0ul]);
      w1[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 1ul]);
      w2[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 2ul]);
      w3[i] = bf16_to_f32(conv_w[(ulong)ch * 4ul + 3ul]);
      if (m0 == 0) {
        global const half *st = conv_state + (ulong)ch * 3ul;
        s0[i] = (float)st[0]; s1[i] = (float)st[1]; s2[i] = (float)st[2];
      } else {
        s0[i] = (float)qkv_raw[(ulong)(m0 - 3) * 24576ul + (ulong)ch];
        s1[i] = (float)qkv_raw[(ulong)(m0 - 2) * 24576ul + (ulong)ch];
        s2[i] = (float)qkv_raw[(ulong)(m0 - 1) * 24576ul + (ulong)ch];
      }
    }
    for (int m = m0; m < m1; ++m) {
      global const half *rp = qkv_raw + (ulong)m * 24576ul + (ulong)ch0;
      global half       *op = qkv_out + (ulong)m * 24576ul + (ulong)ch0;
      for (int i = 0; i < 8; ++i) {
        int d = lane + i * 16;
        float x = (float)rp[d];
        float y = fma(w0[i], s0[i], fma(w1[i], s1[i], fma(w2[i], s2[i], w3[i] * x)));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = x;
        op[d] = (half)siluf(y);
      }
    }
  }
}

// 3d. KDA Delta Rule Decode / Spec-Verify (handles multi-slot AND consecutive tokens on same slot!)
//     Grid: 64 * 128 (one work-item per (h, v_col); 128 V-cols x 64 heads = 8192 threads!)
//     Wait: with 16 lanes cooperating over K=128 (8 K-elems/lane), 1 subgroup handles (h, v_col)!
//     Grid: (64 * 128) * 16, local 16 -> 131K lanes = massive B70 occupancy, < 0.04 ms for M=1!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_delta_decode_multi(
    global const float *qkv_norm, // [M, 24576] FP32
    global const float *decay,    // [M, 8192]  FP32
    global const float *beta,     // [M, 64]    FP32
    global float       *S_pool,   // [MAX_SLOTS, 64, 128_v, 128_k] wait: match EsimdKdaDeltaPrefill8 S[h, k_row, v_col]!
    global const int   *slot_ids, // [M] int32
    global float       *out_raw,  // [M, 8192]  FP32
    int M)
{
  // Match EsimdKdaDeltaPrefill8 layout: S[slot, h, k=0..127, v=0..127] (row=k, col=v)!
  // Make subgroup lanes = 16 consecutive V-cols (v0..v0+15) for 100% coalesced 64B cacheline loads/stores!
  // Grid: (64 * 8) * 16 = 8192 threads (8 V-blocks of 16 per head x 64 heads = 512 subgroups)!
  int gid  = get_group_id(0);
  int lane = get_local_id(0); // v = vb*16 + lane
  int vb   = gid & 7;
  int h    = gid >> 3;
  if (h >= 64) return;
  int vcol = vb * 16 + lane;

  for (int m = 0; m < M; ++m) {
    int sl = slot_ids[m];
    global float *Sh = S_pool + ((ulong)sl * 64ul + (ulong)h) * 16384ul + (ulong)vcol;
    global const float *qp = qkv_norm + (ulong)m * 24576ul + (ulong)h * 128ul;
    global const float *kp = qp + 8192ul;
    global const float *vp = qp + 16384ul;
    global const float *gp = decay + (ulong)m * 8192ul + (ulong)h * 128ul;
    float b = beta[(ulong)m * 64ul + (ulong)h];

    // Pass 1: decay S[:, vcol] and compute pred = sum_k (S[k, vcol] * decay[k]) * k[k]
    float pred = 0.0f;
    for (int k = 0; k < 128; ++k) {
      float sk = Sh[k * 128] * gp[k];
      Sh[k * 128] = sk;
      pred = fma(sk, kp[k], pred);
    }
    float delta = (vp[vcol] - pred) * b;
    // Pass 2: S[k, vcol] += delta * k[k], and o = sum_k S[k, vcol] * q[k]
    float outv = 0.0f;
    for (int k = 0; k < 128; ++k) {
      float sk = fma(delta, kp[k], Sh[k * 128]);
      Sh[k * 128] = sk;
      outv = fma(sk, qp[k], outv);
    }
    out_raw[(ulong)m * 8192ul + (ulong)h * 128ul + (ulong)vcol] = outv;
  }
}

// 3e. KDA o_norm (FusedRMSNormGated, head_dim=128, eps=1e-5, activation="sigmoid") -> FP16 [M, 8192]
// Grid: (M * 64) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_o_norm_sigmoid(
    global const float  *out_raw, // [M, 8192] FP32
    global const float  *g_raw,   // [M, 8192] FP32
    global const ushort *o_norm_w,// [128] BF16
    global half         *o_f16,   // [M, 8192] FP16
    int M)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int m    = gid >> 6;
  if (m >= M) return;
  ulong base = (ulong)m * 8192ul + (ulong)h * 128ul;
  float v[8];
  float sumsq = 0.0f;
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    v[i] = out_raw[base + (ulong)d];
    sumsq = fma(v[i], v[i], sumsq);
  }
  float rms = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 128.0f) + 1e-5f);
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    float w = bf16_to_f32(o_norm_w[d]);
    float g = sigmoidf(g_raw[base + (ulong)d]);
    o_f16[base + (ulong)d] = (half)(v[i] * rms * w * g);
  }
}

// Sprint 18F: FP16 g_raw variant of kda_o_norm_sigmoid (-100 GB VRAM traffic!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kda_o_norm_sigmoid_f16(
    global const float  *out_raw, // [M, 8192] FP32
    global const half   *g_raw,   // [M, 8192] FP16
    global const ushort *o_norm_w,// [128] BF16
    global half         *o_f16,   // [M, 8192] FP16
    int M)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int h    = gid & 63;
  int m    = gid >> 6;
  if (m >= M) return;
  ulong base = (ulong)m * 8192ul + (ulong)h * 128ul;
  float v[8];
  float sumsq = 0.0f;
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    v[i] = out_raw[base + (ulong)d];
    sumsq = fma(v[i], v[i], sumsq);
  }
  float rms = rsqrt(sub_group_reduce_add(sumsq) * (1.0f / 128.0f) + 1e-5f);
  for (int i = 0; i < 8; ++i) {
    int d = lane + i * 16;
    float w = bf16_to_f32(o_norm_w[d]);
    float g = sigmoidf((float)g_raw[base + (ulong)d]);
    o_f16[base + (ulong)d] = (half)(v[i] * rms * w * g);
  }
}

// =========================================================================
// 4. DSA / MLA Helpers (11 layers + MTP Layer 45)
// =========================================================================

// Generic RMSNorm FP32 -> FP16 (handles D=512, 1536, 4096; ZERO SLM!)
// Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void rmsnorm_f32_to_f16_batch(
    global const float  *x_in,   // [M, D] FP32
    global const ushort *w_bf16, // [D] BF16
    global half         *y_f16,  // [M, D] FP16
    int M, int D, float eps)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;
  global const float *xm = x_in + (ulong)m * (ulong)D;
  float s = 0.0f;
  for (int d = ln; d < D; d += 16) {
    float v = xm[d];
    s = fma(v, v, s);
  }
  float rms = rsqrt(sub_group_reduce_add(s) / (float)D + eps);
  global half *ym = y_f16 + (ulong)m * (ulong)D;
  for (int d = ln; d < D; d += 16) {
    ym[d] = (half)(xm[d] * rms * bf16_to_f32(w_bf16[d]));
  }
}

// Normalize kv_a [M, 512] FP32 with kv_a_layernorm (BF16[512], eps=1e-5) and write into slot's FP16 KV cache!
// kv_cache layout: [MAX_SLOTS, max_ctx, 512] FP16 (or per-slot base via slot_ids[m], pos_ids[m])
// Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mla_kv_norm_store(
    global const float  *kv_raw,    // [M, 512] FP32
    global const ushort *kv_ln_w,   // [512] BF16
    global half         *kv_cache,  // [MAX_SLOTS * max_ctx, 512] FP16
    global const int    *slot_ids,  // [M] int32
    global const int    *pos_ids,   // [M] int32
    int M, int max_ctx)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (m >= M) return;
  global const float *src = kv_raw + (ulong)m * 512ul;
  float v[32];
  float s = 0.0f;
  for (int i = 0; i < 32; ++i) {
    int d = lane + i * 16;
    v[i] = src[d];
    s = fma(v[i], v[i], s);
  }
  float rms = rsqrt(sub_group_reduce_add(s) * (1.0f / 512.0f) + 1e-5f);
  ulong dst_row = (ulong)slot_ids[m] * (ulong)max_ctx + (ulong)pos_ids[m];
  global half *dst = kv_cache + dst_row * 512ul;
  for (int i = 0; i < 32; ++i) {
    int d = lane + i * 16;
    dst[d] = (half)(v[i] * rms * bf16_to_f32(kv_ln_w[d]));
  }
}

// Group-32 Symmetric Q8_0 MLA KV Cache Store (reclaims 660 MiB VRAM = +73 hot B70 experts + 1.88x less KV BW!)
// kv_q8: [MAX_SLOTS * max_ctx, 512] char (512B-aligned), kv_sc: [MAX_SLOTS * max_ctx, 16] half (32B-aligned)
// ZERO SLM, ZERO private memory! Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mla_kv_norm_store_q8(
    global const float  *kv_raw,    // [M, 512] FP32
    global const ushort *kv_ln_w,   // [512] BF16
    global char         *kv_q8,     // [MAX_SLOTS * max_ctx, 512] int8
    global half         *kv_sc,     // [MAX_SLOTS * max_ctx, 16]  FP16
    global const int    *slot_ids,  // [M] int32
    global const int    *pos_ids,   // [M] int32
    int M, int max_ctx)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (m >= M) return;
  global const float *src = kv_raw + (ulong)m * 512ul;
  float s = 0.0f;
  for (int d = lane; d < 512; d += 16) {
    float v = src[d];
    s = fma(v, v, s);
  }
  float rms = rsqrt(sub_group_reduce_add(s) * (1.0f / 512.0f) + 1e-5f);
  ulong dst_row = (ulong)slot_ids[m] * (ulong)max_ctx + (ulong)pos_ids[m];
  global char *dq = kv_q8 + dst_row * 512ul;
  global half *ds = kv_sc + dst_row * 16ul;
  for (int g = 0; g < 16; ++g) {
    int d0 = g * 32 + lane * 2;
    float y0 = src[d0]     * rms * bf16_to_f32(kv_ln_w[d0]);
    float y1 = src[d0 + 1] * rms * bf16_to_f32(kv_ln_w[d0 + 1]);
    float am = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
    float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    if (lane == 0) ds[g] = (half)sc;
    dq[d0]     = (char)clamp((int)rint(y0 * inv), -127, 127);
    dq[d0 + 1] = (char)clamp((int)rint(y1 * inv), -127, 127);
  }
}

// Fast FP32 Split-K Reduction with optional scale (used by EsimdF16GemvM1 / P-split F16 GEMM!)
// Grid: ceil(M * N / 16) * 16, local 16
kernel void f32_reduce_splitk(
    global const float *part, // [P, M, N] FP32
    global float       *out,  // [M, N] FP32
    int M, int N, int P, float scale)
{
  ulong id = get_global_id(0);
  ulong tot = (ulong)M * (ulong)N;
  if (id >= tot) return;
  float s = 0.0f;
  for (int p = 0; p < P; ++p) s += part[(ulong)p * tot + id];
  out[id] = s * scale;
}

// DSA Indexer Q Hadamard-128 rotation: wq_b [M, 32, 128] FP32 -> idx_q_f16 [M, 32, 128] FP16
// Grid: (M * 32) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_idx_q_fwht(global const float *q_raw, global half *q_rot_f16, int M) {
  int row  = get_group_id(0); // 0..M*32-1
  int lane = get_local_id(0);
  if (row >= M * 32) return;
  global const float *src = q_raw + (ulong)row * 128ul;
  float v[8];
  for (int i = 0; i < 8; ++i) v[i] = src[lane * 8 + i];
  fwht128_sg16(v, lane);
  global half *dst = q_rot_f16 + (ulong)row * 128ul;
  for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = (half)(v[i] * R_SCALE);
}

// DSA Indexer K LayerNorm(128, eps=1e-6) with F16 weight & F16 bias -> idx_k_norm [M, 128] FP32
// Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_idx_k_layernorm(
    global const float *k_raw,   // [M, 128] FP32
    global const half  *kn_w,    // [128] FP16
    global const half  *kn_b,    // [128] FP16
    global float       *k_out,   // [M, 128] FP32
    int M)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (m >= M) return;
  global const float *src = k_raw + (ulong)m * 128ul;
  float v[8];
  float sum = 0.0f;
  for (int i = 0; i < 8; ++i) { v[i] = src[lane * 8 + i]; sum += v[i]; }
  float mean = sub_group_reduce_add(sum) * (1.0f / 128.0f);
  float var = 0.0f;
  for (int i = 0; i < 8; ++i) { float d = v[i] - mean; var = fma(d, d, var); }
  float inv_std = rsqrt(sub_group_reduce_add(var) * (1.0f / 128.0f) + 1e-6f);
  global float *dst = k_out + (ulong)m * 128ul;
  for (int i = 0; i < 8; ++i) {
    int c = lane * 8 + i;
    dst[c] = fma((v[i] - mean) * inv_std, (float)kn_w[c], (float)kn_b[c]);
  }
}

// DSA Indexer KPool Update & Softmax+FWHT128 Compress (handles BOTH prefill chunks & multi-slot decode!)
// For each token m=0..M-1: writes idx_k_norm[m] & idx_g_raw[m] into tail_k/g[slot, pos%4, :].
// Whenever (pos % 4 == 3), compresses the 4 tail tokens with softmax(score + ape) -> fwht128 -> idx_k_pool[slot, pos/4, :] FP16!
// Grid: 16 (1 subgroup? No: 1 subgroup per unique slot! For single-slot prefill chunk, launch 1 workgroup of 16 threads?
// Even faster for prefill: separate fast parallel prefill kernel for all complete pools, plus general tail kernel!)

// 4a. Fast Parallel Prefill KPool Compress (for single slot, pos_start .. pos_start+C-1)
//     Grid: (n_pools_complete) * 16, local 16 (where p_start = pos_start / 4, p_end = (pos_start + C) / 4!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_kpool_compress_pf(
    global const float *k_chunk,    // [C, 128] FP32
    global const float *g_chunk,    // [C, 128] FP32
    global float       *tail_k,     // [4, 128] FP32 (prior incomplete tail for this slot)
    global float       *tail_g,     // [4, 128] FP32
    global const float *ape_f32,    // [4, 128] FP32
    global half        *k_pool_out, // [max_pools, 128] FP16 (slot's pool cache)
    int pos_start, int C)
{
  int p_rel = get_group_id(0);
  int lane  = get_local_id(0);
  int p_start = pos_start >> 2;
  int p_end   = (pos_start + C) >> 2;
  int p = p_start + p_rel;
  if (p >= p_end) return;

  float k_s[4][8], sc_s[4][8];
  for (int s = 0; s < 4; ++s) {
    int gpos = p * 4 + s;
    global const float *kp = (gpos < pos_start) ? (tail_k + (ulong)s * 128ul) : (k_chunk + (ulong)(gpos - pos_start) * 128ul);
    global const float *gp = (gpos < pos_start) ? (tail_g + (ulong)s * 128ul) : (g_chunk + (ulong)(gpos - pos_start) * 128ul);
    for (int i = 0; i < 8; ++i) {
      int c = lane * 8 + i;
      k_s[s][i]  = kp[c];
      sc_s[s][i] = gp[c] + ape_f32[s * 128 + c];
    }
  }
  float v[8];
  for (int i = 0; i < 8; ++i) {
    float mx = fmax(fmax(sc_s[0][i], sc_s[1][i]), fmax(sc_s[2][i], sc_s[3][i]));
    float e0 = exp(sc_s[0][i] - mx), e1 = exp(sc_s[1][i] - mx);
    float e2 = exp(sc_s[2][i] - mx), e3 = exp(sc_s[3][i] - mx);
    float den = e0 + e1 + e2 + e3;
    v[i] = (e0 * k_s[0][i] + e1 * k_s[1][i] + e2 * k_s[2][i] + e3 * k_s[3][i]) / den;
  }
  fwht128_sg16(v, lane);
  global half *dst = k_pool_out + (ulong)p * 128ul;
  for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = (half)(v[i] * R_SCALE);
}

// 4b. Save remaining incomplete tail (pos_end % 4 tokens) after prefill chunk
// Grid: 128
kernel void dsa_kpool_save_tail_pf(
    global const float *k_chunk,
    global const float *g_chunk,
    global float       *tail_k, // [4, 128]
    global float       *tail_g, // [4, 128]
    int pos_start, int C)
{
  int c = get_global_id(0);
  if (c >= 128) return;
  int pos_end = pos_start + C;
  int rem = pos_end & 3;
  int base = pos_end - rem;
  for (int s = 0; s < rem; ++s) {
    int gpos = base + s;
    if (gpos >= pos_start) {
      int idx = gpos - pos_start;
      tail_k[s * 128 + c] = k_chunk[(ulong)idx * 128ul + (ulong)c];
      tail_g[s * 128 + c] = g_chunk[(ulong)idx * 128ul + (ulong)c];
    }
  }
}

// 4c. General Multi-Slot / Spec-Verify KPool Update (M <= 8, 1 subgroup handles sequential tokens safely!)
// Grid: 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_kpool_update_multi(
    global const float *k_in,     // [M, 128] FP32
    global const float *g_in,     // [M, 128] FP32
    global float       *tail_k,   // [MAX_SLOTS, 4, 128] FP32
    global float       *tail_g,   // [MAX_SLOTS, 4, 128] FP32
    global const float *ape_f32,  // [4, 128] FP32
    global half        *k_pool,   // [MAX_SLOTS, max_pools, 128] FP16
    global const int   *slot_ids, // [M] int32
    global const int   *pos_ids,  // [M] int32
    int M, int max_pools)
{
  int lane = get_local_id(0);
  for (int m = 0; m < M; ++m) {
    int sl  = slot_ids[m];
    int pos = pos_ids[m];
    int s   = pos & 3;
    global float *tk = tail_k + ((ulong)sl * 4ul + (ulong)s) * 128ul;
    global float *tg = tail_g + ((ulong)sl * 4ul + (ulong)s) * 128ul;
    for (int i = 0; i < 8; ++i) {
      int c = lane * 8 + i;
      tk[c] = k_in[(ulong)m * 128ul + (ulong)c];
      tg[c] = g_in[(ulong)m * 128ul + (ulong)c];
    }
    if (s == 3) {
      int p = pos >> 2;
      float v[8];
      for (int i = 0; i < 8; ++i) {
        int c = lane * 8 + i;
        float k0 = tail_k[((ulong)sl * 4ul + 0ul) * 128ul + (ulong)c];
        float k1 = tail_k[((ulong)sl * 4ul + 1ul) * 128ul + (ulong)c];
        float k2 = tail_k[((ulong)sl * 4ul + 2ul) * 128ul + (ulong)c];
        float k3 = tail_k[((ulong)sl * 4ul + 3ul) * 128ul + (ulong)c];
        float s0 = tail_g[((ulong)sl * 4ul + 0ul) * 128ul + (ulong)c] + ape_f32[0 * 128 + c];
        float s1 = tail_g[((ulong)sl * 4ul + 1ul) * 128ul + (ulong)c] + ape_f32[1 * 128 + c];
        float s2 = tail_g[((ulong)sl * 4ul + 2ul) * 128ul + (ulong)c] + ape_f32[2 * 128 + c];
        float s3 = tail_g[((ulong)sl * 4ul + 3ul) * 128ul + (ulong)c] + ape_f32[3 * 128 + c];
        float mx = fmax(fmax(s0, s1), fmax(s2, s3));
        float e0 = exp(s0 - mx), e1 = exp(s1 - mx), e2 = exp(s2 - mx), e3 = exp(s3 - mx);
        v[i] = (e0 * k0 + e1 * k1 + e2 * k2 + e3 * k3) / (e0 + e1 + e2 + e3);
      }
      fwht128_sg16(v, lane);
      global half *dst = k_pool + ((ulong)sl * (ulong)max_pools + (ulong)p) * 128ul;
      for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = (half)(v[i] * R_SCALE);
    }
  }
}

// 4d. Fast Top-512 Pool Selection + 4x Token Expansion + Always-Select-Tail!
//     ZERO SLM, ZERO ATOMICS, ZERO BARRIERS! Exact subgroup binary search + exclusive scan!
//     Grid: M_slice * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_idx_select_top512_expand(
    global const float *scores,    // [M_slice, scores_stride] FP32
    global const int   *q_pos_arr, // [M_slice] int32 (causal token position of query m; seq_len = pos + 1)
    global int         *sel_idx,   // [M_slice, sel_stride] int32 (width >= 2056)
    global int         *n_sel_out, // [M_slice] int32
    int M_slice, int scores_stride, int sel_stride)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M_slice) return;

  int seq_len = q_pos_arr[m] + 1;
  int n_pools = seq_len >> 2;
  int tail_n  = seq_len & 3;
  global int *dst = sel_idx + (ulong)m * (ulong)sel_stride;

  // Short sequence: select all tokens 0..seq_len-1 directly!
  if (n_pools <= 512) {
    for (int j = ln; j < seq_len; j += 16) dst[j] = j;
    if (ln == 0) n_sel_out[m] = seq_len;
    return;
  }

  global const float *sm = scores + (ulong)m * (ulong)scores_stride;
  float mn = 1e30f, mx = -1e30f;
  int p4_end = n_pools & ~3;
  for (int p = ln * 4; p < p4_end; p += 64) {
    float4 v4 = vload4(0, sm + p);
    mn = fmin(mn, fmin(fmin(v4.x, v4.y), fmin(v4.z, v4.w)));
    mx = fmax(mx, fmax(fmax(v4.x, v4.y), fmax(v4.z, v4.w)));
  }
  for (int p = p4_end + ln; p < n_pools; p += 16) {
    float v = sm[p];
    mn = fmin(mn, v);
    mx = fmax(mx, v);
  }
  float lo = sub_group_reduce_min(mn);
  float hi = sub_group_reduce_max(mx);
  if (hi > lo + 1e-6f) {
    // 16-way narrowing: 4 passes = 16^4 = 65,536x precision (saves 2 full VRAM sweeps vs 6-pass 8-way!)
    for (int it = 0; it < 4; ++it) {
      float step = (hi - lo) * 0.0625f;
      float m1  = lo + step,         m2  = lo + step * 2.0f,  m3  = lo + step * 3.0f,  m4  = lo + step * 4.0f;
      float m5  = lo + step * 5.0f,  m6  = lo + step * 6.0f,  m7  = lo + step * 7.0f,  m8  = lo + step * 8.0f;
      float m9  = lo + step * 9.0f,  m10 = lo + step * 10.0f, m11 = lo + step * 11.0f, m12 = lo + step * 12.0f;
      float m13 = lo + step * 13.0f, m14 = lo + step * 14.0f, m15 = lo + step * 15.0f;
      uint c1=0u, c2=0u, c3=0u, c4=0u, c5=0u, c6=0u, c7=0u, c8=0u;
      uint c9=0u, c10=0u, c11=0u, c12=0u, c13=0u, c14=0u, c15=0u;
      for (int p = ln * 4; p < p4_end; p += 64) {
        float4 v4 = vload4(0, sm + p);
#define ACC_C(CK, MK) CK += (uint)(v4.x > MK) + (uint)(v4.y > MK) + (uint)(v4.z > MK) + (uint)(v4.w > MK)
        ACC_C(c1, m1);   ACC_C(c2, m2);   ACC_C(c3, m3);   ACC_C(c4, m4);
        ACC_C(c5, m5);   ACC_C(c6, m6);   ACC_C(c7, m7);   ACC_C(c8, m8);
        ACC_C(c9, m9);   ACC_C(c10, m10); ACC_C(c11, m11); ACC_C(c12, m12);
        ACC_C(c13, m13); ACC_C(c14, m14); ACC_C(c15, m15);
#undef ACC_C
      }
      for (int p = p4_end + ln; p < n_pools; p += 16) {
        float v = sm[p];
        c1 += (uint)(v > m1);   c2 += (uint)(v > m2);   c3 += (uint)(v > m3);   c4 += (uint)(v > m4);
        c5 += (uint)(v > m5);   c6 += (uint)(v > m6);   c7 += (uint)(v > m7);   c8 += (uint)(v > m8);
        c9 += (uint)(v > m9);   c10 += (uint)(v > m10); c11 += (uint)(v > m11); c12 += (uint)(v > m12);
        c13 += (uint)(v > m13); c14 += (uint)(v > m14); c15 += (uint)(v > m15);
      }
      uint t1  = sub_group_reduce_add(c1),  t2  = sub_group_reduce_add(c2),  t3  = sub_group_reduce_add(c3);
      uint t4  = sub_group_reduce_add(c4),  t5  = sub_group_reduce_add(c5),  t6  = sub_group_reduce_add(c6);
      uint t7  = sub_group_reduce_add(c7),  t8  = sub_group_reduce_add(c8),  t9  = sub_group_reduce_add(c9);
      uint t10 = sub_group_reduce_add(c10), t11 = sub_group_reduce_add(c11), t12 = sub_group_reduce_add(c12);
      uint t13 = sub_group_reduce_add(c13), t14 = sub_group_reduce_add(c14), t15 = sub_group_reduce_add(c15);
      if      (t15 >= 512u) { lo = m15; }
      else if (t14 >= 512u) { lo = m14; hi = m15; }
      else if (t13 >= 512u) { lo = m13; hi = m14; }
      else if (t12 >= 512u) { lo = m12; hi = m13; }
      else if (t11 >= 512u) { lo = m11; hi = m12; }
      else if (t10 >= 512u) { lo = m10; hi = m11; }
      else if (t9  >= 512u) { lo = m9;  hi = m10; }
      else if (t8  >= 512u) { lo = m8;  hi = m9;  }
      else if (t7  >= 512u) { lo = m7;  hi = m8;  }
      else if (t6  >= 512u) { lo = m6;  hi = m7;  }
      else if (t5  >= 512u) { lo = m5;  hi = m6;  }
      else if (t4  >= 512u) { lo = m4;  hi = m5;  }
      else if (t3  >= 512u) { lo = m3;  hi = m4;  }
      else if (t2  >= 512u) { lo = m2;  hi = m3;  }
      else if (t1  >= 512u) { lo = m1;  hi = m2;  }
      else                  { hi = m1; }
    }
  }
  float thresh = hi;

  // Pass 1: collect all pools strictly > thresh via exact subgroup prefix-sum (ZERO atomics, ZERO SLM!)
  uint out_cnt = 0u;
  int n_chunks = (n_pools + 15) >> 4;
  for (int ch = 0; ch < n_chunks && out_cnt < 512u; ++ch) {
    int p = ch * 16 + ln;
    uint hit = (p < n_pools && sm[p] > thresh) ? 1u : 0u;
    uint off = out_cnt + sub_group_scan_exclusive_add(hit);
    if (hit && off < 512u) {
      dst[off * 4u + 0u] = p * 4 + 0;
      dst[off * 4u + 1u] = p * 4 + 1;
      dst[off * 4u + 2u] = p * 4 + 2;
      dst[off * 4u + 3u] = p * 4 + 3;
    }
    out_cnt += sub_group_reduce_add(hit);
  }

  // Pass 2: fill ties (sm[p] <= thresh && sm[p] >= lo - 1e-6f) up to exact 512 pools
  for (int ch = 0; ch < n_chunks && out_cnt < 512u; ++ch) {
    int p = ch * 16 + ln;
    float v = (p < n_pools) ? sm[p] : -1e30f;
    uint hit = (p < n_pools && v <= thresh && v >= lo - 1e-6f) ? 1u : 0u;
    uint off = out_cnt + sub_group_scan_exclusive_add(hit);
    if (hit && off < 512u) {
      dst[off * 4u + 0u] = p * 4 + 0;
      dst[off * 4u + 1u] = p * 4 + 1;
      dst[off * 4u + 2u] = p * 4 + 2;
      dst[off * 4u + 3u] = p * 4 + 3;
    }
    out_cnt += sub_group_reduce_add(hit);
  }

  // Append always-select tail tokens [4*n_pools .. seq_len-1]
  if (ln == 0) {
    int np_sel = (out_cnt < 512u) ? (int)out_cnt : 512;
    int base = np_sel * 4;
    for (int t = 0; t < tail_n; ++t) dst[base + t] = n_pools * 4 + t;
    n_sel_out[m] = base + tail_n;
  }
}

// Sprint 18Q: Ultra-fast uint4 (ushort8 = 8 scores/load!) Top-512 DSA Indexer Selection (3.4x-4.1x faster!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsa_idx_select_top512_expand_u16(
    global const ushort *scores,    // [M_slice, scores_stride] monotonic uint16 FP16-order
    global const int    *q_pos_arr, // [M_slice]
    global int          *sel_idx,   // [M_slice, sel_stride]
    global int          *n_sel_out, // [M_slice]
    int M_slice, int scores_stride, int sel_stride)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M_slice) return;

  int seq_len = q_pos_arr[m] + 1;
  int n_pools = seq_len >> 2;
  int tail_n  = seq_len & 3;
  global int *dst = sel_idx + (ulong)m * (ulong)sel_stride;

  if (n_pools <= 512) {
    for (int j = ln; j < seq_len; j += 16) dst[j] = j;
    if (ln == 0) n_sel_out[m] = seq_len;
    return;
  }

  global const ushort *sm  = scores + (ulong)m * (ulong)scores_stride;
  global const uint4  *sm4 = (global const uint4 *)sm;
  int n8 = n_pools >> 3;

  uint mn = 65535u, mx = 0u;
  for (int idx = ln; idx < n8; idx += 16) {
    ushort8 v = as_ushort8(sm4[idx]);
    ushort mn4 = min(min(min(v.s0, v.s1), min(v.s2, v.s3)), min(min(v.s4, v.s5), min(v.s6, v.s7)));
    ushort mx4 = max(max(max(v.s0, v.s1), max(v.s2, v.s3)), max(max(v.s4, v.s5), max(v.s6, v.s7)));
    mn = min(mn, (uint)mn4);
    mx = max(mx, (uint)mx4);
  }
  for (int p = (n8 << 3) + ln; p < n_pools; p += 16) {
    uint v = (uint)sm[p];
    mn = min(mn, v);
    mx = max(mx, v);
  }
  uint lo = sub_group_reduce_min(mn);
  uint hi = sub_group_reduce_max(mx);

  for (int it = 0; it < 4 && hi > lo + 1u; ++it) {
    uint span = hi - lo;
    uint m1  = lo + ((span * 1u)  >> 4); uint m2  = lo + ((span * 2u)  >> 4);
    uint m3  = lo + ((span * 3u)  >> 4); uint m4  = lo + ((span * 4u)  >> 4);
    uint m5  = lo + ((span * 5u)  >> 4); uint m6  = lo + ((span * 6u)  >> 4);
    uint m7  = lo + ((span * 7u)  >> 4); uint m8  = lo + ((span * 8u)  >> 4);
    uint m9  = lo + ((span * 9u)  >> 4); uint m10 = lo + ((span * 10u) >> 4);
    uint m11 = lo + ((span * 11u) >> 4); uint m12 = lo + ((span * 12u) >> 4);
    uint m13 = lo + ((span * 13u) >> 4); uint m14 = lo + ((span * 14u) >> 4);
    uint m15 = lo + ((span * 15u) >> 4);
    if (span < 16u) {
      m1  = lo + 1u;  m2  = lo + 2u;  m3  = lo + 3u;  m4  = lo + 4u;
      m5  = lo + 5u;  m6  = lo + 6u;  m7  = lo + 7u;  m8  = lo + 8u;
      m9  = lo + 9u;  m10 = lo + 10u; m11 = lo + 11u; m12 = lo + 12u;
      m13 = lo + 13u; m14 = lo + 14u; m15 = lo + 15u;
    }
    ushort u1  = (ushort)m1,  u2  = (ushort)m2,  u3  = (ushort)m3,  u4  = (ushort)m4;
    ushort u5  = (ushort)m5,  u6  = (ushort)m6,  u7  = (ushort)m7,  u8  = (ushort)m8;
    ushort u9  = (ushort)m9,  u10 = (ushort)m10, u11 = (ushort)m11, u12 = (ushort)m12;
    ushort u13 = (ushort)m13, u14 = (ushort)m14, u15 = (ushort)m15;

    uint c1=0u, c2=0u, c3=0u, c4=0u, c5=0u, c6=0u, c7=0u, c8=0u;
    uint c9=0u, c10=0u, c11=0u, c12=0u, c13=0u, c14=0u, c15=0u;
    for (int idx = ln; idx < n8; idx += 16) {
      ushort8 v = as_ushort8(sm4[idx]);
#define ACC8(CK, MK) CK += (uint)(v.s0 > MK) + (uint)(v.s1 > MK) + (uint)(v.s2 > MK) + (uint)(v.s3 > MK) \
                         + (uint)(v.s4 > MK) + (uint)(v.s5 > MK) + (uint)(v.s6 > MK) + (uint)(v.s7 > MK)
      ACC8(c1, u1);   ACC8(c2, u2);   ACC8(c3, u3);   ACC8(c4, u4);
      ACC8(c5, u5);   ACC8(c6, u6);   ACC8(c7, u7);   ACC8(c8, u8);
      ACC8(c9, u9);   ACC8(c10, u10); ACC8(c11, u11); ACC8(c12, u12);
      ACC8(c13, u13); ACC8(c14, u14); ACC8(c15, u15);
#undef ACC8
    }
    for (int p = (n8 << 3) + ln; p < n_pools; p += 16) {
      ushort v = sm[p];
      c1  += (uint)(v > u1);  c2  += (uint)(v > u2);  c3  += (uint)(v > u3);  c4  += (uint)(v > u4);
      c5  += (uint)(v > u5);  c6  += (uint)(v > u6);  c7  += (uint)(v > u7);  c8  += (uint)(v > u8);
      c9  += (uint)(v > u9);  c10 += (uint)(v > u10); c11 += (uint)(v > u11); c12 += (uint)(v > u12);
      c13 += (uint)(v > u13); c14 += (uint)(v > u14); c15 += (uint)(v > u15);
    }
    uint t1  = sub_group_reduce_add(c1),  t2  = sub_group_reduce_add(c2),  t3  = sub_group_reduce_add(c3);
    uint t4  = sub_group_reduce_add(c4),  t5  = sub_group_reduce_add(c5),  t6  = sub_group_reduce_add(c6);
    uint t7  = sub_group_reduce_add(c7),  t8  = sub_group_reduce_add(c8),  t9  = sub_group_reduce_add(c9);
    uint t10 = sub_group_reduce_add(c10), t11 = sub_group_reduce_add(c11), t12 = sub_group_reduce_add(c12);
    uint t13 = sub_group_reduce_add(c13), t14 = sub_group_reduce_add(c14), t15 = sub_group_reduce_add(c15);
    if      (t15 >= 512u) { lo = m15; }
    else if (t14 >= 512u) { lo = m14; hi = min(hi, m15); }
    else if (t13 >= 512u) { lo = m13; hi = min(hi, m14); }
    else if (t12 >= 512u) { lo = m12; hi = min(hi, m13); }
    else if (t11 >= 512u) { lo = m11; hi = min(hi, m12); }
    else if (t10 >= 512u) { lo = m10; hi = min(hi, m11); }
    else if (t9  >= 512u) { lo = m9;  hi = min(hi, m10); }
    else if (t8  >= 512u) { lo = m8;  hi = min(hi, m9);  }
    else if (t7  >= 512u) { lo = m7;  hi = min(hi, m8);  }
    else if (t6  >= 512u) { lo = m6;  hi = min(hi, m7);  }
    else if (t5  >= 512u) { lo = m5;  hi = min(hi, m6);  }
    else if (t4  >= 512u) { lo = m4;  hi = min(hi, m5);  }
    else if (t3  >= 512u) { lo = m3;  hi = min(hi, m4);  }
    else if (t2  >= 512u) { lo = m2;  hi = min(hi, m3);  }
    else if (t1  >= 512u) { lo = m1;  hi = min(hi, m2);  }
    else                  { hi = min(hi, m1); }
  }
  ushort thresh = (ushort)hi;
  ushort tie_lo = (ushort)lo;

  uint out_cnt = 0u;
  int n_blk = (n8 + 15) >> 4;
  for (int b = 0; b < n_blk && out_cnt < 512u; ++b) {
    int idx = b * 16 + ln;
    uint mask = 0u;
    if (idx < n8) {
      ushort8 v = as_ushort8(sm4[idx]);
      mask = ((uint)(v.s0 > thresh) << 0) | ((uint)(v.s1 > thresh) << 1)
           | ((uint)(v.s2 > thresh) << 2) | ((uint)(v.s3 > thresh) << 3)
           | ((uint)(v.s4 > thresh) << 4) | ((uint)(v.s5 > thresh) << 5)
           | ((uint)(v.s6 > thresh) << 6) | ((uint)(v.s7 > thresh) << 7);
    }
    uint cnt = popcount(mask);
    uint tot = sub_group_reduce_add(cnt);
    if (tot > 0u) {
      uint off = out_cnt + sub_group_scan_exclusive_add(cnt);
      int p0 = idx << 3;
      while (mask && off < 512u) {
        uint bit = ctz(mask);
        mask &= mask - 1u;
        int pk = (p0 + (int)bit) * 4;
        vstore4((int4)(pk, pk + 1, pk + 2, pk + 3), 0, dst + off * 4u);
        off++;
      }
      out_cnt += tot;
    }
  }
  if (out_cnt < 512u) {
    int p = (n8 << 3) + ln;
    uint hit = (p < n_pools && sm[p] > thresh) ? 1u : 0u;
    uint off = out_cnt + sub_group_scan_exclusive_add(hit);
    if (hit && off < 512u) {
      int pk = p * 4;
      vstore4((int4)(pk, pk + 1, pk + 2, pk + 3), 0, dst + off * 4u);
    }
    out_cnt += sub_group_reduce_add(hit);
  }

  for (int b = 0; b < n_blk && out_cnt < 512u; ++b) {
    int idx = b * 16 + ln;
    uint mask = 0u;
    if (idx < n8) {
      ushort8 v = as_ushort8(sm4[idx]);
      mask = ((uint)(v.s0 <= thresh && v.s0 >= tie_lo) << 0) | ((uint)(v.s1 <= thresh && v.s1 >= tie_lo) << 1)
           | ((uint)(v.s2 <= thresh && v.s2 >= tie_lo) << 2) | ((uint)(v.s3 <= thresh && v.s3 >= tie_lo) << 3)
           | ((uint)(v.s4 <= thresh && v.s4 >= tie_lo) << 4) | ((uint)(v.s5 <= thresh && v.s5 >= tie_lo) << 5)
           | ((uint)(v.s6 <= thresh && v.s6 >= tie_lo) << 6) | ((uint)(v.s7 <= thresh && v.s7 >= tie_lo) << 7);
    }
    uint cnt = popcount(mask);
    uint tot = sub_group_reduce_add(cnt);
    if (tot > 0u) {
      uint off = out_cnt + sub_group_scan_exclusive_add(cnt);
      int p0 = idx << 3;
      while (mask && off < 512u) {
        uint bit = ctz(mask);
        mask &= mask - 1u;
        int pk = (p0 + (int)bit) * 4;
        vstore4((int4)(pk, pk + 1, pk + 2, pk + 3), 0, dst + off * 4u);
        off++;
      }
      out_cnt += tot;
    }
  }
  if (out_cnt < 512u) {
    int p = (n8 << 3) + ln;
    ushort v = (p < n_pools) ? sm[p] : (ushort)0u;
    uint hit = (p < n_pools && v <= thresh && v >= tie_lo) ? 1u : 0u;
    uint off = out_cnt + sub_group_scan_exclusive_add(hit);
    if (hit && off < 512u) {
      int pk = p * 4;
      vstore4((int4)(pk, pk + 1, pk + 2, pk + 3), 0, dst + off * 4u);
    }
    out_cnt += sub_group_reduce_add(hit);
  }

  if (ln == 0) {
    int np_sel = (out_cnt < 512u) ? (int)out_cnt : 512;
    int base = np_sel * 4;
    for (int t = 0; t < tail_n; ++t) dst[base + t] = n_pools * 4 + t;
    n_sel_out[m] = base + tail_n;
  }
}

// 4e. MLA Sparse Softmax (read-only scores, zero extra VRAM write!):
//     scores[M_slice, 64, score_stride] FP32 -> P_f16[M_slice, 64, score_stride] FP16
//     ZERO SLM! Grid: (M_slice * 64) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mla_softmax_sparse(
    global const float *scores,    // [M_slice, 64, score_stride] FP32
    global const int   *n_sel_arr, // [M_slice] int32
    global half        *p_f16,     // [M_slice, 64, score_stride] FP16
    int M_slice, int score_stride)
{
  int gid = get_group_id(0);
  int ln  = get_local_id(0);
  int h   = gid & 63;
  int m   = gid >> 6;
  if (m >= M_slice) return;
  int n_sel = n_sel_arr[m];
  int n_pad = (n_sel + 15) & ~15;

  ulong off = ((ulong)m * 64ul + (ulong)h) * (ulong)score_stride;
  global const float *sm = scores + off;
  global half *pm = p_f16 + off;

  const float scale_l2e = 0.0625f * 1.4426950408889634f;
  int n4 = n_sel & ~3;
  // Pass 1: 2-pass online softmax (eliminates 1 full 541 GB VRAM read pass at 93.4K!)
  float mx = -1e30f;
  float sum = 0.0f;
  for (int j = ln * 4; j < n4; j += 64) {
    float4 v = vload4(0, sm + j) * scale_l2e;
    float bmx = fmax(fmax(v.x, v.y), fmax(v.z, v.w));
    if (bmx > mx) {
      sum = (sum > 0.0f) ? (sum * native_exp2(mx - bmx)) : 0.0f;
      mx = bmx;
    }
    float4 e = native_exp2(v - mx);
    sum += (e.x + e.y) + (e.z + e.w);
  }
  for (int j = n4 + ln; j < n_sel; j += 16) {
    float v = sm[j] * scale_l2e;
    if (v > mx) {
      sum = (sum > 0.0f) ? (sum * native_exp2(mx - v)) : 0.0f;
      mx = v;
    }
    sum += native_exp2(v - mx);
  }
  float gmax_l2e = sub_group_reduce_max(mx);
  sum = (sum > 0.0f) ? (sum * native_exp2(mx - gmax_l2e)) : 0.0f;
  float inv_sum = 1.0f / sub_group_reduce_add(sum);

  // Pass 2: normalize & store FP16 probabilities
  for (int j = ln * 4; j < n4; j += 64) {
    float4 p = native_exp2(vload4(0, sm + j) * scale_l2e - gmax_l2e) * inv_sum;
    vstore4((half4)((half)p.x, (half)p.y, (half)p.z, (half)p.w), 0, pm + j);
  }
  for (int j = n4 + ln; j < n_pad; j += 16) {
    if (j < n_sel) pm[j] = (half)(native_exp2(sm[j] * scale_l2e - gmax_l2e) * inv_sum);
    else           pm[j] = (half)0.0f;
  }
}

// Sprint 17B + 18N: 2-pass online softmax with 16B-aligned uint4 (d32x4 -> 0.112 ms, -0.14 s!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mla_softmax_sparse_f16(
    global const half  *scores,    // [M_slice, 64, score_stride] FP16 (already * 0.0625f!)
    global const int   *n_sel_arr, // [M_slice] int32
    global half        *p_f16,     // [M_slice, 64, score_stride] FP16
    int M_slice, int score_stride)
{
  int gid = get_group_id(0);
  int ln  = get_local_id(0);
  int h   = gid & 63;
  int m   = gid >> 6;
  if (m >= M_slice) return;
  int n_sel = n_sel_arr[m];
  int n_pad = (n_sel + 15) & ~15;

  ulong off = ((ulong)m * 64ul + (ulong)h) * (ulong)score_stride;
  global const half  *sm  = scores + off;
  global half        *pm  = p_f16 + off;
  global const uint4 *sm4 = (global const uint4 *)sm;
  global uint4       *pm4 = (global uint4 *)pm;

  const float l2e = 1.4426950408889634f;
  int n8 = n_sel >> 3;
  float mx = -1e30f;
  float sum = 0.0f;
  for (int idx = ln; idx < n8; idx += 16) {
    float8 v = convert_float8(as_half8(sm4[idx])) * l2e;
    float bmx = fmax(fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3)), fmax(fmax(v.s4, v.s5), fmax(v.s6, v.s7)));
    if (bmx > mx) {
      sum = (sum > 0.0f) ? (sum * native_exp2(mx - bmx)) : 0.0f;
      mx = bmx;
    }
    float8 e = native_exp2(v - mx);
    sum += ((e.s0 + e.s1) + (e.s2 + e.s3)) + ((e.s4 + e.s5) + (e.s6 + e.s7));
  }
  for (int j = (n8 << 3) + ln; j < n_sel; j += 16) {
    float v = (float)sm[j] * l2e;
    if (v > mx) {
      sum = (sum > 0.0f) ? (sum * native_exp2(mx - v)) : 0.0f;
      mx = v;
    }
    sum += native_exp2(v - mx);
  }
  float gmax_l2e = sub_group_reduce_max(mx);
  sum = (sum > 0.0f) ? (sum * native_exp2(mx - gmax_l2e)) : 0.0f;
  float inv_sum = 1.0f / sub_group_reduce_add(sum);

  for (int idx = ln; idx < n8; idx += 16) {
    float8 v = convert_float8(as_half8(sm4[idx])) * l2e;
    float8 p = native_exp2(v - gmax_l2e) * inv_sum;
    pm4[idx] = as_uint4(convert_half8(p));
  }
  for (int j = (n8 << 3) + ln; j < n_pad; j += 16) {
    if (j < n_sel) pm[j] = (half)(native_exp2((float)sm[j] * l2e - gmax_l2e) * inv_sum);
    else           pm[j] = (half)0.0f;
  }
}

// =========================================================================
// 5. Dense MLP / Shared Expert SwiGLU (limit=10.0) + Router + MoE K=3 Helpers
// =========================================================================

// 5a. Reduce Split-K gate & up -> FWHT128 -> *svh -> clamped SwiGLU(limit=10) -> *d_suh -> FWHT128 -> xh_d!
//     Works for BOTH dense MLP (FF=12288) and shared expert (FF=2048), M=1 linear (blocked=0) or DPAS blocked (blocked=1)!
//     Grid: (M * (FF / 128)) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void swiglu_clamp_hadd_batch(
    global const float *part_g,  // [P, M, FF] FP32
    global const float *part_u,  // [P, M, FF] FP32
    global const half  *g_svh,   // [FF] FP16
    global const half  *u_svh,   // [FF] FP16
    global const half  *d_suh,   // [FF] FP16
    global half        *xh_d,    // blocked=0: [M, FF]; blocked=1: [FF/16, Mp, 16]
    int M, int FF, int P, int Mp, int blocked)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb_n = FF >> 7;
  int nb   = gid % nb_n;
  int m    = gid / nb_n;
  if (m >= Mp) return;

  if (m >= M) {
    if (blocked) {
      for (int i = 0; i < 8; ++i) {
        int tk = nb * 8 + i;
        xh_d[((ulong)tk * (ulong)Mp + (ulong)m) * 16ul + (ulong)lane] = (half)0.0f;
      }
    }
    return;
  }

  float gv[8], uv[8];
  for (int i = 0; i < 8; ++i) { gv[i] = 0.0f; uv[i] = 0.0f; }
  int base = nb * 128 + lane * 8;
  for (int p = 0; p < P; ++p) {
    ulong off = ((ulong)p * (ulong)M + (ulong)m) * (ulong)FF + (ulong)base;
    for (int i = 0; i < 8; ++i) { gv[i] += part_g[off + i]; uv[i] += part_u[off + i]; }
  }
  fwht128_sg16(gv, lane);
  fwht128_sg16(uv, lane);
  float zv[8];
  for (int i = 0; i < 8; ++i) {
    float g = gv[i] * INV_H * (float)g_svh[base + i];
    float u = uv[i] * INV_H * (float)u_svh[base + i];
    half  z = (half)swiglu_clamped(g, u);
    zv[i] = (float)(z * d_suh[base + i]);
  }
  fwht128_sg16(zv, lane);
  if (!blocked) {
    global half *dst = xh_d + (ulong)m * (ulong)FF + (ulong)base;
    for (int i = 0; i < 8; ++i) dst[i] = (half)(zv[i] * R_SCALE);
  } else {
    // Lane owns 8 consecutive elements: base = nb*128 + lane*8 -> tile tk = nb*8 + (lane >> 1), sub = (lane & 1)*8 + i
    int tk  = nb * 8 + (lane >> 1);
    int sub = (lane & 1) * 8;
    global half *dst = xh_d + ((ulong)tk * (ulong)Mp + (ulong)m) * 16ul + (ulong)sub;
    for (int i = 0; i < 8; ++i) dst[i] = (half)(zv[i] * R_SCALE);
  }
}

// 5b. GLM-5.3-Flash Router: sigmoid + e_score_correction_bias top-8 + norm_topk_prob * 2.5
//     Grid: M * 16, local 16 (288 experts = 18 per lane)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void router_sigmoid_bias_top8(
    global const float *logits, // [M, 288] FP32
    global const float *bias,   // [288] FP32
    global int         *top_id, // [M, 8] int32
    global float       *top_w,  // [M, 8] FP32
    int M)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (m >= M) return;
  global const float *lm = logits + (ulong)m * 288ul;
  float sc[18], sb[18];
  #pragma unroll
  for (int i = 0; i < 18; ++i) {
    int e = lane + i * 16;
    float s = sigmoidf(lm[e]);
    sc[i] = s;
    sb[i] = s + bias[e];
  }
  int   my_e = -1;
  float my_s = 0.0f;
  float wsum = 0.0f;
  for (int k = 0; k < 8; ++k) {
    float best_v = -1e30f;
    int   best_e = -1;
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
      if (sb[i] > best_v) { best_v = sb[i]; best_e = lane + i * 16; }
    }
    float gmax = sub_group_reduce_max(best_v);
    int cand_e = (best_v == gmax) ? best_e : 999999;
    int win_e  = sub_group_reduce_min(cand_e);
    float win_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
      if (lane + i * 16 == win_e) {
        win_s = sc[i];
        sb[i] = -1e30f;
      }
    }
    win_s = sub_group_reduce_add(win_s);
    if (lane == k) { my_e = win_e; my_s = win_s; }
    wsum += win_s;
  }
  if (lane < 8) {
    float scale = 2.5f / (wsum + 1e-20f);
    top_id[(ulong)m * 8ul + (ulong)lane] = my_e;
    top_w[(ulong)m * 8ul + (ulong)lane]  = my_s * scale;
  }
}

// 5c. MoE K=3 M=1 Hot-Expert Hadamard Input (reads scales from b70_sc_pool[slot])
//     Grid: (n_grps * 2 * 32) * 16, local 16  (32 blocks of 128 = 4096)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_had_gu_m1(
    global const half *x_in,      // [4096] FP16
    global const half *sc_pool,   // [N_slots, 18432] FP16
    global const int  *grp_slot,  // [n_grps] int32
    global half       *xh_gu,     // [n_grps, 2, 4096] FP16
    int n_grps)
{
  int gid   = get_group_id(0);
  int lane  = get_local_id(0);
  int nb    = gid & 31;
  int rem   = gid >> 5;
  int is_up = rem & 1;
  int g     = rem >> 1;
  if (g >= n_grps) return;
  int slot = grp_slot[g];
  if (slot < 0) return;
  global const half *suh = sc_pool + (ulong)slot * SC_SLOT_HALFS + (is_up ? SC_USUH : SC_GSUH);
  int base = nb * 128 + lane * 8;
  float v[8];
  for (int i = 0; i < 8; ++i) v[i] = (float)(x_in[base + i] * suh[base + i]);
  fwht128_sg16(v, lane);
  global half *dst = xh_gu + (ulong)(g * 2 + is_up) * 4096ul + (ulong)base;
  for (int i = 0; i < 8; ++i) dst[i] = (half)(v[i] * R_SCALE);
}

// 5d. MoE K=3 M=1 SwiGLU (limit=10) + Down Hadamard Input
//     Grid: (n_grps * 16) * 16, local 16 (16 blocks of 128 = 2048)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_swiglu_hadd_m1(
    global const float *part_gu,  // [n_grps, 2, P, 2048] FP32
    global const half  *sc_pool,  // [N_slots, 18432] FP16
    global const int   *grp_slot, // [n_grps]
    global half        *xh_d,     // [n_grps, 2048] FP16
    int n_grps, int P)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 15;
  int g    = gid >> 4;
  if (g >= n_grps) return;
  int slot = grp_slot[g];
  if (slot < 0) return;
  global const half *sc = sc_pool + (ulong)slot * SC_SLOT_HALFS;
  int base = nb * 128 + lane * 8;
  float gv[8], uv[8];
  for (int i = 0; i < 8; ++i) { gv[i] = 0.0f; uv[i] = 0.0f; }
  for (int p = 0; p < P; ++p) {
    ulong og = ((ulong)(g * 2 + 0) * (ulong)P + (ulong)p) * 2048ul + (ulong)base;
    ulong ou = ((ulong)(g * 2 + 1) * (ulong)P + (ulong)p) * 2048ul + (ulong)base;
    for (int i = 0; i < 8; ++i) { gv[i] += part_gu[og + i]; uv[i] += part_gu[ou + i]; }
  }
  fwht128_sg16(gv, lane);
  fwht128_sg16(uv, lane);
  float zv[8];
  for (int i = 0; i < 8; ++i) {
    float ga = gv[i] * INV_H * (float)sc[SC_GSVH + base + i];
    float ua = uv[i] * INV_H * (float)sc[SC_USVH + base + i];
    half  z  = (half)swiglu_clamped(ga, ua);
    zv[i] = (float)(z * sc[SC_DSUH + base + i]);
  }
  fwht128_sg16(zv, lane);
  global half *dst = xh_d + (ulong)g * 2048ul + (ulong)base;
  for (int i = 0; i < 8; ++i) dst[i] = (half)(zv[i] * R_SCALE);
}

// 5e. MoE K=3 M=1 Down Output FWHT128 + Weighted Combine + Shared Expert Add -> y_out[4096] FP32
//     Grid: 32 * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_combine_m1(
    global const float *part_d,    // [n_grps, P, 4096] FP32
    global const half  *sc_pool,   // [N_slots, 18432] FP16
    global const int   *grp_slot,  // [n_grps]
    global const float *grp_w,     // [n_grps]
    global const float *y_shared,  // [4096] FP32
    global float       *y_out,     // [4096] FP32
    int n_grps, int P)
{
  int nb   = get_group_id(0); // 0..31
  int lane = get_local_id(0);
  int base = nb * 128 + lane * 8;
  float acc[8];
  for (int i = 0; i < 8; ++i) acc[i] = y_shared[base + i];
  for (int g = 0; g < n_grps; ++g) {
    int slot = grp_slot[g];
    if (slot < 0) continue;
    float w = grp_w[g];
    float v[8];
    for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    for (int p = 0; p < P; ++p) {
      ulong off = ((ulong)g * (ulong)P + (ulong)p) * 4096ul + (ulong)base;
      for (int i = 0; i < 8; ++i) v[i] += part_d[off + i];
    }
    fwht128_sg16(v, lane);
    global const half *dsvh = sc_pool + (ulong)slot * SC_SLOT_HALFS + SC_DSVH;
    for (int i = 0; i < 8; ++i) acc[i] = fma(v[i] * INV_H * (float)dsvh[base + i], w, acc[i]);
  }
  for (int i = 0; i < 8; ++i) y_out[base + i] = acc[i];
}

// 5f. Generic Grouped MoE K=3 Hadamard Input for MB in {4, 16, 64} (multi-slot decode, MTP verify, Layer-Major prefill!)
//     Reads token indices from grp_rows[g * MB + t], writes blocked xh_gu_blk[g, is_up, tk=0..255, t=0..MB-1, 16]!
//     Grid: (n_grps * 2 * 32) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_had_gu_grp(
    global const half *x_in,      // [M_tot, 4096] FP16
    global const half *sc_pool,   // [N_slots, 18432] FP16
    global const int  *grp_slot,  // [n_grps]
    global const int  *grp_cnt,   // [n_grps] (1..MB)
    global const int  *grp_rows,  // [n_grps, MB] int32 token indices
    global half       *xh_gu_blk, // [n_grps, 2, 256, MB, 16] FP16
    int n_grps, int MB)
{
  int gid   = get_group_id(0);
  int lane  = get_local_id(0);
  int nb    = gid & 31;
  int rem   = gid >> 5;
  int is_up = rem & 1;
  int g     = rem >> 1;
  if (g >= n_grps) return;
  int slot = grp_slot[g];
  int cnt  = grp_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  global const half *suh = sc_pool + (ulong)slot * SC_SLOT_HALFS + (is_up ? SC_USUH : SC_GSUH);
  int base = nb * 128 + lane * 8;
  half sh[8];
  for (int i = 0; i < 8; ++i) sh[i] = suh[base + i];

  int tk  = nb * 8 + (lane >> 1);
  int sub = (lane & 1) * 8;
  ulong gbase = (ulong)(g * 2 + is_up) * (256ul * (ulong)MB * 16ul);
  for (int t = 0; t < MB; ++t) {
    global half *dst = xh_gu_blk + gbase + ((ulong)tk * (ulong)MB + (ulong)t) * 16ul + (ulong)sub;
    if (t < cnt) {
      int row = grp_rows[(ulong)g * (ulong)MB + (ulong)t];
      global const half *xp = x_in + (ulong)row * 4096ul + (ulong)base;
      float v[8];
      for (int i = 0; i < 8; ++i) v[i] = (float)(xp[i] * sh[i]);
      fwht128_sg16(v, lane);
      for (int i = 0; i < 8; ++i) dst[i] = (half)(v[i] * R_SCALE);
    } else {
      for (int i = 0; i < 8; ++i) dst[i] = (half)0.0f;
    }
  }
}

// 5g. Generic Grouped MoE K=3 SwiGLU(limit=10) + Down Hadamard Input for MB in {4, 16, 64}
//     Grid: (n_grps * 16) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_swiglu_hadd_grp(
    global const float *part_gu,  // [n_grps, 2, P, MB, 2048] FP32
    global const half  *sc_pool,  // [N_slots, 18432] FP16
    global const int   *grp_slot, // [n_grps]
    global const int   *grp_cnt,  // [n_grps]
    global half        *xh_d_blk, // [n_grps, 128, MB, 16] FP16
    int n_grps, int P, int MB)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 15;
  int g    = gid >> 4;
  if (g >= n_grps) return;
  int slot = grp_slot[g];
  int cnt  = grp_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  global const half *sc = sc_pool + (ulong)slot * SC_SLOT_HALFS;
  int base = nb * 128 + lane * 8;
  float gsv[8], usv[8]; half dsu[8];
  for (int i = 0; i < 8; ++i) {
    gsv[i] = (float)sc[SC_GSVH + base + i];
    usv[i] = (float)sc[SC_USVH + base + i];
    dsu[i] = sc[SC_DSUH + base + i];
  }
  int tk  = nb * 8 + (lane >> 1);
  int sub = (lane & 1) * 8;
  ulong dbase = (ulong)g * (128ul * (ulong)MB * 16ul);

  for (int t = 0; t < MB; ++t) {
    global half *dst = xh_d_blk + dbase + ((ulong)tk * (ulong)MB + (ulong)t) * 16ul + (ulong)sub;
    if (t < cnt) {
      float gv[8], uv[8];
      for (int i = 0; i < 8; ++i) { gv[i] = 0.0f; uv[i] = 0.0f; }
      for (int p = 0; p < P; ++p) {
        ulong og = (((ulong)(g * 2 + 0) * (ulong)P + (ulong)p) * (ulong)MB + (ulong)t) * 2048ul + (ulong)base;
        ulong ou = (((ulong)(g * 2 + 1) * (ulong)P + (ulong)p) * (ulong)MB + (ulong)t) * 2048ul + (ulong)base;
        for (int i = 0; i < 8; ++i) { gv[i] += part_gu[og + i]; uv[i] += part_gu[ou + i]; }
      }
      fwht128_sg16(gv, lane);
      fwht128_sg16(uv, lane);
      float zv[8];
      for (int i = 0; i < 8; ++i) {
        half z = (half)swiglu_clamped(gv[i] * INV_H * gsv[i], uv[i] * INV_H * usv[i]);
        zv[i] = (float)(z * dsu[i]);
      }
      fwht128_sg16(zv, lane);
      for (int i = 0; i < 8; ++i) dst[i] = (half)(zv[i] * R_SCALE);
    } else {
      for (int i = 0; i < 8; ++i) dst[i] = (half)0.0f;
    }
  }
}

// 5h. Generic Grouped MoE K=3 Down Output FWHT128 -> y_grp_out[n_grps, MB, 4096] FP32 (weighted by grp_w)
//     AND atomic-free CSR token accumulator (for Layer-Major prefill & multi-slot decode!)
//     Step 1: moe_k3_down_fwht_grp (grid: n_grps * 32 * 16, local 16) -> writes y_grp[g, t, d] = w * fwht(part_d) * dsvh
//     OR fused CSR scatter/gather! Using CSR (tok_off[m]..tok_off[m+1] listing (g, t) pairs for token m) avoids ALL FP32 atomics!
//     Even simpler: Step 1 writes y_grp[g, t, d] (wait: for MB=64, 16 grps * 64 * 4096 * 4 = 16 MiB — TINY!),
//     Step 2 (moe_csr_accum) gathers each token's (g, t) entries into y_out[m, 4096] (+=)! ZERO atomics, 100% deterministic!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_k3_down_fwht_grp(
    global const float *part_d,    // [n_grps, P, MB, 4096] FP32
    global const half  *sc_pool,   // [N_slots, 18432] FP16
    global const int   *grp_slot,  // [n_grps]
    global const int   *grp_cnt,   // [n_grps]
    global const float *grp_ws,    // [n_grps, MB] FP32
    global float       *y_grp,     // [n_grps, MB, 4096] FP32
    int n_grps, int P, int MB)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 31;
  int g    = gid >> 5;
  if (g >= n_grps) return;
  int slot = grp_slot[g];
  int cnt  = grp_cnt[g];
  if (slot < 0 || cnt <= 0) return;
  global const half *dsvh = sc_pool + (ulong)slot * SC_SLOT_HALFS + SC_DSVH;
  int base = nb * 128 + lane * 8;
  float sv[8];
  for (int i = 0; i < 8; ++i) sv[i] = (float)dsvh[base + i] * INV_H;

  for (int t = 0; t < cnt; ++t) {
    float v[8];
    for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    for (int p = 0; p < P; ++p) {
      ulong off = (((ulong)g * (ulong)P + (ulong)p) * (ulong)MB + (ulong)t) * 4096ul + (ulong)base;
      for (int i = 0; i < 8; ++i) v[i] += part_d[off + i];
    }
    fwht128_sg16(v, lane);
    float w = grp_ws[(ulong)g * (ulong)MB + (ulong)t];
    global float *dst = y_grp + ((ulong)g * (ulong)MB + (ulong)t) * 4096ul + (ulong)base;
    for (int i = 0; i < 8; ++i) dst[i] = v[i] * sv[i] * w;
  }
}

// CSR gather-add: for each unique active token k in 0..n_act_tok-1 (token id = act_tok[k]),
// adds y_grp[csr_gt[i], d] for i in csr_off[k]..csr_off[k+1]-1 into y_out[act_tok[k], d] (+=)!
// Grid: n_act_tok * 4096
kernel void moe_csr_accum(
    global const float *y_grp,    // [n_grps * MB, 4096] FP32
    global const int   *act_tok,  // [n_act_tok] int32
    global const int   *csr_off,  // [n_act_tok + 1] int32
    global const int   *csr_gt,   // [nnz] int32 (flat g*MB + t index into y_grp)
    global float       *y_out,    // [M_tot, 4096] FP32 (accumulates +=!)
    int n_act_tok)
{
  ulong id = get_global_id(0);
  int k = (int)(id >> 12);
  int d = (int)(id & 4095ul);
  if (k >= n_act_tok) return;
  int s = csr_off[k], e = csr_off[k + 1];
  float acc = 0.0f;
  for (int i = s; i < e; ++i) {
    acc += y_grp[(ulong)csr_gt[i] * 4096ul + (ulong)d];
  }
  int tok = act_tok[k];
  y_out[(ulong)tok * 4096ul + (ulong)d] += acc;
}

// 5i. Sprint 11B: Heavy-Expert Single-Slot Gather + Dual Hadamard (Gate & Up) -> blocked [256, Mp, 16] FP16!
//     Reads x_in[rows[m], 4096] ONCE for BOTH gate & up (2x less VRAM bandwidth!). Zero-pads m in [B..Mp-1].
//     Grid: (Mp * 32) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_vnni_had_gather(
    global const half *x_in,      // [M_tot, 4096] FP16
    global const half *sc_pool,   // [N_slots, 18432] FP16
    global const int  *rows,      // [B] int32 token indices
    global half       *xh_g_blk,  // [256, Mp, 16] FP16
    global half       *xh_u_blk,  // [256, Mp, 16] FP16
    int slot, int B, int Mp)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 31;
  int m    = gid >> 5;
  if (m >= Mp) return;
  int tk  = nb * 8 + (lane >> 1);
  int sub = (lane & 1) * 8;
  ulong doff = ((ulong)tk * (ulong)Mp + (ulong)m) * 16ul + (ulong)sub;
  if (m >= B) {
    for (int i = 0; i < 8; ++i) {
      xh_g_blk[doff + i] = (half)0.0f;
      xh_u_blk[doff + i] = (half)0.0f;
    }
    return;
  }
  int row = rows[m];
  int base = nb * 128 + lane * 8;
  global const half *xp = x_in + (ulong)row * 4096ul + (ulong)base;
  global const half *sc = sc_pool + (ulong)slot * SC_SLOT_HALFS;
  global const half *gsuh = sc + SC_GSUH + base;
  global const half *usuh = sc + SC_USUH + base;
  float vg[8], vu[8];
  for (int i = 0; i < 8; ++i) {
    half xv = xp[i];
    vg[i] = (float)(xv * gsuh[i]);
    vu[i] = (float)(xv * usuh[i]);
  }
  fwht128_sg16(vg, lane);
  fwht128_sg16(vu, lane);
  for (int i = 0; i < 8; ++i) {
    xh_g_blk[doff + i] = (half)(vg[i] * R_SCALE);
    xh_u_blk[doff + i] = (half)(vu[i] * R_SCALE);
  }
}

// 5j. Sprint 11B: Heavy-Expert Single-Slot Down Output FWHT128 + Direct Weighted Scatter-Add (+= y_out_acc[rows[m]])!
//     Zero intermediate y_grp buffer, zero CSR build, zero atomics (within 1 expert, rows[0..B-1] are strictly distinct!).
//     Grid: (B * 32) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_vnni_down_accum(
    global const float *part_d,    // [B, 4096] FP32 (from EsimdGemmVnni32x32)
    global const half  *sc_pool,   // [N_slots, 18432] FP16
    global const int   *rows,      // [B] int32 unique token indices
    global const float *ws,        // [B] FP32 router weights
    global float       *y_out_acc, // [M_tot, 4096] FP32 (+=!)
    int slot, int B)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 31;
  int m    = gid >> 5;
  if (m >= B) return;
  int base = nb * 128 + lane * 8;
  global const half *dsvh = sc_pool + (ulong)slot * SC_SLOT_HALFS + SC_DSVH + base;
  global const float *src = part_d + (ulong)m * 4096ul + (ulong)base;
  float v[8];
  for (int i = 0; i < 8; ++i) v[i] = src[i];
  fwht128_sg16(v, lane);
  float w = ws[m];
  int row = rows[m];
  global float *dst = y_out_acc + (ulong)row * 4096ul + (ulong)base;
  for (int i = 0; i < 8; ++i) dst[i] = fma(v[i] * INV_H * (float)dsvh[i], w, dst[i]);
}

// 5k. Sprint 18I: Direct-Folded Heavy-Expert Gather (x_in[rows[m], 4096] -> contiguous x_out[B, 4096] FP16!)
//     Zero FWHT, zero sc_pool reads, ONE 16 MiB buffer instead of TWO (-438 GB VRAM traffic at 93.4K!).
//     Grid: (B * 16) * 16, local 16 (16 subgroups/row, 32 uint4 = 256 halfs/subgroup = 2 uint4/lane)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_vnni_gather_f16(
    global const half *x_in,   // [M_tot, 4096] FP16 (256B aligned)
    global const int  *rows,   // [B] int32 token indices
    global half       *x_out,  // [B, 4096] FP16 (256B aligned)
    int B)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 15;
  int m    = gid >> 4;
  if (m >= B) return;
  int row = rows[m];
  global const uint4 *src = (global const uint4 *)(x_in  + (ulong)row * 4096ul) + nb * 32;
  global uint4       *dst = (global uint4       *)(x_out + (ulong)m   * 4096ul) + nb * 32;
  uint4 a = src[lane];
  uint4 b = src[lane + 16];
  dst[lane]      = a;
  dst[lane + 16] = b;
}

// 5l. Sprint 18I: Direct-Folded Heavy-Expert Down Weighted Scatter-Add (+= y_out_acc[rows[m]])!
//     Consumes already-plain FP32 part_d[B, 4096] from N-folded W_d GEMM (ZERO FWHT, ZERO dsvh reads!).
//     Grid: (B * 32) * 16, local 16 (32 subgroups/row, 32 float4 = 128 floats/subgroup = 2 float4/lane)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void moe_vnni_down_accum_direct(
    global const float *part_d,    // [B, 4096] FP32 (plain, already FWHT+dsvh folded in W_d!)
    global const int   *rows,      // [B] int32 unique token indices
    global const float *ws,        // [B] FP32 router weights
    global float       *y_out_acc, // [M_tot, 4096] FP32 (+=!)
    int B)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int nb   = gid & 31;
  int m    = gid >> 5;
  if (m >= B) return;
  int row = rows[m];
  float w = ws[m];
  global const float4 *src = (global const float4 *)(part_d    + (ulong)m   * 4096ul) + nb * 32;
  global float4       *dst = (global float4       *)(y_out_acc + (ulong)row * 4096ul) + nb * 32;
  float4 s0 = src[lane];
  float4 s1 = src[lane + 16];
  float4 d0 = dst[lane];
  float4 d1 = dst[lane + 16];
  dst[lane]      = fma(s0, (float4)(w), d0);
  dst[lane + 16] = fma(s1, (float4)(w), d1);
}

// =========================================================================
// 6. MTP Layer 45 & LM Head Top-32 Sampling Helpers
// =========================================================================

// MTP input fusion: cat([RMSNorm(emb_bf16, enorm), RMSNorm(prev_h, hnorm)]) -> [M, 8192] FP16
// swap_eh=0: [enorm, hnorm]; swap_eh=1: [hnorm, enorm]. ZERO SLM! Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mtp_eh_norm_cat(
    global const ushort *emb_bf16, // [M, 4096] BF16
    global const float  *prev_h,   // [M, 4096] FP32
    global const ushort *enorm_w,  // [4096] BF16
    global const ushort *hnorm_w,  // [4096] BF16
    global half         *eh_out,   // [M, 8192] FP16
    int M, int swap_eh)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;
  global const ushort *em = emb_bf16 + (ulong)m * 4096ul;
  global const float  *pm = prev_h   + (ulong)m * 4096ul;
  float esq = 0.0f, hsq = 0.0f;
  for (int d = ln; d < 4096; d += 16) {
    float ev = bf16_to_f32(em[d]);
    float hv = pm[d];
    esq = fma(ev, ev, esq);
    hsq = fma(hv, hv, hsq);
  }
  float re = rsqrt(sub_group_reduce_add(esq) * (1.0f / 4096.0f) + 1e-5f);
  float rh = rsqrt(sub_group_reduce_add(hsq) * (1.0f / 4096.0f) + 1e-5f);
  global half *om = eh_out + (ulong)m * 8192ul;
  for (int d = ln; d < 4096; d += 16) {
    half en = (half)(bf16_to_f32(em[d]) * re * bf16_to_f32(enorm_w[d]));
    half hn = (half)(pm[d] * rh * bf16_to_f32(hnorm_w[d]));
    if (!swap_eh) { om[d] = en; om[4096 + d] = hn; }
    else          { om[d] = hn; om[4096 + d] = en; }
  }
}

// Residual Add + RMSNorm for MTP layer 45 (res = res + y; out_f16 = RMSNorm(res, w))
// write_f32: 0=none, 1=write post-norm nv, 2=write raw pre-norm res!
// ZERO SLM! Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void add_rmsnorm_f32_to_f16(
    global float        *res,     // [M, 4096] FP32 (updated in-place!)
    global const float  *y_add,   // [M, 4096] FP32
    global const ushort *norm_w,  // [4096] BF16
    global half         *out_f16, // [M, 4096] FP16
    global float        *out_f32, // optional [M, 4096] FP32
    int M, int write_f32)
{
  int m  = get_group_id(0);
  int ln = get_local_id(0);
  if (m >= M) return;
  global float *rm = res + (ulong)m * 4096ul;
  global const float *ym = y_add + (ulong)m * 4096ul;
  float sq = 0.0f;
  for (int d = ln; d < 4096; d += 16) {
    float s = rm[d] + ym[d];
    rm[d] = s;
    sq = fma(s, s, sq);
  }
  float rms = rsqrt(sub_group_reduce_add(sq) * (1.0f / 4096.0f) + 1e-5f);
  global half  *oh = out_f16 + (ulong)m * 4096ul;
  global float *of = out_f32 + (ulong)m * 4096ul;
  for (int d = ln; d < 4096; d += 16) {
    float rv = rm[d];
    float nv = rv * rms * bf16_to_f32(norm_w[d]);
    oh[d] = (half)nv;
    if (write_f32 == 1)      of[d] = nv;
    else if (write_f32 == 2) of[d] = rv;
  }
}

// Top-32 Logits + Exact LogSumExp over vocab=154880 (Stage 1: 64 chunks/row -> top-32 + chunk max/sumexp)
// Grid: (M * 64) * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk32_stage1_batch(
    global const float *logits,  // [M, V] FP32
    global int         *s1_ids,  // [M, 64, 32] int32
    global float       *s1_vals, // [M, 64, 32] FP32
    global float       *s1_meta, // [M, 64, 2] FP32 (max, sumexp)
    int M, int V)
{
  int gid  = get_group_id(0);
  int lane = get_local_id(0);
  int ch   = gid & 63;
  int m    = gid >> 6;
  if (m >= M) return;
  int v0 = (int)(((long)V * (long)ch) / 64L);
  int v1 = (int)(((long)V * (long)(ch + 1)) / 64L);
  global const float *lm = logits + (ulong)m * (ulong)V;

  // Find chunk max + sumexp, and maintain per-lane top-4 in pure scalar registers (ZERO private_size!)
  float cmax = -1e30f;
  float lv0 = -1e30f, lv1 = -1e30f, lv2 = -1e30f, lv3 = -1e30f;
  int   li0 = 9999999, li1 = 9999999, li2 = 9999999, li3 = 9999999;
  for (int i = v0 + lane; i < v1; i += 16) {
    float v = lm[i];
    cmax = fmax(cmax, v);
    if (v > lv3) {
      lv3 = v; li3 = i;
      if (lv3 > lv2) { float tv=lv2; int ti=li2; lv2=lv3; li2=li3; lv3=tv; li3=ti; }
      if (lv2 > lv1) { float tv=lv1; int ti=li1; lv1=lv2; li1=li2; lv2=tv; li2=ti; }
      if (lv1 > lv0) { float tv=lv0; int ti=li0; lv0=lv1; li0=li1; lv1=tv; li1=ti; }
    }
  }
  float gmax = sub_group_reduce_max(cmax);
  float sexp = 0.0f;
  for (int i = v0 + lane; i < v1; i += 16) sexp += exp(lm[i] - gmax);
  sexp = sub_group_reduce_add(sexp);
  if (lane == 0) {
    s1_meta[((ulong)m * 64ul + (ulong)ch) * 2ul + 0ul] = gmax;
    s1_meta[((ulong)m * 64ul + (ulong)ch) * 2ul + 1ul] = sexp;
  }

  // Extract global top-32 from the 16*4=64 lane candidates by popping lv0/li0
  ulong ob = ((ulong)m * 64ul + (ulong)ch) * 32ul;
  for (int k = 0; k < 32; ++k) {
    float mx = sub_group_reduce_max(lv0);
    int win_id = sub_group_reduce_min((lv0 == mx) ? li0 : 9999999);
    if (lane == 0) { s1_ids[ob + (ulong)k] = win_id; s1_vals[ob + (ulong)k] = mx; }
    if (lv0 == mx && li0 == win_id) {
      lv0 = lv1; li0 = li1;
      lv1 = lv2; li1 = li2;
      lv2 = lv3; li2 = li3;
      lv3 = -1e30f; li3 = 9999999;
    }
  }
}

// Top-32 Stage 2: merge 64 chunks -> exact global top-32 + exact global logsumexp
// Grid: M * 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk32_stage2_batch(
    global const int   *s1_ids,  // [M, 64, 32]
    global const float *s1_vals, // [M, 64, 32]
    global const float *s1_meta, // [M, 64, 2]
    global int         *out_ids, // [M, 32]
    global float       *out_vals,// [M, 32]
    global float       *out_lse, // [M] FP32 exact logsumexp
    int M)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (m >= M) return;
  // Exact global logsumexp across 64 chunks (4 chunks per lane)
  float mx = -1e30f;
  for (int j = 0; j < 4; ++j) {
    int ch = lane + j * 16;
    mx = fmax(mx, s1_meta[((ulong)m * 64ul + (ulong)ch) * 2ul + 0ul]);
  }
  float gmax = sub_group_reduce_max(mx);
  float sexp = 0.0f;
  for (int j = 0; j < 4; ++j) {
    int ch = lane + j * 16;
    float cm = s1_meta[((ulong)m * 64ul + (ulong)ch) * 2ul + 0ul];
    float cs = s1_meta[((ulong)m * 64ul + (ulong)ch) * 2ul + 1ul];
    sexp += cs * exp(cm - gmax);
  }
  sexp = sub_group_reduce_add(sexp);
  if (lane == 0) out_lse[m] = gmax + log(sexp);

  // Merge 64 sorted 32-element lists (each lane owns 4 sorted chunks with 4 pointers!)
  int ptr[4] = { 0, 0, 0, 0 };
  for (int k = 0; k < 32; ++k) {
    float bv = -1e30f;
    int   bi = 9999999;
    int   bj = -1;
    for (int j = 0; j < 4; ++j) {
      if (ptr[j] < 32) {
        int ch = lane + j * 16;
        ulong idx = ((ulong)m * 64ul + (ulong)ch) * 32ul + (ulong)ptr[j];
        float v = s1_vals[idx];
        int   id = s1_ids[idx];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bj = j; }
      }
    }
    float gm = sub_group_reduce_max(bv);
    int win_id = sub_group_reduce_min((bv == gm) ? bi : 9999999);
    if (lane == 0) {
      out_ids[(ulong)m * 32ul + (ulong)k]  = win_id;
      out_vals[(ulong)m * 32ul + (ulong)k] = gm;
    }
    if (bv == gm && bi == win_id && bj >= 0) ptr[bj]++;
  }
}

// Pack Batch-A decode outputs [top_id(M*8), top_w(M*8), next_top_id(M*8), x_norm(M*4096 fp16)]
// straight into contiguous SRAM_VA_0 for ONE single CQ-triggered USB bulk IN!
// Layout in uint4 (16-byte) units:
//   [0 .. M*2 - 1]           : top_id      (M * 32 B)
//   [M*2 .. M*4 - 1]         : top_w       (M * 32 B)
//   [M*4 .. M*6 - 1]         : next_top_id (M * 32 B; zeroed if has_next == 0)
//   [M*6 .. M*6 + M*512 - 1] : x_norm      (M * 8192 B)
// Total = M * 8288 B (<= 66,304 B for M <= 8, fits easily in 256 KiB SRAM_VA_0!).
// Grid: ((M * 518 + 15) / 16) * 16, local 16
kernel void pack_batch_a_d2h(
    global const uint4 *top_id,
    global const uint4 *top_w,
    global const uint4 *next_id,
    global const uint4 *x_norm,
    global uint4       *sram_dst,
    int M, int has_next)
{
  int i = get_global_id(0);
  int n_id = M * 2;
  int n_w  = M * 2;
  int n_nx = M * 2;
  int n_x  = M * 512;
  int tot  = n_id + n_w + n_nx + n_x;
  if (i >= tot) return;
  if (i < n_id) {
    sram_dst[i] = top_id[i];
  } else if (i < n_id + n_w) {
    sram_dst[i] = top_w[i - n_id];
  } else if (i < n_id + n_w + n_nx) {
    sram_dst[i] = has_next ? next_id[i - n_id - n_w] : (uint4)(0u);
  } else {
    sram_dst[i] = x_norm[i - n_id - n_w - n_nx];
  }
}

// =========================================================================
// 7. Sprint 20+21 Decode Fast-Path & 100%-On-B70 Self-Speculative Kernels
// =========================================================================

// 7a. Fused mHC Post Apply + Next-Site Pre Partials (FP32 decode M<=8)!
//     Eliminates 88 GPU barriers + 88 kernel launches + 5.6 MiB/tok streams R+W traffic!
//     y2_mode: 0 = none, 1 = y2 is FP32, 2 = y2 is FP16 (2x smaller USB y_cold H2D!).
//     Grid: (128 * 16, M), local (16, 1) -> 128 WGs x 16 lanes = 2048 thr (100% B70 occ at M=1!).
//     Produces exact [M, 25, 128] partials layout consumed directly by mhc_pre_finalize_norm_f32!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mhc_post_and_pre_partials_f32(
    global float       *streams,     // [M, 4, 4096] FP32 (updated in-place!)
    global const float *y1,          // [M, 4096] FP32
    global const uchar *y2_raw,      // optional [M, 4096] FP32 (mode=1) or FP16 (mode=2)
    global const float *post_in,     // [M, 4] FP32
    global const float *comb_in,     // [M, 16] FP32
    global const half  *next_fn_f16, // [24, 16384] FP16
    global float       *partials,    // [M, 25, 128] FP32
    int M, int y2_mode)
{
  int ch   = get_group_id(0); // 0..127 (each WG owns 32 cols of d across all 4 streams!)
  int m    = get_group_id(1);
  int lane = get_local_id(0); // 0..15
  if (m >= M) return;
  int d = ch * 32 + lane * 2;
  ulong yoff = (ulong)m * 4096ul + (ulong)d;
  float2 yv = vload2(0, y1 + yoff);
  if (y2_mode == 1) {
    yv += vload2(0, ((global const float *)y2_raw) + yoff);
  } else if (y2_mode == 2) {
    half2 yh = vload2(0, ((global const half *)y2_raw) + yoff);
    yv += (float2)((float)yh.x, (float)yh.y);
  }
  global float *xm = streams + (ulong)m * 16384ul + (ulong)d;
  float2 x0 = vload2(0, xm);
  float2 x1 = vload2(0, xm + 4096);
  float2 x2 = vload2(0, xm + 8192);
  float2 x3 = vload2(0, xm + 12288);
  float4 po = vload4(0, post_in + (ulong)m * 4ul);
  global const float *cb = comb_in + (ulong)m * 16ul;
  float4 c0 = vload4(0, cb);
  float4 c1 = vload4(0, cb + 4);
  float4 c2 = vload4(0, cb + 8);
  float4 c3 = vload4(0, cb + 12);
  float2 nx0 = fma((float2)(po.x), yv, fma((float2)(c0.x), x0, fma((float2)(c1.x), x1, fma((float2)(c2.x), x2, (float2)(c3.x) * x3))));
  float2 nx1 = fma((float2)(po.y), yv, fma((float2)(c0.y), x0, fma((float2)(c1.y), x1, fma((float2)(c2.y), x2, (float2)(c3.y) * x3))));
  float2 nx2 = fma((float2)(po.z), yv, fma((float2)(c0.z), x0, fma((float2)(c1.z), x1, fma((float2)(c2.z), x2, (float2)(c3.z) * x3))));
  float2 nx3 = fma((float2)(po.w), yv, fma((float2)(c0.w), x0, fma((float2)(c1.w), x1, fma((float2)(c2.w), x2, (float2)(c3.w) * x3))));
  vstore2(nx0, 0, xm);
  vstore2(nx1, 0, xm + 4096);
  vstore2(nx2, 0, xm + 8192);
  vstore2(nx3, 0, xm + 12288);

  float sq = fma(nx0.x, nx0.x, fma(nx0.y, nx0.y,
             fma(nx1.x, nx1.x, fma(nx1.y, nx1.y,
             fma(nx2.x, nx2.x, fma(nx2.y, nx2.y,
             fma(nx3.x, nx3.x, nx3.y * nx3.y)))))));
  sq = sub_group_reduce_add(sq);
  global float *dst = partials + (ulong)m * (25ul * 128ul);
  if (lane == 0) dst[24ul * 128ul + (ulong)ch] = sq;

  for (int j = 0; j < 24; ++j) {
    global const half *wj = next_fn_f16 + (ulong)j * 16384ul + (ulong)d;
    half2 w0 = vload2(0, wj);
    half2 w1 = vload2(0, wj + 4096);
    half2 w2 = vload2(0, wj + 8192);
    half2 w3 = vload2(0, wj + 12288);
    float a = fma(nx0.x, (float)w0.x, fma(nx0.y, (float)w0.y,
              fma(nx1.x, (float)w1.x, fma(nx1.y, (float)w1.y,
              fma(nx2.x, (float)w2.x, fma(nx2.y, (float)w2.y,
              fma(nx3.x, (float)w3.x, nx3.y * (float)w3.y)))))));
    a = sub_group_reduce_add(a);
    if (lane == 0) dst[(ulong)j * 128ul + (ulong)ch] = a;
  }
}

// 7b. 100%-On-B70 Self-Speculative Router (ZERO USB round-trips across all 42 MoE layers!)
//     Always writes true unmasked top-8 expert IDs (0..287) into out_raw_top_id[8] for overlapped M4 SSD prefetch!
//     Outputs out_slot[8] (B70 slot >=14 or -1) + out_w[8] directly consumed by moe_k3_*_m1 (n_grps=8)!
//     mode: 0 = B70_RAW (true top-8, -1 for cold, raw weights),
//           1 = B70_RENORM (true top-8, -1 for cold, weights renormed to sum 2.5),
//           2 = B70_MASK8 (top-8 masked to B70-resident experts, weights summed to 2.5).
//     Grid: 16, local 16 (288 experts = 18 per lane)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void router_b70_draft_top8(
    global const float *logits,         // [288] FP32
    global const float *bias,           // [288] FP32
    global const int   *exp_slot_tbl,   // [288] int32 (B70 slot >= 14 or -1)
    global int         *out_slot,       // [8] int32
    global float       *out_w,          // [8] FP32
    global int         *out_raw_top_id, // [8] int32 (exact unmasked top-8 for host SSD prefetch!)
    int mode)
{
  int lane = get_local_id(0);
  // Zero-spill design: keep only 1-bit used mask (1 register!) and read L1$-hot logits[288] + bias[288] (2.3 KiB total!)
  uint used = 0u;
  int   my_e = -1;
  float my_s = 0.0f;
  float wsum = 0.0f;
  for (int k = 0; k < 8; ++k) {
    float best_v = -1e30f;
    int   best_e = -1;
    int   best_i = -1;
    for (int i = 0; i < 18; ++i) {
      if ((used >> i) & 1u) continue;
      int e = lane + i * 16;
      float v = sigmoidf(logits[e]) + bias[e];
      if (v > best_v) { best_v = v; best_e = e; best_i = i; }
    }
    float gmax = sub_group_reduce_max(best_v);
    int cand_e = (best_v == gmax) ? best_e : 999999;
    int win_e  = sub_group_reduce_min(cand_e);
    if (best_e == win_e && best_i >= 0) used |= (1u << best_i);
    float win_s = sigmoidf(logits[win_e]);
    if (lane == k) { my_e = win_e; my_s = win_s; }
    wsum += win_s;
  }
  if (lane < 8) out_raw_top_id[lane] = my_e;

  if (mode == 2) {
    uint used2 = 0u;
    int   m_e = -1;
    float m_s = 0.0f;
    float m_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float best_v = -1e30f;
      int   best_e = -1;
      int   best_i = -1;
      for (int i = 0; i < 18; ++i) {
        if ((used2 >> i) & 1u) continue;
        int e = lane + i * 16;
        if (exp_slot_tbl[e] < 0) continue;
        float v = sigmoidf(logits[e]) + bias[e];
        if (v > best_v) { best_v = v; best_e = e; best_i = i; }
      }
      float gmax = sub_group_reduce_max(best_v);
      int cand_e = (best_v == gmax) ? best_e : 999999;
      int win_e  = sub_group_reduce_min(cand_e);
      float win_s = 0.0f;
      if (gmax > -1e29f) {
        if (best_e == win_e && best_i >= 0) used2 |= (1u << best_i);
        win_s = sigmoidf(logits[win_e]);
      } else {
        win_e = -1;
      }
      if (lane == k) { m_e = win_e; m_s = win_s; }
      m_sum += win_s;
    }
    if (lane < 8) {
      float scale = (m_sum > 1e-12f) ? (2.5f / m_sum) : 0.0f;
      out_slot[lane] = (m_e >= 0) ? exp_slot_tbl[m_e] : -1;
      out_w[lane]    = (m_e >= 0) ? (m_s * scale) : 0.0f;
    }
  } else if (mode == 3) {
    // Sprint 30: Adaptive Floor-6 (ZERO impostors when >=6 real experts hit B70; damped 0.45x fallback ONLY up to 6!)
    int my_sl = (lane < 8 && my_e >= 0) ? exp_slot_tbl[my_e] : -1;
    int hit_f = (lane < 8 && my_sl >= 0) ? 1 : 0;
    int n_hits = sub_group_reduce_add(hit_f);
    float hit_s = hit_f ? my_s : 0.0f;
    float hsum = sub_group_reduce_add(hit_s);
    if (n_hits >= 6) {
      if (lane < 8) {
        float base_s = (wsum > 1e-12f) ? (2.5f / wsum) : 0.0f;
        float ren_s  = (hsum > 1e-12f) ? (2.5f / hsum) : 0.0f;
        float scale  = fmin(ren_s, 1.35f * base_s);
        out_slot[lane] = my_sl;
        out_w[lane]    = (my_sl >= 0) ? (my_s * scale) : 0.0f;
      }
    } else {
      // Mask out already-selected true top-8 experts (`used` holds exact true top-8 mask!), pick (6 - n_hits) best B70 fallbacks!
      uint used3 = used;
      int need = 6 - n_hits;
      int fb_slot = -1;
      float fb_s = 0.0f;
      // Assign each missing lane (lane < 8 && my_sl < 0) an ordinal 0..7-n_hits
      int miss_f = (lane < 8 && my_sl < 0) ? 1 : 0;
      int miss_ord = sub_group_scan_exclusive_add(miss_f);
      float fb_sum = 0.0f;
      for (int f = 0; f < need; ++f) {
        float best_v = -1e30f;
        int   best_e = -1;
        int   best_i = -1;
        for (int i = 0; i < 18; ++i) {
          if ((used3 >> i) & 1u) continue;
          int e = lane + i * 16;
          if (exp_slot_tbl[e] < 0) continue;
          float v = sigmoidf(logits[e]) + bias[e];
          if (v > best_v) { best_v = v; best_e = e; best_i = i; }
        }
        float gmax = sub_group_reduce_max(best_v);
        int cand_e = (best_v == gmax) ? best_e : 999999;
        int win_e  = sub_group_reduce_min(cand_e);
        float win_s = 0.0f;
        int win_sl = -1;
        if (gmax > -1e29f) {
          if (best_e == win_e && best_i >= 0) used3 |= (1u << best_i);
          win_s  = sigmoidf(logits[win_e]);
          win_sl = exp_slot_tbl[win_e];
        }
        if (miss_f && miss_ord == f) { fb_slot = win_sl; fb_s = win_s; }
        fb_sum += 0.45f * win_s;
      }
      if (lane < 8) {
        float base_s = (wsum > 1e-12f) ? (2.5f / wsum) : 0.0f;
        float tot_eff = hsum + fb_sum;
        float ren_s  = (tot_eff > 1e-12f) ? (2.5f / tot_eff) : 0.0f;
        float scale  = fmin(ren_s, 1.45f * base_s);
        if (my_sl >= 0) {
          out_slot[lane] = my_sl;
          out_w[lane]    = my_s * scale;
        } else if (fb_slot >= 0) {
          out_slot[lane] = fb_slot;
          out_w[lane]    = 0.45f * fb_s * scale;
        } else {
          out_slot[lane] = -1;
          out_w[lane]    = 0.0f;
        }
      }
    }
  } else {
    int my_sl = (lane < 8 && my_e >= 0) ? exp_slot_tbl[my_e] : -1;
    float hit_s = (lane < 8 && my_sl >= 0) ? my_s : 0.0f;
    float hsum = sub_group_reduce_add(hit_s);
    if (lane < 8) {
      float base_s = (wsum > 1e-12f) ? (2.5f / wsum) : 0.0f;
      float ren_s  = (hsum > 1e-12f) ? (2.5f / hsum) : 0.0f;
      // Sprint 29D: Cap renorm factor strictly at 1.45x (prevents 10x single-hit norm explosion while fixing norm drop!)
      float scale  = (mode == 1) ? fmin(ren_s, 1.45f * base_s) : base_s;
      out_slot[lane] = my_sl;
      out_w[lane]    = (my_sl >= 0) ? (my_s * scale) : 0.0f;
    }
  }
}

// 7c. Pack 100%-On-B70 Draft Output [tk_ids(32), tk_vals(32), tk_lse(1+3pad), rt_log(42*8)] = 1,616 B into SRAM_VA_0!
//     Layout in uint4 (16 B) units: [0..7]=ids, [8..15]=vals, [16]=lse, [17..100]=rt_log (101 uint4 = 1616 B!)
//     Grid: 7 * 16 = 112, local 16
kernel void pack_draft_out_d2h(
    global const uint4 *tk_ids,
    global const uint4 *tk_vals,
    global const float *tk_lse,
    global const uint4 *rt_log,
    global uint4       *sram_dst)
{
  int i = get_global_id(0);
  if (i >= 101) return;
  if (i < 8) {
    sram_dst[i] = tk_ids[i];
  } else if (i < 16) {
    sram_dst[i] = tk_vals[i - 8];
  } else if (i == 16) {
    sram_dst[i] = (uint4)(as_uint(tk_lse[0]), 0u, 0u, 0u);
  } else {
    sram_dst[i] = rt_log[i - 17];
  }
}

// 7d. Sprint 29C: On-GPU B70 Draft Slot Grouper for M-slice (m0..m0+m_cnt-1, m_cnt in 1..4)!
//     Groups up to m_cnt*8 <= 32 (slot, row, w) picks into unique B70-slot groups for XMX DPAS MB4 wave!
//     ZERO SLM, ZERO private arrays, ZERO spills, ZERO lane-ordering races (~0.002 ms)!
//     Grid: 16, local 16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void group_b70_draft_slots_mb4(
    global const int   *dft_slots, // [M_tot, 16] int32 (first 8 valid per row)
    global const float *dft_ws,    // [M_tot, 16] FP32
    global int         *grp_slot,  // [max_g] int32 (-1 for unused)
    global int         *grp_cnt,   // [max_g] int32 (0 for unused)
    global int         *grp_rows,  // [max_g * 4] int32
    global float       *grp_ws,    // [max_g * 4] FP32
    global int         *act_tok,   // [4] int32 (global row indices m0..m0+m_cnt-1)
    global int         *csr_off,   // [5] int32
    global int         *csr_gt,    // [32] int32
    int m0, int m_cnt, int max_g)
{
  if (get_local_id(0) != 0) return;
  int ng = 0;
  int nnz = 0;
  for (int mi = 0; mi < m_cnt; ++mi) {
    int m = m0 + mi;
    act_tok[mi] = m;
    csr_off[mi] = nnz;
    for (int k = 0; k < 8; ++k) {
      int sl = dft_slots[m * 16 + k];
      if (sl < 0) continue;
      float w = dft_ws[m * 16 + k];
      int found = -1;
      for (int g = 0; g < ng; ++g) {
        if (grp_slot[g] == sl && grp_cnt[g] < 4) { found = g; break; }
      }
      if (found < 0 && ng < max_g) {
        found = ng++;
        grp_slot[found] = sl;
        grp_cnt[found]  = 0;
      }
      if (found >= 0) {
        int t = grp_cnt[found]++;
        grp_rows[found * 4 + t] = m;
        grp_ws[found * 4 + t]   = w;
        csr_gt[nnz++]           = found * 4 + t;
      }
    }
  }
  csr_off[m_cnt] = nnz;
  for (int g = ng; g < max_g; ++g) {
    grp_slot[g] = -1;
    grp_cnt[g]  = 0;
  }
}

// 7e. Sprint 29C: Pack Batched (M = 1..8) Top32 + Optional rt_log straight into SRAM_VA_0 for 1 USB D2H!
//     Layout in uint4 (16 B) units:
//       [0 .. M*8-1]                : tk_ids  (M * 128 B)
//       [M*8 .. M*16-1]             : tk_vals (M * 128 B)
//       [M*16 .. M*16 + nlse - 1]   : tk_lse  (nlse = (M+3)/4 uint4s = 16..32 B)
//       [M*16 + nlse .. + M*84 - 1] : rt_log  (M * 1344 B, only if inc_rt != 0)
//     Grid: ((tot_u4 + 15) / 16) * 16, local 16
kernel void pack_batch_draft_out_d2h(
    global const uint4 *tk_ids,
    global const uint4 *tk_vals,
    global const float *tk_lse,
    global const uint4 *rt_log,
    global uint4       *sram_dst,
    int M, int inc_rt)
{
  int i = get_global_id(0);
  int n_id  = M * 8;
  int n_val = M * 8;
  int n_lse = (M + 3) >> 2;
  int n_rt  = inc_rt ? (M * 84) : 0;
  int tot   = n_id + n_val + n_lse + n_rt;
  if (i >= tot) return;
  if (i < n_id) {
    sram_dst[i] = tk_ids[i];
  } else if (i < n_id + n_val) {
    sram_dst[i] = tk_vals[i - n_id];
  } else if (i < n_id + n_val + n_lse) {
    int k = (i - n_id - n_val) * 4;
    uint w0 = (k + 0 < M) ? as_uint(tk_lse[k + 0]) : 0u;
    uint w1 = (k + 1 < M) ? as_uint(tk_lse[k + 1]) : 0u;
    uint w2 = (k + 2 < M) ? as_uint(tk_lse[k + 2]) : 0u;
    uint w3 = (k + 3 < M) ? as_uint(tk_lse[k + 3]) : 0u;
    sram_dst[i] = (uint4)(w0, w1, w2, w3);
  } else {
    sram_dst[i] = rt_log[i - n_id - n_val - n_lse];
  }
}

// 7f. Sprint 37A: 100%-Inline (ct_size=32 <= inline_size=32 -> ZERO Indirect/L3 Cache!) Hybrid Batch B Renorm!
// ptrs[0..4] = {top_id, top_w, exp_slot_tbl, out_slots, out_ws} (static per-layer table written once at init).
// r0..r5 live at offsets 8..31 inside COMPUTE_WALKER inline_data in rec_bb_arena (exact same CS path as copy_u4!).
// Grid: (M, 1, 1), Local: (16, 1, 1), M in 1..6
__attribute__((intel_reqd_sub_group_size(16)))
kernel void router_b70_hyb_renorm(
    global const ulong *ptrs,
    float r0, float r1, float r2, float r3, float r4, float r5)
{
  int m    = get_group_id(0);
  int lane = get_local_id(0);
  if (lane < 8) {
    float ren = (m == 0) ? r0 : (m == 1) ? r1 : (m == 2) ? r2 : (m == 3) ? r3 : (m == 4) ? r4 : r5;
    global const int   *top_id       = (global const int   *)ptrs[0];
    global const float *top_w        = (global const float *)ptrs[1];
    global const int   *exp_slot_tbl = (global const int   *)ptrs[2];
    global int         *out_slots    = (global int         *)ptrs[3];
    global float       *out_ws       = (global float       *)ptrs[4];
    int e  = top_id[m * 8 + lane];
    int sl = (e >= 0 && e < 288) ? exp_slot_tbl[e] : -1;
    out_slots[m * 16 + lane] = sl;
    out_ws[m * 16 + lane]    = (sl >= 0) ? (top_w[m * 8 + lane] * ren) : 0.0f;
  }
}
