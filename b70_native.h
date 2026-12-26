#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct B70Ctx B70Ctx;
typedef struct B70Kernel B70Kernel;

typedef struct {
  uint64_t va;
  uint64_t vram;
  uint64_t size;
} B70Buf;

typedef struct {
  uint64_t bb_va;
  uint32_t bb_len;
  uint32_t ind_len;
  uint64_t patch_vram;
  uint32_t last_patch[8];
  uint8_t  patch_valid;
} B70Recorded;

typedef struct {
  int      arg_type;   // 0=global_id_off, 1=local_size, 2=num_wg, 3=global_size, 4=work_dim, 5=ptr, 6=val, 7=const_base
  int      arg_index;
  uint32_t offset;
  uint32_t size;
  uint32_t source_offset;
} B70PayloadArg;

struct B70Kernel {
  char     name[96];
  uint64_t isa_va;
  uint64_t const_va;
  uint32_t simd;
  uint32_t inline_size;
  uint32_t skip;
  uint32_t local_channels;
  uint32_t ct_size;
  int      n_payload;
  B70PayloadArg payload[32];
};

// Open Chestnut ASM2464 USB device, reset/init Intel Arc Pro B70 GT, build 5-level PPGTT VM & CCS0 context.
B70Ctx *b70_open(const char *libusb_path, int reset_gt);
void    b70_close(B70Ctx *ctx);

// Query topology / free VRAM / SRAM & CQ VAs
void     b70_info(B70Ctx *ctx, int *dss, int *eus_per_dss, int *max_threads, uint64_t *vram_used, uint64_t *vram_usable);
uint64_t b70_sram_va(int half_idx); // half_idx 0 -> 0x0800000000 (256 KiB), half_idx 1 -> 0x0800040000 (256 KiB)
uint64_t b70_cq_va(void);           // 0x080008000C (maps to ASM2464 PCIe 0x82200C completion queue doorbell!)

// Low-level MMIO & single-word VRAM pokes (fast 0xF0 mode 0 control transfers)
uint32_t b70_mmio_rd(B70Ctx *ctx, uint64_t off);
void     b70_mmio_wr(B70Ctx *ctx, uint64_t off, uint32_t val);
int      b70_vpoke32(B70Ctx *ctx, uint64_t vram_addr, uint32_t val);

// Allocate VRAM and map into 5-level PPGTT (cached=1 -> PAT=0 L3 WB; large=1 -> 2 MiB PDEs!)
B70Buf b70_alloc(B70Ctx *ctx, uint64_t size, int cached, int large);

// Direct BAR2 writes/reads
int b70_vwrite(B70Ctx *ctx, uint64_t vram_addr, const void *data, size_t len);
int b70_vread(B70Ctx *ctx, uint64_t vram_addr, void *out, size_t len);

// Fast direct write into ASM2464 SRAM (slot_start 0..31, len <= 256 KiB, ~700 MB/s!)
int b70_sram_write(B70Ctx *ctx, int slot_start, const void *data, size_t len);

// Register a pre-parsed kernel (upload ISA to VRAM)
int  b70_register_kernel(B70Ctx *ctx, B70Kernel *k, const void *isa_bytes, size_t isa_len);
void b70_set_copy_kernel(B70Ctx *ctx, const B70Kernel *copy_k);

// Fast pipelined double-buffered SRAM H2D & D2H DMA (~400 MB/s H2D, ~340 MB/s D2H!)
int b70_h2d_fast(B70Ctx *ctx, uint64_t dst_va, const void *host_src, size_t len);
int b70_h2d_fast_nowait(B70Ctx *ctx, uint64_t dst_va, const void *host_src, size_t len);
int b70_d2h_fast(B70Ctx *ctx, uint64_t src_va, void *host_dst, size_t len);

// Dynamic multi-walker compute batch API
void   b70_batch_begin(B70Ctx *ctx);
int    b70_batch_dispatch(B70Ctx *ctx, const B70Kernel *k,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t lx, uint32_t ly, uint32_t lz,
                          const uint64_t *args, int n_args, int need_flush_after);
double b70_batch_submit(B70Ctx *ctx, double timeout_s);
int    b70_batch_submit_async(B70Ctx *ctx);
double b70_batch_submit_and_d2h(B70Ctx *ctx, void *d2h_dst, size_t d2h_bytes, double timeout_s);
double b70_batch_wait(B70Ctx *ctx, double timeout_s);

// Full-Duplex Zero-Bubble USB H2D+D2H Pipelined Batch API (Lever 10E)
uint64_t b70_batch_reserve_ind(B70Ctx *ctx, const void *src, size_t len);
uint64_t b70_batch_stage_async(B70Ctx *ctx, int *slot_out);
int      b70_submit_bb_va_async(B70Ctx *ctx, uint64_t bb_va, int slot);
int      b70_d2h_fast_and_submit_bb(B70Ctx *ctx, uint64_t src_va, void *host_dst, size_t len, uint64_t next_bb_va, int next_slot);

// Pre-recorded VRAM batch API (ZERO BB/IND USB upload during inference!)
void        b70_batch_begin_record(B70Ctx *ctx);
uint64_t    b70_batch_last_arg_vram(B70Ctx *ctx, const B70Kernel *k, int arg_index);
B70Recorded b70_batch_end_record(B70Ctx *ctx, int ring_cq_for_d2h);
int         b70_submit_recorded_async(B70Ctx *ctx, const B70Recorded *rec);
// Sprint 37A: Atomically patch changed <=8 uint32s in recorded BB/IND (CS-read, zero L3 cache!) + submit in ONE USB packet!
int         b70_submit_recorded_patched_async(B70Ctx *ctx, B70Recorded *rec, const uint32_t *vals, int n_vals);
double      b70_submit_recorded(B70Ctx *ctx, const B70Recorded *rec, double timeout_s);
// Arm 0xF2|0x8000 D2H bulk IN, submit recorded batch (which writes payload to SRAM_VA_0 and rings CQ),
// receive payload via 700 MB/s bulk IN, and confirm fence (optional via B70_SKIP_D2H_FENCE)!
double      b70_submit_recorded_and_d2h(B70Ctx *ctx, const B70Recorded *rec, void *d2h_dst, size_t d2h_bytes, double timeout_s);
// Sprint 36C: Fused y_cold SRAM H2D + pre-armed 0xF2|0x8000 D2H + recorded batch launch in ONE USB transaction!
double      b70_sram_write_and_submit_rec_d2h(B70Ctx *ctx, int h2d_slot, const void *h2d_buf, size_t h2d_len,
                                              const B70Recorded *rec, void *d2h_dst, size_t d2h_bytes, double timeout_s);
// Sprint 37B: Fused y_cold SRAM H2D + recorded async submit (for Hybrid -> Zero-USB KDA transitions, skips copy_u4!)
int         b70_sram_write_and_submit_rec_async(B70Ctx *ctx, int h2d_slot, const void *h2d_buf, size_t h2d_len,
                                                const B70Recorded *rec);

// Hardware-concurrent Xe2 Battlemage BCS0 (0x22000) Blitter Copy Engine API (Sprint 10)
int      b70_has_bcs(B70Ctx *ctx);
uint32_t b70_ccs_seq(B70Ctx *ctx);
uint32_t b70_bcs_seq(B70Ctx *ctx);
int      b70_bcs_wait(B70Ctx *ctx, double timeout_s);
int      b70_bcs_h2d_nowait(B70Ctx *ctx, uint64_t dst_va, const void *host_src, size_t len,
                            uint32_t wait_ccs_seq, int use_mega, uint32_t *bcs_seq_out);
int      b70_bcs_h2d_pair_nowait(B70Ctx *ctx,
                                 uint64_t dst1, const void *src1, size_t len1,
                                 uint64_t dst2, const void *src2, size_t len2,
                                 uint32_t wait_ccs_seq, uint32_t *bcs_seq_out);
int      b70_bcs_h2d_sg_nowait(B70Ctx *ctx,
                               uint64_t dst1, const void *src1, size_t len1,
                               uint64_t dst2, const void *const *srcs2, size_t seg_len2, int n_seg2,
                               uint32_t wait_ccs_seq, uint32_t *bcs_seq_out);
int      b70_bcs_d2h(B70Ctx *ctx, uint64_t src_va, void *host_dst, size_t len, uint32_t wait_ccs_seq);
void     b70_batch_wait_bcs(B70Ctx *ctx, uint32_t bcs_seq);
void     b70_set_force_bcs_stage(B70Ctx *ctx, int on);

#ifdef __cplusplus
}
#endif
