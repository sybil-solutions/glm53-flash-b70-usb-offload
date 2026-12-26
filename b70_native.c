// b70_native.c - Native C bare-metal Intel Arc Pro B70 runtime over Chestnut ASM2464 USB4 (macOS arm64).
// v2: Async libusb command batching (tgusb.c protocol), 0xF0 mode-0 pokes/reads, 2x256 KiB pipelined
//     MI_SEMAPHORE_WAIT SRAM H2D (~600 MB/s), CQ-triggered 0xF2|0x8000 SRAM D2H (~700 MB/s),
//     and Pre-Recorded VRAM Batch Buffers (zero BB/IND upload per inference step!).

#include "b70_native.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/time.h>

// Minimal libusb-1.0 ABI (matches libusb 1.0.2x on macOS arm64)
typedef void libusb_context;
typedef void libusb_device;
typedef void libusb_device_handle;

struct libusb_device_descriptor {
  uint8_t  bLength, bDescriptorType;
  uint16_t bcdUSB;
  uint8_t  bDeviceClass, bDeviceSubClass, bDeviceProtocol, bMaxPacketSize0;
  uint16_t idVendor, idProduct, bcdDevice;
  uint8_t  iManufacturer, iProduct, iSerialNumber, bNumConfigurations;
};

struct libusb_transfer {
  libusb_device_handle *dev_handle;
  uint8_t flags;
  unsigned char endpoint;
  unsigned char type;
  unsigned int timeout;
  int status;
  int length;
  int actual_length;
  void (*callback)(struct libusb_transfer *);
  void *user_data;
  unsigned char *buffer;
  int num_iso_packets;
};

static int     (*p_init)(libusb_context **);
static void    (*p_exit)(libusb_context *);
static ssize_t (*p_get_dev_list)(libusb_context *, libusb_device ***);
static void    (*p_free_dev_list)(libusb_device **, int);
static int     (*p_get_dev_desc)(libusb_device *, struct libusb_device_descriptor *);
static int     (*p_open)(libusb_device *, libusb_device_handle **);
static void    (*p_close)(libusb_device_handle *);
static int     (*p_kernel_active)(libusb_device_handle *, int);
static int     (*p_detach_kernel)(libusb_device_handle *, int);
static int     (*p_reset_dev)(libusb_device_handle *);
static int     (*p_set_cfg)(libusb_device_handle *, int);
static int     (*p_claim_if)(libusb_device_handle *, int);
static int     (*p_set_alt)(libusb_device_handle *, int, int);
static int     (*p_ctrl_xfer)(libusb_device_handle *, uint8_t, uint8_t, uint16_t, uint16_t, unsigned char *, uint16_t, unsigned int);
static int     (*p_bulk_xfer)(libusb_device_handle *, unsigned char, unsigned char *, int, int *, unsigned int);
static struct libusb_transfer *(*p_alloc_xfer)(int);
static int     (*p_submit_xfer)(struct libusb_transfer *);
static int     (*p_handle_events)(libusb_context *, struct timeval *);

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define BAR0          (32ULL << 30)
#define BAR2          (64ULL << 30)
#define VRAM_SIZE     (32ULL << 30)
#define VRAM_USABLE   (VRAM_SIZE - (256ULL << 20)) // Hard ceiling 144 MiB below Xe2 Flat-CCS (0x7_F900_0000) & GSMBASE (0x7_FD00_0000)!
#define CCS0          0x1A000ULL
#define BCS0          0x22000ULL
#define GSM           (8ULL << 20)
#define PAGE          4096ULL
#define PPGTT_UC      ((1ULL << 3) | (1ULL << 4))
#define PPGTT_WB      0ULL

// Full 512 KiB ASM2464 SRAM (32 slots x 16 KiB) + Completion Queue Doorbell (0x82200C)!
#define SRAM_SLOT_SZ  0x4000ULL
#define SRAM_PHYS_0   0x200000ULL
#define SRAM_PHYS_1   0x240000ULL
#define SRAM_HALF     0x40000ULL                 // 256 KiB = 16 slots
#define SRAM_FULL     0x80000ULL                 // 512 KiB = 32 slots (contiguous SRAM_VA_0..SRAM_VA_1)
#define SRAM_CHUNK    (SRAM_HALF - 512ULL)       // 261,632 B payload + 512 B tail (sentinel at end-4)
#define CQ_PHYS_PAGE  0x822000ULL                // CQ doorbell at +0x00C (0x82200C)

#define SRAM_VA_0     0x0800000000ULL
#define SRAM_VA_1     (SRAM_VA_0 + SRAM_HALF)
#define CQ_VA_PAGE    (SRAM_VA_0 + 2ULL * SRAM_HALF)
#define CQ_DOORBELL_VA (CQ_VA_PAGE + 0x00CULL)

#define BB_MAX_DW     (65536)
#define IND_MAX_B     (262144)
#define NUM_BB_SLOTS  48
#define MAX_USB_OPS   32
#define PT_HT_CAP     16384

// Hash table for PPGTT page table cache
typedef struct {
  uint64_t key;
  uint64_t vram;
  uint8_t  level;
  uint8_t  used;
} PtEntry;

struct B70Ctx {
  void *dl;
  libusb_context *uctx;
  libusb_device_handle *uh;

  // Async libusb executor (tgusb.c protocol, g_fence = 11: bit0=ctrl-after-bulk, bit1=arm-to-bulk, bit3=hdr-to-bulk)
  struct libusb_transfer *ux[MAX_USB_OPS];
  uint8_t  ucb[MAX_USB_OPS][8 + 16];
  volatile int u_inflight;
  int      u_nops;
  int      u_fence;

  uint64_t vram_next;
  uint64_t vram_usable;
  uint64_t ggtt_next;
  uint64_t va_low;
  uint64_t va_high;
  uint32_t ctx_id;
  uint32_t seq;
  uint32_t h2d_sem_seq;
  uint32_t h2d_gate_seq;
  int      dss, eus_per_dss, max_threads;
  int      fast_submit; // 1 = patch only changed ring+HEAD/TAIL dwords via async pokes (no 1KB regs_template rewrite!)
  int      skip_d2h_fence; // 1 = skip redundant fence poll after CQ-triggered D2H bulk IN (saves ~7.5 ms/tok!)
  int      ring_fifo;      // 1 = persistent 16 KiB CCS0 Lite-Restore FIFO ring (eliminates Batch B->A fence waits!)
  uint32_t ring_tail;      // current ring tail byte offset (0..0x3FE0, step 32)
  uint32_t slot_bb_lo[512];// cached lower 32 bits of bb_va per ring slot
  uint32_t slot_bb_hi[512];// cached upper 32 bits of bb_va per ring slot
  uint32_t last_bb_hi;     // skip redundant bb_hi poke when upper 32 bits of bb_va unchanged!

  // PPGTT
  uint64_t pt_root;
  PtEntry *pt_ht;

  // CCS0 execlist context
  uint64_t ctx_vram, hwsp_vram, fence_vram, h2d_sem_vram;
  uint64_t ctx_ggtt, hwsp_ggtt, fence_ggtt, h2d_sem_ggtt;
  uint64_t fence_va, h2d_sem_va;
  uint32_t regs_template[256];

  // Dynamic batch & indirect buffers (24-slot ring so CCS0 async submits never block BCS0 H2D waves!)
  B70Buf   ind_buf[NUM_BB_SLOTS];
  uint32_t bb_slot_seq[NUM_BB_SLOTS];
  int      bb_slot;
  int      h2d_bank;
  uint32_t h2d_bank_seq[2];

  // Permanent arenas for Pre-Recorded VRAM batches!
  B70Buf   rec_bb_arena;
  uint64_t rec_bb_off;
  B70Buf   rec_ind_arena; // in low VA (< 4 GiB) for IndirectDataStartAddress!
  uint64_t rec_ind_off;
  int      recording;
  uint64_t rec_ind_start;

  // CPU-side staging for current batch (extra BB_MAX_DW*4 + 512 tail so ind+bb pack into ONE 256B-aligned SRAM DMA!)
  uint32_t bb_dw[BB_MAX_DW];
  uint32_t bb_len;
  uint8_t  ind_data[IND_MAX_B + BB_MAX_DW * 4 + 512];
  uint32_t ind_len;
  int      batch_walkers;
  uint64_t last_isa_va;
  uint32_t last_walker_dw;
  uint32_t last_ind_off;

  // Copy kernel + pre-recorded double-buffered 256 KiB H2D & D2H batches!
  B70Kernel   copy_k;
  int         has_copy_k;
  B70Recorded h2d_rec[2];
  uint64_t    h2d_dst_vram[2]; // VRAM address of dst_va (arg1) inside recorded BB/IND
  uint64_t    h2d_nu4_vram[2]; // VRAM address of n_u4 (arg2) inside recorded BB/IND
  uint64_t    h2d_gx_vram[2];  // VRAM address of gx (ThreadGroupIDXDimension) inside recorded BB
  uint32_t    h2d_last_nu4[2];
  uint32_t    h2d_last_dst_hi[2];
  B70Recorded d2h_rec;
  uint64_t    d2h_src_vram;    // VRAM address of src_va (arg0) inside recorded BB/IND
  uint64_t    d2h_nu4_vram;    // VRAM address of n_u4 (arg2) inside recorded BB/IND
  uint64_t    d2h_gx_vram;     // VRAM address of gx (ThreadGroupIDXDimension) inside recorded BB
  uint32_t    d2h_last_nu4;
  uint32_t    d2h_last_src_hi;

  // Bulk staging buffer (>= 256 KiB)
  uint8_t *bulk_stage;

  // Xe2 Battlemage BCS0 (0x22000) Blitter Copy Engine (concurrent with CCS0!)
  int      has_bcs;
  uint64_t bcs_ctx_vram, bcs_hwsp_vram, bcs_fence_vram;
  uint64_t bcs_ctx_ggtt, bcs_hwsp_ggtt, bcs_fence_ggtt, bcs_fence_va;
  uint32_t bcs_seq, bcs_ring_tail, bcs_sem_seq;
  uint32_t bcs_slot_bb_lo[512], bcs_slot_bb_hi[512];
  B70Buf   bcs_h2d_bb[2];     // 2 x 4 KiB pre-recorded MEM_COPY batches (SRAM bank 0/1)
  B70Buf   bcs_d2h_bb[2];     // 2 x 4 KiB pre-recorded D2H MEM_COPY+CQ batches (0=no_wait, 1=wait_ccs_seq)
  uint32_t bcs_d2h_last_src_hi[2], bcs_d2h_last_w[2];
  B70Buf   bcs_mega_bb[2];    // 2 x 64 KiB double-buffered mega-batch MEM_COPY buffers
  int      bcs_mega_slot;
  uint32_t bcs_mega_seq[2];
  int      bcs_h2d_bank;
  uint32_t bcs_h2d_bank_seq[2];
  uint32_t bcs_h2d_last_dst_hi[2];
  uint32_t bcs_h2d_last_w[2];
  uint32_t bcs_mega_dw[16384];
  int      force_bcs_stage;   // Sprint 18P: 1 = stage all <=256 KiB batches via BCS0 (zero CCS0 h2d_bank_seq stalls!)
  char     cur_bb_log[256];
  char     slot_bb_log[NUM_BB_SLOTS][256];
  uint32_t slot_bb_seq_dbg[NUM_BB_SLOTS];
};

static uint32_t xe2_pat(uint32_t np, uint32_t comp, uint32_t clos, uint32_t l3, uint32_t l4, uint32_t coh) {
  return (np << 10) | (comp << 9) | (clos << 6) | (l3 << 4) | (l4 << 2) | coh;
}

// ============================================================================
// Async libusb executor (adapted directly from proven tgusb.c!)
// ============================================================================
static void u_cb(struct libusb_transfer *t) {
  B70Ctx *c = (B70Ctx *)t->user_data;
  c->u_inflight--;
}

static void u_begin(B70Ctx *c) {
  c->u_nops = 0;
  c->u_inflight = 0;
}

static int u_drain(B70Ctx *c, double timeout_ms) {
  double t0 = now_sec() * 1e3;
  while (c->u_inflight > 0) {
    struct timeval tv = {0, 100000};
    p_handle_events(c->uctx, &tv);
    if (now_sec() * 1e3 - t0 > timeout_ms) return -2;
  }
  return 0;
}

static int u_ctrl(B70Ctx *c, uint8_t bm, uint8_t req, uint16_t wv, uint16_t wi, const void *data, int len) {
  if (c->u_nops >= MAX_USB_OPS || len > 16) return -9;
  struct libusb_transfer *t = c->ux[c->u_nops];
  uint8_t *b = c->ucb[c->u_nops];
  b[0] = bm; b[1] = req;
  memcpy(b + 2, &wv, 2);
  memcpy(b + 4, &wi, 2);
  uint16_t l = (uint16_t)len;
  memcpy(b + 6, &l, 2);
  if (data && len) memcpy(b + 8, data, (size_t)len);
  t->dev_handle = c->uh;
  t->flags = 0; t->endpoint = 0; t->type = 0;
  t->timeout = 5000; t->status = -1;
  t->length = 8 + len; t->actual_length = 0;
  t->callback = u_cb; t->user_data = c;
  t->buffer = b; t->num_iso_packets = 0;
  c->u_nops++; c->u_inflight++;
  if (p_submit_xfer(t)) { c->u_inflight--; c->u_nops--; return -1; }
  return 0;
}

static int u_bulk(B70Ctx *c, unsigned char ep, void *data, int len, unsigned timeout_ms) {
  if (c->u_nops >= MAX_USB_OPS) return -9;
  struct libusb_transfer *t = c->ux[c->u_nops];
  t->dev_handle = c->uh;
  t->flags = 0; t->endpoint = ep; t->type = 2;
  t->timeout = timeout_ms; t->status = -1;
  t->length = len; t->actual_length = 0;
  t->callback = u_cb; t->user_data = c;
  t->buffer = (unsigned char *)data; t->num_iso_packets = 0;
  c->u_nops++; c->u_inflight++;
  if (p_submit_xfer(t)) { c->u_inflight--; c->u_nops--; return -1; }
  return 0;
}

static int u_finish(B70Ctx *c, int rc, double timeout_ms) {
  if (u_drain(c, timeout_ms)) return rc ? rc : -2;
  for (int i = 0; i < c->u_nops; ++i) {
    if (c->ux[i]->status != 0) return -3 - 10 * c->ux[i]->status;
    if (c->ux[i]->type == 2 && c->ux[i]->actual_length != c->ux[i]->length) return -4;
  }
  return rc;
}

static void pack_f0(uint64_t addr, uint32_t val, uint8_t *d) {
  uint32_t w[3] = {(uint32_t)addr, (uint32_t)(addr >> 32), val};
  memcpy(d, w, 12);
}

static int u_poke(B70Ctx *c, uint64_t addr, uint32_t val) {
  uint8_t d[12];
  pack_f0(addr, val, d);
  uint16_t wv = (uint16_t)(((addr >> 32) ? 0x60 : 0x40) | 0x0F00);
  return u_ctrl(c, 0x40, 0xF0, wv, 0, d, 12);
}

static int u_stream_hdr(B70Ctx *c, uint64_t addr, uint32_t dwords, int write) {
  uint8_t d[12];
  pack_f0(addr, dwords, d);
  uint16_t wv = (uint16_t)((write ? ((addr >> 32) ? 0x60 : 0x40) : ((addr >> 32) ? 0x20 : 0x00)) | 0x0F00);
  int rc = u_ctrl(c, 0x40, 0xF0, wv, write ? 1 : 2, d, 12);
  if (!rc && (c->u_fence & 8) && u_drain(c, 6000)) return -2;
  return rc;
}

static int u_read32_q(B70Ctx *c, uint64_t addr) {
  uint8_t d[12];
  pack_f0(addr, 0, d);
  uint16_t wv = (uint16_t)(((addr >> 32) ? 0x20 : 0x00) | 0x0F00);
  int rc = u_ctrl(c, 0x40, 0xF0, wv, 0, d, 12);
  if (rc) return rc;
  return u_ctrl(c, 0xC0, 0xF0, 0, 0, NULL, 8);
}

static int u_read32_res(B70Ctx *c, int op, uint32_t *val) {
  const uint8_t *r = c->ucb[op + 1] + 8;
  if (r[7] != 0 || ((r[4] >> 5) & 7) != 0) return -20 - r[7];
  uint32_t v;
  memcpy(&v, r, 4);
  *val = v;
  return 0;
}

static int usb_poke_sync(B70Ctx *c, uint64_t addr, uint32_t val) {
  u_begin(c);
  int rc = u_poke(c, addr, val);
  return u_finish(c, rc, 6000);
}

static int usb_read32_sync(B70Ctx *c, uint64_t addr, uint32_t *val) {
  for (int tries = 0; tries < 11; ++tries) {
    u_begin(c);
    int rc = u_read32_q(c, addr);
    if (rc) { u_finish(c, rc, 6000); return rc; }
    rc = u_finish(c, 0, 6000);
    if (rc) return rc;
    if (u_read32_res(c, 0, val) == 0) return 0;
    struct timespec ts = {0, 500000};
    nanosleep(&ts, NULL);
  }
  return -21;
}

// --- Low-level BAR2 PCIe stream transfers ---
static int pcie_mem_write(B70Ctx *c, uint64_t addr, const void *data, size_t len) {
  if (!len) return 0;
  if (len == 4 && (addr & 3ULL) == 0) {
    uint32_t v; memcpy(&v, data, 4);
    return usb_poke_sync(c, addr, v);
  }
  size_t pad = (len + 3) & ~3ULL;
  const uint8_t *src = (const uint8_t *)data;
  uint8_t *tmp = NULL;
  if (pad != len) { tmp = (uint8_t *)calloc(1, pad); memcpy(tmp, data, len); src = tmp; }
  const size_t CHUNK = 0x10000;
  int ret = 0;
  for (size_t off = 0; off < pad; off += CHUNK) {
    size_t n = (pad - off < CHUNK) ? (pad - off) : CHUNK;
    u_begin(c);
    int rc = u_stream_hdr(c, addr + off, (uint32_t)(n / 4), 1);
    if (!rc) rc = u_bulk(c, 0x02, (void *)(src + off), (int)n, 5000);
    if (u_finish(c, rc, 6000) != 0) { ret = -1; break; }
  }
  free(tmp);
  return ret;
}

static int pcie_mem_read(B70Ctx *c, uint64_t addr, void *out, size_t len) {
  if (!len) return 0;
  if (len == 4 && (addr & 3ULL) == 0) {
    uint32_t v = 0;
    if (usb_read32_sync(c, addr, &v) != 0) return -1;
    memcpy(out, &v, 4);
    return 0;
  }
  size_t pad = (len + 3) & ~3ULL;
  uint8_t *dst = (uint8_t *)out;
  uint8_t *tmp = NULL;
  if (pad != len) { tmp = (uint8_t *)malloc(pad); dst = tmp; }
  const size_t CHUNK = 0x10000;
  int ret = 0;
  for (size_t off = 0; off < pad; off += CHUNK) {
    size_t n = (pad - off < CHUNK) ? (pad - off) : CHUNK;
    u_begin(c);
    int rc = u_stream_hdr(c, addr + off, (uint32_t)(n / 4), 0);
    if (!rc) rc = u_bulk(c, 0x81, dst + off, (int)n, 30000);
    if (u_finish(c, rc, 30000) != 0) { ret = -1; break; }
  }
  if (tmp) { if (ret == 0) memcpy(out, tmp, len); free(tmp); }
  return ret;
}

uint32_t b70_mmio_rd(B70Ctx *c, uint64_t off) {
  uint32_t v = 0;
  usb_read32_sync(c, BAR0 + off, &v);
  return v;
}

void b70_mmio_wr(B70Ctx *c, uint64_t off, uint32_t v) {
  usb_poke_sync(c, BAR0 + off, v);
}

int b70_vpoke32(B70Ctx *c, uint64_t vram_addr, uint32_t val) {
  return usb_poke_sync(c, BAR2 + vram_addr, val);
}

static uint32_t mmio_rd(B70Ctx *c, uint64_t off) { return b70_mmio_rd(c, off); }
static void mmio_wr(B70Ctx *c, uint64_t off, uint32_t v) { b70_mmio_wr(c, off, v); }

int b70_vwrite(B70Ctx *c, uint64_t vram_addr, const void *data, size_t len) {
  return pcie_mem_write(c, BAR2 + vram_addr, data, len);
}

int b70_vread(B70Ctx *c, uint64_t vram_addr, void *out, size_t len) {
  return pcie_mem_read(c, BAR2 + vram_addr, out, len);
}

static uint32_t vram_rd32(B70Ctx *c, uint64_t vram_addr) {
  uint32_t v = 0;
  usb_read32_sync(c, BAR2 + vram_addr, &v);
  return v;
}

uint64_t b70_sram_va(int half_idx) {
  return (half_idx == 0) ? SRAM_VA_0 : SRAM_VA_1;
}

uint64_t b70_cq_va(void) {
  return CQ_DOORBELL_VA;
}

int b70_sram_write(B70Ctx *c, int slot_start, const void *buf, size_t len) {
  size_t pad = (len + 511ULL) & ~511ULL;
  if (pad == 0) pad = 512;
  uint8_t *src = (uint8_t *)buf;
  if (pad != len) {
    memcpy(c->bulk_stage, buf, len);
    memset(c->bulk_stage + len, 0, pad - len);
    src = c->bulk_stage;
  }
  uint16_t nsec = (uint16_t)(pad / 512ULL);
  uint16_t nslots = (uint16_t)((pad + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  uint16_t idx = (uint16_t)((slot_start & 0xFF) | (nslots << 8));
  u_begin(c);
  int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
  if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
  if (!rc) rc = u_bulk(c, 0x02, src, (int)pad, 5000);
  return u_finish(c, rc, 6000);
}

// --- VRAM / GGTT / PPGTT ---
static uint64_t vram_alloc(B70Ctx *c, uint64_t size, uint64_t align) {
  uint64_t lim = c->vram_usable ? c->vram_usable : VRAM_USABLE;
  uint64_t a = (c->vram_next + align - 1) & ~(align - 1);
  if (a + size > lim) {
    fprintf(stderr, "b70_native: VRAM exhausted! need %#llx > %#llx\n",
            (unsigned long long)(a + size), (unsigned long long)lim);
    return 0;
  }
  c->vram_next = a + size;
  return a;
}

static uint64_t ggtt_map(B70Ctx *c, uint64_t vram, uint64_t size, uint32_t pat) {
  uint64_t ga = c->ggtt_next;
  uint64_t npg = (size + PAGE - 1) / PAGE;
  c->ggtt_next += npg * PAGE;
  uint64_t *ptes = (uint64_t *)malloc(npg * 8);
  uint64_t pbits = 1ULL | 2ULL | ((uint64_t)(pat & 1) << 52) | ((uint64_t)((pat >> 1) & 1) << 53);
  for (uint64_t i = 0; i < npg; ++i) ptes[i] = (vram + i * PAGE) | pbits;
  pcie_mem_write(c, BAR0 + GSM + (ga >> 12) * 8, ptes, npg * 8);
  free(ptes);
  (void)mmio_rd(c, 0x1901F8);
  mmio_wr(c, 0xCF80, 1u << 6);
  mmio_wr(c, 0xCF7C, 1u);
  return ga;
}

static uint64_t pt_hash(uint8_t level, uint64_t key) {
  uint64_t h = (key * 11400714819323198485ULL) ^ ((uint64_t)level * 0x9e3779b97f4a7c15ULL);
  return h & (PT_HT_CAP - 1);
}

static uint64_t pt_get(B70Ctx *c, uint8_t level, uint64_t key, int *found) {
  uint64_t slot = pt_hash(level, key);
  for (int i = 0; i < PT_HT_CAP; ++i) {
    PtEntry *e = &c->pt_ht[(slot + i) & (PT_HT_CAP - 1)];
    if (!e->used) { *found = 0; return 0; }
    if (e->level == level && e->key == key) { *found = 1; return e->vram; }
  }
  *found = 0;
  return 0;
}

static void pt_put(B70Ctx *c, uint8_t level, uint64_t key, uint64_t vram) {
  uint64_t slot = pt_hash(level, key);
  for (int i = 0; i < PT_HT_CAP; ++i) {
    PtEntry *e = &c->pt_ht[(slot + i) & (PT_HT_CAP - 1)];
    if (!e->used) { e->used = 1; e->level = level; e->key = key; e->vram = vram; return; }
  }
  fprintf(stderr, "b70_native: PT hash table full!\n");
}

static uint64_t pt_alloc_table(B70Ctx *c, uint8_t level, uint64_t key) {
  uint64_t a = vram_alloc(c, PAGE, PAGE);
  uint8_t zeros[PAGE];
  memset(zeros, 0, PAGE);
  b70_vwrite(c, a, zeros, PAGE);
  pt_put(c, level, key, a);
  return a;
}

static uint64_t pt_walk_to(B70Ctx *c, uint64_t va, int stop_level) {
  uint64_t parent = c->pt_root;
  for (int level = 4; level >= stop_level; --level) {
    uint64_t idx = (va >> (12 + 9 * level)) & 511ULL;
    uint64_t key = va >> (12 + 9 * level);
    int found = 0;
    uint64_t child = pt_get(c, (uint8_t)(level - 1), key, &found);
    if (!found) {
      child = pt_alloc_table(c, (uint8_t)(level - 1), key);
      uint64_t pde = child | 1ULL | 2ULL | PPGTT_UC;
      b70_vwrite(c, parent + idx * 8, &pde, 8);
    }
    parent = child;
  }
  return parent;
}

static void vm_map_4k(B70Ctx *c, uint64_t va, uint64_t phys, uint64_t size, int sysmem, int cached) {
  uint64_t pat = (cached && !sysmem) ? PPGTT_WB : PPGTT_UC;
  uint64_t lmem = sysmem ? 0ULL : (1ULL << 11);
  uint64_t ptes[512];
  uint64_t off = 0;
  while (off < size) {
    uint64_t cur_va = va + off;
    uint64_t leaf = pt_walk_to(c, cur_va, 1);
    uint64_t start_idx = (cur_va >> 12) & 511ULL;
    uint64_t max_in_leaf = 512ULL - start_idx;
    uint64_t rem_pages = (size - off) / PAGE;
    uint64_t cnt = (rem_pages < max_in_leaf) ? rem_pages : max_in_leaf;
    for (uint64_t j = 0; j < cnt; ++j) {
      ptes[j] = (phys + off + j * PAGE) | 1ULL | 2ULL | pat | lmem;
    }
    b70_vwrite(c, leaf + start_idx * 8, ptes, cnt * 8);
    off += cnt * PAGE;
  }
}

static void vm_map_2m(B70Ctx *c, uint64_t va, uint64_t vram, uint64_t size, int cached) {
  uint64_t pat = cached ? PPGTT_WB : PPGTT_UC;
  uint64_t pdes[512];
  uint64_t off = 0;
  const uint64_t STEP = 2ULL << 20;
  while (off < size) {
    uint64_t cur_va = va + off;
    uint64_t tbl = pt_walk_to(c, cur_va, 2);
    uint64_t start_idx = (cur_va >> 21) & 511ULL;
    uint64_t max_in_tbl = 512ULL - start_idx;
    uint64_t rem = (size - off) / STEP;
    uint64_t cnt = (rem < max_in_tbl) ? rem : max_in_tbl;
    for (uint64_t j = 0; j < cnt; ++j) {
      pdes[j] = (vram + off + j * STEP) | 1ULL | 2ULL | (1ULL << 7) | (1ULL << 11) | pat;
    }
    b70_vwrite(c, tbl + start_idx * 8, pdes, cnt * 8);
    off += cnt * STEP;
  }
}

// --- Xe2 Command Packing ---
static void put_bits(uint32_t *dw, int lo, int hi, uint64_t v) {
  for (int b = lo / 32; b <= hi / 32; ++b) {
    int shift = lo - 32 * b;
    if (shift >= 0) dw[b] |= (uint32_t)(v << shift);
    else            dw[b] |= (uint32_t)(v >> (-shift));
  }
}

static void emit_pipe_control(B70Ctx *c, int cs_stall, int inv_all, int flush_lsc) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 6 * 4);
  put_bits(dw, 0, 7, 4);
  put_bits(dw, 16, 23, 0);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 3);
  put_bits(dw, 29, 31, 3);
  if (cs_stall) put_bits(dw, 52, 52, 1);
  if (inv_all) {
    put_bits(dw, 34, 34, 1);
    put_bits(dw, 35, 35, 1);
    put_bits(dw, 42, 42, 1);
    put_bits(dw, 43, 43, 1);
  }
  if (flush_lsc) {
    put_bits(dw, 9, 9, 1);
    put_bits(dw, 11, 11, 1);
  }
  c->bb_len += 6;
}

static void emit_sba(B70Ctx *c, uint64_t isa_va, int full, uint32_t mocs, uint32_t l1) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 22 * 4);
  put_bits(dw, 0, 7, 20);
  put_bits(dw, 16, 23, 1);
  put_bits(dw, 24, 26, 1);
  put_bits(dw, 27, 28, 0);
  put_bits(dw, 29, 31, 3);
  if (full) {
    put_bits(dw, 32, 32, 1);
    put_bits(dw, 36, 42, mocs);
    put_bits(dw, 112, 118, mocs);
    put_bits(dw, 119, 121, l1);
    put_bits(dw, 256, 256, 1);
    put_bits(dw, 260, 266, mocs);
    put_bits(dw, 384, 384, 1);
    put_bits(dw, 396, 415, 0xFFFFF);
    put_bits(dw, 448, 448, 1);
    put_bits(dw, 460, 479, 0xFFFFF);
  }
  put_bits(dw, 320, 320, 1);
  put_bits(dw, 324, 330, mocs);
  put_bits(dw, 332, 383, isa_va >> 12);
  put_bits(dw, 480, 480, 1);
  put_bits(dw, 492, 511, 0xFFFFF);
  c->bb_len += 22;
}

static void emit_cfe_state(B70Ctx *c) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 6 * 4);
  put_bits(dw, 0, 7, 4);
  put_bits(dw, 18, 23, 0);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 2);
  put_bits(dw, 29, 31, 3);
  put_bits(dw, 112, 127, (uint64_t)c->max_threads);
  c->bb_len += 6;
}

static void emit_mi_store_imm_ppgtt(B70Ctx *c, uint64_t va, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  dw[0] = (0x20u << 23) | 2u; // MI_STORE_DATA_IMM, PPGTT (bit22=0), DWordLength=2 (4 dwords total)
  dw[1] = (uint32_t)(va & 0xFFFFFFFFULL);
  dw[2] = (uint32_t)(va >> 32);
  dw[3] = val;
  c->bb_len += 4;
}

static void emit_mi_store_imm_ggtt(B70Ctx *c, uint32_t ggtt_addr, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  dw[0] = (0x20u << 23) | (1u << 22) | 2u; // UseGlobalGTT=1
  dw[1] = ggtt_addr;
  dw[2] = 0u;
  dw[3] = val;
  c->bb_len += 4;
}

static void emit_mi_sem_wait_eq_ppgtt(B70Ctx *c, uint64_t va, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  // MI_SEMAPHORE_WAIT: opcode=0x1C, PPGTT (bit22=0), POLL (bit15=1), SAD_EQ_SDD (4<<12), DWordLength=3 (5 dwords total)
  dw[0] = (0x1Cu << 23) | (1u << 15) | (4u << 12) | 3u;
  dw[1] = val;
  dw[2] = (uint32_t)(va & 0xFFFFFFFFULL);
  dw[3] = (uint32_t)(va >> 32);
  dw[4] = 0u;
  c->bb_len += 5;
}

static void emit_mi_sem_wait_ge_ggtt(B70Ctx *c, uint32_t ggtt_addr, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  // MI_SEMAPHORE_WAIT: opcode=0x1C, GGTT (bit22=1), POLL (bit15=1), SAD_GREATER_THAN_OR_EQUAL_SDD (1<<12), DWordLen=3
  dw[0] = (0x1Cu << 23) | (1u << 22) | (1u << 15) | (1u << 12) | 3u;
  dw[1] = val;
  dw[2] = ggtt_addr;
  dw[3] = 0u;
  dw[4] = 0u;
  c->bb_len += 5;
}

static void emit_bb_end(B70Ctx *c) {
  c->bb_dw[c->bb_len++] = (10u << 23);
  if (c->bb_len & 1u) c->bb_dw[c->bb_len++] = 0;
}

// --- GT init ---
static int forcewake(B70Ctx *c) {
  const uint64_t reqs[2] = {0xA188, 0xA278};
  const uint64_t acks[2] = {0xDFC,  0xD84};
  for (int i = 0; i < 2; ++i) {
    mmio_wr(c, reqs[i], 0x00010001u);
    double t0 = now_sec();
    while (!(mmio_rd(c, acks[i]) & 1u)) {
      if (now_sec() - t0 > 2.0) return -1;
    }
  }
  return 0;
}

static int gt_reset_and_init(B70Ctx *c) {
  mmio_wr(c, 0x941C, 1u);
  double t0 = now_sec();
  while (mmio_rd(c, 0x941C) & 1u) {
    if (now_sec() - t0 > 5.0) return -1;
  }
  if (forcewake(c)) return -2;
  t0 = now_sec();
  while ((mmio_rd(c, 0xFD0) & 1u) != 1u) {
    if (now_sec() - t0 > 1.0) return -3;
  }
  static const uint32_t pat_vals[32] = {
    (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|2,
    (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|3, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|2, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|2,
    (1<<10)|(0<<9)|(0<<6)|(1<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|3,
    (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|0, (0<<10)|(1<<9)|(0<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(3<<4)|(0<<2)|0, (1<<10)|(1<<9)|(0<<6)|(1<<4)|(3<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(3<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(0<<4)|(0<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(0<<4)|(0<<2)|0, (1<<10)|(1<<9)|(0<<6)|(1<<4)|(1<<2)|0,
    0,0,0,0,
    (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(1<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|3,
    (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(2<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|3,
    (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(3<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|3,
  };
  for (int i = 0; i < 32; ++i) {
    uint64_t off = (i < 8) ? (0x4800ULL + 4 * i) : (0x4848ULL + 4 * (i - 8));
    mmio_wr(c, off, pat_vals[i]);
  }
  mmio_wr(c, 0x47FC, xe2_pat(0, 0, 0, 0, 3, 3));
  mmio_wr(c, 0x4820, xe2_pat(0, 0, 0, 0, 3, 0));
  static const uint32_t mocs_tbl[5] = {0x00C, 0x10C, 0x130, 0x13C, 0x100};
  for (int i = 0; i < 16; ++i) mmio_wr(c, 0x4000ULL + 4 * i, i < 5 ? mocs_tbl[i] : mocs_tbl[4]);
  mmio_wr(c, 0xFD0, 1u);
  mmio_wr(c, 0x14800, 0x00010001u);
  mmio_wr(c, 0x14804, 0x0FFF0000u);
  mmio_wr(c, CCS0 + 0xC4, (0x3F3Eu << 16) | 0x610u);
  mmio_wr(c, CCS0 + 0x98, 0xFFFFFFFFu);
  mmio_wr(c, CCS0 + 0x29C, 0x00080008u);
  mmio_wr(c, CCS0 + 0xD4, 0xC080C080u);
  if (!(mmio_rd(c, 0x14800) & 1u) || mmio_rd(c, 0x4808) != 0xFu) return -4;
  return 0;
}

static void init_ctx_regs_template(B70Ctx *c) {
  memset(c->regs_template, 0, sizeof(c->regs_template));
  uint32_t *r = c->regs_template;
  static const uint32_t o1[15] = {0x244,0x34,0x30,0x38,0x3C,0x168,0x140,0x110,0x1C0,0x1C4,0x1C8,0x180,0x2B4,0x120,0x124};
  static const uint32_t o2[9]  = {0x3A8,0x3AC,0x108,0x284,0x280,0x27C,0x278,0x274,0x270};
  r[0x01] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 15 - 1);
  for (int k = 0; k < 15; ++k) r[0x01 + 1 + 2 * k] = (uint32_t)(CCS0 + o1[k]);
  r[0x21] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 9 - 1);
  for (int k = 0; k < 9; ++k)  r[0x21 + 1 + 2 * k] = (uint32_t)(CCS0 + o2[k]);
  r[0x34] = 0x05000001u;
  uint64_t root = c->pt_root | 1ULL | 2ULL | PPGTT_UC;
  r[0x03] = 0x00090009u;
  r[0x05] = 0;
  r[0x07] = 11 * 4;
  r[0x09] = (uint32_t)c->ctx_ggtt;
  r[0x0B] = 0x3001u;
  r[0x2F] = 1u;
  r[0x31] = (uint32_t)(root >> 32);
  r[0x33] = (uint32_t)(root & 0xFFFFFFFFULL);
}

B70Ctx *b70_open(const char *libusb_path, int reset_gt) {
  B70Ctx *c = (B70Ctx *)calloc(1, sizeof(B70Ctx));
  c->dl = dlopen(libusb_path, RTLD_NOW);
  if (!c->dl) { fprintf(stderr, "b70_native: dlopen(%s): %s\n", libusb_path, dlerror()); free(c); return NULL; }
  #define SYM(var, name) var = dlsym(c->dl, name); if (!var) { fprintf(stderr, "missing %s\n", name); free(c); return NULL; }
  SYM(p_init, "libusb_init");
  SYM(p_exit, "libusb_exit");
  SYM(p_get_dev_list, "libusb_get_device_list");
  SYM(p_free_dev_list, "libusb_free_device_list");
  SYM(p_get_dev_desc, "libusb_get_device_descriptor");
  SYM(p_open, "libusb_open");
  SYM(p_close, "libusb_close");
  SYM(p_kernel_active, "libusb_kernel_driver_active");
  SYM(p_detach_kernel, "libusb_detach_kernel_driver");
  SYM(p_reset_dev, "libusb_reset_device");
  SYM(p_set_cfg, "libusb_set_configuration");
  SYM(p_claim_if, "libusb_claim_interface");
  SYM(p_set_alt, "libusb_set_interface_alt_setting");
  SYM(p_ctrl_xfer, "libusb_control_transfer");
  SYM(p_bulk_xfer, "libusb_bulk_transfer");
  SYM(p_alloc_xfer, "libusb_alloc_transfer");
  SYM(p_submit_xfer, "libusb_submit_transfer");
  SYM(p_handle_events, "libusb_handle_events_timeout");
  #undef SYM

  if (p_init(&c->uctx) < 0) { free(c); return NULL; }
  libusb_device **devs = NULL;
  ssize_t n = p_get_dev_list(c->uctx, &devs);
  for (ssize_t i = 0; i < n; ++i) {
    struct libusb_device_descriptor dd;
    if (p_get_dev_desc(devs[i], &dd) == 0 &&
        ((dd.idVendor == 0x3801 && dd.idProduct == 0x0001) ||
         (dd.idVendor == 0xADD1 && dd.idProduct == 0x0001))) {
      for (int r = 0; r < 8; ++r) {
        if (p_open(devs[i], &c->uh) == 0) break;
        usleep(250000);
      }
      if (c->uh) break;
    }
  }
  p_free_dev_list(devs, 1);
  if (!c->uh) { fprintf(stderr, "b70_native: Chestnut USB device not found\n"); free(c); return NULL; }
  if (p_kernel_active(c->uh, 0) == 1) { p_detach_kernel(c->uh, 0); p_reset_dev(c->uh); }
  p_set_cfg(c->uh, 1);
  p_claim_if(c->uh, 0);
  p_set_alt(c->uh, 0, 0);

  c->u_fence = 11; // proven safe under load (tgusb.c)
  const char *fenv = getenv("B70_FAST_SUBMIT");
  c->fast_submit = (fenv && fenv[0] == '0') ? 0 : 1;
  const char *senv = getenv("B70_SKIP_D2H_FENCE");
  c->skip_d2h_fence = (senv && senv[0] == '0') ? 0 : 1;
  const char *renv = getenv("B70_RING_FIFO");
  c->ring_fifo = (renv && renv[0] == '0') ? 0 : 1;
  c->ring_tail = 0;
  c->last_bb_hi = 0xFFFFFFFFu;

  for (int i = 0; i < MAX_USB_OPS; ++i) c->ux[i] = p_alloc_xfer(0);
  c->bulk_stage = (uint8_t *)malloc(SRAM_FULL + 4096);

  c->vram_next = 64ULL << 20; // Reclaimed +960 MiB VRAM (+405 hot experts!) vs old 1 GiB start
  c->ggtt_next = 16ULL << 20;
  c->va_low    = 0x80000000ULL;
  c->va_high   = 0x1000000000ULL;
  c->pt_ht     = (PtEntry *)calloc(PT_HT_CAP, sizeof(PtEntry));

  if (reset_gt) {
    int rc = gt_reset_and_init(c);
    if (rc) { fprintf(stderr, "b70_native: gt_reset_and_init failed (%d)\n", rc); b70_close(c); return NULL; }
  } else {
    forcewake(c);
    if (!(mmio_rd(c, 0x14800) & 1u) || mmio_rd(c, 0x4808) != 0xFu) {
      fprintf(stderr, "b70_native: GT uninitialized after reset/power-cycle -> auto gt_reset_and_init()\n");
      int rc = gt_reset_and_init(c);
      if (rc) { fprintf(stderr, "b70_native: auto gt_reset_and_init failed (%d)\n", rc); b70_close(c); return NULL; }
    }
  }

  uint32_t g0 = mmio_rd(c, 0x913C) | mmio_rd(c, 0x9144);
  uint32_t g1 = mmio_rd(c, 0x9150) | mmio_rd(c, 0x9148);
  uint32_t g2 = mmio_rd(c, 0x9154) | mmio_rd(c, 0x914C);
  uint32_t eu_mask = mmio_rd(c, 0x9134) & 0xFFFFu;
  c->dss = __builtin_popcount(g0) + __builtin_popcount(g1) + __builtin_popcount(g2);
  c->eus_per_dss = __builtin_popcount(eu_mask);
  c->max_threads = c->dss * c->eus_per_dss * 8;
  // Detect exact hardware GSMBASE (0x108100) and stay >= 192 MiB below it (clear of Xe2 64 MiB Flat-CCS + GSM/DSM)!
  {
    uint64_t gsm = ((uint64_t)mmio_rd(c, 0x108104) << 32) | (uint64_t)mmio_rd(c, 0x108100);
    uint64_t lim = VRAM_USABLE;
    if (gsm > (256ULL << 20) && gsm <= VRAM_SIZE) {
      uint64_t safe = (gsm - (192ULL << 20)) & ~((2ULL << 20) - 1ULL);
      if (safe < lim) lim = safe;
    }
    c->vram_usable = lim;
    fprintf(stderr, "b70_native: dss=%d eus=%d max_threads=%d fast_submit=%d (g0=%#x g1=%#x g2=%#x eu=%#x gsm=%#llx usable=%.2f GiB)\n",
            c->dss, c->eus_per_dss, c->max_threads, c->fast_submit, g0, g1, g2, eu_mask,
            (unsigned long long)gsm, c->vram_usable / (1024.0 * 1024.0 * 1024.0));
  }

  c->pt_root = pt_alloc_table(c, 4, 0);

  c->ctx_vram     = vram_alloc(c, 0x8000, PAGE);
  c->hwsp_vram    = vram_alloc(c, PAGE, PAGE);
  c->fence_vram   = vram_alloc(c, PAGE, PAGE);
  c->h2d_sem_vram = vram_alloc(c, PAGE, PAGE);
  uint8_t *z = (uint8_t *)calloc(1, 0x8000);
  b70_vwrite(c, c->ctx_vram, z, 0x8000);
  b70_vwrite(c, c->hwsp_vram, z, PAGE);
  b70_vwrite(c, c->fence_vram, z, PAGE);
  b70_vwrite(c, c->h2d_sem_vram, z, PAGE);
  free(z);
  c->ctx_ggtt     = ggtt_map(c, c->ctx_vram, 0x8000, 3);
  c->hwsp_ggtt    = ggtt_map(c, c->hwsp_vram, PAGE, 3);
  c->fence_ggtt   = ggtt_map(c, c->fence_vram, PAGE, 3);
  c->h2d_sem_ggtt = ggtt_map(c, c->h2d_sem_vram, PAGE, 3);
  // Also map fence & semaphore pages into PPGTT (UC) so non-privileged PPGTT batches can wait/signal across CCS0 <-> BCS0!
  c->fence_va     = c->va_high; c->va_high += PAGE; vm_map_4k(c, c->fence_va, c->fence_vram, PAGE, 0, 0);
  c->h2d_sem_va   = c->va_high; c->va_high += PAGE; vm_map_4k(c, c->h2d_sem_va, c->h2d_sem_vram, PAGE, 0, 0);
  init_ctx_regs_template(c);

  // Write static LRC template, ring skeleton, WA page, and HWSP register ONCE!
  uint32_t wa = 0x05000000u;
  b70_vwrite(c, c->ctx_vram + 0x7000, &wa, 4);
  if (c->ring_fifo) c->regs_template[0x07] = 0; // initial TAIL=0 for persistent FIFO ring!
  b70_vwrite(c, c->ctx_vram + 0x5000, c->regs_template, sizeof(c->regs_template));
  if (c->ring_fifo) {
    // Pre-fill all 512 x 32B (16 KiB) ring slots with MI_BATCH_BUFFER_START + MI_STORE_DATA_IMM(fence) template!
    uint32_t *ring_all = (uint32_t *)calloc(512 * 8, 4);
    for (int s = 0; s < 512; ++s) {
      uint32_t *e = ring_all + s * 8;
      e[0] = 0x18800101u; // MI_BATCH_BUFFER_START (PPGTT, 2nd level)
      e[1] = 0u;          // bb_lo (patched on submit)
      e[2] = 0u;          // bb_hi (patched on change)
      e[3] = 0x10400002u; // MI_STORE_DATA_IMM (GGTT)
      e[4] = (uint32_t)c->fence_ggtt;
      e[5] = 0u;
      e[6] = 0u;          // seq (patched on submit)
      e[7] = 0u;          // MI_NOOP
      c->slot_bb_hi[s] = 0u;
    }
    b70_vwrite(c, c->ctx_vram, ring_all, 0x4000);
    free(ring_all);
  } else {
    uint32_t ring_init[11] = {
      0x04000001u, 0x18800101u, 0u, 0u, 0u,
      0x10400002u, (uint32_t)c->fence_ggtt, 0u, 0u, 0u, 0u
    };
    b70_vwrite(c, c->ctx_vram, ring_init, sizeof(ring_init));
  }
  mmio_wr(c, CCS0 + 0x80, (uint32_t)c->hwsp_ggtt);
  (void)mmio_rd(c, CCS0 + 0x80);

  // Dynamic batch & indirect buffers (24 slots x 512 KiB = 12 MiB low-VA ring -> zero host stalls!)
  for (int i = 0; i < NUM_BB_SLOTS; ++i) {
    uint64_t sz = (IND_MAX_B + BB_MAX_DW * 4 + 128 + PAGE - 1) & ~(PAGE - 1);
    uint64_t va = c->va_low; c->va_low += sz;
    uint64_t vr = vram_alloc(c, sz, PAGE);
    vm_map_4k(c, va, vr, sz, 0, 0);
    c->ind_buf[i] = (B70Buf){va, vr, sz};
  }

  // Permanent arenas for Pre-Recorded VRAM batches (16 MiB BB + 16 MiB low-VA IND for chained mega-batches!)
  c->rec_bb_arena = b70_alloc(c, 16ULL << 20, 0, 1);
  c->rec_bb_off = 0;
  // Pre-seed bb_hi of all 512 ring slots to rec_bb_arena.va >> 32 so recorded batches skip bb_hi pokes forever!
  if (c->ring_fifo) {
    uint32_t rhi = (uint32_t)(c->rec_bb_arena.va >> 32);
    uint32_t *ring_all = (uint32_t *)calloc(512 * 8, 4);
    for (int s = 0; s < 512; ++s) {
      uint32_t *e = ring_all + s * 8;
      e[0] = 0x18800101u;
      e[2] = rhi;
      e[3] = 0x10400002u;
      e[4] = (uint32_t)c->fence_ggtt;
      c->slot_bb_hi[s] = rhi;
    }
    b70_vwrite(c, c->ctx_vram, ring_all, 0x4000);
    free(ring_all);
  }
  {
    uint64_t sz = 16ULL << 20;
    uint64_t va = c->va_low; c->va_low += sz;
    uint64_t vr = vram_alloc(c, sz, PAGE);
    vm_map_4k(c, va, vr, sz, 0, 0);
    c->rec_ind_arena = (B70Buf){va, vr, sz};
    c->rec_ind_off = 0;
  }

  // Map FULL 512 KiB ASM2464 SRAM (slots 0..31) + Completion Queue Doorbell page (0x822000) as sysmem UC!
  vm_map_4k(c, SRAM_VA_0, SRAM_PHYS_0, SRAM_HALF, 1, 0);
  vm_map_4k(c, SRAM_VA_1, SRAM_PHYS_1, SRAM_HALF, 1, 0);
  vm_map_4k(c, CQ_VA_PAGE, CQ_PHYS_PAGE, PAGE, 1, 0);

  // Xe2 Battlemage BCS0 (0x22000) Blitter Copy Engine init (default ON; disable via B70_BCS_ENABLE=0)
  {
    const char *benv = getenv("B70_BCS_ENABLE");
    if (!benv || atoi(benv) != 0) {
      mmio_wr(c, BCS0 + 0x29C, 0x00080008u); // Execlist enable on BCS0
      c->bcs_ctx_vram   = vram_alloc(c, 0x8000, PAGE);
      c->bcs_hwsp_vram  = vram_alloc(c, PAGE, PAGE);
      c->bcs_fence_vram = vram_alloc(c, PAGE, PAGE);
      uint8_t *zb = (uint8_t *)calloc(1, 0x8000);
      b70_vwrite(c, c->bcs_ctx_vram, zb, 0x8000);
      b70_vwrite(c, c->bcs_hwsp_vram, zb, PAGE);
      b70_vwrite(c, c->bcs_fence_vram, zb, PAGE);
      free(zb);
      c->bcs_ctx_ggtt   = ggtt_map(c, c->bcs_ctx_vram, 0x8000, 3);
      c->bcs_hwsp_ggtt  = ggtt_map(c, c->bcs_hwsp_vram, PAGE, 3);
      c->bcs_fence_ggtt = ggtt_map(c, c->bcs_fence_vram, PAGE, 3);
      c->bcs_fence_va   = c->va_high; c->va_high += PAGE; vm_map_4k(c, c->bcs_fence_va, c->bcs_fence_vram, PAGE, 0, 0);

      // Build xe2_bcs_offsets LRC context image (identical XE2_CTX_COMMON + BCS_SWCTRL/BLIT_CCTL)
      uint32_t br[256];
      memset(br, 0, sizeof(br));
      static const uint32_t o1[15] = {0x244,0x34,0x30,0x38,0x3C,0x168,0x140,0x110,0x1C0,0x1C4,0x1C8,0x180,0x2B4,0x120,0x124};
      static const uint32_t o2[9]  = {0x3A8,0x3AC,0x108,0x284,0x280,0x27C,0x278,0x274,0x270};
      br[0x01] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 15 - 1);
      for (int k = 0; k < 15; ++k) br[0x01 + 1 + 2 * k] = (uint32_t)(BCS0 + o1[k]);
      br[0x21] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 9 - 1);
      for (int k = 0; k < 9; ++k)  br[0x21 + 1 + 2 * k] = (uint32_t)(BCS0 + o2[k]);
      uint64_t root = c->pt_root | 1ULL | 2ULL | PPGTT_UC;
      br[0x03] = 0x00090009u;
      br[0x05] = 0u;
      br[0x07] = 0u; // persistent FIFO ring starts at TAIL=0
      br[0x09] = (uint32_t)c->bcs_ctx_ggtt;
      br[0x0B] = 0x3001u;
      br[0x2F] = 1u;
      br[0x31] = (uint32_t)(root >> 32);
      br[0x33] = (uint32_t)(root & 0xFFFFFFFFULL);
      // xe2_bcs_offsets: NOP(13) at 0x34..0x40, LRI(2, POSTED) at 0x41 -> BCS_SWCTRL(0x200), BLIT_CCTL(0x204)
      br[0x41] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 2 - 1);
      br[0x42] = (uint32_t)(BCS0 + 0x200); br[0x43] = 0u;
      br[0x44] = (uint32_t)(BCS0 + 0x204); br[0x45] = 0u;
      br[0x46] = 0x05000001u; // MI_BATCH_BUFFER_END
      uint32_t bwa = 0x05000000u;
      b70_vwrite(c, c->bcs_ctx_vram + 0x7000, &bwa, 4);
      b70_vwrite(c, c->bcs_ctx_vram + 0x5000, br, sizeof(br));

      // Pre-fill 512 x 32B BCS0 ring slots: MI_BATCH_BUFFER_START + MI_FLUSH_DW(bcs_fence_ggtt) + MI_NOOP
      uint32_t *bring = (uint32_t *)calloc(512 * 8, 4);
      for (int s = 0; s < 512; ++s) {
        uint32_t *e = bring + s * 8;
        e[0] = 0x18800101u; // MI_BATCH_BUFFER_START (PPGTT)
        e[3] = (0x26u << 23) | (1u << 14) | 2u; // MI_FLUSH_DW | OP_STOREDW | len(4-2)
        e[4] = (uint32_t)c->bcs_fence_ggtt | (1u << 2); // MI_FLUSH_DW_USE_GTT
        c->bcs_slot_bb_lo[s] = 0u;
        c->bcs_slot_bb_hi[s] = 0u;
      }
      b70_vwrite(c, c->bcs_ctx_vram, bring, 0x4000);
      free(bring);

      mmio_wr(c, BCS0 + 0x80, (uint32_t)c->bcs_hwsp_ggtt);
      (void)mmio_rd(c, BCS0 + 0x80);

      // Pre-record 2 permanent MEM_COPY batches (one per 256 KiB SRAM half) + 2 x 64 KiB mega-batch buffers
      for (int b = 0; b < 2; ++b) {
        c->bcs_h2d_bb[b] = b70_alloc(c, PAGE, 0, 0);
        uint64_t sram_va = (b == 0) ? SRAM_VA_0 : SRAM_VA_1;
        uint32_t dw[12];
        memset(dw, 0, sizeof(dw));
        dw[0]  = (2u << 29) | (0x5au << 22) | (1u << 19) | 8u; // MEM_COPY_CMD | PAGE_COPY_MODE | 8
        dw[1]  = (uint32_t)(SRAM_HALF / 256u) - 1u;
        dw[5]  = (uint32_t)(sram_va & 0xFFFFFFFFULL);
        dw[6]  = (uint32_t)(sram_va >> 32);
        dw[9]  = (3u << 28) | (3u << 3); // UC MOCS src=3, dst=3
        dw[10] = (10u << 23); // MI_BATCH_BUFFER_END
        b70_vwrite(c, c->bcs_h2d_bb[b].vram, dw, sizeof(dw));
        c->bcs_h2d_last_dst_hi[b] = 0xFFFFFFFFu;
        c->bcs_h2d_last_w[b] = dw[1];
        c->bcs_mega_bb[b] = b70_alloc(c, 65536, 0, 0);
      }
      // Pre-record 2 permanent D2H MEM_COPY batches (src_va -> SRAM_VA_0 + MI_FLUSH_DW + CQ_DOORBELL):
      //   bcs_d2h_bb[0]: direct (no wait)
      //   bcs_d2h_bb[1]: prepends 5-DW MI_SEMAPHORE_WAIT on CCS0 fence_va >= wait_ccs_seq!
      for (int b = 0; b < 2; ++b) {
        c->bcs_d2h_bb[b] = b70_alloc(c, PAGE, 0, 0);
        uint32_t dw[28];
        memset(dw, 0, sizeof(dw));
        uint32_t n = 0;
        if (b == 1) {
          dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u; // MI_SEMAPHORE_WAIT PPGTT POLL >=
          dw[n++] = 0u; // patched per call: wait_ccs_seq (dw[1])
          dw[n++] = (uint32_t)(c->fence_va & 0xFFFFFFFFULL);
          dw[n++] = (uint32_t)(c->fence_va >> 32);
          dw[n++] = 0u;
        }
        // MEM_COPY_CMD (PAGE_COPY_MODE = 256B units): src_va (L3 WB MOCS=2) -> SRAM_VA_0 (UC MOCS=3)
        dw[n++] = (2u << 29) | (0x5au << 22) | (1u << 19) | 8u;
        dw[n++] = (uint32_t)(SRAM_FULL / 256u) - 1u; // patched: width_m1 (b==0 ? dw[1] : dw[6])
        dw[n++] = 0u; dw[n++] = 0u; dw[n++] = 0u;
        dw[n++] = 0u; // patched: src_lo (b==0 ? dw[5] : dw[10])
        dw[n++] = 0u; // patched: src_hi (b==0 ? dw[6] : dw[11])
        dw[n++] = (uint32_t)(SRAM_VA_0 & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(SRAM_VA_0 >> 32);
        dw[n++] = (3u << 28) | (2u << 3); // dst=3 (UC SRAM), src=2 (L3 WB coherent with CCS0!)
        // MI_FLUSH_DW (flush MEM_COPY to Chestnut SRAM before ringing CQ_DOORBELL!)
        uint64_t flush_va = c->h2d_sem_va + 32ULL; // 8-byte aligned PPGTT UC scratch
        dw[n++] = (0x26u << 23) | (1u << 14) | 2u;
        dw[n++] = (uint32_t)(flush_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(flush_va >> 32);
        dw[n++] = 0u;
        // MI_STORE_DATA_IMM (PPGTT, 4B aligned): ring Chestnut CQ_DOORBELL_VA!
        dw[n++] = (0x20u << 23) | 2u;
        dw[n++] = (uint32_t)(CQ_DOORBELL_VA & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(CQ_DOORBELL_VA >> 32);
        dw[n++] = 0u;
        dw[n++] = (10u << 23); // MI_BATCH_BUFFER_END
        if (n & 1u) dw[n++] = 0u;
        b70_vwrite(c, c->bcs_d2h_bb[b].vram, dw, (size_t)n * 4ULL);
        c->bcs_d2h_last_src_hi[b] = 0xFFFFFFFFu;
        c->bcs_d2h_last_w[b] = (uint32_t)(SRAM_FULL / 256u) - 1u;
      }
      c->has_bcs = 1;
      fprintf(stderr, "b70_native: BCS0 (0x22000) initialized (mode=%#x ctx_ggtt=%#llx fence_ggtt=%#llx)\n",
              mmio_rd(c, BCS0 + 0x29C), (unsigned long long)c->bcs_ctx_ggtt, (unsigned long long)c->bcs_fence_ggtt);
    }
  }

  // Set stock GT operating frequency via RPNSWREQ (clamped safely to hardware RPn..RP0 from MTL_RP_CAP 0x138000!)
  // Default: 2400 MHz (or B70_CLK_MHZ env var; 0 = keep boot RPn 400 MHz). Restored to RPn in b70_close()!
  {
    uint32_t rp_cap = mmio_rd(c, 0x138000);
    uint32_t rp0 = rp_cap & 0xFFu;
    uint32_t rpn = (rp_cap >> 16) & 0xFFu;
    const char *cenv = getenv("B70_CLK_MHZ");
    int req_mhz = cenv ? atoi(cenv) : 2800;
    if (req_mhz > 0 && rp0 >= rpn && rp0 <= 200u) {
      uint32_t ratio = (uint32_t)((req_mhz * 3 + 25) / 50); // 16.667 MHz steps
      if (ratio > rp0) ratio = rp0;
      if (ratio < rpn) ratio = rpn;
      mmio_wr(c, 0x00A008, ratio << 23);
      usleep(20000);
      uint32_t ps = mmio_rd(c, 0x1381B4);
      uint32_t cagf = (ps >> 11) & 0x1FFu;
      fprintf(stderr, "b70_native: GT clock = %.0f MHz (req=%d MHz, RPn=%.0f..RP0=%.0f MHz, V=%.0f mV)\n",
              cagf * 50.0 / 3.0, req_mhz, rpn * 50.0 / 3.0, rp0 * 50.0 / 3.0, (ps & 0x7FFu) * 2.5);
    }
  }
  return c;
}

void b70_close(B70Ctx *c) {
  if (!c) return;
  if (c->uh) {
    // Return B70 cleanly to idle RPn (400 MHz) on close!
    mmio_wr(c, 0x00A008, 24u << 23);
    p_close(c->uh);
  }
  if (c->uctx) p_exit(c->uctx);
  free(c->pt_ht);
  free(c->bulk_stage);
  if (c->dl) dlclose(c->dl);
  free(c);
}

void b70_info(B70Ctx *c, int *dss, int *eus_per_dss, int *max_threads, uint64_t *vram_used, uint64_t *vram_usable) {
  if (dss) *dss = c->dss;
  if (eus_per_dss) *eus_per_dss = c->eus_per_dss;
  if (max_threads) *max_threads = c->max_threads;
  if (vram_used) *vram_used = c->vram_next;
  if (vram_usable) *vram_usable = c->vram_usable ? c->vram_usable : VRAM_USABLE;
}

B70Buf b70_alloc(B70Ctx *c, uint64_t size, int cached, int large) {
  if (large) {
    const uint64_t A = 2ULL << 20;
    size = (size + A - 1) & ~(A - 1);
    uint64_t va = (c->va_high + A - 1) & ~(A - 1);
    c->va_high = va + size;
    uint64_t vram = vram_alloc(c, size, A);
    vm_map_2m(c, va, vram, size, cached);
    return (B70Buf){va, vram, size};
  }
  size = (size + PAGE - 1) & ~(PAGE - 1);
  uint64_t va = c->va_high;
  c->va_high += size;
  uint64_t vram = vram_alloc(c, size, PAGE);
  vm_map_4k(c, va, vram, size, 0, cached);
  return (B70Buf){va, vram, size};
}

int b70_register_kernel(B70Ctx *c, B70Kernel *k, const void *isa_bytes, size_t isa_len) {
  // Always include a +4 KiB zeroed guard page after ISA so Xe2 instruction prefetch never hits an unmapped page!
  B70Buf b = b70_alloc(c, isa_len + PAGE, 1, 0);
  uint8_t *tmp = (uint8_t *)calloc(1, b.size);
  memcpy(tmp, isa_bytes, isa_len);
  int rc = b70_vwrite(c, b.vram, tmp, b.size);
  free(tmp);
  k->isa_va = b.va;
  return rc;
}

void b70_set_copy_kernel(B70Ctx *c, const B70Kernel *copy_k) {
  c->copy_k = *copy_k;
  c->has_copy_k = 1;
  // Pre-record 2 permanent copy_u4 batches (one per 256 KiB SRAM half) and record exact VRAM offsets of dst_va, n_u4, gx!
  for (int b = 0; b < 2; ++b) {
    uint64_t sram_va = (b == 0) ? SRAM_VA_0 : SRAM_VA_1;
    uint32_t nu4 = (uint32_t)(SRAM_HALF / 16ULL);
    uint64_t args[3] = {sram_va, 0ULL, (uint64_t)nu4};
    b70_batch_begin_record(c);
    uint64_t bb_base_vram = c->rec_bb_arena.vram + ((c->rec_bb_off + 63ULL) & ~63ULL);
    uint64_t ind_base_vram = c->rec_ind_arena.vram + c->rec_ind_start;
    b70_batch_dispatch(c, &c->copy_k, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, args, 3, 0);
    // Walker starts right after PIPE_CONTROL(6) + SBA(22) + PIPE_CONTROL(6) + CFE_STATE(6) = dword 40!
    uint32_t w_dw = 40;
    // ThreadGroupIDXDimension is at B + 192 = bit 224 = dword 7 of walker!
    c->h2d_gx_vram[b] = bb_base_vram + (uint64_t)(w_dw + 7) * 4ULL;
    // Find exact byte offset of arg1 (dst_va) and arg2 (n_u4) in inline data (walker dword 32..39) or indirect data!
    for (int i = 0; i < copy_k->n_payload; ++i) {
      const B70PayloadArg *a = &copy_k->payload[i];
      if (a->arg_type == 5 || a->arg_type == 6) {
        uint64_t vram_loc = (a->offset < copy_k->inline_size)
            ? (bb_base_vram + (uint64_t)(w_dw + 32) * 4ULL + a->offset)
            : (ind_base_vram + (a->offset - copy_k->inline_size));
        if (a->arg_index == 1) c->h2d_dst_vram[b] = vram_loc;
        if (a->arg_index == 2) c->h2d_nu4_vram[b] = vram_loc;
      }
    }
    c->h2d_rec[b] = b70_batch_end_record(c, 0);
    c->h2d_last_nu4[b] = nu4;
    c->h2d_last_dst_hi[b] = 0xFFFFFFFFu;
  }
  // Pre-record 1 permanent 256 KiB D2H copy_u4 batch (src_va -> SRAM_VA_0 + CQ_DOORBELL!)
  {
    uint32_t nu4 = (uint32_t)(SRAM_HALF / 16ULL);
    uint64_t args[3] = {0ULL, SRAM_VA_0, (uint64_t)nu4};
    b70_batch_begin_record(c);
    uint64_t bb_base_vram = c->rec_bb_arena.vram + ((c->rec_bb_off + 63ULL) & ~63ULL);
    uint64_t ind_base_vram = c->rec_ind_arena.vram + c->rec_ind_start;
    b70_batch_dispatch(c, &c->copy_k, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, args, 3, 0);
    uint32_t w_dw = 40;
    c->d2h_gx_vram = bb_base_vram + (uint64_t)(w_dw + 7) * 4ULL;
    for (int i = 0; i < copy_k->n_payload; ++i) {
      const B70PayloadArg *a = &copy_k->payload[i];
      if (a->arg_type == 5 || a->arg_type == 6) {
        uint64_t vram_loc = (a->offset < copy_k->inline_size)
            ? (bb_base_vram + (uint64_t)(w_dw + 32) * 4ULL + a->offset)
            : (ind_base_vram + (a->offset - copy_k->inline_size));
        if (a->arg_index == 0) c->d2h_src_vram = vram_loc;
        if (a->arg_index == 2) c->d2h_nu4_vram = vram_loc;
      }
    }
    c->d2h_rec = b70_batch_end_record(c, 1);
    c->d2h_last_nu4 = nu4;
    c->d2h_last_src_hi = 0xFFFFFFFFu;
  }
}

void b70_batch_begin(B70Ctx *c) {
  c->recording = 0;
  c->bb_len = 0;
  c->ind_len = 0;
  c->batch_walkers = 0;
  c->last_isa_va = 0;
  c->cur_bb_log[0] = '\0';
}

void b70_batch_begin_record(B70Ctx *c) {
  c->recording = 1;
  c->rec_ind_start = (c->rec_ind_off + 63ULL) & ~63ULL;
  c->bb_len = 0;
  c->ind_len = 0;
  c->batch_walkers = 0;
  c->last_isa_va = 0;
}

int b70_batch_dispatch(B70Ctx *c, const B70Kernel *k,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t lx, uint32_t ly, uint32_t lz,
                       const uint64_t *args, int n_args, int need_flush_after)
{
  (void)n_args;
  uint8_t ct[256];
  memset(ct, 0, k->ct_size);
  uint32_t groups[3] = {gx, gy, gz};
  uint32_t local[3]  = {lx, ly, lz};
  uint32_t gsize[3]  = {gx * lx, gy * ly, gz * lz};
  uint32_t wdim = (gsize[2] > 1) ? 3u : ((gsize[1] > 1) ? 2u : 1u);

  for (int i = 0; i < k->n_payload; ++i) {
    const B70PayloadArg *a = &k->payload[i];
    if (a->arg_type == 0)      memset(ct + a->offset, 0, a->size);
    else if (a->arg_type == 1) memcpy(ct + a->offset, local, a->size);
    else if (a->arg_type == 2) memcpy(ct + a->offset, groups, a->size);
    else if (a->arg_type == 3) memcpy(ct + a->offset, gsize, a->size);
    else if (a->arg_type == 4) memcpy(ct + a->offset, &wdim, a->size);
    else if (a->arg_type == 7) memcpy(ct + a->offset, &k->const_va, a->size);
    else {
      uint64_t v = args[a->arg_index];
      memcpy(ct + a->offset, &v, a->size);
    }
  }

  uint32_t inline_sz = k->inline_size;
  uint8_t inline_b[32];
  memset(inline_b, 0, 32);
  if (inline_sz && k->ct_size) {
    uint32_t cp = k->ct_size < inline_sz ? k->ct_size : inline_sz;
    if (cp > 32) cp = 32;
    memcpy(inline_b, ct, cp);
  }
  uint32_t items = lx * ly * lz;
  uint32_t ind_bytes = (k->ct_size > inline_sz) ? ((k->ct_size - inline_sz + 31u) & ~31u) : 0u;
  // ESIMD (simd==1) prologue loads align32(ct_size) cross-thread at ind_va+0 AND items*64B per-thread packed_local_ids at ind_va+esimd_ct_pad!
  uint32_t esimd_ct_pad = 0;
  if (k->simd == 1) {
    esimd_ct_pad = (ind_bytes + 31u) & ~31u;
    ind_bytes = esimd_ct_pad + items * 64u;
  }
  uint64_t ind_va = 0;
  c->last_ind_off = 0;
  if (ind_bytes) {
    uint32_t ind_off = (c->ind_len + 63u) & ~63u;
    if (ind_off + ind_bytes > IND_MAX_B) return -1;
    c->last_ind_off = ind_off;
    memset(c->ind_data + c->ind_len, 0, ind_off - c->ind_len + ind_bytes);
    memcpy(c->ind_data + ind_off, ct + inline_sz, k->ct_size - inline_sz);
    if (k->simd == 1) {
      for (uint32_t tz = 0, ti = 0; tz < lz; ++tz) {
        for (uint32_t ty = 0; ty < ly; ++ty) {
          for (uint32_t tx = 0; tx < lx; ++tx, ++ti) {
            uint16_t lid[3] = {(uint16_t)tx, (uint16_t)ty, (uint16_t)tz};
            memcpy(c->ind_data + ind_off + esimd_ct_pad + ti * 64u, lid, 6);
          }
        }
      }
    }
    uint64_t base_va = c->recording ? (c->rec_ind_arena.va + c->rec_ind_start) : c->ind_buf[c->bb_slot].va;
    ind_va = base_va + ind_off;
    c->ind_len = ind_off + ind_bytes;
  }

  if (!c->recording) {
    size_t cl = strlen(c->cur_bb_log);
    if (cl < sizeof(c->cur_bb_log) - 32) {
      snprintf(c->cur_bb_log + cl, sizeof(c->cur_bb_log) - cl, "%s%s(%u)", cl ? "," : "", k->name, gx);
    }
  }
  const uint32_t mocs = 2u;
  const uint32_t l1   = 2u;
  if (c->batch_walkers == 0) {
    emit_pipe_control(c, 1, 0, 0);
    emit_sba(c, k->isa_va, 1, mocs, l1);
    emit_pipe_control(c, 1, 1, 0);
    emit_cfe_state(c);
    c->last_isa_va = k->isa_va;
  } else if (k->isa_va != c->last_isa_va) {
    emit_sba(c, k->isa_va, 0, mocs, l1);
    c->last_isa_va = k->isa_va;
  }

  uint32_t simd_eff = (k->simd == 1) ? 16u : k->simd;
  uint32_t nthreads = (k->simd == 1) ? items : ((items + k->simd - 1) / k->simd);
  uint32_t rem = items % simd_eff;
  uint32_t mask = (k->simd == 1) ? 0xFFFFFFFFu : ((rem == 0) ? (k->simd == 32 ? 0xFFFFFFFFu : ((1u << k->simd) - 1u)) : ((1u << rem) - 1u));
  uint32_t hw_ids = k->local_channels > 0 ? 1u : 0u;
  uint32_t simd_enc = (k->simd == 16) ? 1u : 2u; // SIMD32 (2) for SIMD32 AND ESIMD (simd==1)!

  uint32_t *dw = &c->bb_dw[c->bb_len];
  c->last_walker_dw = c->bb_len;
  memset(dw, 0, 40 * 4);
  put_bits(dw, 0, 7, 38);
  static int systolic_all = -1;
  if (systolic_all < 0) {
    const char *se = getenv("B70_SYSTOLIC_ALL");
    systolic_all = (se && se[0] == '0') ? 0 : 1;
  }
  if (k->simd == 1 && (strstr(k->name, "Dpas") != NULL || strstr(k->name, "dpas") != NULL || strstr(k->name, "gr_up") != NULL ||
                       (systolic_all && (strstr(k->name, "Gemm") != NULL || strstr(k->name, "MhcBf16PreMixSq") != NULL ||
                                         strstr(k->name, "MoeK3GuMB") != NULL || strstr(k->name, "MoeK3DownMB") != NULL ||
                                         strstr(k->name, "MoeK3GuGrp") != NULL || strstr(k->name, "MoeK3DownGrp") != NULL ||
                                         strstr(k->name, "MoeQ") != NULL))))
    put_bits(dw, 14, 14, 1u); // SystolicModeEnable = 1 for ALL Xe2 XMX DPAS kernels!
  put_bits(dw, 18, 23, 2);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 2);
  put_bits(dw, 29, 31, 3);
  const int B = 32;
  put_bits(dw, B + 32, B + 48, ind_bytes);
  if (ind_bytes) put_bits(dw, B + 70, B + 95, ind_va >> 6);
  put_bits(dw, B + 113, B + 114, simd_enc);
  put_bits(dw, B + 121, B + 121, (inline_sz && k->ct_size) ? 1u : 0u);
  put_bits(dw, B + 122, B + 124, (1u << k->local_channels) - 1u);
  put_bits(dw, B + 125, B + 125, hw_ids);
  put_bits(dw, B + 126, B + 127, simd_enc);
  put_bits(dw, B + 128, B + 159, mask);
  if (hw_ids) {
    put_bits(dw, B + 160, B + 169, lx - 1);
    put_bits(dw, B + 170, B + 179, ly - 1);
    put_bits(dw, B + 180, B + 189, lz - 1);
  }
  put_bits(dw, B + 192, B + 223, gx);
  put_bits(dw, B + 224, B + 255, gy);
  put_bits(dw, B + 256, B + 287, gz);
  const int IDD = B + 576;
  if (hw_ids) put_bits(dw, IDD + 6, IDD + 31, k->skip >> 6);
  if (k->simd == 1) put_bits(dw, IDD + 82, IDD + 82, 1u); // SingleProgramFlow = 1 for ESIMD!
  put_bits(dw, IDD + 160, IDD + 169, nthreads);
  for (int j = 0; j < 8; ++j) {
    uint32_t w; memcpy(&w, inline_b + j * 4, 4);
    dw[(B + 992) / 32 + j] = w;
  }
  c->bb_len += 40;
  c->batch_walkers++;
  if (need_flush_after) emit_pipe_control(c, 1, 0, 1);
  return 0;
}

uint64_t b70_batch_last_arg_vram(B70Ctx *c, const B70Kernel *k, int arg_index) {
  if (!c || !k || !c->recording) return 0ULL;
  uint64_t bb_base_vram  = c->rec_bb_arena.vram + ((c->rec_bb_off + 63ULL) & ~63ULL);
  uint64_t ind_base_vram = c->rec_ind_arena.vram + c->rec_ind_start + (uint64_t)c->last_ind_off;
  for (int i = 0; i < k->n_payload; ++i) {
    const B70PayloadArg *a = &k->payload[i];
    if ((a->arg_type == 5 || a->arg_type == 6) && a->arg_index == arg_index) {
      return (a->offset < k->inline_size)
          ? (bb_base_vram + (uint64_t)(c->last_walker_dw + 32u) * 4ULL + (uint64_t)a->offset)
          : (ind_base_vram + (uint64_t)(a->offset - k->inline_size));
    }
  }
  return 0ULL;
}

B70Recorded b70_batch_end_record(B70Ctx *c, int ring_cq_for_d2h) {
  B70Recorded res;
  memset(&res, 0, sizeof(res));
  emit_pipe_control(c, 1, 0, 1);
  if (ring_cq_for_d2h) {
    emit_mi_store_imm_ppgtt(c, CQ_DOORBELL_VA, 0u);
  }
  emit_bb_end(c);
  uint64_t bb_off = (c->rec_bb_off + 63ULL) & ~63ULL;
  uint64_t bb_bytes = (uint64_t)c->bb_len * 4ULL;
  if (bb_off + bb_bytes > c->rec_bb_arena.size || c->rec_ind_start + c->ind_len > c->rec_ind_arena.size) {
    fprintf(stderr, "b70_native: rec arena overflow!\n");
    return res;
  }
  if (c->ind_len) {
    b70_vwrite(c, c->rec_ind_arena.vram + c->rec_ind_start, c->ind_data, c->ind_len);
    c->rec_ind_off = c->rec_ind_start + c->ind_len;
  }
  b70_vwrite(c, c->rec_bb_arena.vram + bb_off, c->bb_dw, bb_bytes);
  c->rec_bb_off = bb_off + bb_bytes;
  c->recording = 0;
  res.bb_va   = c->rec_bb_arena.va + bb_off;
  res.bb_len  = c->bb_len;
  res.ind_len = c->ind_len;
  return res;
}

// Core low-level CCS0 execlist submit for a batch buffer already in VRAM at `bb_va`.
// Optional: arm_d2h_sectors > 0 arms 0xF2|0x8000 bulk IN BEFORE submitting the batch!
static int submit_bb_va_internal(B70Ctx *c, uint64_t bb_va, int arm_d2h_sectors, int arm_d2h_slots) {
  c->seq++;

  if (c->ring_fifo) {
    // PERSISTENT 16 KiB CCS0 LITE-RESTORE FIFO RING:
    //   - Constant ctx_id=1 -> Intel Xe2 Hardware Lite-Restore appends directly behind active batches in FIFO order!
    //   - ZERO LRC HEAD reset, ZERO Batch B -> Batch A fence wait needed!
    //   - Only 6 pokes (bb_lo, seq, LRC TAIL, ELSP lo/hi/load) — bb_hi pre-seeded!
    uint32_t slot = (c->ring_tail >> 5) & 511u;
    uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
    uint32_t bb_hi = (uint32_t)(bb_va >> 32);
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
    u_begin(c);
    int rc = 0;
    if (arm_d2h_sectors > 0) {
      rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
    }
    uint32_t bb_lo = (uint32_t)(bb_va & 0xFFFFFFFFULL);
    if (!rc && bb_lo != c->slot_bb_lo[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
      c->slot_bb_lo[slot] = bb_lo;
    }
    if (!rc && bb_hi != c->slot_bb_hi[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
      c->slot_bb_hi[slot] = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    c->ring_tail = next_tail;
    return u_finish(c, rc, 6000);
  }

  c->ctx_id++;
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);

  if (!c->fast_submit) {
    uint32_t ring[11] = {
      0x04000001u, 0x18800101u,
      (uint32_t)(bb_va & 0xFFFFFFFFULL), (uint32_t)(bb_va >> 32), 0u,
      0x10400002u, (uint32_t)c->fence_ggtt, 0u, c->seq, 0u, 0u
    };
    b70_vwrite(c, c->ctx_vram + 0x5000, c->regs_template, sizeof(c->regs_template));
    b70_vwrite(c, c->ctx_vram, ring, sizeof(ring));
    u_begin(c);
    int rc = 0;
    if (arm_d2h_sectors > 0) {
      rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
    }
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    return u_finish(c, rc, 6000);
  }

  // FAST PATH: ONE SINGLE ASYNC LIBUSB BATCH (~0.18 ms!!):
  //   - Optional 0xF2|0x8000 IN arm (must precede GPU submit!)
  //   - 3 pokes to ring (bb_lo, bb_hi, seq)
  //   - 2 pokes to LRC (HEAD=0 at +0x05*4, TAIL=44 at +0x07*4)
  //   - 3 pokes to ELSP (0x510, 0x514, 0x550)
  //   Total: 8-9 control transfers pipelined in ONE async USB round!
  u_begin(c);
  int rc = 0;
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);
  if (arm_d2h_sectors > 0) {
    rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
  if (!rc && bb_hi != c->last_bb_hi) {
    rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
    c->last_bb_hi = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  return u_finish(c, rc, 6000);
}

int b70_submit_recorded_async(B70Ctx *c, const B70Recorded *rec) {
  return submit_bb_va_internal(c, rec->bb_va, 0, 0);
}

int b70_submit_recorded_patched_async(B70Ctx *c, B70Recorded *rec, const uint32_t *vals, int n_vals) {
  if (!rec || !rec->bb_va) return -1;
  if (!c->ring_fifo || n_vals <= 0 || !vals || !rec->patch_vram) {
    if (vals && n_vals > 0 && rec->patch_vram) {
      if (b70_vwrite(c, rec->patch_vram, vals, (size_t)n_vals * 4ULL) != 0) return -1;
    }
    return submit_bb_va_internal(c, rec->bb_va, 0, 0);
  }
  if (n_vals > 8) n_vals = 8;
  c->seq++;
  uint32_t slot = (c->ring_tail >> 5) & 511u;
  uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
  uint32_t bb_lo = (uint32_t)(rec->bb_va & 0xFFFFFFFFULL);
  uint32_t bb_hi = (uint32_t)(rec->bb_va >> 32);
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
  u_begin(c);
  int rc = 0;
  for (int i = 0; i < n_vals && !rc; ++i) {
    if (!rec->patch_valid || rec->last_patch[i] != vals[i]) {
      rc = u_poke(c, BAR2 + rec->patch_vram + (uint64_t)i * 4ULL, vals[i]);
      rec->last_patch[i] = vals[i];
    }
  }
  if (!rc) rec->patch_valid = 1;
  if (!rc && bb_lo != c->slot_bb_lo[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
    c->slot_bb_lo[slot] = bb_lo;
  }
  if (!rc && bb_hi != c->slot_bb_hi[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
    c->slot_bb_hi[slot] = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  c->ring_tail = next_tail;
  return u_finish(c, rc, 6000);
}

double b70_submit_recorded(B70Ctx *c, const B70Recorded *rec, double timeout_s) {
  if (submit_bb_va_internal(c, rec->bb_va, 0, 0) != 0) return -1.0;
  return b70_batch_wait(c, timeout_s);
}

static int wait_fence_seq(B70Ctx *c, uint32_t want, double timeout_s);
static int wait_bcs_seq(B70Ctx *c, uint32_t want, double timeout_s);

double b70_sram_write_and_submit_rec_d2h(B70Ctx *c, int h2d_slot, const void *h2d_buf, size_t h2d_len,
                                         const B70Recorded *rec, void *d2h_dst, size_t d2h_bytes, double timeout_s) {
  if (!c->ring_fifo) {
    if (h2d_buf && h2d_len > 0) {
      if (b70_sram_write(c, h2d_slot, h2d_buf, h2d_len) != 0) return -1.0;
    }
    return b70_submit_recorded_and_d2h(c, rec, d2h_dst, d2h_bytes, timeout_s);
  }
  if (h2d_buf && h2d_len > 0) {
    int hbank = (h2d_slot >= 16) ? 1 : 0;
    if (c->h2d_bank_seq[hbank] != 0) {
      if (wait_fence_seq(c, c->h2d_bank_seq[hbank], timeout_s) < 0) return -4.0;
      c->h2d_bank_seq[hbank] = 0;
    }
    if (c->has_bcs && c->bcs_h2d_bank_seq[hbank] != 0) {
      if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[hbank], timeout_s) < 0) return -5.0;
      c->bcs_h2d_bank_seq[hbank] = 0;
    }
  }
  size_t wire = (d2h_bytes + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  int nsec = (int)(wire / 512ULL);
  int nslots = (int)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  double t0 = now_sec();

  c->seq++;
  uint32_t slot = (c->ring_tail >> 5) & 511u;
  uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
  uint32_t bb_lo = (uint32_t)(rec->bb_va & 0xFFFFFFFFULL);
  uint32_t bb_hi = (uint32_t)(rec->bb_va >> 32);
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);

  u_begin(c);
  int rc = 0;
  if (h2d_buf && h2d_len > 0) {
    size_t hpad = (h2d_len + 511ULL) & ~511ULL;
    if (hpad == 0) hpad = 512;
    uint8_t *hsrc = (uint8_t *)h2d_buf;
    if (hpad != h2d_len) {
      memcpy(c->bulk_stage, h2d_buf, h2d_len);
      memset(c->bulk_stage + h2d_len, 0, hpad - h2d_len);
      hsrc = c->bulk_stage;
    }
    uint16_t hnsec = (uint16_t)(hpad / 512ULL);
    uint16_t hnslots = (uint16_t)((hpad + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t hidx = (uint16_t)((h2d_slot & 0xFF) | (hnslots << 8));
    rc = u_ctrl(c, 0x40, 0xF2, hnsec, hidx, NULL, 0);
    if (!rc) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x02, hsrc, (int)hpad, 5000);
    if (!rc) rc = u_drain(c, 6000);
  }
  if (!rc) rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
  if (!rc && bb_lo != c->slot_bb_lo[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
    c->slot_bb_lo[slot] = bb_lo;
  }
  if (!rc && bb_hi != c->slot_bb_hi[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
    c->slot_bb_hi[slot] = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  if (!rc) rc = u_drain(c, 6000);
  if (!rc) rc = u_bulk(c, 0x81, c->bulk_stage, (int)wire, (unsigned)(timeout_s * 1000.0));
  c->ring_tail = next_tail;
  if (u_finish(c, rc, timeout_s * 1000.0) != 0) {
    fprintf(stderr, "b70_native: fused d2h bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
            mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
    return -2.0;
  }
  memcpy(d2h_dst, c->bulk_stage, d2h_bytes);
  if (!c->skip_d2h_fence) {
    if (b70_batch_wait(c, timeout_s) < 0) return -3.0;
  } else {
    c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
    memset(c->bb_slot_seq, 0, sizeof(c->bb_slot_seq));
  }
  return (now_sec() - t0) * 1000.0;
}

int b70_sram_write_and_submit_rec_async(B70Ctx *c, int h2d_slot, const void *h2d_buf, size_t h2d_len,
                                        const B70Recorded *rec) {
  if (!c->ring_fifo) {
    if (h2d_buf && h2d_len > 0 && b70_sram_write(c, h2d_slot, h2d_buf, h2d_len) != 0) return -1;
    return submit_bb_va_internal(c, rec->bb_va, 0, 0);
  }
  int hbank = (h2d_slot >= 16) ? 1 : 0;
  if (h2d_buf && h2d_len > 0) {
    if (c->h2d_bank_seq[hbank] != 0) {
      if (wait_fence_seq(c, c->h2d_bank_seq[hbank], 15.0) < 0) return -4;
      c->h2d_bank_seq[hbank] = 0;
    }
    if (c->has_bcs && c->bcs_h2d_bank_seq[hbank] != 0) {
      if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[hbank], 15.0) < 0) return -5;
      c->bcs_h2d_bank_seq[hbank] = 0;
    }
  }
  c->seq++;
  uint32_t slot = (c->ring_tail >> 5) & 511u;
  uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
  uint32_t bb_lo = (uint32_t)(rec->bb_va & 0xFFFFFFFFULL);
  uint32_t bb_hi = (uint32_t)(rec->bb_va >> 32);
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
  u_begin(c);
  int rc = 0;
  if (h2d_buf && h2d_len > 0) {
    size_t hpad = (h2d_len + 511ULL) & ~511ULL;
    if (hpad == 0) hpad = 512;
    uint8_t *hsrc = (uint8_t *)h2d_buf;
    if (hpad != h2d_len) {
      memcpy(c->bulk_stage, h2d_buf, h2d_len);
      memset(c->bulk_stage + h2d_len, 0, hpad - h2d_len);
      hsrc = c->bulk_stage;
    }
    uint16_t hnsec = (uint16_t)(hpad / 512ULL);
    uint16_t hnslots = (uint16_t)((hpad + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t hidx = (uint16_t)((h2d_slot & 0xFF) | (hnslots << 8));
    rc = u_ctrl(c, 0x40, 0xF2, hnsec, hidx, NULL, 0);
    if (!rc) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x02, hsrc, (int)hpad, 5000);
    if (!rc) rc = u_drain(c, 6000);
  }
  if (!rc && bb_lo != c->slot_bb_lo[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
    c->slot_bb_lo[slot] = bb_lo;
  }
  if (!rc && bb_hi != c->slot_bb_hi[slot]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
    c->slot_bb_hi[slot] = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  c->ring_tail = next_tail;
  if (h2d_buf && h2d_len > 0) c->h2d_bank_seq[hbank] = c->seq;
  return u_finish(c, rc, 6000);
}

double b70_submit_recorded_and_d2h(B70Ctx *c, const B70Recorded *rec, void *d2h_dst, size_t d2h_bytes, double timeout_s) {
  if (c->ring_fifo) {
    return b70_sram_write_and_submit_rec_d2h(c, 0, NULL, 0, rec, d2h_dst, d2h_bytes, timeout_s);
  }
  size_t wire = (d2h_bytes + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  int nsec = (int)(wire / 512ULL);
  int nslots = (int)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  double t0 = now_sec();
  if (submit_bb_va_internal(c, rec->bb_va, nsec, nslots) != 0) return -1.0;
  // Bulk IN blocks until B70 writes payload to SRAM_VA_0 and rings CQ_DOORBELL_VA!
  u_begin(c);
  int rc = u_bulk(c, 0x81, c->bulk_stage, (int)wire, (unsigned)(timeout_s * 1000.0));
  if (u_finish(c, rc, timeout_s * 1000.0) != 0) {
    fprintf(stderr, "b70_native: d2h bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
            mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
    return -2.0;
  }
  memcpy(d2h_dst, c->bulk_stage, d2h_bytes);
  // CQ_DOORBELL is emitted AFTER PIPE_CONTROL(cs_stall+flush) at the very end of the batch;
  // by the time USB bulk IN completes (~50us), CCS0's 4-dword ring fence+ctx save (<3us) is already complete.
  // Because CCS0 executes strictly FIFO, ALL prior H2D copies and dynamic batches are guaranteed finished!
  if (!c->skip_d2h_fence) {
    if (b70_batch_wait(c, timeout_s) < 0) return -3.0;
  } else {
    c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
    memset(c->bb_slot_seq, 0, sizeof(c->bb_slot_seq));
  }
  return (now_sec() - t0) * 1000.0;
}

static int h2d_fast_impl(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len, int wait_end);
static int wait_fence_seq(B70Ctx *c, uint32_t want, double timeout_s);
static int wait_bcs_seq(B70Ctx *c, uint32_t want, double timeout_s);
static int queue_bcs_h2d_chunk_pokes(B70Ctx *c, int bank, uint64_t dst_va, uint32_t width_m1);

void b70_set_force_bcs_stage(B70Ctx *c, int on) {
  if (c) c->force_bcs_stage = on ? 1 : 0;
}

int b70_batch_submit_async(B70Ctx *c) {
  emit_pipe_control(c, 1, 0, 1);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return -1;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  // Use BCS0 upload for large prefill batches (>16 KiB) or whenever BCS0 wave H2D is active (zero CCS0 h2d_bank_seq stall!).
  // Small decode batches (<=16 KiB with BCS0 idle) keep zero-wait CCS0 SRAM H2D (~0.08 ms, no wait_bcs_seq poll!).
  if (c->has_bcs && c->ring_fifo && tot_bytes > 512u && tot_bytes <= SRAM_HALF &&
      !getenv("B70_NO_BCS_STAGE") &&
      (c->force_bcs_stage ||
       (c->h2d_bank_seq[0] == 0 && c->h2d_bank_seq[1] == 0 &&
        (tot_bytes > 16384u || c->bcs_h2d_bank_seq[0] != 0 || c->bcs_h2d_bank_seq[1] != 0)))) {
    uint32_t pad256 = (tot_bytes + 255u) & ~255u;
    size_t wire = (pad256 + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (wire > tot_bytes) memset(c->ind_data + tot_bytes, 0, wire - tot_bytes);
    // Sprint 18Q: Fast 3-RTT piggybacked single-chunk BCS0 stage (eliminates wait_bcs_seq USB RTT!)
    for (int b = 0; b < 2; ++b) {
      if (c->h2d_bank_seq[b] != 0) {
        if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -1;
        c->h2d_bank_seq[b] = 0;
      }
    }
    int bank = c->bcs_h2d_bank;
    if (c->bcs_h2d_bank_seq[bank] != 0) {
      if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[bank], 15.0) < 0) return -1;
      c->bcs_h2d_bank_seq[bank] = 0;
    }
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
    u_begin(c);
    int brc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
    if (!brc) brc = u_drain(c, 6000);
    if (!brc) brc = u_bulk(c, 0x02, c->ind_data, (int)wire, 5000);
    if (u_finish(c, brc, 6000) != 0) return -1;
    u_begin(c);
    brc = queue_bcs_h2d_chunk_pokes(c, bank, ind.va, (uint32_t)(pad256 / 256u) - 1u);
    uint32_t bseq = c->bcs_seq;
    int q_op = c->u_nops;
    if (!brc) brc = u_read32_q(c, BAR2 + c->bcs_fence_vram);
    if (u_finish(c, brc, 6000) != 0) return -1;
    uint32_t fval = 0;
    if (u_read32_res(c, q_op, &fval) != 0 || ((fval - bseq) & 0xFFFFFFFFu) >= 0x80000000u) {
      if (wait_bcs_seq(c, bseq, 15.0) < 0) return -1;
    }
    c->bcs_h2d_bank_seq[0] = 0;
    c->bcs_h2d_bank_seq[1] = 0;
    c->bcs_h2d_bank = bank ^ 1;
  } else if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u && tot_bytes <= SRAM_HALF) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return -1;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  int rc = submit_bb_va_internal(c, bb_va, 0, 0);
  c->bb_slot_seq[sl] = c->seq;
  c->slot_bb_seq_dbg[sl] = c->seq;
  memcpy(c->slot_bb_log[sl], c->cur_bb_log, sizeof(c->cur_bb_log));
  c->bb_slot = (sl + 1) % NUM_BB_SLOTS;
  return rc;
}

double b70_batch_submit_and_d2h(B70Ctx *c, void *d2h_dst, size_t d2h_bytes, double timeout_s) {
  emit_pipe_control(c, 1, 0, 1);
  emit_mi_store_imm_ppgtt(c, CQ_DOORBELL_VA, 0u);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return -1.0;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u && tot_bytes <= SRAM_HALF) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return -1.0;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  c->bb_slot = (sl + 1) % NUM_BB_SLOTS;
  B70Recorded tmp = {bb_va, c->bb_len, c->ind_len};
  double ms = b70_submit_recorded_and_d2h(c, &tmp, d2h_dst, d2h_bytes, timeout_s);
  c->bb_slot_seq[sl] = c->seq;
  return ms;
}

double b70_batch_wait(B70Ctx *c, double timeout_s) {
  double t0 = now_sec();
  while (vram_rd32(c, c->fence_vram) != c->seq) {
    if (now_sec() - t0 > timeout_s) {
      fprintf(stderr, "b70_native: submit timeout! HEAD=%#x TAIL=%#x IPEHR=%#x EIR=%#x\n",
              mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30),
              mmio_rd(c, CCS0 + 0x68), mmio_rd(c, CCS0 + 0xB0));
      return -1.0;
    }
  }
  c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
  memset(c->bb_slot_seq, 0, sizeof(c->bb_slot_seq));
  return (now_sec() - t0) * 1000.0;
}

double b70_batch_submit(B70Ctx *c, double timeout_s) {
  if (b70_batch_submit_async(c) != 0) return -1.0;
  return b70_batch_wait(c, timeout_s);
}

uint64_t b70_batch_reserve_ind(B70Ctx *c, const void *src, size_t len) {
  if (!src || len == 0) return 0ULL;
  uint32_t off = (c->ind_len + 63u) & ~63u;
  if (off + len > IND_MAX_B) return 0ULL;
  if (off > c->ind_len) memset(c->ind_data + c->ind_len, 0, off - c->ind_len);
  memcpy(c->ind_data + off, src, len);
  c->ind_len = off + (uint32_t)len;
  uint64_t base_va = c->recording ? (c->rec_ind_arena.va + c->rec_ind_start) : c->ind_buf[c->bb_slot].va;
  return base_va + off;
}

uint64_t b70_batch_stage_async(B70Ctx *c, int *slot_out) {
  emit_pipe_control(c, 1, 0, 1);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return 0ULL;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return 0ULL;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  c->bb_slot = (sl + 1) % NUM_BB_SLOTS;
  if (slot_out) *slot_out = sl;
  return bb_va;
}

int b70_submit_bb_va_async(B70Ctx *c, uint64_t bb_va, int slot) {
  int rc = submit_bb_va_internal(c, bb_va, 0, 0);
  if (rc == 0 && slot >= 0 && slot < NUM_BB_SLOTS) c->bb_slot_seq[slot] = c->seq;
  return rc;
}

// ============================================================================
// Fast Pipelined 2x256 KiB SRAM H2D DMA (MI_SEMAPHORE_WAIT + async 0xF2 bulk OUT!)
// ============================================================================
static int wait_h2d_sem(B70Ctx *c, uint32_t want, double timeout_s) {
  double t0 = now_sec();
  for (;;) {
    uint32_t cur = vram_rd32(c, c->h2d_sem_vram);
    if (((cur - want) & 0xFFFFFFFFu) < 0x80000000u) return 0;
    if (now_sec() - t0 > timeout_s) {
      fprintf(stderr, "b70_native: h2d_sem timeout want=%u cur=%u HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              want, cur, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -1;
    }
  }
}

static int queue_h2d_submit_pokes(B70Ctx *c, int bank, uint64_t dva, uint32_t nu4) {
  c->seq++;
  uint64_t bb_va = c->h2d_rec[bank].bb_va;
  uint32_t bb_lo = (uint32_t)(bb_va & 0xFFFFFFFFULL);
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);
  uint32_t dva_hi = (uint32_t)(dva >> 32);
  int rc = u_poke(c, BAR2 + c->h2d_dst_vram[bank], (uint32_t)(dva & 0xFFFFFFFFULL));
  if (!rc && dva_hi != c->h2d_last_dst_hi[bank]) {
    rc = u_poke(c, BAR2 + c->h2d_dst_vram[bank] + 4, dva_hi);
    c->h2d_last_dst_hi[bank] = dva_hi;
  }
  if (!rc && nu4 != c->h2d_last_nu4[bank]) {
    rc = u_poke(c, BAR2 + c->h2d_nu4_vram[bank], nu4);
    if (!rc) rc = u_poke(c, BAR2 + c->h2d_gx_vram[bank], (nu4 + 255u) / 256u);
    c->h2d_last_nu4[bank] = nu4;
  }
  if (c->ring_fifo) {
    uint32_t slot = (c->ring_tail >> 5) & 511u;
    uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
    if (!rc && bb_lo != c->slot_bb_lo[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
      c->slot_bb_lo[slot] = bb_lo;
    }
    if (!rc && bb_hi != c->slot_bb_hi[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
      c->slot_bb_hi[slot] = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    c->ring_tail = next_tail;
  } else {
    c->ctx_id++;
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
    if (!rc && bb_hi != c->last_bb_hi) {
      rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
      c->last_bb_hi = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  }
  return rc;
}

static int wait_fence_seq(B70Ctx *c, uint32_t want, double timeout_s) {
  double t0 = now_sec();
  for (;;) {
    uint32_t cur = vram_rd32(c, c->fence_vram);
    if (((cur - want) & 0xFFFFFFFFu) < 0x80000000u) return 0;
    if (now_sec() - t0 > timeout_s) {
      uint32_t act_lo = mmio_rd(c, CCS0 + 0x74), act_hi = mmio_rd(c, CCS0 + 0x5C);
      uint64_t act_va = ((uint64_t)act_hi << 32) | act_lo;
      uint32_t ring_sl = (cur) & 511u;
      fprintf(stderr, "b70_native: fence_seq timeout want=%u cur=%u HEAD=%#x TAIL=%#x IPEHR=%#x ACTHD=%#llx ring_bb[%u]=%#x:%#x\n",
              want, cur, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68),
              (unsigned long long)act_va, ring_sl, c->slot_bb_hi[ring_sl], c->slot_bb_lo[ring_sl]);
      for (int s = 0; s < NUM_BB_SLOTS; ++s) {
        if (c->slot_bb_seq_dbg[s] >= cur && c->slot_bb_seq_dbg[s] <= want + 1) {
          fprintf(stderr, "  slot[%d] seq=%u va=%#llx log=%s\n", s, c->slot_bb_seq_dbg[s],
                  (unsigned long long)c->ind_buf[s].va, c->slot_bb_log[s]);
          if (act_va >= c->ind_buf[s].va && act_va < c->ind_buf[s].va + c->ind_buf[s].size) {
            uint64_t off = act_va - c->ind_buf[s].va;
            uint64_t wbase = (off >= 184ULL) ? (off - 184ULL) : 0ULL;
            uint32_t wdump[48] = {0};
            b70_vread(c, c->ind_buf[s].vram + wbase, wdump, sizeof(wdump));
            fprintf(stderr, "  walker@+%#llx (act_off=%#llx): cmd=%08x gx=%u ind_len=%u ind_va=%#x ksp=%08x\n",
                    (unsigned long long)wbase, (unsigned long long)off,
                    wdump[0], wdump[7], wdump[2] & 0x1FFFFu, wdump[3], wdump[19]);
            uint64_t ind_va_w = (uint64_t)wdump[3];
            if (ind_va_w >= c->ind_buf[s].va && ind_va_w < c->ind_buf[s].va + c->ind_buf[s].size) {
              uint64_t args_d[12] = {0};
              b70_vread(c, c->ind_buf[s].vram + (ind_va_w - c->ind_buf[s].va), args_d, sizeof(args_d));
              fprintf(stderr, "  ind_args@%#llx:", (unsigned long long)ind_va_w);
              for (int k = 0; k < 10; ++k) fprintf(stderr, " %#llx", (unsigned long long)args_d[k]);
              fprintf(stderr, "\n");
              uint64_t sl_va = args_d[5], cn_va = args_d[6];
              fprintf(stderr, "  EIR=%#x FAULT_REG=%#x FAULT_TLB0=%#x FAULT_TLB1=%#x\n",
                      mmio_rd(c, CCS0 + 0xB0), mmio_rd(c, 0xCEC4), mmio_rd(c, 0x4B10), mmio_rd(c, 0x4B14));
              if (sl_va >= c->ind_buf[s].va && sl_va + 64 <= c->ind_buf[s].va + c->ind_buf[s].size) {
                int32_t sls[16] = {0}, cns[16] = {0};
                b70_vread(c, c->ind_buf[s].vram + (sl_va - c->ind_buf[s].va), sls, 64);
                b70_vread(c, c->ind_buf[s].vram + (cn_va - c->ind_buf[s].va), cns, 64);
                fprintf(stderr, "  grp_slot(cnt):");
                for (int k = 0; k < 16; ++k) fprintf(stderr, " %d(%d)", sls[k], cns[k]);
                fprintf(stderr, "\n");
              }
            }
          }
        }
      }
      return -1;
    }
  }
}

static int h2d_fast_impl(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len, int wait_end) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  if (c->has_bcs) {
    for (int b = 0; b < 2; ++b) {
      if (c->bcs_h2d_bank_seq[b] != 0) {
        if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
        c->bcs_h2d_bank_seq[b] = 0;
      }
    }
  }
  const uint8_t *src = (const uint8_t *)host_src;
  size_t pos = 0;
  int inflight = 0;

  static int h2d_mode = -1;
  if (h2d_mode < 0) {
    const char *m = getenv("B70_H2D_MODE");
    if (m) h2d_mode = atoi(m);
    else {
      const char *e = getenv("B70_H2D_PIPE");
      h2d_mode = (e && e[0] == '0') ? 99 : 2; // 2x256 KiB zero-mid-fence pipelined H2D (~475-500 MB/s byte-exact!)
    }
  }

  // Mode 6: MI_SEMAPHORE_WAIT Mega-Batch 2x256 KiB Pipelined H2D (~600+ MB/s!!):
  //   Builds ONE GPU command buffer for up to 256 chunks (64 MiB), then each 256 KiB host chunk sends
  //   ONLY [0xF2 + ONE single 0xF0 semaphore poke] -> u_drain -> u_bulk(256 KiB) (eliminating 7 of 8 pokes!)
  if (c->ring_fifo && h2d_mode == 6 && len >= (1ULL << 20) && c->batch_walkers == 0 && !c->recording) {
    // Wait for any previous H2D bank copies BEFORE reusing SRAM banks 0 & 1
    for (int b = 0; b < 2; ++b) {
      if (c->h2d_bank_seq[b] != 0) {
        if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -3;
        c->h2d_bank_seq[b] = 0;
      }
    }
    const size_t MAX_BATCH_CHUNKS = 256; // 64 MiB per mega-batch (~52 KiB BB)
    while (pos < len) {
      size_t rem_bytes = len - pos;
      size_t n_ch = (rem_bytes + SRAM_HALF - 1ULL) / SRAM_HALF;
      if (n_ch > MAX_BATCH_CHUNKS) n_ch = MAX_BATCH_CHUNKS;
      uint32_t base_sem = c->h2d_sem_seq;
      uint32_t prev_seq = c->seq;

      // 1. Build ONE GPU mega-batch for all n_ch chunks
      b70_batch_begin(c);
      for (size_t i = 0; i < n_ch; ++i) {
        size_t off = pos + i * SRAM_HALF;
        size_t sz = (len - off < SRAM_HALF) ? (len - off) : SRAM_HALF;
        size_t pad16 = (sz + 15ULL) & ~15ULL;
        uint32_t nu4 = (uint32_t)(pad16 / 16ULL);
        uint64_t sram_va = (i & 1) ? SRAM_VA_1 : SRAM_VA_0;
        uint64_t args[3] = {sram_va, dst_va + off, (uint64_t)nu4};
        emit_mi_sem_wait_ge_ggtt(c, (uint32_t)c->h2d_sem_ggtt, base_sem + (uint32_t)i + 1u);
        b70_batch_dispatch(c, &c->copy_k, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, args, 3, 1);
        if (i == 0) {
          emit_mi_store_imm_ggtt(c, (uint32_t)(c->h2d_sem_ggtt + 4u), base_sem + 1u);
        }
      }
      int sl = 0;
      uint64_t bb_va = b70_batch_stage_async(c, &sl);
      if (!bb_va) return -7;
      if (b70_submit_bb_va_async(c, bb_va, sl) != 0) return -8;
      c->h2d_sem_seq = base_sem + (uint32_t)n_ch;

      // 2. Stream all n_ch chunks: ONLY 0xF2 + 1 semaphore poke -> u_drain -> 256 KiB bulk OUT!
      for (size_t i = 0; i < n_ch; ++i) {
        int bank = (int)(i & 1);
        size_t off = pos + i * SRAM_HALF;
        size_t sz = (len - off < SRAM_HALF) ? (len - off) : SRAM_HALF;
        size_t pad16 = (sz + 15ULL) & ~15ULL;
        size_t wire = (pad16 + 511ULL) & ~511ULL;
        if (wire == 0) wire = 512;
        uint16_t nsec = (uint16_t)(wire / 512ULL);
        uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
        uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
        uint8_t *wsrc = (uint8_t *)(src + off);
        if (wire != sz) {
          memcpy(c->bulk_stage, src + off, sz);
          memset(c->bulk_stage + sz, 0, wire - sz);
          wsrc = c->bulk_stage;
        }
        // Before chunk 2 overwrites SRAM bank 0, verify chunk 0 actually completed (protects against slow prior compute batches!)
        if (i == 2 && prev_seq != 0) {
          double tw0 = now_sec();
          for (;;) {
            uint32_t done_s = vram_rd32(c, c->h2d_sem_vram + 4u);
            if (((done_s - (base_sem + 1u)) & 0xFFFFFFFFu) < 0x80000000u) break;
            if (now_sec() - tw0 > 15.0) {
              fprintf(stderr, "b70_native: h2d_sem(m6) start timeout want=%u cur=%u\n", base_sem + 1u, done_s);
              return -6;
            }
          }
        }
        u_begin(c);
        int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
        if (!rc && i > 0) rc = u_poke(c, BAR2 + c->h2d_sem_vram, base_sem + (uint32_t)i);
        if (!rc) rc = u_drain(c, 6000);
        if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
        if (u_finish(c, rc, 6000) != 0) return -2;
      }
      // Release final chunk in this mega-batch!
      if (usb_poke_sync(c, BAR2 + c->h2d_sem_vram, base_sem + (uint32_t)n_ch) != 0) return -4;

      c->h2d_bank_seq[0] = c->seq;
      c->h2d_bank_seq[1] = c->seq;
      c->h2d_bank = 0;
      pos += n_ch * SRAM_HALF;
      if (pos > len) pos = len;
      // Wait before building the next mega-batch (if > 64 MiB) so SRAM banks are free!
      if (pos < len) {
        if (wait_fence_seq(c, c->seq, 15.0) < 0) return -5;
        c->h2d_bank_seq[0] = 0;
        c->h2d_bank_seq[1] = 0;
      }
    }
    if (wait_end) {
      if (b70_batch_wait(c, 5.0) < 0) return -5;
      c->h2d_bank_seq[0] = 0;
      c->h2d_bank_seq[1] = 0;
    }
    return 0;
  }

  // Mode 3: 512 KiB single-shot SRAM H2D (uses full 512 KiB SRAM_VA_0..SRAM_VA_1!)
  if (c->ring_fifo && h2d_mode == 3) {
    for (int b = 0; b < 2; ++b) {
      if (c->h2d_bank_seq[b] != 0) {
        if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -3;
        c->h2d_bank_seq[b] = 0;
      }
    }
    while (pos < len) {
      size_t sz = (len - pos < SRAM_FULL) ? (len - pos) : SRAM_FULL;
      size_t pad16 = (sz + 15ULL) & ~15ULL;
      size_t wire = (pad16 + 511ULL) & ~511ULL;
      if (wire == 0) wire = 512;
      uint16_t nsec = (uint16_t)(wire / 512ULL);
      uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
      uint16_t idx = (uint16_t)(nslots << 8);
      uint8_t *wsrc = (uint8_t *)(src + pos);
      if (wire != sz) {
        memcpy(c->bulk_stage, src + pos, sz);
        memset(c->bulk_stage + sz, 0, wire - sz);
        wsrc = c->bulk_stage;
      }
      if (c->h2d_bank_seq[0] != 0) {
        if (wait_fence_seq(c, c->h2d_bank_seq[0], 15.0) < 0) return -3;
        c->h2d_bank_seq[0] = 0;
      }
      u_begin(c);
      int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
      if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
      if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
      if (u_finish(c, rc, 6000) != 0) return -2;

      u_begin(c);
      rc = queue_h2d_submit_pokes(c, 0, dst_va + pos, (uint32_t)(pad16 / 16ULL));
      if (u_finish(c, rc, 6000) != 0) return -4;
      c->h2d_bank_seq[0] = c->seq;
      c->h2d_bank_seq[1] = c->seq;
      inflight = 1;
      pos += sz;
    }
    if (inflight && wait_end) {
      if (b70_batch_wait(c, 5.0) < 0) return -5;
    }
    return 0;
  }

  int prev_pending = 0;
  int prev_bank = 0;
  uint64_t prev_dva = 0;
  uint32_t prev_nu4 = 0;

  while (pos < len) {
    int bank = c->h2d_bank;
    size_t sz = (len - pos < SRAM_HALF) ? (len - pos) : SRAM_HALF;
    size_t pad16 = (sz + 15ULL) & ~15ULL;
    size_t wire = (pad16 + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    int slot_start = bank * 16;
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t idx = (uint16_t)((slot_start & 0xFF) | (nslots << 8));
    uint8_t *wsrc = (uint8_t *)(src + pos);
    if (wire != sz) {
      memcpy(c->bulk_stage, src + pos, sz);
      memset(c->bulk_stage + sz, 0, wire - sz);
      wsrc = c->bulk_stage;
    }

    // Mode 5: 2x256 KiB Full-Duplex EP2||EP0 H2D:
    //   0xF2(bank) -> u_drain -> [u_bulk(bank, EP02) || queue_h2d_submit_pokes(prev_bank, EP00)] -> u_finish!
    //   Overlaps 100% of the 8 submit pokes (~160 us) with the 256 KiB USB bulk OUT (~350 us)!
    if (c->ring_fifo && h2d_mode == 5) {
      uint32_t want_seq = c->h2d_bank_seq[bank];
      if (want_seq != 0 && pos < SRAM_FULL) {
        if (prev_pending) {
          u_begin(c);
          int rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
          c->h2d_bank_seq[prev_bank] = c->seq;
          prev_pending = 0;
          int fence_op = c->u_nops;
          if (!rc) rc = u_read32_q(c, BAR2 + c->fence_vram);
          if (u_finish(c, rc, 6000) != 0) return -2;
          uint32_t cur = 0;
          if (u_read32_res(c, fence_op, &cur) != 0 || ((cur - want_seq) & 0xFFFFFFFFu) >= 0x80000000u) {
            if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
          }
        } else {
          if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
        }
        c->h2d_bank_seq[bank] = 0;
      } else if (want_seq != 0) {
        c->h2d_bank_seq[bank] = 0;
      }

      u_begin(c);
      int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
      if (!rc) rc = u_drain(c, 6000);
      if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
      if (!rc && prev_pending) {
        rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
        c->h2d_bank_seq[prev_bank] = c->seq;
        prev_pending = 0;
      }
      if (u_finish(c, rc, 6000) != 0) return -2;

      prev_pending = 1;
      prev_bank = bank;
      prev_dva  = dst_va + pos;
      prev_nu4  = (uint32_t)(pad16 / 16ULL);
      c->h2d_bank = bank ^ 1;
      inflight = 1;
      pos += sz;
      continue;
    }

    // Mode 1 (piggybacked fence check inside 0xF2 u_drain) & Mode 2 (zero mid-fence after chunks 0..2) & Mode 4 (no u_drain):
    if (c->ring_fifo && (h2d_mode == 1 || h2d_mode == 2 || h2d_mode == 4)) {
      uint32_t want_seq = c->h2d_bank_seq[bank];
      if (want_seq != 0 && pos < (3ULL * SRAM_HALF)) {
        // First 3 chunks (0..2): wait cleanly BEFORE 0xF2 so chunk 2 confirms chunk 0 drained any slow prior compute batch!
        if (prev_pending) {
          u_begin(c);
          int rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
          c->h2d_bank_seq[prev_bank] = c->seq;
          prev_pending = 0;
          int fence_op = c->u_nops;
          if (!rc) rc = u_read32_q(c, BAR2 + c->fence_vram);
          if (u_finish(c, rc, 6000) != 0) return -2;
          uint32_t cur = 0;
          if (u_read32_res(c, fence_op, &cur) != 0 || ((cur - want_seq) & 0xFFFFFFFFu) >= 0x80000000u) {
            if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
          }
        } else {
          if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
        }
        c->h2d_bank_seq[bank] = 0;
        want_seq = 0;
      }

      u_begin(c);
      int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0); // 0xF2 ALWAYS FIRST!
      if (!rc && prev_pending) {
        rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
        c->h2d_bank_seq[prev_bank] = c->seq;
        prev_pending = 0;
      }
      int fence_op = -1;
      if (!rc && h2d_mode == 1 && want_seq != 0) {
        fence_op = c->u_nops;
        rc = u_read32_q(c, BAR2 + c->fence_vram);
      }
      if (!rc && h2d_mode != 4) rc = u_drain(c, 6000);
      if (!rc && fence_op >= 0) {
        uint32_t cur = 0;
        if (u_read32_res(c, fence_op, &cur) != 0 || ((cur - want_seq) & 0xFFFFFFFFu) >= 0x80000000u) {
          // Rare fallback: wait for bank to finish, then re-arm 0xF2 cleanly before bulk OUT!
          if (u_finish(c, 0, 6000) != 0) return -2;
          if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
          u_begin(c);
          rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
          if (!rc) rc = u_drain(c, 6000);
        }
        c->h2d_bank_seq[bank] = 0;
      } else if (want_seq != 0 && (h2d_mode == 2 || h2d_mode == 4)) {
        c->h2d_bank_seq[bank] = 0;
      }
      if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
      if (u_finish(c, rc, 6000) != 0) return -2;

      prev_pending = 1;
      prev_bank = bank;
      prev_dva  = dst_va + pos;
      prev_nu4  = (uint32_t)(pad16 / 16ULL);
      c->h2d_bank = bank ^ 1;
      inflight = 1;
      pos += sz;
      continue;
    }

    if (c->ring_fifo && h2d_mode == 0) {
      // SAFE PIPELINED H2D:
      // ASM2464 firmware rule: 0xF2 (0-byte setup) MUST ALWAYS precede 0xF0 (12-byte DATA_OUT) in any batch!
      // Check fence FIRST (if busy), THEN send 0xF2 FIRST + prev_bank 0xF0 submit pokes + bulk OUT!
      uint32_t want_seq = c->h2d_bank_seq[bank];
      if (want_seq != 0) {
        if (prev_pending) {
          u_begin(c);
          int rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
          c->h2d_bank_seq[prev_bank] = c->seq;
          prev_pending = 0;
          int fence_op = c->u_nops;
          if (!rc) rc = u_read32_q(c, BAR2 + c->fence_vram);
          if (u_finish(c, rc, 6000) != 0) return -2;
          uint32_t cur = 0;
          if (u_read32_res(c, fence_op, &cur) != 0 || ((cur - want_seq) & 0xFFFFFFFFu) >= 0x80000000u) {
            if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
          }
        } else {
          if (wait_fence_seq(c, want_seq, 15.0) < 0) return -3;
        }
        c->h2d_bank_seq[bank] = 0;
      }

      u_begin(c);
      int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0); // 0xF2 ALWAYS FIRST!
      if (!rc && prev_pending) {
        rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
        c->h2d_bank_seq[prev_bank] = c->seq;
        prev_pending = 0;
      }
      if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
      if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
      if (u_finish(c, rc, 6000) != 0) return -2;

      prev_pending = 1;
      prev_bank = bank;
      prev_dva  = dst_va + pos;
      prev_nu4  = (uint32_t)(pad16 / 16ULL);
      c->h2d_bank = bank ^ 1;
      inflight = 1;
      pos += sz;
      continue;
    }

    // Wait for THIS bank's previous GPU copy BEFORE overwriting SRAM bank or h2d_rec[bank]'s VRAM args!
    if (c->h2d_bank_seq[bank] != 0) {
      double tw0 = now_sec();
      if (wait_fence_seq(c, c->h2d_bank_seq[bank], 15.0) < 0) return -3;
      double dw = (now_sec() - tw0) * 1e3;
      static int wlog = 0;
      if (getenv("B70_STAGE_DEBUG") && dw > 0.5 && wlog < 8) {
        fprintf(stderr, "b70_native: h2d_fast_impl waited %.2f ms on bank=%d (len=%zu pos=%zu)\n", dw, bank, len, pos);
        wlog++;
      }
      c->h2d_bank_seq[bank] = 0;
    }
    if (!c->ring_fifo && inflight) {
      if (b70_batch_wait(c, 5.0) < 0) return -3;
      inflight = 0;
    }

    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
    if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
    if (u_finish(c, rc, 6000) != 0) return -2;

    u_begin(c);
    rc = queue_h2d_submit_pokes(c, bank, dst_va + pos, (uint32_t)(pad16 / 16ULL));
    if (u_finish(c, rc, 6000) != 0) return -4;

    c->h2d_bank_seq[bank] = c->seq;
    c->h2d_bank = bank ^ 1;
    inflight = 1;
    pos += sz;
  }
  if (prev_pending) {
    u_begin(c);
    int rc = queue_h2d_submit_pokes(c, prev_bank, prev_dva, prev_nu4);
    if (u_finish(c, rc, 6000) != 0) return -4;
    c->h2d_bank_seq[prev_bank] = c->seq;
    prev_pending = 0;
  }
  if (inflight && (wait_end || !c->ring_fifo)) {
    if (b70_batch_wait(c, 5.0) < 0) return -5;
  }
  return 0;
}

int b70_h2d_fast(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len) {
  return h2d_fast_impl(c, dst_va, host_src, len, 1);
}

int b70_h2d_fast_nowait(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len) {
  return h2d_fast_impl(c, dst_va, host_src, len, 0);
}

// ============================================================================
// Fast CQ-Triggered 256 KiB Chunked SRAM D2H DMA (~340 MB/s!)
// ============================================================================
int b70_d2h_fast(B70Ctx *c, uint64_t src_va, void *host_dst, size_t len) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  if (c->has_bcs) {
    for (int b = 0; b < 2; ++b) {
      if (c->bcs_h2d_bank_seq[b] != 0) {
        if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
        c->bcs_h2d_bank_seq[b] = 0;
      }
    }
  }
  // Note: d2h_rec runs on the same CCS0 FIFO after any queued h2d_rec[0] copy, so SRAM_VA_0 is
  // guaranteed free on the GPU side, and clearing h2d_bank_seq[0] after D2H keeps state clean.
  uint8_t *dst = (uint8_t *)host_dst;
  size_t pos = 0;
  uint64_t bb_va = c->d2h_rec.bb_va;
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);

  static int use_d2h_512k = -1;
  if (use_d2h_512k < 0) {
    const char *e = getenv("B70_D2H_512K");
    use_d2h_512k = (e && e[0] == '0') ? 0 : 1;
  }
  static int d2h_mode = -1;
  if (d2h_mode < 0) {
    const char *e = getenv("B70_D2H_MODE");
    d2h_mode = e ? atoi(e) : 0;
  }
  const size_t max_chunk = use_d2h_512k ? SRAM_FULL : SRAM_HALF;

  while (pos < len) {
    size_t sz = (len - pos < max_chunk) ? (len - pos) : max_chunk;
    size_t pad16 = (sz + 15ULL) & ~15ULL;
    size_t wire = (pad16 + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    uint32_t nu4 = (uint32_t)(pad16 / 16ULL);
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint64_t sva = src_va + pos;
    c->seq++;

    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
    uint32_t sva_hi = (uint32_t)(sva >> 32);
    if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram, (uint32_t)(sva & 0xFFFFFFFFULL));
    if (!rc && sva_hi != c->d2h_last_src_hi) {
      rc = u_poke(c, BAR2 + c->d2h_src_vram + 4, sva_hi);
      c->d2h_last_src_hi = sva_hi;
    }
    if (!rc && nu4 != c->d2h_last_nu4) {
      rc = u_poke(c, BAR2 + c->d2h_nu4_vram, nu4);
      if (!rc) rc = u_poke(c, BAR2 + c->d2h_gx_vram, (nu4 + 255u) / 256u);
      c->d2h_last_nu4 = nu4;
    }
    if (c->ring_fifo) {
      uint32_t slot = (c->ring_tail >> 5) & 511u;
      uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
      uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
      uint32_t bb_lo = (uint32_t)(bb_va & 0xFFFFFFFFULL);
      if (!rc && bb_lo != c->slot_bb_lo[slot]) {
        rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, bb_lo);
        c->slot_bb_lo[slot] = bb_lo;
      }
      if (!rc && bb_hi != c->slot_bb_hi[slot]) {
        rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
        c->slot_bb_hi[slot] = bb_hi;
      }
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
      c->ring_tail = next_tail;
    } else {
      c->ctx_id++;
      uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
      if (!rc && bb_hi != c->last_bb_hi) {
        rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
        c->last_bb_hi = bb_hi;
      }
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    }
    uint8_t *rdst = (wire == sz) ? (dst + pos) : c->bulk_stage;
    if (d2h_mode == 1) {
      if (!rc) rc = u_drain(c, 6000);
      if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
      if (u_finish(c, rc, 15000) != 0) {
        fprintf(stderr, "b70_native: d2h_fast(m1) bulk IN failed at pos=%zu! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
                pos, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
        return -3;
      }
    } else if (d2h_mode == 2) {
      if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
      if (u_finish(c, rc, 15000) != 0) {
        fprintf(stderr, "b70_native: d2h_fast(m2) bulk IN failed at pos=%zu! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
                pos, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
        return -3;
      }
    } else {
      if (u_finish(c, rc, 6000) != 0) return -2;
      u_begin(c);
      rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
      if (u_finish(c, rc, 15000) != 0) {
        fprintf(stderr, "b70_native: d2h_fast bulk IN failed at pos=%zu! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
                pos, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
        return -3;
      }
    }
    if (rdst != dst + pos) memcpy(dst + pos, c->bulk_stage, sz);
    pos += sz;
  }
  if (!c->skip_d2h_fence) {
    if (b70_batch_wait(c, 5.0) < 0) return -4;
  } else {
    c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
    memset(c->bb_slot_seq, 0, sizeof(c->bb_slot_seq));
  }
  return 0;
}

int b70_d2h_fast_and_submit_bb(B70Ctx *c, uint64_t src_va, void *host_dst, size_t len, uint64_t next_bb_va, int next_slot) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  if (c->has_bcs) {
    for (int b = 0; b < 2; ++b) {
      if (c->bcs_h2d_bank_seq[b] != 0) {
        if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
        c->bcs_h2d_bank_seq[b] = 0;
      }
    }
  }
  if (!c->ring_fifo || len > SRAM_FULL || next_bb_va == 0ULL) {
    int rc = b70_d2h_fast(c, src_va, host_dst, len);
    if (rc != 0) return rc;
    if (next_bb_va != 0ULL) return b70_submit_bb_va_async(c, next_bb_va, next_slot);
    return 0;
  }
  size_t pad16 = (len + 15ULL) & ~15ULL;
  size_t wire = (pad16 + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  uint32_t nu4 = (uint32_t)(pad16 / 16ULL);
  uint16_t nsec = (uint16_t)(wire / 512ULL);
  uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  uint64_t d2h_bb_va = c->d2h_rec.bb_va;
  uint32_t d2h_bb_hi = (uint32_t)(d2h_bb_va >> 32);
  uint32_t nxt_bb_hi = (uint32_t)(next_bb_va >> 32);

  uint32_t seq_d2h = ++c->seq;
  uint32_t seq_nxt = ++c->seq;
  uint32_t slot0 = (c->ring_tail >> 5) & 511u;
  uint32_t tail1 = (c->ring_tail + 32u) & 0x3FFFu;
  uint32_t slot1 = (tail1 >> 5) & 511u;
  uint32_t tail2 = (tail1 + 32u) & 0x3FFFu;
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);

  static int d2h_ov_mode = -1;
  if (d2h_ov_mode < 0) {
    const char *e = getenv("B70_D2H_MODE");
    d2h_ov_mode = e ? atoi(e) : 1;
  }

  u_begin(c);
  int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
  uint32_t sva_hi = (uint32_t)(src_va >> 32);
  if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram, (uint32_t)(src_va & 0xFFFFFFFFULL));
  if (!rc && sva_hi != c->d2h_last_src_hi) {
    rc = u_poke(c, BAR2 + c->d2h_src_vram + 4, sva_hi);
    c->d2h_last_src_hi = sva_hi;
  }
  if (!rc && nu4 != c->d2h_last_nu4) {
    rc = u_poke(c, BAR2 + c->d2h_nu4_vram, nu4);
    if (!rc) rc = u_poke(c, BAR2 + c->d2h_gx_vram, (nu4 + 255u) / 256u);
    c->d2h_last_nu4 = nu4;
  }
  // Ring slot 0: d2h_rec(cur) -> writes SRAM_VA_0..len and rings CQ_DOORBELL!
  uint32_t d2h_bb_lo = (uint32_t)(d2h_bb_va & 0xFFFFFFFFULL);
  if (!rc && d2h_bb_lo != c->slot_bb_lo[slot0]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 4u, d2h_bb_lo);
    c->slot_bb_lo[slot0] = d2h_bb_lo;
  }
  if (!rc && d2h_bb_hi != c->slot_bb_hi[slot0]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 8u, d2h_bb_hi);
    c->slot_bb_hi[slot0] = d2h_bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 24u, seq_d2h);
  // Ring slot 1: compute(next) -> runs on B70 IN PARALLEL WITH USB Bulk IN (0x81)!
  uint32_t nxt_bb_lo = (uint32_t)(next_bb_va & 0xFFFFFFFFULL);
  if (!rc && nxt_bb_lo != c->slot_bb_lo[slot1]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 4u, nxt_bb_lo);
    c->slot_bb_lo[slot1] = nxt_bb_lo;
  }
  if (!rc && nxt_bb_hi != c->slot_bb_hi[slot1]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 8u, nxt_bb_hi);
    c->slot_bb_hi[slot1] = nxt_bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 24u, seq_nxt);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, tail2);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  c->ring_tail = tail2;

  uint8_t *rdst = (wire == len) ? (uint8_t *)host_dst : c->bulk_stage;
  if (d2h_ov_mode == 1) {
    if (!rc) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
    if (u_finish(c, rc, 15000) != 0) {
      fprintf(stderr, "b70_native: d2h_and_submit(m1) bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -3;
    }
  } else if (d2h_ov_mode == 2) {
    if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
    if (u_finish(c, rc, 15000) != 0) {
      fprintf(stderr, "b70_native: d2h_and_submit(m2) bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -3;
    }
  } else {
    if (u_finish(c, rc, 6000) != 0) return -2;
    u_begin(c);
    rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
    if (u_finish(c, rc, 15000) != 0) {
      fprintf(stderr, "b70_native: d2h_and_submit bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -3;
    }
  }
  if (rdst != (uint8_t *)host_dst) memcpy(host_dst, c->bulk_stage, len);
  c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
  if (next_slot >= 0 && next_slot < NUM_BB_SLOTS) {
    memset(c->bb_slot_seq, 0, sizeof(c->bb_slot_seq));
    c->bb_slot_seq[next_slot] = seq_nxt;
  }
  return 0;
}

// ============================================================================
// Xe2 Battlemage BCS0 (0x22000) Concurrent Copy Engine Implementation (Sprint 10)
// ============================================================================
int b70_has_bcs(B70Ctx *c) { return c ? c->has_bcs : 0; }
uint32_t b70_ccs_seq(B70Ctx *c) { return c ? c->seq : 0u; }
uint32_t b70_bcs_seq(B70Ctx *c) { return c ? c->bcs_seq : 0u; }

static int wait_bcs_seq(B70Ctx *c, uint32_t want, double timeout_s) {
  double t0 = now_sec();
  for (;;) {
    uint32_t cur = vram_rd32(c, c->bcs_fence_vram);
    if (((cur - want) & 0xFFFFFFFFu) < 0x80000000u) return 0;
    if (now_sec() - t0 > timeout_s) {
      uint32_t act_lo = mmio_rd(c, BCS0 + 0x74), act_hi = mmio_rd(c, BCS0 + 0x5C);
      uint32_t sem_in = vram_rd32(c, c->h2d_sem_vram + 16u);
      uint32_t sem_dn = vram_rd32(c, c->h2d_sem_vram + 24u);
      uint32_t ccs_f  = vram_rd32(c, c->fence_vram);
      uint64_t act_va = ((uint64_t)act_hi << 32) | act_lo;
      fprintf(stderr,
              "b70_native: bcs_fence timeout want=%u cur=%u HEAD=%#x TAIL=%#x IPEHR=%#x ACTHD=%#llx "
              "sem_in=%u sem_dn=%u bcs_sem=%u ccs_f=%u ccs_seq=%u mega_va=[%#llx,%#llx] mega_seq=[%u,%u] bank_seq=[%u,%u]\n",
              want, cur, mmio_rd(c, BCS0 + 0x34), mmio_rd(c, BCS0 + 0x30), mmio_rd(c, BCS0 + 0x68),
              (unsigned long long)act_va, sem_in, sem_dn, c->bcs_sem_seq, ccs_f, c->seq,
              (unsigned long long)c->bcs_mega_bb[0].va, (unsigned long long)c->bcs_mega_bb[1].va,
              c->bcs_mega_seq[0], c->bcs_mega_seq[1], c->bcs_h2d_bank_seq[0], c->bcs_h2d_bank_seq[1]);
      for (int m = 0; m < 2; ++m) {
        if (act_va >= c->bcs_mega_bb[m].va && act_va < c->bcs_mega_bb[m].va + 65536ULL) {
          uint64_t off = act_va - c->bcs_mega_bb[m].va;
          uint64_t base = (off >= 32ULL) ? (off - 32ULL) : 0ULL;
          uint32_t dump[16] = {0};
          b70_vread(c, c->bcs_mega_bb[m].vram + base, dump, sizeof(dump));
          fprintf(stderr, "  bcs_mega_bb[%d]+%#llx (act_off=%#llx):", m, (unsigned long long)base, (unsigned long long)off);
          for (int k = 0; k < 16; ++k) fprintf(stderr, " %08x", dump[k]);
          fprintf(stderr, "\n");
        }
      }
      return -1;
    }
  }
}

int b70_bcs_wait(B70Ctx *c, double timeout_s) {
  if (!c || !c->has_bcs || c->bcs_seq == 0) return 0;
  int rc = wait_bcs_seq(c, c->bcs_seq, timeout_s);
  if (rc == 0) {
    c->bcs_h2d_bank_seq[0] = 0;
    c->bcs_h2d_bank_seq[1] = 0;
  }
  return rc;
}

void b70_batch_wait_bcs(B70Ctx *c, uint32_t bcs_seq) {
  if (!c || !c->has_bcs || bcs_seq == 0) return;
  // PPGTT MI_SEMAPHORE_WAIT (bit22=0, POLL=1, SAD_GTE_SDD=1<<12) on bcs_fence_va >= bcs_seq!
  uint32_t *dw = &c->bb_dw[c->bb_len];
  dw[0] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
  dw[1] = bcs_seq;
  dw[2] = (uint32_t)(c->bcs_fence_va & 0xFFFFFFFFULL);
  dw[3] = (uint32_t)(c->bcs_fence_va >> 32);
  dw[4] = 0u;
  c->bb_len += 5;
}

static int queue_bcs_submit_bb_pokes(B70Ctx *c, uint64_t bb_va) {
  c->bcs_seq++;
  uint32_t slot = (c->bcs_ring_tail >> 5) & 511u;
  uint32_t next_tail = (c->bcs_ring_tail + 32u) & 0x3FFFu;
  uint32_t bb_lo = (uint32_t)(bb_va & 0xFFFFFFFFULL);
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);
  uint64_t desc = (c->bcs_ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
  int rc = 0;
  if (bb_lo != c->bcs_slot_bb_lo[slot]) {
    rc = u_poke(c, BAR2 + c->bcs_ctx_vram + slot * 32u + 4u, bb_lo);
    c->bcs_slot_bb_lo[slot] = bb_lo;
  }
  if (!rc && bb_hi != c->bcs_slot_bb_hi[slot]) {
    rc = u_poke(c, BAR2 + c->bcs_ctx_vram + slot * 32u + 8u, bb_hi);
    c->bcs_slot_bb_hi[slot] = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->bcs_ctx_vram + slot * 32u + 24u, c->bcs_seq);
  if (!rc) rc = u_poke(c, BAR2 + c->bcs_ctx_vram + 0x5000 + 0x07 * 4, next_tail);
  if (!rc) rc = u_poke(c, BAR0 + BCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + BCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + BCS0 + 0x550, 1u);
  c->bcs_ring_tail = next_tail;
  return rc;
}

static int queue_bcs_h2d_chunk_pokes(B70Ctx *c, int bank, uint64_t dva, uint32_t width_m1) {
  int rc = 0;
  uint32_t dva_hi = (uint32_t)(dva >> 32);
  rc = u_poke(c, BAR2 + c->bcs_h2d_bb[bank].vram + 7u * 4u, (uint32_t)(dva & 0xFFFFFFFFULL));
  if (!rc && dva_hi != c->bcs_h2d_last_dst_hi[bank]) {
    rc = u_poke(c, BAR2 + c->bcs_h2d_bb[bank].vram + 8u * 4u, dva_hi);
    c->bcs_h2d_last_dst_hi[bank] = dva_hi;
  }
  if (!rc && width_m1 != c->bcs_h2d_last_w[bank]) {
    rc = u_poke(c, BAR2 + c->bcs_h2d_bb[bank].vram + 1u * 4u, width_m1);
    c->bcs_h2d_last_w[bank] = width_m1;
  }
  if (!rc) rc = queue_bcs_submit_bb_pokes(c, c->bcs_h2d_bb[bank].va);
  return rc;
}

// Sprint 18R: Fast SRAM bank-1 + BCS0 upload & submit of bcs_mega_dw -> bcs_mega_bb[msl].va.
// Replaces slow 8051 BAR2 b70_vwrite (~2–19 ms!) with ~0.20 ms 0xF2 SRAM OUT + chained BCS0 copy + mega_bb submit!
// Caller guarantees SRAM_VA_1 (h2d_bank_seq[1]==0, bcs_h2d_bank_seq[1]==0) and bcs_mega_bb[msl] are idle.
// Sets *copy_seq_out = 0 if piggybacked u_read32_q already confirms copy done, else copy_seq to wait before chunk i==1.
static int bcs_sram_mega_enabled(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("B70_BCS_SRAM_MEGA"); v = (e && e[0] == '0') ? 0 : 1; }
  return v;
}

static int upload_and_submit_mega_bb_h2d(B70Ctx *c, int msl, const uint32_t *dw, uint32_t n_dw, uint32_t *copy_seq_out) {
  size_t bytes = (size_t)n_dw * 4ULL;
  size_t pad256 = (bytes + 255ULL) & ~255ULL;
  if (!bcs_sram_mega_enabled() || pad256 == 0 || bytes <= 4096ULL || pad256 > 65536ULL || pad256 > SRAM_HALF) {
    if (b70_vwrite(c, c->bcs_mega_bb[msl].vram, dw, bytes) != 0) return -7;
    u_begin(c);
    int rc = queue_bcs_submit_bb_pokes(c, c->bcs_mega_bb[msl].va);
    if (u_finish(c, rc, 6000) != 0) return -8;
    if (copy_seq_out) *copy_seq_out = 0u;
    return 0;
  }
  size_t wire = (pad256 + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  memcpy(c->bulk_stage, dw, bytes);
  if (wire > bytes) memset(c->bulk_stage + bytes, 0, wire - bytes);
  const int bank = 1; // Disjoint from chunk i=0 (bank 0, SRAM_VA_0)!
  uint16_t nsec = (uint16_t)(wire / 512ULL);
  uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
  u_begin(c);
  int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
  if (!rc) rc = u_drain(c, 6000);
  if (!rc) rc = u_bulk(c, 0x02, c->bulk_stage, (int)wire, 5000);
  if (u_finish(c, rc, 6000) != 0) return -7;

  // Copy mega_bb via BCS0 and WAIT for copy completion BEFORE submitting mega_bb (prevents Xe2 BCS0 CS prefetch hazard!)
  u_begin(c);
  rc = queue_bcs_h2d_chunk_pokes(c, bank, c->bcs_mega_bb[msl].va, (uint32_t)(pad256 / 256u) - 1u);
  uint32_t copy_seq = c->bcs_seq;
  if (u_finish(c, rc, 6000) != 0) return -8;
  if (wait_bcs_seq(c, copy_seq, 5.0) < 0) return -8;

  u_begin(c);
  rc = queue_bcs_submit_bb_pokes(c, c->bcs_mega_bb[msl].va);
  if (u_finish(c, rc, 6000) != 0) return -8;
  if (copy_seq_out) *copy_seq_out = 0u;
  return 0;
}

int b70_bcs_h2d_nowait(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len,
                       uint32_t wait_ccs_seq, int use_mega, uint32_t *bcs_seq_out) {
  if (!c || !c->has_bcs || len == 0) return len == 0 ? 0 : -1;
  // Require 256B alignment on dst_va and len for PAGE_COPY_MODE; fallback cleanly if unaligned
  if ((dst_va & 255ULL) != 0 || (len & 255ULL) != 0) {
    if (bcs_seq_out) *bcs_seq_out = 0;
    return -10;
  }
  // Ensure CCS0 isn't still reading SRAM banks from an earlier CCS0 H2D!
  for (int b = 0; b < 2; ++b) {
    if (c->h2d_bank_seq[b] != 0) {
      if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -3;
      c->h2d_bank_seq[b] = 0;
    }
  }
  const uint8_t *src = (const uint8_t *)host_src;
  size_t pos = 0;

  // Mega-batch mode: ONE BCS0 batch with MI_SEMAPHORE_WAIT + MEM_COPY + MI_FLUSH_DW per 256 KiB chunk!
  // Host sends ONLY [0xF2 + 1 semaphore poke] -> 256 KiB bulk OUT per chunk (~700+ MB/s)!
  if (use_mega && len > SRAM_HALF) {
    for (int b = 0; b < 2; ++b) {
      if (c->bcs_h2d_bank_seq[b] != 0) {
        if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
        c->bcs_h2d_bank_seq[b] = 0;
      }
    }
    const size_t MAX_CH = 256; // 64 MiB per mega-batch (256 x 20 DW = 20 KiB << 64 KiB)
    while (pos < len) {
      size_t rem = len - pos;
      size_t n_ch = (rem + SRAM_HALF - 1ULL) / SRAM_HALF;
      if (n_ch > MAX_CH) n_ch = MAX_CH;
      int msl = c->bcs_mega_slot;
      if (c->bcs_mega_seq[msl] != 0) {
        if (wait_bcs_seq(c, c->bcs_mega_seq[msl], 15.0) < 0) return -3;
        c->bcs_mega_seq[msl] = 0;
      }
      uint32_t base_sem = c->bcs_sem_seq;
      uint32_t *dw = c->bcs_mega_dw;
      uint32_t n = 0;
      // Optional GPU-side PPGTT wait for CCS0 to finish reading this ping-pong destination bank!
      if (pos == 0 && wait_ccs_seq != 0) {
        dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
        dw[n++] = wait_ccs_seq;
        dw[n++] = (uint32_t)(c->fence_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(c->fence_va >> 32);
        dw[n++] = 0u;
      }
      uint64_t sem_in_va   = c->h2d_sem_va + 16ULL;
      uint64_t sem_done_va = c->h2d_sem_va + 24ULL; // 8-byte aligned for MI_FLUSH_DW!
      for (size_t i = 0; i < n_ch; ++i) {
        size_t off = pos + i * SRAM_HALF;
        size_t sz  = (len - off < SRAM_HALF) ? (len - off) : SRAM_HALF;
        uint64_t sram_va = (i & 1) ? SRAM_VA_1 : SRAM_VA_0;
        uint64_t dva = dst_va + off;
        // Wait for host to fill sram_va[i&1] and poke h2d_sem_vram+16 (PPGTT UC!)
        dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
        dw[n++] = base_sem + (uint32_t)i + 1u;
        dw[n++] = (uint32_t)(sem_in_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(sem_in_va >> 32);
        dw[n++] = 0u;
        // Native Xe2 MEM_COPY (PAGE_COPY_MODE = 256B units)
        dw[n++] = (2u << 29) | (0x5au << 22) | (1u << 19) | 8u;
        dw[n++] = (uint32_t)(sz / 256u) - 1u;
        dw[n++] = 0u;
        dw[n++] = 0u;
        dw[n++] = 0u;
        dw[n++] = (uint32_t)(sram_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(sram_va >> 32);
        dw[n++] = (uint32_t)(dva & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(dva >> 32);
        dw[n++] = (2u << 28) | (3u << 3); // Sprint 37E: dst=2 (L3 WB coherent with CCS0!), src=3 (UC SRAM!)
        // Signal chunk 0 completion on h2d_sem_va+24 (PPGTT UC, 8-byte aligned!)
        if (i == 0) {
          dw[n++] = (0x26u << 23) | (1u << 14) | 2u;
          dw[n++] = (uint32_t)(sem_done_va & 0xFFFFFFFFULL);
          dw[n++] = (uint32_t)(sem_done_va >> 32);
          dw[n++] = base_sem + 1u;
        }
      }
      dw[n++] = (10u << 23); // MI_BATCH_BUFFER_END
      if (n & 1u) dw[n++] = 0u;

      uint32_t mega_copy_seq = 0u;
      int rc = upload_and_submit_mega_bb_h2d(c, msl, dw, n, &mega_copy_seq);
      if (rc != 0) return rc;
      c->bcs_mega_seq[msl] = c->bcs_seq;
      c->bcs_mega_slot = msl ^ 1;
      c->bcs_sem_seq = base_sem + (uint32_t)n_ch;

      // Always drain EP0 0xF2 BEFORE EP02 Bulk OUT! (Without u_drain, EP02 can beat EP0 on USB4/xHCI and drop leading bytes!)
      for (size_t i = 0; i < n_ch; ++i) {
        if (i == 1 && mega_copy_seq != 0u) {
          if (wait_bcs_seq(c, mega_copy_seq, 15.0) < 0) return -3;
          mega_copy_seq = 0u;
        }
        int bank = (int)(i & 1);
        size_t off = pos + i * SRAM_HALF;
        size_t sz  = (len - off < SRAM_HALF) ? (len - off) : SRAM_HALF;
        size_t wire = (sz + 511ULL) & ~511ULL;
        if (wire == 0) wire = 512;
        uint16_t nsec = (uint16_t)(wire / 512ULL);
        uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
        uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
        uint8_t *wsrc = (uint8_t *)(src + off);
        if (wire != sz) {
          memcpy(c->bulk_stage, src + off, sz);
          memset(c->bulk_stage + sz, 0, wire - sz);
          wsrc = c->bulk_stage;
        }
        if (i == 2) {
          double tw0 = now_sec();
          for (;;) {
            uint32_t done_s = vram_rd32(c, c->h2d_sem_vram + 24u);
            if (((done_s - (base_sem + 1u)) & 0xFFFFFFFFu) < 0x80000000u) break;
            if (now_sec() - tw0 > 15.0) {
              fprintf(stderr, "b70_native: bcs_mega start timeout want=%u cur=%u BCS_HEAD=%#x BCS_TAIL=%#x BCS_IPEHR=%#x\n",
                      base_sem + 1u, done_s, mmio_rd(c, BCS0 + 0x34), mmio_rd(c, BCS0 + 0x30), mmio_rd(c, BCS0 + 0x68));
              return -6;
            }
          }
        }
        u_begin(c);
        rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
        if (!rc && i > 0) rc = u_poke(c, BAR2 + c->h2d_sem_vram + 16u, base_sem + (uint32_t)i);
        if (!rc) rc = u_drain(c, 6000);
        if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
        if (u_finish(c, rc, 6000) != 0) return -2;
      }
      if (usb_poke_sync(c, BAR2 + c->h2d_sem_vram + 16u, base_sem + (uint32_t)n_ch) != 0) return -4;

      c->bcs_h2d_bank_seq[0] = c->bcs_seq;
      c->bcs_h2d_bank_seq[1] = c->bcs_seq;
      c->bcs_h2d_bank = 0;
      pos += n_ch * SRAM_HALF;
      if (pos > len) pos = len;
      if (pos < len) {
        if (wait_bcs_seq(c, c->bcs_seq, 15.0) < 0) return -5;
        c->bcs_h2d_bank_seq[0] = 0;
        c->bcs_h2d_bank_seq[1] = 0;
      }
    }
    if (bcs_seq_out) *bcs_seq_out = c->bcs_seq;
    return 0;
  }

  // Per-chunk pipelined Mode 2 on BCS0 (zero mid-fence after chunks 0..2!)
  if (wait_ccs_seq != 0) {
    if (wait_fence_seq(c, wait_ccs_seq, 15.0) < 0) return -3;
  }
  int prev_pending = 0, prev_bank = 0;
  uint64_t prev_dva = 0;
  uint32_t prev_w = 0;
  while (pos < len) {
    int bank = c->bcs_h2d_bank;
    size_t sz = (len - pos < SRAM_HALF) ? (len - pos) : SRAM_HALF;
    size_t wire = (sz + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
    uint8_t *wsrc = (uint8_t *)(src + pos);
    if (wire != sz) {
      memcpy(c->bulk_stage, src + pos, sz);
      memset(c->bulk_stage + sz, 0, wire - sz);
      wsrc = c->bulk_stage;
    }
    uint32_t want_seq = c->bcs_h2d_bank_seq[bank];
    if (want_seq != 0 && pos < (3ULL * SRAM_HALF)) {
      if (prev_pending) {
        u_begin(c);
        int rc = queue_bcs_h2d_chunk_pokes(c, prev_bank, prev_dva, prev_w);
        c->bcs_h2d_bank_seq[prev_bank] = c->bcs_seq;
        prev_pending = 0;
        if (u_finish(c, rc, 6000) != 0) return -2;
      }
      if (wait_bcs_seq(c, want_seq, 15.0) < 0) return -3;
      c->bcs_h2d_bank_seq[bank] = 0;
    } else if (want_seq != 0) {
      c->bcs_h2d_bank_seq[bank] = 0;
    }
    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
    if (!rc && prev_pending) {
      rc = queue_bcs_h2d_chunk_pokes(c, prev_bank, prev_dva, prev_w);
      c->bcs_h2d_bank_seq[prev_bank] = c->bcs_seq;
      prev_pending = 0;
    }
    if (!rc) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
    if (u_finish(c, rc, 6000) != 0) return -2;

    prev_pending = 1;
    prev_bank = bank;
    prev_dva = dst_va + pos;
    prev_w = (uint32_t)(sz / 256u) - 1u;
    c->bcs_h2d_bank = bank ^ 1;
    pos += sz;
  }
  if (prev_pending) {
    u_begin(c);
    int rc = queue_bcs_h2d_chunk_pokes(c, prev_bank, prev_dva, prev_w);
    if (u_finish(c, rc, 6000) != 0) return -4;
    c->bcs_h2d_bank_seq[prev_bank] = c->bcs_seq;
  }
  if (bcs_seq_out) *bcs_seq_out = c->bcs_seq;
  return 0;
}

// Single-mega-batch scatter-gather H2D on BCS0 (e.g. sc_pack + N disjoint expert slots in lru.arena -> ZERO memcpy!)
// Overlaps 100% with CCS0 compute; GPU-side wait_ccs_seq protects ping-pong destination bank!
int b70_bcs_h2d_sg_nowait(B70Ctx *c,
                          uint64_t dst1, const void *src1, size_t len1,
                          uint64_t dst2, const void *const *srcs2, size_t seg_len2, int n_seg2,
                          uint32_t wait_ccs_seq, uint32_t *bcs_seq_out) {
  if (!c || !c->has_bcs) return -1;
  if ((len1 && ((dst1 & 255ULL) || (len1 & 255ULL))) ||
      (n_seg2 > 0 && seg_len2 && ((dst2 & 255ULL) || (seg_len2 & 255ULL)))) return -10;
  for (int b = 0; b < 2; ++b) {
    if (c->h2d_bank_seq[b] != 0) {
      if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -3;
      c->h2d_bank_seq[b] = 0;
    }
    if (c->bcs_h2d_bank_seq[b] != 0) {
      if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
      c->bcs_h2d_bank_seq[b] = 0;
    }
  }
  typedef struct { uint64_t dva; const uint8_t *src; size_t sz; } BcsCh;
  BcsCh chs[512];
  size_t n_tot = 0;
  if (len1) {
    const uint8_t *p1 = (const uint8_t *)src1;
    for (size_t off = 0; off < len1; off += SRAM_HALF) {
      if (n_tot >= 512) return -11;
      size_t sz = (len1 - off < SRAM_HALF) ? (len1 - off) : SRAM_HALF;
      chs[n_tot].dva = dst1 + off;
      chs[n_tot].src = p1 + off;
      chs[n_tot].sz  = sz;
      n_tot++;
    }
  }
  if (n_seg2 > 0 && seg_len2 > 0) {
    uint64_t cur_d2 = dst2;
    for (int s = 0; s < n_seg2; ++s) {
      const uint8_t *p2 = (const uint8_t *)srcs2[s];
      for (size_t off = 0; off < seg_len2; off += SRAM_HALF) {
        if (n_tot >= 512) return -11;
        size_t sz = (seg_len2 - off < SRAM_HALF) ? (seg_len2 - off) : SRAM_HALF;
        chs[n_tot].dva = cur_d2 + off;
        chs[n_tot].src = p2 + off;
        chs[n_tot].sz  = sz;
        n_tot++;
      }
      cur_d2 += seg_len2;
    }
  }
  if (n_tot == 0) { if (bcs_seq_out) *bcs_seq_out = c->bcs_seq; return 0; }

  const size_t MAX_CH = 256;
  size_t c0 = 0;
  while (c0 < n_tot) {
    size_t n_ch = (n_tot - c0 < MAX_CH) ? (n_tot - c0) : MAX_CH;
    int msl = c->bcs_mega_slot;
    if (c->bcs_mega_seq[msl] != 0) {
      if (wait_bcs_seq(c, c->bcs_mega_seq[msl], 15.0) < 0) return -3;
      c->bcs_mega_seq[msl] = 0;
    }
    uint32_t base_sem = c->bcs_sem_seq;
    uint32_t *dw = c->bcs_mega_dw;
    uint32_t n = 0;
    if (c0 == 0 && wait_ccs_seq != 0) {
      dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
      dw[n++] = wait_ccs_seq;
      dw[n++] = (uint32_t)(c->fence_va & 0xFFFFFFFFULL);
      dw[n++] = (uint32_t)(c->fence_va >> 32);
      dw[n++] = 0u;
    }
    uint64_t sem_in_va   = c->h2d_sem_va + 16ULL;
    uint64_t sem_done_va = c->h2d_sem_va + 24ULL;
    for (size_t i = 0; i < n_ch; ++i) {
      uint64_t sram_va = (i & 1) ? SRAM_VA_1 : SRAM_VA_0;
      const BcsCh *ch = &chs[c0 + i];
      dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
      dw[n++] = base_sem + (uint32_t)i + 1u;
      dw[n++] = (uint32_t)(sem_in_va & 0xFFFFFFFFULL);
      dw[n++] = (uint32_t)(sem_in_va >> 32);
      dw[n++] = 0u;
      dw[n++] = (2u << 29) | (0x5au << 22) | (1u << 19) | 8u;
      dw[n++] = (uint32_t)(ch->sz / 256u) - 1u;
      dw[n++] = 0u; dw[n++] = 0u; dw[n++] = 0u;
      dw[n++] = (uint32_t)(sram_va & 0xFFFFFFFFULL);
      dw[n++] = (uint32_t)(sram_va >> 32);
      dw[n++] = (uint32_t)(ch->dva & 0xFFFFFFFFULL);
      dw[n++] = (uint32_t)(ch->dva >> 32);
      dw[n++] = (2u << 28) | (3u << 3); // Sprint 37E: dst=2 (L3 WB coherent with CCS0!), src=3 (UC SRAM!)
      if (i == 0) {
        dw[n++] = (0x26u << 23) | (1u << 14) | 2u;
        dw[n++] = (uint32_t)(sem_done_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(sem_done_va >> 32);
        dw[n++] = base_sem + 1u;
      }
    }
    dw[n++] = (10u << 23);
    if (n & 1u) dw[n++] = 0u;

    uint32_t mega_copy_seq = 0u;
    int rc = upload_and_submit_mega_bb_h2d(c, msl, dw, n, &mega_copy_seq);
    if (rc != 0) return rc;
    c->bcs_mega_seq[msl] = c->bcs_seq;
    c->bcs_mega_slot = msl ^ 1;
    c->bcs_sem_seq = base_sem + (uint32_t)n_ch;

    for (size_t i = 0; i < n_ch; ++i) {
      if (i == 1 && mega_copy_seq != 0u) {
        if (wait_bcs_seq(c, mega_copy_seq, 15.0) < 0) return -3;
        mega_copy_seq = 0u;
      }
      int bank = (int)(i & 1);
      const BcsCh *ch = &chs[c0 + i];
      size_t wire = (ch->sz + 511ULL) & ~511ULL;
      if (wire == 0) wire = 512;
      uint16_t nsec = (uint16_t)(wire / 512ULL);
      uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
      uint16_t idx = (uint16_t)(((bank * 16) & 0xFF) | (nslots << 8));
      uint8_t *wsrc = (uint8_t *)ch->src;
      if (wire != ch->sz) {
        memcpy(c->bulk_stage, ch->src, ch->sz);
        memset(c->bulk_stage + ch->sz, 0, wire - ch->sz);
        wsrc = c->bulk_stage;
      }
      if (i == 2) {
        double tw0 = now_sec();
        for (;;) {
          uint32_t done_s = vram_rd32(c, c->h2d_sem_vram + 24u);
          if (((done_s - (base_sem + 1u)) & 0xFFFFFFFFu) < 0x80000000u) break;
          if (now_sec() - tw0 > 15.0) {
            fprintf(stderr, "b70_native: bcs_pair start timeout want=%u cur=%u BCS_HEAD=%#x CCS_HEAD=%#x\n",
                    base_sem + 1u, done_s, mmio_rd(c, BCS0 + 0x34), mmio_rd(c, CCS0 + 0x34));
            return -6;
          }
        }
      }
      u_begin(c);
      rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
      if (!rc && i > 0) rc = u_poke(c, BAR2 + c->h2d_sem_vram + 16u, base_sem + (uint32_t)i);
      if (!rc) rc = u_drain(c, 6000);
      if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
      if (u_finish(c, rc, 6000) != 0) return -2;
    }
    if (usb_poke_sync(c, BAR2 + c->h2d_sem_vram + 16u, base_sem + (uint32_t)n_ch) != 0) return -4;

    c->bcs_h2d_bank_seq[0] = c->bcs_seq;
    c->bcs_h2d_bank_seq[1] = c->bcs_seq;
    c->bcs_h2d_bank = 0;
    c0 += n_ch;
    if (c0 < n_tot) {
      if (wait_bcs_seq(c, c->bcs_seq, 15.0) < 0) return -5;
      c->bcs_h2d_bank_seq[0] = 0;
      c->bcs_h2d_bank_seq[1] = 0;
    }
  }
  if (bcs_seq_out) *bcs_seq_out = c->bcs_seq;
  return 0;
}

int b70_bcs_h2d_pair_nowait(B70Ctx *c,
                            uint64_t dst1, const void *src1, size_t len1,
                            uint64_t dst2, const void *src2, size_t len2,
                            uint32_t wait_ccs_seq, uint32_t *bcs_seq_out) {
  const void *s2 = src2;
  return b70_bcs_h2d_sg_nowait(c, dst1, src1, len1, dst2, &s2, len2, len2 ? 1 : 0, wait_ccs_seq, bcs_seq_out);
}

// Hardware-concurrent BCS0 D2H (VRAM -> 512 KiB SRAM_VA_0 -> CQ_DOORBELL -> USB Bulk IN 0x81)!
// Runs 100% in parallel with CCS0 compute (ZERO CCS0 PIPE_CONTROL stalls, ZERO chunk splitting!).
// Requires 256B alignment on src_va and len (automatically true for xport4 = 2304B/row = 9*256B!).
int b70_bcs_d2h(B70Ctx *c, uint64_t src_va, void *host_dst, size_t len, uint32_t wait_ccs_seq) {
  if (!c || !c->has_bcs || !c->ring_fifo || len == 0) {
    if (len == 0) return 0;
    return b70_d2h_fast(c, src_va, host_dst, len);
  }
  if ((src_va & 255ULL) != 0 || (len & 255ULL) != 0) {
    return b70_d2h_fast(c, src_va, host_dst, len);
  }
  // Ensure SRAM_VA_0..1 is idle from any earlier CCS0 H2D before BCS0 writes into it!
  for (int b = 0; b < 2; ++b) {
    if (c->h2d_bank_seq[b] != 0) {
      if (wait_fence_seq(c, c->h2d_bank_seq[b], 15.0) < 0) return -3;
      c->h2d_bank_seq[b] = 0;
    }
  }
  const int no_drain = ({
    static int _nd = -1;
    if (_nd < 0) { const char *_e = getenv("B70_BCS_NO_DRAIN"); _nd = (_e && _e[0] == '0') ? 0 : 1; }
    _nd;
  });
  uint8_t *dst = (uint8_t *)host_dst;

  // Sprint 18B + 18P: Mega-BB 512 KiB NO_DRAIN BCS0 D2H (470 MB/s, FIFO-ordered behind earlier BCS0 H2D -> zero wait_bcs_seq RTT!)
  if (no_drain && len > SRAM_FULL) {
    const size_t MAX_CH = 128; // up to 64 MiB per mega-batch
    size_t pos = 0;
    while (pos < len) {
      size_t rem_ch = (len - pos + SRAM_FULL - 1ULL) / SRAM_FULL;
      size_t n_ch = (rem_ch < MAX_CH) ? rem_ch : MAX_CH;
      int msl = c->bcs_mega_slot;
      if (c->bcs_mega_seq[msl] != 0) {
        if (wait_bcs_seq(c, c->bcs_mega_seq[msl], 15.0) < 0) return -3;
        c->bcs_mega_seq[msl] = 0;
      }
      uint32_t base_sem = c->bcs_sem_seq;
      uint32_t *dw = c->bcs_mega_dw;
      uint32_t n = 0;
      if (pos == 0 && wait_ccs_seq != 0u) {
        dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
        dw[n++] = wait_ccs_seq;
        dw[n++] = (uint32_t)(c->fence_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(c->fence_va >> 32);
        dw[n++] = 0u;
      }
      uint64_t sem_in_va = c->h2d_sem_va + 16ULL;
      uint64_t flush_va  = c->h2d_sem_va + 32ULL;
      for (size_t i = 0; i < n_ch; ++i) {
        size_t off = pos + i * SRAM_FULL;
        size_t sz  = (len - off < SRAM_FULL) ? (len - off) : SRAM_FULL;
        if (i >= 1) {
          dw[n++] = (0x1Cu << 23) | (1u << 15) | (1u << 12) | 3u;
          dw[n++] = base_sem + (uint32_t)i;
          dw[n++] = (uint32_t)(sem_in_va & 0xFFFFFFFFULL);
          dw[n++] = (uint32_t)(sem_in_va >> 32);
          dw[n++] = 0u;
        }
        dw[n++] = (2u << 29) | (0x5au << 22) | (1u << 19) | 8u;
        dw[n++] = (uint32_t)(sz / 256u) - 1u;
        dw[n++] = 0u; dw[n++] = 0u; dw[n++] = 0u;
        dw[n++] = (uint32_t)((src_va + off) & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)((src_va + off) >> 32);
        dw[n++] = (uint32_t)(SRAM_VA_0 & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(SRAM_VA_0 >> 32);
        dw[n++] = (3u << 28) | (2u << 3);
        dw[n++] = (0x26u << 23) | (1u << 14) | 2u;
        dw[n++] = (uint32_t)(flush_va & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(flush_va >> 32);
        dw[n++] = 0u;
        dw[n++] = (0x20u << 23) | 2u;
        dw[n++] = (uint32_t)(CQ_DOORBELL_VA & 0xFFFFFFFFULL);
        dw[n++] = (uint32_t)(CQ_DOORBELL_VA >> 32);
        dw[n++] = 0u;
      }
      dw[n++] = (10u << 23);
      if (n & 1u) dw[n++] = 0u;
      if (b70_vwrite(c, c->bcs_mega_bb[msl].vram, dw, (size_t)n * 4ULL) != 0) return -7;
      c->bcs_sem_seq = base_sem + (uint32_t)(n_ch - 1);

      size_t sz0 = (len - pos < SRAM_FULL) ? (len - pos) : SRAM_FULL;
      size_t wire0 = (sz0 + 511ULL) & ~511ULL;
      if (wire0 == 0) wire0 = 512;
      uint16_t nsec0 = (uint16_t)(wire0 / 512ULL);
      uint16_t nslots0 = (uint16_t)((wire0 + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
      uint8_t *rdst0 = (wire0 == sz0) ? (dst + pos) : c->bulk_stage;
      u_begin(c);
      int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec0 | 0x8000), (uint16_t)(nslots0 << 8), NULL, 0);
      if (!rc) rc = queue_bcs_submit_bb_pokes(c, c->bcs_mega_bb[msl].va);
      if (!rc) rc = u_bulk(c, 0x81, rdst0, (int)wire0, 15000);
      if (u_finish(c, rc, 15000) != 0) {
        fprintf(stderr, "b70_native: bcs_d2h_mega chunk0 failed! BCS_HEAD=%#x CCS_HEAD=%#x\n",
                mmio_rd(c, BCS0 + 0x34), mmio_rd(c, CCS0 + 0x34));
        return -2;
      }
      if (rdst0 != dst + pos) memcpy(dst + pos, c->bulk_stage, sz0);
      c->bcs_h2d_bank_seq[0] = 0;
      c->bcs_h2d_bank_seq[1] = 0;
      c->bcs_mega_seq[msl] = c->bcs_seq;
      c->bcs_mega_slot = msl ^ 1;

      for (size_t i = 1; i < n_ch; ++i) {
        size_t off = pos + i * SRAM_FULL;
        size_t sz  = (len - off < SRAM_FULL) ? (len - off) : SRAM_FULL;
        size_t wire = (sz + 511ULL) & ~511ULL;
        if (wire == 0) wire = 512;
        uint16_t nsec = (uint16_t)(wire / 512ULL);
        uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
        uint8_t *rdst = (wire == sz) ? (dst + off) : c->bulk_stage;
        u_begin(c);
        rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
        if (!rc) rc = u_poke(c, BAR2 + c->h2d_sem_vram + 16u, base_sem + (uint32_t)i);
        if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
        if (u_finish(c, rc, 15000) != 0) {
          fprintf(stderr, "b70_native: bcs_d2h_mega failed at i=%zu! BCS_HEAD=%#x CCS_HEAD=%#x\n",
                  i, mmio_rd(c, BCS0 + 0x34), mmio_rd(c, CCS0 + 0x34));
          return -2;
        }
        if (rdst != dst + off) memcpy(dst + off, c->bulk_stage, sz);
      }
      pos += n_ch * SRAM_FULL;
      if (pos > len) pos = len;
      if (pos < len) {
        if (wait_bcs_seq(c, c->bcs_seq, 15.0) < 0) return -5;
      }
    }
    return 0;
  }

  for (int b = 0; b < 2; ++b) {
    if (c->bcs_h2d_bank_seq[b] != 0) {
      if (wait_bcs_seq(c, c->bcs_h2d_bank_seq[b], 15.0) < 0) return -3;
      c->bcs_h2d_bank_seq[b] = 0;
    }
  }
  size_t pos = 0;
  while (pos < len) {
    size_t sz = (len - pos < SRAM_FULL) ? (len - pos) : SRAM_FULL;
    size_t wire = (sz + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    int use_w = (pos == 0 && wait_ccs_seq != 0u) ? 1 : 0;
    uint64_t bb_vram = c->bcs_d2h_bb[use_w].vram;
    uint32_t base_dw = use_w ? 5u : 0u;
    uint64_t sva = src_va + pos;
    uint32_t sva_hi = (uint32_t)(sva >> 32);
    uint32_t w_m1 = (uint32_t)(sz / 256u) - 1u;

    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
    if (!rc && use_w) {
      rc = u_poke(c, BAR2 + bb_vram + 1u * 4u, wait_ccs_seq);
    }
    if (!rc) rc = u_poke(c, BAR2 + bb_vram + (base_dw + 5u) * 4u, (uint32_t)(sva & 0xFFFFFFFFULL));
    if (!rc && sva_hi != c->bcs_d2h_last_src_hi[use_w]) {
      rc = u_poke(c, BAR2 + bb_vram + (base_dw + 6u) * 4u, sva_hi);
      c->bcs_d2h_last_src_hi[use_w] = sva_hi;
    }
    if (!rc && w_m1 != c->bcs_d2h_last_w[use_w]) {
      rc = u_poke(c, BAR2 + bb_vram + (base_dw + 1u) * 4u, w_m1);
      c->bcs_d2h_last_w[use_w] = w_m1;
    }
    if (!rc) rc = queue_bcs_submit_bb_pokes(c, c->bcs_d2h_bb[use_w].va);
    uint8_t *rdst = (wire == sz) ? (dst + pos) : c->bulk_stage;
    if (!rc && !no_drain) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
    if (u_finish(c, rc, 15000) != 0) {
      fprintf(stderr, "b70_native: bcs_d2h bulk IN failed at pos=%zu! BCS_HEAD=%#x BCS_TAIL=%#x BCS_IPEHR=%#x CCS_HEAD=%#x\n",
              pos, mmio_rd(c, BCS0 + 0x34), mmio_rd(c, BCS0 + 0x30), mmio_rd(c, BCS0 + 0x68), mmio_rd(c, CCS0 + 0x34));
      return -2;
    }
    if (rdst != dst + pos) memcpy(dst + pos, c->bulk_stage, sz);
    pos += sz;
  }
  return 0;
}
