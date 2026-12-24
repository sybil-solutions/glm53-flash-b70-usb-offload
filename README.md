# glm53-flash-b70-usb-offload

Bare-metal three-tier EXL3 inference engine for **GLM-5.3-Flash (EXL3 3.05 bpw, ~117 GiB)** on an **Apple Mac mini M4 (16 GiB unified RAM)** paired with an **Intel Arc Pro B70 (32 GiB VRAM, Battlemage BMG-G31 / Xe2)** over a **tinygrad Chestnut ASM2464 USB4 PCIe dock**.

Zero expert dropping, zero model repacking (direct safetensors reads — fits inside a 256 GB SSD with zero duplicate store), zero external GPU driver stack on macOS, full **131,072-token** context window (KDA linear attention + Group-32 Q8_0 DSA/MLA sparse attention), Tier-2.5 macOS unified page-cache decode acceleration with flat `0.00 MiB` swap growth, idle background tail-B70 restore, and **C=1..4** continuous batching.

## Three-Tier Exact Architecture (Sprint 11D)

1. **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4, `libb70native.dylib`, 2800 MHz)**
   - Bare-metal userspace MMIO / GGTT / PPGTT / CCS0 Lite-Restore FIFO ring + **hardware-concurrent Xe2 Battlemage `BCS0` (`0x22000`) blitter copy-engine** driver over `libusb-1.0` (`b70_native.c`): `568 MB/s` mega-batch `BCS0` H2D running concurrently with `CCS0` compute (`MI_SEMAPHORE_WAIT` ping-pong bank handoff) and `410 MB/s` `BCS0` D2H (`b70_bcs_d2h`, eliminating 5-way `b70_attn` chunk splitting and 19K `CCS0` `PIPE_CONTROL` pipeline stalls).
   - Holds all **45 dense layers** (34 KDA linear-attention + 11 DSA/MLA sparse-attention + 3 dense MLPs + 42 shared experts + 90 mHC residual/stream transforms + 42 top-8 routers), LM head (`K=6`), 128K Group-32 `Q8_0` MLA KV cache + DSA KPool, 4-slot FP32 KDA recurrent states, **2,648 elastic hot routed experts** (multi-domain prior `stats_multidomain.json`), and **14 double-buffered `BCS0` USB4 prefill staging slots (`2 × 7` ping-pong banks)** (`31.80 / 31.99 GiB`).
   - **96 zero-spill `grf_count=128` Xe2 kernels** (50 OpenCL + 46 ESIMD XMX DPAS, verified `spill=0, private=0, scratch=0, slm=0`; `b70_glm53_kernels.bin` + `esimd_bins/*.bin`), including **Two-Stage EXL3 Dequant -> Pre-VNNI FP16 + Pure XMX `32×32` Software-Pipelined GEMM** (`EsimdDequantK{3,4,5}Vnni + EsimdGemmVnni32x32`) with 16 MiB L2-resident N-slicing for KDA/DSA/Shared projections AND heavy B70 MoE experts (`R >= 512`, `1.36 ms / 1K tok`, direct scatter-add with zero `y_grp`/CSR), fused KDA `conv + norm + gate + beta`, `EsimdF16Gemm2D64x16OutF16`, `EsimdKdaDeltaPrefill4` (2D-LSC + lockstep `kda_dot4`, also used on single-slot M=1 decode), and 4-row 2D-LSC Q8 MLA Score/Value DPAS.

2. **Tier 2 — Apple M4 Unified RAM + Metal GPU + BF16 SME (`libexl3metal_k3.dylib`, `exl3_amx_k3.h`)**
   - Permanent `425.2 MiB` all-12,096 expert scales pool + **784 mlocked cold routed-expert SLRU trellis slots** (`6.89 GiB`) disjoint from B70 VRAM + 48-slot (`432 MiB`) triple-buffered NVMe streaming ring.
   - Apple M4 Metal K=3 fused-decode `128×64` double-buffered `simdgroup_matrix` prefill & `tg32_n2` decode kernels running in parallel with B70 Xe2 XMX DPAS and 6-worker Apple M4 CPU BF16 SME (`exl3_amx_k3.h`, `QOS_CLASS_DEFAULT` below main USB4 `QOS_CLASS_USER_INTERACTIVE`), using a **Joint Analytic Heavy-RAM + Heavy-Cold 3-Engine Wave Scheduler** (`pf_amx_pct=30`) that stages the heaviest RAM SLRU experts (`R = 3K..12K`) onto B70 via `BCS0` during `wave0_reader` (zero extra RAM/VRAM/NVMe I/O), **Cross-Layer `BCS0`-Overlapped `h2dq4`** (streaming Layer `l`'s touched cold `q4` inside Layer `l+1`'s `b70_attn` via idle `nvme_ring` -> `h2dq4` cut from `8.88 s` to `1.14 s`), and opportunistic idle background tail-B70 restore.

3. **Tier 2.5 + Tier 3 — macOS Unified Page Cache & Internal NVMe SSD (Zero Duplicate Storage)**
   - Decode misses use `F_NOCACHE=0` (`decode_cache=1`) to leverage unused macOS unified page cache while keeping prefill (`short_pf_cache_max=0`) strictly `F_NOCACHE=1` direct 16-thread `pread` from the 15 read-only Hugging Face `safetensors` shards (`turboderp/GLM-5.3-Flash-exl3`). Zero routed experts are ever dropped; `0.00 MiB` swap growth across 93.4K prefill and multi-wave concurrency sweeps.

## Verified Quality & Performance (Sprint 11D, Mac mini M4 16 GiB + 256 GB NVMe)

- **Quality parity (`score_ref_panel.py`, 8 prompts / 2,154 positions vs ExLlamaV3 reference):** **`top1_agreement = 0.9861`**, **`mean_kl_top20 = 0.00319`** (3/8 prompts at `1.0000` exact); cross-engine `g53_selftest` passes all 6 checks (`B70_MB4=1.16e-3`, `B70_VNNI=1.16e-3`, `Metal_PF=1.22e-3`, `Metal_DEC_C1/C4=1.38e-3`, `CPU_SME=4.35e-3`).
- **93.4K Cold Context Prefill (exact needle `58213` PASS):** **`707.3 tok/s` TTFT (`132.09 s`) / `697.6 tok/s` wall (`133.94 s`)** — **`3.35×`** faster than Sprint 4B baseline (`211 tok/s`, `442.4 s`) and **`1.49×`** faster than Sprint 9C (`474 tok/s`, `197.2 s`), with `0.00 MiB` swap delta (`111.38 MiB` flat) and idle background tail-B70 restore (`12.2 s`).
- **Decode & Concurrency (`stats_multidomain.json` + `decode_cache=1` + M=1 KDA ESIMD):** C=1 up to **`~2.7 tok/s`**, C=2 **`~3.2 tok/s`**, C=4 **`~3.5–3.7 tok/s`** decode (hardware-bound by single 256 GB Mac mini SSD on `71.6%` tail experts; zero experts dropped).
- **Cold Startup:** **`68.7 s`** (`-41.5 s` vs baseline `110.2 s` and `-9.5 s` vs Sprint 9C `78.2 s`, uploading `23.27 GiB` of 2,648 hot experts in `44.3 s` over `BCS0` USB4).

## Requirements

- Apple Silicon Mac (tested on Mac mini M4, 16 GiB RAM, 256 GB NVMe SSD, macOS 26 / Xcode Command Line Tools).
- Intel Arc Pro B70 32 GB in a tinygrad Chestnut ASM2464 USB4 dock (Gen3 x4 PCIe link).
- `libusb-1.0.dylib` (Homebrew `brew install libusb`, or set `LIBUSB_PATH`).
- Python 3.11+ with `requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `jinja2`, `tokenizers`, `huggingface_hub`).
- Weights: `turboderp/GLM-5.3-Flash-exl3` at revision `332ab457b709b7ba30dd9a448be5de03b80a7ac9` (~117 GiB).

## Build & Run

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build libb70native.dylib, libexl3metal_k3.dylib, libglm53.dylib, and glm53_manifest.bin
./scripts/build.sh /path/to/GLM-5.3-Flash-exl3

# 3. Start the OpenAI-compatible server (128K context, C=1..4 continuous batching, 2,653 B70 + 784 RAM)
python3 serve_glm53.py \
  --model-dir /path/to/GLM-5.3-Flash-exl3 \
  --b70-dir "$(pwd)" \
  --b70-experts -1 \
  --ram-slots 784 \
  --max-ctx 131072 \
  --mtp-k 0 \
  --reasoning-effort low \
  --host 127.0.0.1 \
  --port 8080
```

## Endpoints

- `GET /health` — live readiness, VRAM/RAM slot counts, tier hit rates, prefetch hits, background restore queue, and per-stage `ms` telemetry.
- `GET /v1/models` — served model listing (`glm-5.3-flash`).
- `POST /tokenize` — exact tokenizer counting.
- `POST /v1/chat/completions` — streaming & non-streaming OpenAI chat API with `chat_template.jinja`, `<think>...</think>` -> `reasoning_content` separation, and GLM `<tool_call>` -> OpenAI `tool_calls` parsing.
- `POST /v1/completions` — raw text completions.
- `POST /generate` — SGLang-compatible teacher-forced top-K logprob endpoint for `score_ref_panel.py`.

## License

MIT
