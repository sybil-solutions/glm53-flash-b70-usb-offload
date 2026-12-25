# glm53-flash-b70-usb-offload

Bare-metal three-tier EXL3 inference engine for **GLM-5.3-Flash (EXL3 3.05 bpw, ~117 GiB)** on an **Apple Mac mini M4 (16 GiB unified RAM)** paired with an **Intel Arc Pro B70 (32 GiB VRAM, Battlemage BMG-G31 / Xe2)** over a **tinygrad Chestnut ASM2464 USB4 PCIe dock**.

Zero expert dropping, zero model repacking (direct safetensors reads — fits inside a 256 GB SSD with zero duplicate store), zero external GPU driver stack on macOS, full **131,072-token** context window (KDA linear attention + Group-32 Q8_0 DSA/MLA sparse attention), Tier-2.5 macOS unified page-cache decode acceleration with flat `0.00 MiB` swap growth, idle background tail-B70 restore, and **C=1..4** continuous batching.

## Three-Tier Exact Architecture (Sprint 16)

1. **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4, `libb70native.dylib`, 2800 MHz)**
   - Bare-metal userspace MMIO / GGTT / PPGTT / CCS0 Lite-Restore FIFO ring (`NUM_BB_SLOTS = 48`) + **hardware-concurrent Xe2 Battlemage `BCS0` (`0x22000`) blitter copy-engine** driver over `libusb-1.0` (`b70_native.c`): `568 MB/s` mega-batch `BCS0` H2D running concurrently with `CCS0` compute (`MI_SEMAPHORE_WAIT` ping-pong bank handoff) and `410 MB/s` `BCS0` D2H (`b70_bcs_d2h`, eliminating 5-way `b70_attn` chunk splitting and 19K `CCS0` `PIPE_CONTROL` pipeline stalls).
   - Holds all **45 dense layers** (34 KDA linear-attention + 11 DSA/MLA sparse-attention + 3 dense MLPs + 42 shared experts + 90 mHC residual/stream transforms + 42 top-8 routers), LM head (`K=6`), 128K Group-32 `Q8_0` MLA KV cache + DSA KPool, 4-slot FP32 KDA recurrent states, **2,647 elastic hot routed experts** (multi-domain prior `stats_multidomain.json`, top-35% universal prior protection with anti-churn Reverse-Priority CLOCK `promo_min_hits=3`; or 2,302 hot + all 288 B70-resident MTP Layer 45 experts with `GLM53_USE_MTP=1`), and **14 double-buffered `BCS0` USB4 prefill staging slots (`2 × 7` ping-pong banks)** (`31.81 / 31.99 GiB`).
   - **104 zero-spill `grf_count=128` Xe2 kernels** (50 OpenCL + 54 ESIMD XMX DPAS, verified `spill=0, private=0, scratch=0, slm=0`; `b70_glm53_kernels.bin` + `esimd_bins/*.bin`), including:
     - **One-Shot In-Place EXL3 Hadamard+Scale Folding into Per-Layer `288 MiB` Pre-VNNI Cache (`EsimdVnniFoldN` + `EsimdVnniFoldK`) + Direct 2D-LSC XMX `32×32` GEMM (`EsimdGemmVnniDirect32x32{,F16}`)** — eliminates `EsimdHadInBatch`, `EsimdReduceFwhtBatch`, and `~1.4 TB` of FP32 `part_va` round-trips across all KDA `qkv/o_proj`, DSA `q_a/q_b/kv_a/wq_b/o_proj`, Pass-B Dense MLPs, and Whole-`T` Shared Experts.
     - **Fused `EsimdMhcBf16PreMixSq` (`P=16`, 1,024 threads)** eliminating `550 GB` of intermediate `d_mhc_xf16` VRAM round-trips (`-2.40 s`), **2-pass online-softmax `mla_softmax_sparse`** (`-541 GB` reads), **`EsimdMlaValueQ8Dpas32x32`** (2× fewer int8 KV dequants/shuffles + single group-32 scale), Two-Stage EXL3 VNNI heavy MoE (`R >= 512`), fused KDA `conv + norm + gate + beta`, and `EsimdKdaDeltaPrefill4` (2D-LSC + lockstep `kda_dot4`, plus optional `GLM53_KDA_CHUNK16=1` Chunk-16 WY/XMX KDA).

2. **Tier 2 — Apple M4 Unified RAM + Metal GPU + BF16 SME (`libexl3metal_k3.dylib`, `exl3_amx_k3.h`)**
   - Permanent `435.4 MiB` all-12,384 expert scales pool + **880 mlocked cold routed-expert SLRU trellis slots** (`7.73 GiB`) disjoint from B70 VRAM + 48-slot (`432 MiB`) triple-buffered NVMe streaming ring (with chunk-7 zero-pollution scratch slots for 2-hit **W-TinyLFU ghost admission** `ghost_admit=1` and non-duplicated Tier-2.5 UBC hits).
   - Apple M4 Metal K=3 fused-decode `128×64` double-buffered `simdgroup_matrix` prefill & `tg32_n2` decode kernels running in parallel with B70 Xe2 XMX DPAS and 6-worker Apple M4 CPU BF16 SME (`exl3_amx_k3.h`, `QOS_CLASS_DEFAULT` below main USB4 `QOS_CLASS_USER_INTERACTIVE`), using a **Joint Analytic Heavy-RAM + Heavy-Cold 3-Engine Wave Scheduler** (`pf_amx_pct=30`), **Cross-Layer `BCS0`-Overlapped `h2dq4`**, and opportunistic idle background tail-B70 restore.

3. **Tier 2.5 + Tier 3 — Non-Duplicated macOS UBC & Internal NVMe SSD (Zero Duplicate Storage)**
   - Startup pre-warms **500 non-duplicated Tier-2.5 UBC experts** (`4.39 GiB` clean macOS page cache in `2.3 s`, bringing total deduplicated VRAM+RAM expert coverage to **4,027 experts = 33.3%** of the model with `0.00 MiB` swap growth). Hits 1–2 on Tier-2.5 UBC experts execute through chunk-7 scratch slots (`ubc_no_dup=1`) with zero `RamLruK3` duplication/eviction, while prefill stays strictly `F_NOCACHE=1` direct 16-thread `pread` from the 15 read-only Hugging Face `safetensors` shards (`turboderp/GLM-5.3-Flash-exl3`). Zero routed experts are ever dropped.

## Verified Quality & Performance (Sprint 16, Mac mini M4 16 GiB + 256 GB NVMe)

- **Quality parity (`score_ref_panel.py`, 8 prompts / 2,154 positions vs ExLlamaV3 reference):** **`top1_agreement = 0.9856`**, **`mean_kl_top20 = 0.00379`**; cross-engine `g53_selftest` passes all 6 checks (`B70_MB4=1.16e-3`, `B70_VNNI=1.16e-3`, `Metal_PF=1.22e-3`, `Metal_DEC_C1/C4=1.38e-3`, `CPU_SME=4.35e-3`).
- **93.4K Cold Context Prefill (exact needle `58213` PASS):** **`745.7 tok/s` TTFT (`125.30 s`, `attn=53.53 s`) / `732.9 tok/s` wall (`127.49 s`)** — **`3.53×`** faster than Sprint 4B baseline (`211 tok/s`, `442.4 s`) and **`1.57×`** faster than Sprint 9C (`474 tok/s`, `197.2 s`), with `0.00 MiB` swap delta (`95.38 MiB` flat) and idle background tail-B70 restore (`12.75 s`).
- **Decode & Concurrency (`2,647 B70 + 880 mlocked SLRU + 500 non-dup UBC + ghost_admit=1 + split_miss_min=8`):** Cold novel `T=0.8` C=1 **`2.05 tok/s`** (`+13.9%` vs Sprint 14A), warmed C=1 up to **`2.5+ tok/s`**, C=4 up to **`3.1–3.6 tok/s`** (hardware-bound by the `2.23 GB/s` measured APFS ceiling on the single 256 GB Mac mini SSD for tail experts; zero experts dropped). Optional B70-resident MTP speculative decoding (`GLM53_USE_MTP=1 --mtp-k 4`, 288 MTP experts on B70, `4.9 ms/call`, 100% lossless verification, `715.5 tok/s` 93.4K).
- **Cold Startup:** **`71.7 s`** (`-38.5 s` vs baseline `110.2 s`, uploading `23.48 GiB` of 2,647 hot experts + pre-warming 880 RAM SLRU + 500 Tier-2.5 UBC experts).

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

# 3. Start the OpenAI-compatible server (128K context, C=1..4 continuous batching, 2,647 B70 + 880 RAM + 500 non-dup UBC)
python3 serve_glm53.py \
  --model-dir /path/to/GLM-5.3-Flash-exl3 \
  --b70-dir "$(pwd)" \
  --b70-experts -1 \
  --ram-slots 880 \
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
