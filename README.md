# glm53-flash-b70-usb-offload

Bare-metal three-tier EXL3 inference engine for **GLM-5.3-Flash (EXL3 3.05 bpw, ~117 GiB)** on an **Apple Mac mini M4 (16 GiB unified RAM)** paired with an **Intel Arc Pro B70 (32 GiB VRAM, Battlemage BMG-G31 / Xe2)** over a **tinygrad Chestnut ASM2464 USB4 PCIe dock**.

Zero expert dropping, zero model repacking (direct safetensors reads — fits inside a 256 GB SSD with zero duplicate store), zero external GPU driver stack on macOS, full **131,072-token** context window (KDA linear attention + Group-32 Q8_0 DSA/MLA sparse attention), Tier-2.5 macOS unified page-cache decode acceleration with flat `0.00 MiB` swap growth, idle background tail-B70 restore, and **C=1..4** continuous batching.

## Three-Tier Exact Architecture (Sprint 9C)

1. **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4, `libb70native.dylib`, 2800 MHz)**
   - Bare-metal userspace MMIO / GGTT / PPGTT / CCS0 Lite-Restore FIFO ring driver over `libusb-1.0` (`b70_native.c`) with `2×256 KiB` zero-mid-fence pipelined USB4 H2D (**`496 MB/s`** verified byte-exact) and fused `512 KiB` D2H (`418 MB/s`).
   - Holds all **45 dense layers** (34 KDA linear-attention + 11 DSA/MLA sparse-attention + 3 dense MLPs + 42 shared experts + 90 mHC residual/stream transforms + 42 top-8 routers), LM head (`K=6`), 128K Group-32 `Q8_0` MLA KV cache + DSA KPool, 4-slot FP32 KDA recurrent states, **2,653 elastic hot routed experts** (multi-domain prior `stats_multidomain.json`, `+448` experts via Q8_0 KV & default `--mtp-k 0`), and 10 permanent USB4 prefill staging slots (`31.80 / 31.99 GiB`).
   - **84 zero-spill `grf_count=128` Xe2 kernels** (46 OpenCL + 38 ESIMD XMX DPAS, verified `spill=0, private=0, scratch=0, slm=0`; `b70_glm53_kernels.bin` + `esimd_bins/*.bin`), including 32-wide batched odd-K MUL1 K3/K5 DPAS, 4-row contiguous pool 2D-LSC Q8 MLA Score/Value DPAS, 16-way 4-pass DSA top-512 selection, and touched-only Q4 transport unpack.

2. **Tier 2 — Apple M4 Unified RAM + Metal GPU + BF16 SME (`libexl3metal_k3.dylib`, `exl3_amx_k3.h`)**
   - Permanent `425.2 MiB` all-12,096 expert scales pool + **784 mlocked cold routed-expert SLRU trellis slots** (`6.89 GiB`) disjoint from B70 VRAM + 48-slot (`432 MiB`) triple-buffered NVMe streaming ring.
   - Apple M4 Metal K=3 fused-decode `128×64` double-buffered `simdgroup_matrix` prefill & `tg32_n2` decode kernels running in parallel with B70 Xe2 XMX DPAS and 8-worker Apple M4 CPU BF16 SME (`exl3_amx_k3.h`), using an analytic global R-sorted heavy/light 3-engine wave scheduler (`pf_amx_pct=28`), overlapped `y_out` zero + streaming `pf_q4` unpack inside `b70_attn`, zero-copy fused `(y_metal + y_amx_bf16)` touched-only Q4 compaction, 4-slice pipelined `pack || h2dq4 || unpack`, and opportunistic idle background tail-B70 restore.

3. **Tier 2.5 + Tier 3 — macOS Unified Page Cache & Internal NVMe SSD (Zero Duplicate Storage)**
   - Decode misses use `F_NOCACHE=0` (`decode_cache=1`) to leverage unused macOS unified page cache while keeping prefill (`short_pf_cache_max=0`) strictly `F_NOCACHE=1` direct 16-thread `pread` from the 15 read-only Hugging Face `safetensors` shards (`turboderp/GLM-5.3-Flash-exl3`). Zero routed experts are ever dropped; `0.00 MiB` swap growth across 93.4K prefill and multi-wave concurrency sweeps.

## Verified Quality & Performance (Sprint 9C, Mac mini M4 16 GiB + 256 GB NVMe)

- **Quality parity (`score_ref_panel.py`, 8 prompts / 2,154 positions vs ExLlamaV3 reference):** `top1_agreement = 0.9828`, **`mean_kl_top20 = 0.00336`**; cross-engine `g53_selftest` passes all 5 checks (`B70_MB4=1.16e-3`, `Metal_PF=1.22e-3`, `Metal_DEC_C1/C4=1.38e-3`, `CPU_SME=4.35e-3`).
- **93.4K Cold Context Prefill (exact needle `58213` PASS):** **`464.1 tok/s` TTFT (`201.3 s`) / `460.2 tok/s` wall (`203.0 s`)** — **`2.18×`** faster than Sprint 4B baseline (`211 tok/s`, `442.4 s`), with `0.00 MiB` swap delta (`111.38 MiB` flat) and idle background tail-B70 restore (`14.7 s`).
- **Decode & Concurrency (`stats_multidomain.json` + `decode_cache=1`):** C=1 warmed up to **`2.76 tok/s`**, C=2 **`3.20 tok/s`** (`19.7 s` TTFT), C=4 **`3.74 tok/s`** decode / **`3.41 tok/s`** wall (`23.5 s` TTFT, **`3.25×`** faster TTFT vs baseline `76.5 s`).
- **Cold Startup:** **`78.2 s`** (`-32 s` vs baseline `110.2 s`, uploading `23.32 GiB` of 2,653 hot experts over `496 MB/s` pipelined USB4 + double-buffered NVMe).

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
