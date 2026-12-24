# glm53-flash-b70-usb-offload

Bare-metal three-tier EXL3 inference engine for **GLM-5.3-Flash (EXL3 3.05 bpw, ~117 GiB)** on an **Apple Mac mini M4 (16 GiB unified RAM)** paired with an **Intel Arc Pro B70 (32 GiB VRAM, Battlemage BMG-G31 / Xe2)** over a **tinygrad Chestnut ASM2464 USB4 PCIe dock**.

Zero expert dropping, zero model repacking (direct safetensors reads — fits inside a 256 GB SSD with zero duplicate store), zero external GPU driver stack on macOS, full **131,072-token** context window (KDA linear attention + DSA/MLA sparse attention), confidence-gated **whole-resident MTP Layer 45** speculative decoding (`K=4`), and **C=1..4** continuous batching.

## Three-Tier Exact Architecture

1. **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4, `libb70native.dylib`, 2800 MHz)**
   - Bare-metal userspace MMIO / GGTT / PPGTT / CCS0 Lite-Restore FIFO ring driver over `libusb-1.0` (`b70_native.c`) with `0xF2`-first pipelined USB4 H2D (`362.6 MB/s` verified byte-exact).
   - Holds all **45 dense layers** (34 KDA linear-attention + 11 DSA/MLA sparse-attention + 3 dense MLPs + 42 shared experts + 90 mHC residual/stream transforms + 42 top-8 routers), LM head (`K=6`), 128K FP16 MLA KV cache + DSA KPool, 4-slot KDA recurrent states, whole-resident **MTP Layer 45** + all 288 MTP experts, **2,205 elastic hot routed experts**, and 8 permanent USB4 prefill staging slots (`31.80 / 31.99 GiB`).
   - **76 zero-spill `grf_count=128` Xe2 kernels** (43 OpenCL + 33 ESIMD XMX DPAS, verified `spill=0, private=0, scratch=0, slm=0`; `b70_glm53_kernels.bin` + `esimd_bins/*.bin`).

2. **Tier 2 — Apple M4 Unified RAM + Metal GPU + BF16 SME (`libexl3metal_k3.dylib`, `exl3_amx_k3.h`)**
   - Permanent `425.2 MiB` all-12,096 expert scales pool + **900 mlocked cold routed-expert SLRU trellis slots** (`7.91 GiB`) disjoint from B70 VRAM + 32-slot (`288 MiB`) NVMe streaming ring reused as a circular prefetch victim cache during decode.
   - Apple M4 Metal K=3 trellis decode/prefill (`tg32_n2` + `uchar4` `cb_mul1_h`, `45.2 GB/s` on random trellis bytes) running in parallel with B70 Xe2 XMX DPAS, 6-worker Apple M4 CPU BF16 SME (`exl3_amx_k3.h`), and surgical top-1 `L+1` NVMe prefetch.
   - During Layer-Major cold prefill, dynamically balances cold routed experts across all 3 engines (B70 USB4 staging `||` Apple M4 Metal `||` Apple M4 CPU SME) using a closed-form context-length schedule `eff_b70_pct(T)`.

3. **Tier 3 — Internal NVMe SSD (Zero Duplicate Storage)**
   - Reads cold tail experts directly via `F_NOCACHE=1` 16-thread `pread` from the 15 read-only Hugging Face `safetensors` shards (`turboderp/GLM-5.3-Flash-exl3`) plus dedicated `F_NOCACHE=0` OS-cached reads for token embeddings. Zero routed experts are ever dropped.

## Verified Quality & Hardware Physics Ceilings (Mac mini M4 16 GiB + 256 GB NVMe)

- **Quality parity (`score_ref_panel.py`, 8 prompts / 2,154 positions vs ExLlamaV3 reference):** `top1_agreement = 0.9847`, `mean_kl_top20 = 0.00369`; 40/40 exact greedy token parity between `mtp_k=0` and confidence-gated adaptive `mtp_k=4`; cross-engine `g53_selftest` passes all 5 checks (`B70_MB4=1.10e-3`, `Metal_PF=1.18e-3`, `Metal_DEC_C1/C4=1.29e-3`, `CPU_SME=4.02e-3`).
- **NVMe decode ceiling:** With `2,205` B70 + `900` RAM = `3,105` cached experts (`25.7%` of 12,096), warmed prose decode still incurs `~18.5–22%` NVMe misses (`~585–700 MB/tok`). The Mac mini M4 256 GB SSD saturates at **`2.23–2.32 GB/s`** random 9 MiB reads (`QD=4`), placing an absolute SSD physics ceiling of `~3.2–3.8 tok/s` (measured warmed decode up to **`3.04 tok/s`**, `2.79x` over Sprint 1 baseline `1.09 tok/s`).
- **3-engine prefill ceiling:** GLM-5.3-Flash requires `31.9 GFLOP/tok` (`4.0x` Qwen3.8). At 17.9K–93.4K cold unique-filler context, all three engines run balanced (`92–100%` overlap) at **`174–223+ tok/s`** (`~7.1–7.5 TFLOPS` sustained + B70 attention + USB4 activation transfer).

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

# 3. Start the OpenAI-compatible server (128K context, C=1..4 continuous batching, MTP K=4)
python3 serve_glm53.py \
  --model-dir /path/to/GLM-5.3-Flash-exl3 \
  --b70-dir "$(pwd)" \
  --b70-experts -1 \
  --ram-slots 900 \
  --max-ctx 131072 \
  --mtp-k 4 \
  --reasoning-effort low \
  --host 127.0.0.1 \
  --port 8080
```

## Endpoints

- `GET /health` — live readiness, VRAM/RAM slot counts, tier hit rates, prefetch hits, MTP accept length, and per-stage `ms` telemetry.
- `GET /v1/models` — served model listing (`glm-5.3-flash`).
- `POST /tokenize` — exact tokenizer counting.
- `POST /v1/chat/completions` — streaming & non-streaming OpenAI chat API with `chat_template.jinja`, `<think>...</think>` -> `reasoning_content` separation, and GLM `<tool_call>` -> OpenAI `tool_calls` parsing.
- `POST /v1/completions` — raw text completions.
- `POST /generate` — SGLang-compatible teacher-forced top-K logprob endpoint for `score_ref_panel.py`.

## License

MIT
