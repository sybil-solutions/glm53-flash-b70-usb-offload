# GLM-5.3-Flash EXL3 3.05 bpw — Mac mini M4 + Intel Arc Pro B70 (USB4) Speed-Climb Plan & Ledger

## Three-Tier Bare-Metal Architecture

- **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM via Chestnut ASM2464 USB4, `libb70native.dylib`, 2800 MHz):**
  - All **45 dense layers** (34 KDA linear-attention + 11 DSA/MLA sparse-attention + 3 dense MLPs + 42 shared experts + 90 mHC residual/stream transforms + 42 top-8 routers), LM head (K=6), 128K FP16 MLA KV cache + DSA KPool, 4-slot KDA recurrent states, whole-resident **MTP Layer 45** + all 288 MTP experts, **2,205 elastic hot routed experts** + 8 permanent USB4 prefill staging slots (`31.80 / 31.99 GiB`).
  - **76 compiled zero-spill `grf_count=128` Xe2 kernels** (43 OpenCL + 33 ESIMD XMX DPAS, `spill=0, private=0, scratch=0, slm=0`).
  - Pipelined `0xF2`-first USB4 H2D (`362.6 MB/s` verified byte-exact, 19.38 GiB upload in `58.2 s`, full startup `READY` in `97.8 s`).
- **Tier 2 — Apple Mac mini M4 (16 GiB Unified RAM, `libexl3metal_k3.dylib` + `exl3_amx_k3.h`):**
  - Permanent `425.2 MiB` all-12,096 expert scales pool.
  - **900 mlocked cold SLRU trellis slots** (`7.91 GiB`) computed in parallel on Apple M4 Metal (`tg32_n2` + `uchar4` `cb_mul1_h`, `45.2 GB/s` on random K=3 trellis bytes) and 6-worker Apple M4 CPU BF16 SME (`exl3_amx_k3.h`).
  - 32-slot (`288 MiB`) NVMe ring reused as a 32-slot circular prefetch victim cache during decode.
- **Tier 3 — Internal 256 GB NVMe SSD (Zero Duplicate Storage):**
  - Direct `F_NOCACHE=1` 16-thread `pread` from the 15 read-only Hugging Face safetensors shards (`turboderp/GLM-5.3-Flash-exl3@332ab457b709b7ba30dd9a448be5de03b80a7ac9`, `116.66 GiB`), plus dedicated `F_NOCACHE=0` OS-cached `emb_fd` for token embeddings.
  - Zero routed experts are ever dropped; every router miss is computed accurately.

## Measured Hardware Physics Ceilings (Mac mini M4 16 GiB + 256 GB NVMe + B70 USB4)

1. **NVMe Random 9 MiB Read Ceiling (`2.23–2.32 GB/s`):**
   - Directly measured across all 15 shards (`F_NOCACHE=1`): `QD=1 -> 1.95 GB/s`, `QD=2 -> 2.12 GB/s`, `QD=4 -> 2.23 GB/s`, `QD=8 -> 2.11 GB/s`, `QD=16 -> 2.12 GB/s` (`~4.1 ms/expert`).
   - With `2,205` B70 + `900` RAM = `3,105` cached experts (`25.7%` of 12,096), warmed prose decode still incurs `~18.5–22%` NVMe misses (`~62–74` experts/tok = `~585–700 MB/tok`), imposing an absolute SSD I/O ceiling of **`~3.2–3.8 tok/s`** (achieved **`3.04 tok/s`** warmed = ~85% of SSD ceiling).
2. **Three-Engine Prefill Ceiling (`~7.1–7.5 TFLOPS` sustained):**
   - GLM-5.3-Flash requires `31.9 GFLOP/tok` (`4.0x` Qwen3.8). At 93.4K tokens, all three engines run balanced (`92–100%` utilization): B70 MoE (`~144 s`, USB4 H2D-limited @ `363 MB/s`) `||` Apple M4 Metal (`~154 s`, ALU-limited) `||` Apple M4 CPU SME (`~157 s`, SME-limited) + B70 Attention (`~112 s`) + USB4 activations (`~48 s`), yielding a physical ceiling of **`~223–240 tok/s`**.
3. **Apple Silicon Wired Memory Ceiling (`~10.67 GiB` on 16 GiB Mac mini):**
   - Setting `ram_slots >= 1000` (`>= 8.8 GiB` mlocked + `~1.5 GiB` scratch) triggers a `6.0 GiB` macOS swap storm during 93.4K prefill. Reclaiming `>1.1 GiB` of host/Metal/AMX scratch (lazy prefill arenas, zero-copy `pf_q4`, `NVME_RING_SLOTS=32`) and defaulting to `ram_slots = 900` (`7.91 GiB` mlocked) keeps swap bounded (`0.5–2.1 GiB`).

## Speed-Climb Ledger (Sprints 1–4)

| Sprint | Key Changes | B70 / RAM | Decode (Warmed) | Prefill (11K / 46K / 93K) | Quality / Verification |
|---|---|---|---|---|---|
| **Sprint 1 (Baseline)** | Initial 3-tier bare-metal bring-up, 76 zero-spill Xe2 kernels, `EsimdDsaIdxScoreDpas16x16` + vectorized top-512 expand (`93.4K DSA 156.6 -> 63.3 ms`, 2.47x) | 2,205 / 900 | `1.09 tok/s` | Bring-up baseline | `g53_selftest == 0`, ref panel parity `top1=0.985, KL=0.0037` |
| **Sprint 2** | Pre-recorded KDA/Dense/MTP static VRAM batches (`attn 90.4 -> 73.3 ms/t`), surgical top-1 `L+1` NVMe prefetch (`nvme 341.6 -> 243.0 ms/t`), Confidence-Gated Adaptive MTP (`k=4, c=0.60/0.45`, `acc=2.71`), `C=4` concurrent `step_multi` | 2,205 / 900 | **`3.04 tok/s`** (**2.79x**; `b70=68.3%, ram=13.2%, miss=18.5%`) | `C=4` cold agg `1.96 tok/s` (`attn=33.9 ms/t`) | **40/40 exact greedy parity** (`k=0` vs adaptive `k=4`), `g53_selftest == 0` |
| **Sprint 3** | Fixed `0xF2`-first pipelined USB4 H2D (`362.6 MB/s`, startup upload `76.7 -> 58.0 s`, `READY 97.3 s`), M4 Metal `tg32_n2` + `uchar4` `cb_mul1_h` (`33.4 -> 45.2 GB/s`, +35.3%), zero-copy `pf_q4` + lazy Metal/AMX scratch (`-1.1 GiB` RAM), 3-way balanced 93.4K prefill | 2,205 / 850 | `c=0.40/0.25 -> acc=3.00`, `attn=36.4 ms/t` | `130.6` / `197.8` / **`223.2 tok/s`** (`418.5 s` @ 93.4K, 92–100% 3-way balanced) | **40/40 exact greedy parity**, swap `522 MiB` decode / `2.11 GiB` 93K |
| **Sprint 4 (Final)** | Reverted `pf_scale_m=0` (`pf_lim=1` optimal for 2.23 GB/s SSD), closed-form 3-engine balanced `eff_b70_pct(T)` (`11K->12%, 46K->35%, 93K->50%`), async chunked prefill B70 submits (eliminated ~8,000 sync USB fence polls @ 93.4K), `ram_slots=900`, `mtp_conf=0.45/0.25` | 2,205 / 900 | Final verified below | Final verified below | `g53_selftest == 0`, ref panel `top1=0.9847, mean_kl_top20=0.00369` (2,154 pos) |

## Rejected Experiments (Kept Out of Production)

- **128 KiB Metal `half` LUT for K=3 dequant:** Thrashed Apple M4 L1 cache on random trellis bytes (`19.2 GB/s` vs `45.2 GB/s` for `uchar4` ALU `cb_mul1_h` + `tg32_n2`).
- **`pf_ahead_max >= 2` / `pf_scale_m = 1`:** Two 9 MiB prefetches (`8.5 ms`) exceeded the `6–7 ms` idle SSD window and regressed `nvme` by `+40 ms/t`.
- **`ram_slots >= 1000`:** Triggered a `6.02 GiB` macOS swap storm at 93.4K prefill.
