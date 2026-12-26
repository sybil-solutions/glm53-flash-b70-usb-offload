#!/usr/bin/env python3
"""Build compact binary manifest glm53_manifest.bin for glm53_engine.cpp.
Parses model.safetensors.index.json, all 15 shard headers, kpool_aux.safetensors,
mtp.safetensors, stats_own_dec.json, b70_glm53_kernels.bin, and all 33 esimd_bins/*.bin (< 2 s).
"""
import argparse, glob, json, os, struct, sys
from pathlib import Path


def _yaml(text):
    lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in text.splitlines() if l.strip() and l.strip() not in ("---", "...")]
    def scalar(s):
        s = s.strip()
        if s.startswith("[") and s.endswith("]"): return [scalar(x) for x in s[1:-1].split(",") if x.strip()]
        if s.startswith("'") and s.endswith("'"): return s[1:-1]
        if s in ("true", "false"): return s == "true"
        try: return int(s, 0)
        except ValueError: return s
    def block(i, ind):
        if lines[i][1].startswith("- "):
            out = []
            while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
                lines[i] = (ind + 2, lines[i][1][2:])
                item, i = block(i, ind + 2)
                out.append(item)
            return out, i
        out = {}
        while i < len(lines) and lines[i][0] == ind:
            k, _, v = lines[i][1].partition(":")
            i += 1
            if v.strip(): out[k] = scalar(v)
            elif i < len(lines) and (lines[i][0] > ind or (lines[i][0] == ind and lines[i][1].startswith("- "))):
                out[k], i = block(i, lines[i][0])
            else: out[k] = None
        return out, i
    return block(0, lines[0][0])[0]


class Kernel:
    def __init__(self, path, name):
        elf = Path(path).read_bytes()
        shoff = struct.unpack_from("<Q", elf, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
        secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
        def nm(s, tab=secs[shstrndx]):
            return elf[tab[4] + s[0] : elf.index(0, tab[4] + s[0])].decode()
        sec = {nm(s): s for s in secs}
        def body(s): return elf[s[4] : s[4] + s[5]]

        isa = bytearray(body(sec[f".text.{name}"]))
        symtab, strtab = sec.get(".symtab"), sec.get(".strtab")
        if f".rel.text.{name}" in sec:
            rel = body(sec[f".rel.text.{name}"])
            for k in range(len(rel) // 16):
                off, info = struct.unpack_from("<QQ", rel, 16 * k)
                st_name = struct.unpack_from("<I", elf, symtab[4] + (info >> 32) * 24)[0]
                sym = elf[strtab[4] + st_name : elf.index(0, strtab[4] + st_name)].decode()
                if sym != "__INTEL_PATCH_CROSS_THREAD_OFFSET_OFF_R0":
                    raise NotImplementedError(f"relocation {sym}")
                struct.pack_into("<I", isa, off, 0)
        self.isa = bytes(isa)
        info = next(k for k in _yaml(body(sec[".ze_info"]).decode())["kernels"] if k["name"] == name)
        env = info["execution_env"]
        self.name, self.simd = name, env["simd_size"]
        self.inline_size = env.get("inline_data_payload_size", 0)
        self.skip = env.get("offset_to_skip_per_thread_data_load", 0)
        self.slm_size = env.get("slm_size", 0)
        self.barrier_count = env.get("barrier_count", 0)
        self.grf_count = env.get("grf_count", 128)
        self.payload = info.get("payload_arguments", [])
        pt = info.get("per_thread_payload_arguments") or []
        self.local_channels = 0
        if pt:
            if len(pt) == 1 and pt[0].get("arg_type") == "packed_local_ids":
                self.local_channels = pt[0]["size"] // 64
            elif (len(pt) != 1 or pt[0].get("arg_type") != "local_id" or pt[0].get("offset") != 0
                  or pt[0].get("size") not in (64, 128, 192)):
                raise NotImplementedError(f"per-thread payload: {pt}")
            else:
                self.local_channels = pt[0]["size"] // 64
        self.ct_size = max((a["offset"] + a["size"] for a in self.payload), default=0)
        if self.slm_size or self.grf_count != 128:
            raise NotImplementedError(f"{name}: unsupported slm={self.slm_size} grf={self.grf_count}")
        for k in ("has_stack_calls", "private_size", "spill_size"):
            if env.get(k):
                raise NotImplementedError(f"{name}: execution_env.{k} = {env[k]} not supported")

TYPE_MAP = {
    "global_id_offset": 0, "local_size": 1, "enqueued_local_size": 1,
    "num_work_groups": 2, "global_size": 3, "work_dimensions": 4,
    "arg_bypointer": 5, "arg_byvalue": 6, "const_base": 7,
}

DTYPE_MAP = {
    "F16": 0,
    "BF16": 1,
    "F32": 2,
    "I16": 3,
    "U16": 3,
    "I32": 4,
    "U32": 4,
}

OCL_KERNELS = [
    "zero_u4", "copy_u4",
    "init_streams_bf16_to_f32", "init_streams_bf16_to_bf16",
    "xport4_pack_f16_to_q4", "xport4_unpack_add_f32", "xport4_unpack_add_f32_idx",
    "mhc_pre_partials_f32", "mhc_pre_finalize_norm_f32",
    "mhc_pre_sinkhorn_f32", "mhc_coll_sq_f32", "mhc_norm_scale_f32",
    "mhc_post_apply_f32", "mhc_contract_norm_f32",
    "mhc_bf16_to_f16_sq", "mhc_sinkhorn_from_mix", "mhc_sinkhorn_from_mix_sqp",
    "mhc_collapse_norm_bf16", "mhc_post_apply_bf16", "mhc_contract_norm_bf16",
    "kda_conv_silu_pf", "kda_conv_silu_multi", "kda_norm_gate_beta",
    "kda_conv_norm_gate_pf", "kda_conv_save_state_pf",
    "kda_conv_norm_gate_pf_f16", "kda_conv_save_state_pf_f16",
    "kda_conv_norm_gate_pf_f16_fg", "kda_conv_norm_gate_pf_f16_io16",
    "kda_delta_decode_multi", "kda_o_norm_sigmoid", "kda_o_norm_sigmoid_f16",
    "rmsnorm_f32_to_f16_batch", "mla_kv_norm_store", "mla_kv_norm_store_q8", "f32_reduce_splitk",
    "dsa_idx_q_fwht", "dsa_idx_k_layernorm",
    "dsa_kpool_compress_pf", "dsa_kpool_save_tail_pf", "dsa_kpool_update_multi",
    "dsa_idx_select_top512_expand", "dsa_idx_select_top512_expand_u16", "mla_softmax_sparse", "mla_softmax_sparse_f16",
    "swiglu_clamp_hadd_batch", "router_sigmoid_bias_top8",
    "moe_k3_had_gu_m1", "moe_k3_swiglu_hadd_m1", "moe_k3_combine_m1",
    "moe_k3_had_gu_grp", "moe_k3_swiglu_hadd_grp", "moe_k3_down_fwht_grp", "moe_csr_accum",
    "moe_vnni_had_gather", "moe_vnni_down_accum",
    "moe_vnni_gather_f16", "moe_vnni_down_accum_direct",
    "mtp_eh_norm_cat", "add_rmsnorm_f32_to_f16",
    "topk32_stage1_batch", "topk32_stage2_batch",
    "pack_batch_a_d2h",
    "mhc_post_and_pre_partials_f32", "router_b70_draft_top8", "router_b70_hyb_renorm", "pack_draft_out_d2h",
    "group_b70_draft_slots_mb4", "pack_batch_draft_out_d2h",
]

ESIMD_KERNELS = [
    "EsimdHadInBatch",
    "EsimdReduceFwhtBatch",
    "EsimdReduceFwhtF16Batch",
    "EsimdGemvK3",
    "EsimdGemvK4",
    "EsimdGemvK5",
    "EsimdGemvK6",
    "EsimdDpasK3MB4",
    "EsimdDpasK3MB8",
    "EsimdDpasK4MB4",
    "EsimdDpasK4MB8",
    "EsimdDpasK4MB64",
    "EsimdDpasK4MB32NT2",
    "EsimdDpasK5MB4",
    "EsimdDpasK5MB8",
    "EsimdDpasK5MB32",
    "EsimdDpasK5MB64",
    "EsimdDpasK5MB32NT2",
    "EsimdDpasK6MB4",
    "EsimdDpasK6MB8",
    "EsimdDequantK3Vnni",
    "EsimdDequantK4Vnni",
    "EsimdDequantK5Vnni",
    "EsimdGemmVnni32x32",
    "EsimdMoeK3GuM1",
    "EsimdMoeK3DownM1",
    "EsimdMoeK3GuMB4",
    "EsimdMoeK3DownMB4",
    "EsimdMoeK3GuGrp16",
    "EsimdMoeK3DownGrp16",
    "EsimdMoeK3GuGrp64",
    "EsimdMoeK3DownGrp64",
    "EsimdF16Gemm2D32x32",
    "EsimdF16Gemm2D64x16",
    "EsimdF16Gemm2D64x16OutF16",
    "EsimdF16GemvM1",
    "EsimdMlaHeadGemm32x32",
    "EsimdKdaDeltaPrefill4",
    "EsimdKdaDeltaPrefill4F16",
    "EsimdKdaDeltaPrefill8",
    "EsimdDsaIdxScoreDpas16x16",
    "EsimdDsaIdxScoreDpas32x16",
    "EsimdDsaIdxScoreDpas32x16U16",
    "EsimdMlaScoreDpas64x16",
    "EsimdMlaValueDpas64x16",
    "EsimdMlaScoreQ8Dpas64x16",
    "EsimdMlaValueQ8Dpas64x16",
    "EsimdMlaValueQ8Dpas16x64",
    "EsimdMhcBf16PreMixSq",
    "EsimdMlaValueQ8Dpas32x32",
    "EsimdKdaChunk16Prep",
    "EsimdKdaChunk16Dpas",
    "EsimdVnniFoldN",
    "EsimdVnniFoldK",
    "EsimdGemmVnniDirect32x32",
    "EsimdGemmVnniDirect32x32F16",
    "EsimdMlaScoreQ8Dpas64x16F16",
    "EsimdQuantK3ToQ2",
    "EsimdQuantK3ToQ1",
    "EsimdMoeQ2GuM1",
    "EsimdMoeQ2DownM1",
    "EsimdMoeQ2GuMB4",
    "EsimdMoeQ2DownMB4",
    "EsimdMoeQ1GuM1",
    "EsimdMoeQ1DownM1",
    "EsimdMoeQ1GuMB4",
    "EsimdMoeQ1DownMB4",
]

SC_EXPECTED_BYTES = [4096, 8192, 8192, 4096, 8192, 4096]  # d.suh, d.svh, g.suh, g.svh, u.suh, u.svh
TR_EXPECTED_BYTES = 3145728  # 3.000 MiB per projection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/glm53-flash-exl3-3.05bpw"))
    ap.add_argument("--work-dir",  default=os.path.expanduser("~/b70-glm53"))
    ap.add_argument("--prior",     default=None)
    ap.add_argument("--out",       default=None)
    args = ap.parse_args()

    model_dir = args.model_dir
    work_dir  = args.work_dir
    md_prior  = os.path.join(work_dir, "stats_multidomain.json")
    prior_path = args.prior or (md_prior if os.path.exists(md_prior) else os.path.join(work_dir, "stats_own_dec.json"))
    out_path   = args.out   or os.path.join(work_dir, "glm53_manifest.bin")
    ocl_path   = os.path.join(work_dir, "b70_glm53_kernels.bin")
    esimd_dir  = os.path.join(work_dir, "esimd_bins")

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    shard_files = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))
    assert len(shard_files) == 15, f"Expected 15 model shards, found {len(shard_files)}"
    kpool_path = os.path.join(model_dir, "kpool_aux.safetensors")
    mtp_path   = os.path.join(model_dir, "mtp.safetensors")
    assert os.path.exists(kpool_path), f"Missing {kpool_path}"
    shard_files.append(kpool_path)
    has_mtp = os.path.exists(mtp_path)
    if has_mtp:
        shard_files.append(mtp_path)

    shard_id = {os.path.basename(p): i for i, p in enumerate(shard_files)}
    hdrs = {}
    for p in shard_files:
        bn = os.path.basename(p)
        with open(p, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdrs[bn] = (8 + hl, json.loads(f.read(hl)))

    def loc(key, force_bn=None):
        bn = force_bn or idx[key]
        base, h = hdrs[bn]
        info = h[key]
        a, b = info["data_offsets"]
        dt = DTYPE_MAP[info["dtype"]]
        return (shard_id[bn], base + a, b - a, dt)

    named = {}
    def add(alias, key, force_bn=None):
        named[alias] = loc(key, force_bn)

    add("embed_tokens",    "model.language_model.embed_tokens.weight")
    add("final_norm",      "model.language_model.norm.weight")
    add("lm_head.trellis", "lm_head.trellis")
    add("lm_head.suh",     "lm_head.suh")
    add("lm_head.svh",     "lm_head.svh")

    for l in range(45):
        lp = f"model.language_model.layers.{l}"
        for site in ("attn", "ffn"):
            add(f"L{l}.hc_{site}.base",  f"{lp}.hc_{site}_base")
            add(f"L{l}.hc_{site}.fn",    f"{lp}.hc_{site}_fn")
            add(f"L{l}.hc_{site}.scale", f"{lp}.hc_{site}_scale")
        add(f"L{l}.input_ln", f"{lp}.input_layernorm.weight")
        add(f"L{l}.post_ln",  f"{lp}.post_attention_layernorm.weight")

        if l % 4 != 3:
            # KDA layer (34 layers)
            for p in ("qkv_proj", "o_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.kda.{p}.{s}", f"{lp}.self_attn.{p}.{s}")
            for alias_s, key_s in (
                ("f_a_proj", "f_a_proj.weight"),
                ("f_b_proj", "f_b_proj.weight"),
                ("g_a_proj", "g_a_proj.weight"),
                ("g_b_proj", "g_b_proj.weight"),
                ("b_proj",   "b_proj.weight"),
                ("conv1d",   "conv1d.weight"),
                ("A_log",    "A_log"),
                ("dt_bias",  "dt_bias"),
                ("o_norm",   "o_norm.weight"),
            ):
                add(f"L{l}.kda.{alias_s}", f"{lp}.self_attn.{key_s}")
        else:
            # DSA/MLA layer (11 layers: 3,7,11,15,19,23,27,31,35,39,43)
            for alias_p, key_p in (
                ("q_a_proj",  "q_a_proj"),
                ("q_b_proj",  "q_b_proj"),
                ("kv_a_proj", "kv_a_proj_with_mqa"),
                ("o_proj",    "o_proj"),
                ("wq_b",      "indexer.wq_b"),
            ):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.dsa.{alias_p}.{s}", f"{lp}.self_attn.{key_p}.{s}")
            for alias_s, key_s in (
                ("q_a_ln",       "q_a_layernorm.weight"),
                ("kv_a_ln",      "kv_a_layernorm.weight"),
                ("kv_b_proj",    "kv_b_proj.weight"),
                ("wk",           "indexer.wk.weight"),
                ("weights_proj", "indexer.weights_proj.weight"),
                ("k_norm_w",     "indexer.k_norm.weight"),
                ("k_norm_b",     "indexer.k_norm.bias"),
            ):
                add(f"L{l}.dsa.{alias_s}", f"{lp}.self_attn.{key_s}")
            add(f"L{l}.dsa.kpool_ape",  f"{lp}.self_attn.indexer.index_kpool_compress_ape",  force_bn="kpool_aux.safetensors")
            add(f"L{l}.dsa.kpool_gate", f"{lp}.self_attn.indexer.index_kpool_compress_gate", force_bn="kpool_aux.safetensors")

        if l < 3:
            for p in ("gate_proj", "up_proj", "down_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.mlp.{p}.{s}", f"{lp}.mlp.{p}.{s}")
        else:
            add(f"L{l}.router_w", f"{lp}.mlp.gate.weight")
            add(f"L{l}.router_b", f"{lp}.mlp.gate.e_score_correction_bias")
            for p in ("gate_proj", "up_proj", "down_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.shared.{p}.{s}", f"{lp}.mlp.shared_experts.{p}.{s}")

    # MTP layer (layers.45 inside mtp.safetensors)
    if has_mtp:
        mp = "model.language_model.layers.45"
        for alias_s, key_s in (
            ("enorm",       "enorm.weight"),
            ("hnorm",       "hnorm.weight"),
            ("input_ln",    "input_layernorm.weight"),
            ("post_ln",     "post_attention_layernorm.weight"),
            ("shared_norm", "shared_head.norm.weight"),
            ("router_w",    "mlp.gate.weight"),
            ("router_b",    "mlp.gate.e_score_correction_bias"),
        ):
            add(f"mtp.{alias_s}", f"{mp}.{key_s}", force_bn="mtp.safetensors")
        for s in ("trellis", "suh", "svh"):
            add(f"mtp.eh_proj.{s}", f"{mp}.eh_proj.{s}", force_bn="mtp.safetensors")
        for alias_p, key_p in (
            ("q_a_proj",  "q_a_proj"),
            ("q_b_proj",  "q_b_proj"),
            ("kv_a_proj", "kv_a_proj_with_mqa"),
            ("o_proj",    "o_proj"),
            ("wq_b",      "indexer.wq_b"),
        ):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.dsa.{alias_p}.{s}", f"{mp}.self_attn.{key_p}.{s}", force_bn="mtp.safetensors")
        for alias_s, key_s in (
            ("q_a_ln",       "q_a_layernorm.weight"),
            ("kv_a_ln",      "kv_a_layernorm.weight"),
            ("kv_b_proj",    "kv_b_proj.weight"),
            ("wk",           "indexer.wk.weight"),
            ("weights_proj", "indexer.weights_proj.weight"),
            ("k_norm_w",     "indexer.k_norm.weight"),
            ("k_norm_b",     "indexer.k_norm.bias"),
            ("kpool_ape",    "indexer.index_kpool_compress_ape"),
            ("kpool_gate",   "indexer.index_kpool_compress_gate"),
        ):
            add(f"mtp.dsa.{alias_s}", f"{mp}.self_attn.{key_s}", force_bn="mtp.safetensors")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.shared.{p}.{s}", f"{mp}.mlp.shared_experts.{p}.{s}", force_bn="mtp.safetensors")

    # Build 12,096 main experts (+ 288 MTP experts if present -> 12,384 total)
    experts = []
    n_contig = 0
    n_split  = 0
    def collect_expert(layer_idx, e, force_bn=None):
        nonlocal n_contig, n_split
        ep = f"model.language_model.layers.{layer_idx}.mlp.experts.{e}"
        sc_keys = [
            f"{ep}.down_proj.suh", f"{ep}.down_proj.svh",
            f"{ep}.gate_proj.suh", f"{ep}.gate_proj.svh",
            f"{ep}.up_proj.suh",   f"{ep}.up_proj.svh",
        ]
        tr_keys = [
            f"{ep}.down_proj.trellis",
            f"{ep}.gate_proj.trellis",
            f"{ep}.up_proj.trellis",
        ]
        sc_sid, sc_off = [], []
        for idx_s, k in enumerate(sc_keys):
            sid, off, nb, dt = loc(k, force_bn)
            assert nb == SC_EXPECTED_BYTES[idx_s] and dt == 0, f"Bad scale {k}: nb={nb} dt={dt}"
            sc_sid.append(sid); sc_off.append(off)
        tr_sid, tr_off = [], []
        for k in tr_keys:
            sid, off, nb, dt = loc(k, force_bn)
            assert nb == TR_EXPECTED_BYTES, f"Bad trellis {k}: nb={nb}"
            tr_sid.append(sid); tr_off.append(off)
        contig = 1 if (tr_sid[0] == tr_sid[1] == tr_sid[2] and
                       tr_off[1] == tr_off[0] + TR_EXPECTED_BYTES and
                       tr_off[2] == tr_off[0] + 2 * TR_EXPECTED_BYTES) else 0
        if layer_idx < 45:
            if contig: n_contig += 1
            else: n_split += 1
        experts.append((sc_sid, sc_off, tr_sid, tr_off, contig))

    for l in range(3, 45):
        for e in range(288):
            collect_expert(l, e)
    assert len(experts) == 12096
    if has_mtp:
        for e in range(288):
            collect_expert(45, e, force_bn="mtp.safetensors")
        assert len(experts) == 12384

    # Build frequency-ranked prior order for all 12,096 main experts (li = l - 3, global = li * 288 + e)
    prior_raw = json.load(open(prior_path))
    if isinstance(prior_raw, dict) and "keys" in prior_raw:
        seen = set(); prior = []
        for k in prior_raw["keys"]:
            if 0 <= k < 12096 and k not in seen:
                seen.add(k); prior.append(k)
        for k in range(12096):
            if k not in seen: prior.append(k)
    else:
        scored = []
        for li in range(42):
            l = li + 3
            arr = prior_raw.get(f"model.language_model.layers.{l}.mlp", [0.0] * 288)
            assert len(arr) == 288
            for e, sc in enumerate(arr):
                scored.append((float(sc), li * 288 + e))
        scored.sort(key=lambda x: (-x[0], x[1]))
        prior = [idx_e for _, idx_e in scored]
    assert len(prior) == 12096

    # Parse OpenCL ZEBin ELF (.data.const + all 42 OpenCL kernels)
    elf = Path(ocl_path).read_bytes()
    shoff, = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3a)
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    st = secs[shstrndx]
    nm = lambda s: elf[st[4]+s[0]:elf.index(0, st[4]+s[0])].decode()
    sec = {nm(s): s for s in secs}
    const_bytes = elf[sec[".data.const"][4]:sec[".data.const"][4]+sec[".data.const"][5]] if ".data.const" in sec else b""

    kernels_out = []
    for kname in OCL_KERNELS:
        k = Kernel(ocl_path, kname)
        pargs = []
        for a in k.payload:
            if a["arg_type"] in TYPE_MAP:
                pargs.append((TYPE_MAP[a["arg_type"]], a.get("arg_index", 0), a["offset"], a["size"], a.get("source_offset", 0)))
        kernels_out.append((kname, k.simd, k.inline_size, k.skip, k.local_channels, k.ct_size, pargs, k.isa))

    # Parse all 33 ESIMD ZEBins
    for kname in ESIMD_KERNELS:
        path = os.path.join(esimd_dir, f"{kname}.bin")
        assert os.path.exists(path), f"Missing ESIMD ZEBin {path}"
        sym = f"_ZTS{len(kname)}{kname}"
        k = Kernel(path, sym)
        pargs = []
        for a in k.payload:
            if a["arg_type"] in TYPE_MAP:
                pargs.append((TYPE_MAP[a["arg_type"]], a.get("arg_index", 0), a["offset"], a["size"], a.get("source_offset", 0)))
        kernels_out.append((kname, k.simd, k.inline_size, k.skip, k.local_channels, k.ct_size, pargs, k.isa))

    # Serialize binary manifest G53M v1
    buf = bytearray()
    buf += struct.pack("<4sIIIIII", b"G53M", 1, len(shard_files), len(named), len(experts), len(kernels_out), 1 if has_mtp else 0)
    for p in shard_files:
        pb = p.encode("utf-8")
        buf += struct.pack("<I", len(pb)) + pb
    for name, (sid, off, nb, dt) in sorted(named.items()):
        nb_name = name.encode("utf-8")
        buf += struct.pack("<IIIQQ", len(nb_name), sid, dt, off, nb) + nb_name
    for sc_sid, sc_off, tr_sid, tr_off, contig in experts:
        buf += struct.pack("<6I6Q3I3QI", *sc_sid, *sc_off, *tr_sid, *tr_off, contig)
    buf += struct.pack(f"<{len(prior)}I", *prior)
    buf += struct.pack("<I", len(const_bytes)) + const_bytes
    for kname, simd, insz, skip, lch, ctsz, pargs, isa in kernels_out:
        kb = kname.encode("utf-8")
        buf += struct.pack("<I", len(kb)) + kb
        buf += struct.pack("<IIIIIII", simd, insz, skip, lch, ctsz, len(pargs), len(isa))
        for at, ai, off, sz, soff in pargs:
            buf += struct.pack("<iiIII", at, ai, off, sz, soff)
        buf += isa

    Path(out_path).write_bytes(bytes(buf))
    print(f"Wrote {out_path}: {len(buf)/1024:.1f} KiB "
          f"({len(named)} dense tensors, {len(experts)} experts [main: {n_contig} contig, {n_split} split; mtp={has_mtp}], "
          f"{len(kernels_out)} B70 kernels, const={len(const_bytes)} B)")

if __name__ == "__main__":
    main()
