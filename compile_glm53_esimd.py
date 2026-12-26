#!/usr/bin/env python3
"""Compile all GLM-5.3-Flash B70 Xe2 ESIMD kernels in parallel on sero-omarchy (strata-sycl-dev:latest)
and strictly assert grf_count=128, ZERO spills, ZERO scratch, ZERO SLM for every kernel!
"""
import concurrent.futures, os, re, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_LOCAL = ROOT / "b70_glm53_esimd.cpp"
OUT_DIR   = ROOT / "esimd_bins"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KERNELS = [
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

def extract_zebin(so_bytes: bytes, kname: str) -> bytes:
    # Scan for embedded ZEBin ELF (magic \x7fELF, e_type == 0xFF00..0xFFFF or containing .ze_info & kname)
    pos = 0
    hits = []
    while True:
        idx = so_bytes.find(b"\x7fELF\x02\x01\x01", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 > len(so_bytes):
            continue
        e_shoff = struct.unpack_from("<Q", so_bytes, idx + 40)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", so_bytes, idx + 58)
        if e_shentsize != 64 or e_shnum < 3 or e_shnum > 200:
            continue
        end = idx + e_shoff + e_shnum * 64
        if end > len(so_bytes) or end <= idx + 64:
            continue
        blob = so_bytes[idx:end]
        if b".ze_info" in blob and kname.encode() in blob:
            hits.append(blob)
    if not hits:
        raise RuntimeError(f"No embedded ZEBin ELF found for {kname}")
    return hits[-1]

def check_ze_info(blob: bytes, kname: str):
    # Parse ELF sections to find .ze_info
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shnum, e_shstrndx = struct.unpack_from("<HH", blob, 60)
    shstr_off = struct.unpack_from("<Q", blob, e_shoff + e_shstrndx * 64 + 24)[0]
    ze_text = None
    for i in range(e_shnum):
        sh = e_shoff + i * 64
        nm_off = struct.unpack_from("<I", blob, sh)[0]
        nm_end = blob.index(b"\x00", shstr_off + nm_off)
        nm = blob[shstr_off + nm_off:nm_end].decode("ascii", "ignore")
        if nm == ".ze_info":
            off, sz = struct.unpack_from("<QQ", blob, sh + 24)
            ze_text = blob[off:off + sz].decode("utf-8", "ignore")
            break
    if not ze_text:
        raise RuntimeError(f"{kname}: missing .ze_info")
    grf = re.search(r"grf_count:\s*(\d+)", ze_text)
    spill = re.search(r"spill_mem_size:\s*(\d+)", ze_text)
    scratch = re.search(r"scratch_mem_size:\s*(\d+)", ze_text)
    slm = re.search(r"slm_size:\s*(\d+)", ze_text)
    g = int(grf.group(1)) if grf else -1
    sp = int(spill.group(1)) if spill else 0
    sc = int(scratch.group(1)) if scratch else 0
    sl = int(slm.group(1)) if slm else 0
    return g, sp, sc, sl

def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else KERNELS
    # Copy source to sero-omarchy:/tmp/glm53_build/
    subprocess.run(["ssh", "-o", "BatchMode=yes", "sero-omarchy", "mkdir -p /tmp/glm53_build"], check=True)
    subprocess.run(["scp", "-q", str(SRC_LOCAL), "sero-omarchy:/tmp/glm53_build/b70_glm53_esimd.cpp"], check=True)

    # Compile selected kernels in parallel inside one docker container on sero-omarchy!
    klist = " ".join(targets)
    cmd = f"""docker run --rm --entrypoint /bin/bash -v /tmp/glm53_build:/work strata-sycl-dev:latest -c '
export PATH=/opt/intel/oneapi/compiler/2026.1/bin:$PATH
compile_one() {{
  k=$1
  icpx -fsycl -fsycl-targets=spir64_gen -DK_$k \
    -Xs "-device bmg -options -vc-codegen -internal_options -ze-intel-128-GRF-per-thread" \
    -O3 -shared -fPIC /work/b70_glm53_esimd.cpp -o /work/$k.so 2>&1 || return 1
}}
export -f compile_one
printf "%s\\n" {klist} | xargs -P 12 -I{{}} bash -c "compile_one {{}} || exit 255"
'"""
    print(f"Compiling {len(targets)} ESIMD kernel(s) on sero-omarchy (P=12)...", flush=True)
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "sero-omarchy", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print("COMPILE FAILED:\n", r.stdout, r.stderr)
        sys.exit(1)
    comb = (r.stdout or "") + "\n" + (r.stderr or "")
    if re.search(r"spill\s+memory|register\s+spill", comb, re.I):
        print("COMPILE SPILL DETECTED (HARD FAIL — VC spills hang b70_native!):\n", comb)
        sys.exit(1)

    # Extract ZEBin ELFs remotely and copy back compact .bin files
    extract_py = r'''
import os, re, struct, sys
out_dir = "/tmp/glm53_build/bins"
os.makedirs(out_dir, exist_ok=True)
bad = 0
for k in sys.argv[1:]:
    so = open(f"/tmp/glm53_build/{k}.so", "rb").read()
    pos = 0; hits = []
    while True:
        idx = so.find(b"\x7fELF\x02\x01\x01", pos)
        if idx < 0: break
        pos = idx + 4
        if idx + 64 > len(so): continue
        e_shoff = struct.unpack_from("<Q", so, idx + 40)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", so, idx + 58)
        if e_shentsize != 64 or e_shnum < 3 or e_shnum > 200: continue
        end = idx + e_shoff + e_shnum * 64
        if end > len(so) or end <= idx + 64: continue
        blob = so[idx:end]
        if b".ze_info" in blob and k.encode() in blob:
            hits.append(blob)
    if not hits:
        print(f"FAIL {k}: no zebin found"); bad += 1; continue
    blob = hits[-1]
    open(f"{out_dir}/{k}.bin", "wb").write(blob)
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shnum, e_shstrndx = struct.unpack_from("<HH", blob, 60)
    shstr_off = struct.unpack_from("<Q", blob, e_shoff + e_shstrndx * 64 + 24)[0]
    ze_text = ""
    for i in range(e_shnum):
        sh = e_shoff + i * 64
        nm_off = struct.unpack_from("<I", blob, sh)[0]
        nm_end = blob.index(b"\x00", shstr_off + nm_off)
        if blob[shstr_off + nm_off:nm_end] == b".ze_info":
            off, sz = struct.unpack_from("<QQ", blob, sh + 24)
            ze_text = blob[off:off + sz].decode("utf-8", "ignore")
            break
    g = int(re.search(r"grf_count:\s*(\d+)", ze_text).group(1)) if re.search(r"grf_count:\s*(\d+)", ze_text) else -1
    sp = int(re.search(r"spill_mem_size:\s*(\d+)", ze_text).group(1)) if re.search(r"spill_mem_size:\s*(\d+)", ze_text) else 0
    sc = int(re.search(r"scratch_mem_size:\s*(\d+)", ze_text).group(1)) if re.search(r"scratch_mem_size:\s*(\d+)", ze_text) else 0
    sl = int(re.search(r"slm_size:\s*(\d+)", ze_text).group(1)) if re.search(r"slm_size:\s*(\d+)", ze_text) else 0
    ok = (g == 128 and sp == 0 and sc == 0 and sl == 0)
    status = "OK" if ok else "BAD"
    if not ok: bad += 1
    print(f"  {status:3s} {k:28s} size={len(blob):6d} B  grf={g} spill={sp} scratch={sc} slm={sl}")
sys.exit(1 if bad else 0)
'''
    r2 = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "sero-omarchy", "python3 - " + klist],
        input=extract_py, text=True, capture_output=True
    )
    print(r2.stdout)
    if r2.stderr:
        print(r2.stderr)
    if r2.returncode != 0:
        print("GUARDRAIL CHECK FAILED (spills/scratch/slm/grf!=128)!")
        sys.exit(1)

    subprocess.run(["rsync", "-az", "sero-omarchy:/tmp/glm53_build/bins/", str(OUT_DIR) + "/"], check=True)
    print(f"ALL {len(targets)} ESIMD ZEBin(s) verified & synced to {OUT_DIR}!")

if __name__ == "__main__":
    main()
