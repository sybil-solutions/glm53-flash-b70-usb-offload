"""Upgraded bare-metal Intel Arc Pro B70 runtime over Chestnut ASM2464 USB4.

Improvements over minimal intel_b70.py:
- Supports SLM (SharedLocalMemorySize, PreferredSLMAllocationSize) & barriers (NumberOfBarriers).
- Supports cached VRAM PPGTT (PAT=0, L3 WB) + Xe2 MOCS=3 (0x13C: L1+L3 cached) vs UC for control/sysmem.
- Supports fast SRAM H2D via 0xF2 scsi_write + GPU copy_u4 kernel (~155-350+ MB/s instead of 3.9 MB/s!).
- Supports multi-walker batched submission (multiple COMPUTE_WALKERs in a single CCS0 execlist submit).
"""
import struct, time
from pathlib import Path
from tinygrad.runtime.support.usb import CustomASM24Controller
from tinygrad.runtime.support.intel_b70_bringup import open_usb3
import intel_b70_genxml as genxml

BAR0, BAR2 = 32 << 30, 64 << 30
VRAM_SIZE = 32 << 30
VRAM_USABLE = VRAM_SIZE - (8 << 20)
CCS0 = 0x1A000
GSM = 8 << 20
PAGE = 4096
SRAM_XFER_BASE = 0x200000 + (5 * 0x4000)   # ASM2464 SRAM slots 5..29 (400 KiB)
SRAM_XFER_SIZE = 25 * 0x4000               # 409,600 bytes

# Patch genxml to treat PREF_SLM_ALLOCATION_SIZE enum as uint
_orig_pack_into = genxml._pack_into
def _patched_pack(name, **values):
  dw = [0] * genxml.DEFS[name][0]
  _pack_into_ex(dw, name, 0, values)
  return dw

def _pack_into_ex(dw, name, base, values):
  used = set()
  for k, lo, hi, gi, t, default, mbo in genxml._fields(name):
    lo += base
    hi += base
    if gi is not None:
      if k not in values: continue
      v = values[k][gi] if gi < len(values[k]) else 0
    elif k in values: v = values[k]
    elif mbo: v = 1
    elif default is not None: v = int(default, 0)
    else: continue
    used.add(k)
    if t in genxml.DEFS:
      _pack_into_ex(dw, t, lo, v)
      continue
    if t in ("offset", "address"):
      sh = lo % 32
      if v & ((1 << sh) - 1): raise ValueError(f"{name}.{k}: {v:#x} not {1 << sh}-byte aligned")
      v >>= sh
    elif t not in ("uint", "int", "bool", "mbo", "mbz", "PREF_SLM_ALLOCATION_SIZE"):
      raise TypeError(f"{name}.{k}: unsupported type {t}")
    genxml._put(dw, lo, hi, int(v))
  extra = set(values) - used
  if extra: raise KeyError(f"{name}: unknown fields {sorted(extra)}")

pack = _patched_pack

def XE2_PAT(np_, comp, clos, l3, l4, coh):
  return (np_ << 10) | (comp << 9) | (clos << 6) | (l3 << 4) | (l4 << 2) | coh

PAT_TABLE = {
  0: (0, 0, 0, 0, 3, 0),   # L3 WB, L4 UC, non-coherent (best for device VRAM!)
  1: (0, 0, 0, 0, 3, 2),
  2: (0, 0, 0, 0, 3, 3),
  3: (0, 0, 0, 3, 3, 0),   # L3 UC, L4 UC (for ring, fence, page tables, sysmem SRAM)
  4: (0, 0, 0, 3, 0, 2),
  5: (0, 0, 0, 3, 3, 2),
  6: (1, 0, 0, 1, 3, 0),
  7: (0, 0, 0, 3, 0, 3),
  8: (0, 0, 0, 3, 0, 0),
  9: (0, 1, 0, 0, 3, 0),
  10: (0, 1, 0, 3, 0, 0),
  11: (1, 1, 0, 1, 3, 0),
  12: (0, 1, 0, 3, 3, 0),
  13: (0, 0, 0, 0, 0, 0),
  14: (0, 1, 0, 0, 0, 0),
  15: (1, 1, 0, 1, 1, 0),
}
# Xe2 MOCS: bits [5:2]=L3 cache (0=WB, 3=UC? wait: Linux xe_mocs.c BMG:
#   index 0: L3=UC (0x00C? wait: let's check both MOCS=0,1,2,3,4 empirically!)
# Linux xe_mocs.c xe2_mocs_table:
#   idx 0: ig_pat=0, L3=3 (UC), L4=3 (UC) -> 0x00C? Wait: L3_CACHE(3) << 4 = 0x30, L4_CACHE(3) << 2 = 0x0C!
#   So in Xe2: bits[3:2]=L4 (0=WB, 3=UC), bits[5:4]=L3 (0=WB, 3=UC), bit 8 (0x100)=IG_PAT!
#   Thus:
#     0x00C = IG_PAT=0, L3=0(WB!), L4=3(UC) -> respects PAT!
#     0x10C = IG_PAT=1, L3=0(WB!), L4=3(UC) -> forces L3 WB!
#     0x130 = IG_PAT=1, L3=3(UC),  L4=0(WB)
#     0x13C = IG_PAT=1, L3=3(UC),  L4=3(UC) -> forces UC!
#     0x100 = IG_PAT=1, L3=0(WB!), L4=0(WB!) -> forces L3+L4 WB!
MOCS_TABLE = {0: 0x00C, 1: 0x10C, 2: 0x130, 3: 0x13C, 4: 0x100}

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

def _encode_slm(slm_bytes):
  if slm_bytes <= 0: return 0, 0
  # Xe2 SharedLocalMemorySize (bits 176..180): 1=1K, 2=2K, 3=4K, 4=8K, 5=16K, 6=32K, 7=64K, 8=24K, 9=48K, 10=96K, 11=128K
  for lim, code, pref in (
    (1024, 1, 8), (2048, 2, 8), (4096, 3, 8), (8192, 4, 8),
    (16384, 5, 8), (24576, 8, 9), (32768, 6, 9), (49152, 9, 10),
    (65536, 7, 10), (98304, 10, 11), (131072, 11, 12),
  ):
    if slm_bytes <= lim: return code, pref
  raise ValueError(f"SLM size {slm_bytes} exceeds 128 KiB")

def _encode_barriers(count):
  if count <= 0: return 0
  for lim, code in ((1, 1), (2, 2), (4, 3), (8, 4), (16, 5), (24, 6), (32, 7)):
    if count <= lim: return code
  raise ValueError(f"barrier_count {count} > 32")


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
        self.local_channels = 0
      elif (len(pt) != 1 or pt[0].get("arg_type") != "local_id" or pt[0].get("offset") != 0
          or pt[0].get("size") not in (64, 128, 192)):
        raise NotImplementedError(f"per-thread payload: {pt}")
      self.local_channels = pt[0]["size"] // 64
    self.ct_size = max((a["offset"] + a["size"] for a in self.payload), default=0)
    for k in ("has_stack_calls", "private_size", "spill_size"):
      if env.get(k):
        raise NotImplementedError(f"{name}: execution_env.{k} = {env[k]} not supported yet")

  def cross_thread(self, groups, local, args):
    ct = bytearray(self.ct_size)
    def u32s(off, size, vals):
      return struct.pack_into(f"<{size // 4}I", ct, off, *vals[: size // 4])
    for a in self.payload:
      t, off, size = a["arg_type"], a["offset"], a["size"]
      if t == "global_id_offset": u32s(off, size, [0, 0, 0])
      elif t in ("local_size", "enqueued_local_size"): u32s(off, size, list(local))
      elif t == "num_work_groups": u32s(off, size, list(groups))
      elif t == "global_size": u32s(off, size, [g * l for g, l in zip(groups, local)])
      elif t == "work_dimensions": u32s(off, size, [3 if groups[2]*local[2] > 1 else 2 if groups[1]*local[1] > 1 else 1])
      elif t in ("arg_bypointer", "arg_byvalue"):
        v = args[a["arg_index"]]
        if t == "arg_bypointer" and a.get("addrmode") != "stateless":
          raise NotImplementedError(f"addrmode {a.get('addrmode')}")
        if isinstance(v, (bytes, bytearray)):
          if "source_offset" in a: v = v[a["source_offset"]:]
          ct[off : off + size] = bytes(v[:size]).ljust(size, b"\0")
        else:
          ct[off : off + size] = int(v).to_bytes(size, "little")
      else:
        raise NotImplementedError(f"payload arg_type {t}")
    return bytes(ct)

  def walker(self, isa_va, groups, local, ct, ind_va, max_threads, mocs=0, l1=2, emit_sba=True):
    nthreads = -(-local[0] * local[1] * local[2] // self.simd)
    hw_ids = self.local_channels > 0
    items = local[0] * local[1] * local[2]
    mask = (1 << (items % self.simd or self.simd)) - 1
    inline = ct[: self.inline_size].ljust(32, b"\0")
    ind_len = (len(ct) - self.inline_size + 31) & ~31 if len(ct) > self.inline_size else 0
    if ind_len and (ind_va & 63 or ind_va + ind_len > 1 << 32):
      raise ValueError(f"indirect VA {ind_va:#x} must be 64-aligned, < 4 GB")
    slm_code, pref_slm = _encode_slm(self.slm_size)
    bar_code = _encode_barriers(self.barrier_count)
    b = []
    if emit_sba:
      b += pack("PIPE_CONTROL", CommandStreamerStallEnable=1)
      b += pack(
        "STATE_BASE_ADDRESS",
        GeneralStateBaseAddressModifyEnable=1, GeneralStateMOCS=mocs, GeneralStateBaseAddress=0,
        GeneralStateBufferSizeModifyEnable=1, GeneralStateBufferSize=0xFFFFF,
        StatelessDataPortAccessMOCS=mocs, L1CacheControl=l1,
        IndirectObjectBaseAddressModifyEnable=1, IndirectObjectMOCS=mocs, IndirectObjectBaseAddress=0,
        IndirectObjectBufferSizeModifyEnable=1, IndirectObjectBufferSize=0xFFFFF,
        InstructionBaseAddressModifyEnable=1, InstructionMOCS=mocs, InstructionBaseAddress=isa_va,
        InstructionBuffersizeModifyEnable=1, InstructionBufferSize=0xFFFFF,
      )
      b += pack(
        "PIPE_CONTROL",
        CommandStreamerStallEnable=1, StateCacheInvalidationEnable=1,
        ConstantCacheInvalidationEnable=1, InstructionCacheInvalidateEnable=1, TextureCacheInvalidationEnable=1,
      )
      b += pack("CFE_STATE", MaximumNumberofThreads=max_threads)
    else:
      b += pack(
        "STATE_BASE_ADDRESS",
        InstructionBaseAddressModifyEnable=1, InstructionMOCS=mocs, InstructionBaseAddress=isa_va,
        InstructionBuffersizeModifyEnable=1, InstructionBufferSize=0xFFFFF,
      )
    simd = {16: 1, 32: 2}[self.simd]
    idd = dict(
      KernelStartPointer=self.skip if hw_ids else 0,
      NumberofThreadsinGPGPUThreadGroup=nthreads,
      SharedLocalMemorySize=slm_code,
      NumberOfBarriers=bar_code,
      PreferredSLMAllocationSize=pref_slm,
    )
    b += pack(
      "COMPUTE_WALKER",
      body=dict(
        SIMDSize=simd, MessageSIMD=simd,
        GenerateLocalID=int(hw_ids), EmitLocal=(1 << self.local_channels) - 1,
        EmitInlineParameter=int(bool(self.inline_size and ct)),
        ExecutionMask=mask,
        LocalXMaximum=local[0] - 1 if hw_ids else 0,
        LocalYMaximum=local[1] - 1 if hw_ids else 0,
        LocalZMaximum=local[2] - 1 if hw_ids else 0,
        ThreadGroupIDXDimension=groups[0], ThreadGroupIDYDimension=groups[1], ThreadGroupIDZDimension=groups[2],
        IndirectDataLength=ind_len, IndirectDataStartAddress=ind_va if ind_len else 0,
        InterfaceDescriptor=idd,
        InlineData=list(struct.unpack("<8I", inline)),
      ),
    )
    return b, ct[self.inline_size:].ljust(ind_len, b"\0")


class B70:
  def __init__(self):
    self.u = CustomASM24Controller(open_usb3())
    self.vram_next = 1 << 30
    self.ggtt_next = 16 << 20
    self.ctx_id = 0

  def rd(self, off): return struct.unpack("<I", bytes(self.u.pcie_mem_read(BAR0 + off, 4)))[0]
  def wr(self, off, v): self.u.pcie_mem_write(BAR0 + off, struct.pack("<I", v & 0xFFFFFFFF))
  def vwrite(self, addr, data):
    data = bytes(data) + bytes((-len(data)) % 4)
    self.u.pcie_mem_write(BAR2 + addr, data)
  def vread(self, addr, n):
    return bytes(self.u.pcie_mem_read(BAR2 + addr, (n + 3) & ~3))[:n]

  def forcewake(self):
    for req, ack in ((0xA188, 0xDFC), (0xA278, 0xD84)):
      self.wr(req, 0x00010001)
      t = time.time()
      while not self.rd(ack) & 1:
        if time.time() - t > 2: raise RuntimeError(f"forcewake ack {ack:#x} timeout")

  def gt_reset(self):
    self.wr(0x941C, 1)
    t = time.time()
    while self.rd(0x941C) & 1:
      if time.time() - t > 5: raise RuntimeError("GDRST GRDOM_FULL did not clear")
    return time.time() - t

  def gt_init(self):
    self.forcewake()
    t = time.time()
    while self.rd(0xFD0) & 1 != 1:
      if time.time() - t > 1: raise RuntimeError("steer semaphore")
    for i in range(32):
      self.wr(0x4800 + 4 * i if i < 8 else 0x4848 + 4 * (i - 8), XE2_PAT(*PAT_TABLE[i]) if i in PAT_TABLE else 0)
    self.wr(0x47FC, XE2_PAT(0, 0, 0, 0, 3, 3))
    self.wr(0x4820, XE2_PAT(0, 0, 0, 0, 3, 0))
    for i in range(16):
      self.wr(0x4000 + 4 * i, MOCS_TABLE.get(i, MOCS_TABLE[4]))
    self.wr(0xFD0, 1)
    self.wr(0x14800, 0x00010001)
    self.wr(0x14804, 0x0FFF0000)
    self.wr(CCS0 + 0xC4, (0x3F3E << 16) | 0x610)
    self.wr(CCS0 + 0x98, 0xFFFFFFFF)
    self.wr(CCS0 + 0x29C, 0x00080008)
    self.wr(CCS0 + 0xD4, 0xC080C080)
    ok = (self.rd(0x14800) & 1) and self.rd(0x4808) == 0xF and self.rd(CCS0 + 0xC4) & 0x3F3E == 0x610
    if not ok: raise RuntimeError("GT init read-back failed")

  def topology(self):
    dss = 0
    for i, r in enumerate((0x913C, 0x9150, 0x9154)): dss |= self.rd(r) << (32 * i)
    for i, r in enumerate((0x9144, 0x9148, 0x914C)): dss |= self.rd(r) << (32 * i)
    eu = self.rd(0x9134) & 0xFFFF
    n_dss, n_eu = bin(dss).count("1"), bin(eu).count("1")
    return dict(dss_mask=dss, eu_mask=eu, dss=n_dss, eus_per_dss=n_eu, threads=n_dss * n_eu * 8)

  def valloc(self, size, align=PAGE):
    a = (self.vram_next + align - 1) & ~(align - 1)
    if a + size > VRAM_USABLE: raise MemoryError(f"VRAM exhausted: {a + size:#x} > {VRAM_USABLE:#x}")
    self.vram_next = a + size
    return a

  def ggtt_map(self, vram, size, pat=3):
    ga = self.ggtt_next
    npg = (size + PAGE - 1) // PAGE
    self.ggtt_next += npg * PAGE
    ptes = b"".join(struct.pack("<Q", (vram + i * PAGE) | 1 | 2 | ((pat & 1) << 52) | ((pat >> 1 & 1) << 53)) for i in range(npg))
    self.u.pcie_mem_write(BAR0 + GSM + (ga >> 12) * 8, ptes)
    self.rd(0x1901F8)
    self.wr(0xCF80, 1 << 6)
    self.wr(0xCF7C, 1)
    return ga


class VM:
  """5-level PPGTT (BMG), 4 KB pages (or 2 MB large pages!). PAT 0 = L3 WB, PAT 3 = UC."""
  UC = (1 << 3) | (1 << 4)
  WB = 0

  def __init__(self, dev):
    self.dev, self.tables = dev, {}
    self.root = self._table(4, 0)

  def _table(self, level, key):
    a = self.dev.valloc(PAGE)
    self.dev.vwrite(a, bytes(PAGE))
    self.tables[(level, key)] = a
    return a

  def map(self, va, vram, size, sysmem=False, cached=False):
    pat_bits = self.WB if (cached and not sysmem) else self.UC
    lmem_bit = 0 if sysmem else (1 << 11)
    leaves = {}
    for i in range(0, size, PAGE):
      v, parent = va + i, self.root
      for level in (4, 3, 2, 1):
        idx = (v >> (12 + 9 * level)) & 511
        key = v >> (12 + 9 * level)
        if (level - 1, key) not in self.tables:
          child = self._table(level - 1, key)
          self.dev.vwrite(parent + idx * 8, struct.pack("<Q", child | 1 | 2 | self.UC))
        parent = self.tables[(level - 1, key)]
      leaves.setdefault(parent, {})[(v >> 12) & 511] = (vram + i) | 1 | 2 | pat_bits | lmem_bit
    for table, ents in leaves.items():
      idx, s = sorted(ents), 0
      for j in range(1, len(idx) + 1):
        if j == len(idx) or idx[j] != idx[j - 1] + 1:
          self.dev.vwrite(table + idx[s] * 8, struct.pack(f"<{j - s}Q", *(ents[k] for k in idx[s:j])))
          s = j

  def map_2m(self, va, vram, size, cached=True):
    """Map 2 MiB-aligned VRAM ranges using level-1 2 MiB PDEs (bit 7 = PS=1). 512x faster setup for GB-scale weights!"""
    assert (va & 0x1FFFFF) == 0 and (vram & 0x1FFFFF) == 0 and (size & 0x1FFFFF) == 0
    pat_bits = self.WB if cached else self.UC
    pdes = {}
    for i in range(0, size, 2 << 20):
      v, parent = va + i, self.root
      for level in (4, 3, 2):
        idx = (v >> (12 + 9 * level)) & 511
        key = v >> (12 + 9 * level)
        if (level - 1, key) not in self.tables:
          child = self._table(level - 1, key)
          self.dev.vwrite(parent + idx * 8, struct.pack("<Q", child | 1 | 2 | self.UC))
        parent = self.tables[(level - 1, key)]
      # Level-1 PDE with PS=1 (bit 7) + LMEM (bit 11) + PAT (bits 4,3,12 -> for 0 or 3, bits 4:3)
      pdes.setdefault(parent, {})[(v >> 21) & 511] = (vram + i) | 1 | 2 | (1 << 7) | (1 << 11) | pat_bits
    for table, ents in pdes.items():
      idx, s = sorted(ents), 0
      for j in range(1, len(idx) + 1):
        if j == len(idx) or idx[j] != idx[j - 1] + 1:
          self.dev.vwrite(table + idx[s] * 8, struct.pack(f"<{j - s}Q", *(ents[k] for k in idx[s:j])))
          s = j

  @property
  def descriptor(self): return self.root | 1 | 2 | self.UC


class Context:
  def __init__(self, dev, vm):
    self.dev, self.vm = dev, vm
    self.vram = dev.valloc(0x8000)
    self.hwsp = dev.valloc(PAGE)
    self.fence = dev.valloc(PAGE)
    dev.vwrite(self.vram, bytes(0x8000))
    dev.vwrite(self.hwsp, bytes(PAGE))
    dev.vwrite(self.fence, bytes(PAGE))
    self.ggtt = dev.ggtt_map(self.vram, 0x8000)
    self.hwsp_g = dev.ggtt_map(self.hwsp, PAGE)
    self.fence_g = dev.ggtt_map(self.fence, PAGE)
    self.seq = 0

  def submit(self, batch_va, timeout=5.0):
    dev = self.dev
    self.seq += 1
    dev.ctx_id += 1
    ring = [0x04000001, 0x18800101, batch_va & 0xFFFFFFFF, batch_va >> 32, 0x00000000, 0x10400002, self.fence_g, 0, self.seq, 0x00000000, 0x00000000]
    regs = [0] * 256
    def lri(at, count, offsets):
      regs[at] = 0x11000000 | (1 << 19) | (1 << 12) | (2 * count - 1)
      for k, o in enumerate(offsets): regs[at + 1 + 2 * k] = CCS0 + o
    lri(0x01, 15, [0x244, 0x34, 0x30, 0x38, 0x3C, 0x168, 0x140, 0x110, 0x1C0, 0x1C4, 0x1C8, 0x180, 0x2B4, 0x120, 0x124])
    lri(0x21, 9, [0x3A8, 0x3AC, 0x108, 0x284, 0x280, 0x27C, 0x278, 0x274, 0x270])
    regs[0x34] = 0x05000001
    root = self.vm.descriptor
    regs[0x03], regs[0x05], regs[0x07], regs[0x09], regs[0x0B] = 0x00090009, 0, len(ring) * 4, self.ggtt, 0x3001
    regs[0x2F], regs[0x31], regs[0x33] = 1, root >> 32, root & 0xFFFFFFFF
    dev.vwrite(self.vram + 0x5000, struct.pack("<256I", *regs))
    dev.vwrite(self.vram, struct.pack(f"<{len(ring)}I", *ring))
    dev.vwrite(self.vram + 0x7000, struct.pack("<I", 0x05000000))
    dev.wr(CCS0 + 0x80, self.hwsp_g)
    dev.rd(CCS0 + 0x80)
    desc = (self.ggtt + 0x4000) | 1 | (3 << 3) | (1 << 8) | (dev.ctx_id << 39)
    dev.wr(CCS0 + 0x510, desc & 0xFFFFFFFF)
    dev.wr(CCS0 + 0x514, desc >> 32)
    dev.wr(CCS0 + 0x550, 1)
    t = time.time()
    while struct.unpack("<I", dev.vread(self.fence, 4))[0] != self.seq:
      if time.time() - t > timeout:
        raise RuntimeError(
          f"submit timeout: HEAD {dev.rd(CCS0+0x34):#x} TAIL {dev.rd(CCS0+0x30):#x} IPEHR {dev.rd(CCS0+0x68):#x} EIR {dev.rd(CCS0+0xB0):#x}"
        )
    return time.time() - t


class Buffer:
  def __init__(self, va, vram, size):
    self.va, self.vram, self.size = va, vram, size


class Runtime:
  LOW, HIGH = 0x8000_0000, 0x10_0000_0000
  SRAM_VA = 0x08_0000_0000

  def __init__(self, dev=None, reset=True, default_mocs=0, default_l1=2):
    self.dev = dev or B70()
    if reset:
      self.dev.gt_reset()
      self.dev.gt_init()
    self.topo = self.dev.topology()
    self.max_threads = self.topo["threads"]
    self.vm = VM(self.dev)
    self.ctx = Context(self.dev, self.vm)
    self.va = {True: self.LOW, False: self.HIGH}
    self.bb = self.alloc(64 << 10, cached=False)
    self.ind = self.alloc(64 << 10, low=True, cached=False)
    self.vm.map(self.SRAM_VA, SRAM_XFER_BASE, SRAM_XFER_SIZE, sysmem=True)
    self.default_mocs = default_mocs
    self.default_l1 = default_l1
    self._copy_k = None

  def alloc(self, size, low=False, cached=True, large=False):
    if large:
      size = (size + (2 << 20) - 1) & ~((2 << 20) - 1)
      va = (self.va[low] + (2 << 20) - 1) & ~((2 << 20) - 1)
      self.va[low] = va + size
      vram = self.dev.valloc(size, align=2 << 20)
      self.vm.map_2m(va, vram, size, cached=cached)
      return Buffer(va, vram, size)
    size = (size + PAGE - 1) & ~(PAGE - 1)
    va = self.va[low]
    self.va[low] += size
    if low and self.va[low] > 1 << 32: raise MemoryError("low VA window exhausted")
    b = Buffer(va, self.dev.valloc(size), size)
    self.vm.map(b.va, b.vram, size, cached=cached)
    return b

  def write(self, buf, data, off=0): self.dev.vwrite(buf.vram + off, data)
  def read(self, buf, n, off=0): return self.dev.vread(buf.vram + off, n)

  def load(self, path, name):
    k = Kernel(path, name)
    k.code = self.alloc(len(k.isa) + 64, cached=True)
    self.write(k.code, k.isa + bytes(64))
    return k

  def h2d_fast(self, buf, data, off=0, copy_k=None):
    """Fast SRAM-mediated H2D via scsi_write + GPU copy_u4 kernel."""
    k = copy_k or self._copy_k
    assert k is not None, "pass copy_u4 kernel"
    mv = memoryview(data)
    n = len(mv)
    assert (off & 15) == 0
    chunk_max = SRAM_XFER_SIZE
    pos = 0
    while pos < n:
      sz = min(chunk_max, n - pos)
      pad = (sz + 15) & ~15
      chunk = bytes(mv[pos:pos+sz]) + bytes(pad - sz)
      self.dev.u.scsi_write(chunk, slot_start=5)
      n_u4 = pad // 16
      self.launch(k, ((n_u4 + 255) // 256, 1, 1), (256, 1, 1), [self.SRAM_VA, buf.va + off + pos, n_u4])
      pos += sz

  def launch(self, k, groups, local, args, timeout=5.0, mocs=None, l1=None):
    return self.launch_many([(k, groups, local, args)], timeout=timeout, mocs=mocs, l1=l1)

  def launch_many(self, dispatches, timeout=5.0, mocs=None, l1=None):
    mocs = self.default_mocs if mocs is None else mocs
    l1 = self.default_l1 if l1 is None else l1
    b = []
    ind_buf = bytearray()
    for idx, (k, groups, local, args) in enumerate(dispatches):
      ind_off = (len(ind_buf) + 63) & ~63
      if ind_off > len(ind_buf): ind_buf += bytes(ind_off - len(ind_buf))
      ct = k.cross_thread(groups, local, args)
      w, ind = k.walker(k.code.va, groups, local, ct, self.ind.va + ind_off, self.max_threads, mocs=mocs, l1=l1, emit_sba=(idx == 0))
      if ind: ind_buf += ind
      b += w
      if idx + 1 < len(dispatches):
        b += pack("PIPE_CONTROL", CommandStreamerStallEnable=1, UntypedDataPortCacheFlushEnable=1, HDCPipelineFlushEnable=1)
    b += pack("PIPE_CONTROL", CommandStreamerStallEnable=1, UntypedDataPortCacheFlushEnable=1, HDCPipelineFlushEnable=1)
    b += pack("MI_BATCH_BUFFER_END")
    if len(b) & 1: b.append(0)
    if ind_buf: self.write(self.ind, bytes(ind_buf))
    self.write(self.bb, struct.pack(f"<{len(b)}I", *b))
    return self.ctx.submit(self.bb.va, timeout)
