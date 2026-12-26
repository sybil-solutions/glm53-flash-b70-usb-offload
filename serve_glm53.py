#!/usr/bin/env python3
"""OpenAI-compatible FastAPI server for GLM-5.3-Flash EXL3 3.05 bpw
(3-tier Intel Arc Pro B70 over Chestnut USB4 + Apple M4 Metal/SME + direct NVMe,
whole-resident MTP Layer 45 speculative decoding + C=1..4 continuous batching + /generate teacher-forced logprobs).
"""
import argparse
import asyncio
import ctypes
import json
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import jinja2
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer


class Glm53Stats(ctypes.Structure):
    _fields_ = [
        ("tokens_done",     ctypes.c_uint64),
        ("b70_hits",        ctypes.c_uint64),
        ("ram_hits",        ctypes.c_uint64),
        ("nvme_misses",     ctypes.c_uint64),
        ("ms_total",        ctypes.c_double),
        ("ms_b70_attn",     ctypes.c_double),
        ("ms_b70_moe",      ctypes.c_double),
        ("ms_metal",        ctypes.c_double),
        ("ms_amx",          ctypes.c_double),
        ("ms_nvme",         ctypes.c_double),
        ("ms_lmhead",       ctypes.c_double),
        ("ms_usb",          ctypes.c_double),
        ("ms_metal_gpu",    ctypes.c_double),
        ("mtp_steps",       ctypes.c_uint64),
        ("mtp_accepted",    ctypes.c_uint64),
        ("ms_mtp_draft",    ctypes.c_double),
        ("ms_mtp_verify",   ctypes.c_double),
        ("ms_mtp_rollback", ctypes.c_double),
        ("pf_hits",         ctypes.c_uint64),
        ("b70_promos",      ctypes.c_uint64),
        ("bytes_t1_vram",   ctypes.c_uint64),
        ("bytes_t2_metal",  ctypes.c_uint64),
        ("bytes_t25_ubc",   ctypes.c_uint64),
        ("bytes_t3_nvme",   ctypes.c_uint64),
        ("bytes_usb_h2d",   ctypes.c_uint64),
        ("bytes_usb_d2h",   ctypes.c_uint64),
        ("ubc_hits",        ctypes.c_uint64),
        ("nvme_cold_reads", ctypes.c_uint64),
        ("b70_demotions",   ctypes.c_uint64),
        ("ms_ubc",          ctypes.c_double),
        ("ms_t3_nvme",      ctypes.c_double),
    ]


TOK_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p)

MODEL_ID = "glm-5.3-flash"
VOCAB = 154880
EOS_IDS = {154820, 154827, 154829}


def find_libusb() -> str:
    for p in [
        os.environ.get("LIBUSB_PATH", ""),
        "/Users/sero/tinygrad/.venv/lib/python3.12/site-packages/libusb_package/libusb-1.0.dylib",
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/opt/homebrew/opt/libusb/lib/libusb-1.0.dylib",
    ]:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("libusb-1.0.dylib not found")


def load_chat_template(model_dir: str) -> jinja2.Template:
    path = os.path.join(model_dir, "chat_template.jinja")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    def raise_exception(msg: str):
        raise ValueError(msg)

    def tojson_filter(v, ensure_ascii=False):
        return json.dumps(v, ensure_ascii=ensure_ascii)

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson_filter
    return env.from_string(src)


def normalize_messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        nm = dict(m)
        if nm.get("content") is None:
            nm["content"] = ""
        if nm.get("tool_calls"):
            fixed_tcs = []
            for tc in nm["tool_calls"]:
                ntc = json.loads(json.dumps(tc))
                fn = ntc.get("function", ntc)
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except ValueError:
                        fn["arguments"] = {"arguments": fn["arguments"]}
                fixed_tcs.append(ntc)
            nm["tool_calls"] = fixed_tcs
        out.append(nm)
    return out


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_TOOL_ARG_RE  = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def parse_tool_calls(content: str, tools: Optional[List[Dict[str, Any]]] = None):
    if not tools or "<tool_call>" not in content:
        return [], content
    schema: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function", t)
        schema[fn.get("name", "")] = (fn.get("parameters") or {}).get("properties") or {}
    calls = []
    for body in _TOOL_CALL_RE.findall(content):
        name = body.split("<arg_key>", 1)[0].strip()
        if not name:
            continue
        args: Dict[str, Any] = {}
        for k, v in _TOOL_ARG_RE.findall(body):
            k, v = k.strip(), v.strip()
            if (schema.get(name, {}).get(k) or {}).get("type") == "string":
                args[k] = v
            else:
                try:
                    args[k] = json.loads(v)
                except ValueError:
                    args[k] = v
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    cleaned = _TOOL_CALL_RE.sub("", content).strip()
    return calls, cleaned


def split_reasoning_and_content(text: str, starts_in_think: bool):
    reasoning = ""
    content = text
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        if pre.startswith("<think>"):
            pre = pre[len("<think>"):]
        reasoning = pre.strip()
        content = post.lstrip("\r\n ").rstrip()
    elif starts_in_think:
        reasoning = text.strip()
        content = ""
    else:
        content = content.replace("<think>", "").replace("</think>", "").strip()
    content = content.replace("<think>", "").replace("</think>", "")
    return reasoning, content


@dataclass
class GenRequest:
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    starts_in_think: bool
    has_tools: bool
    tools: Optional[List[Dict[str, Any]]] = None
    stop_strings: List[str] = field(default_factory=list)
    tok_q: queue.Queue = field(default_factory=queue.Queue)
    async_q: Optional[asyncio.Queue] = None
    loop: Optional[asyncio.AbstractEventLoop] = None
    done_ev: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    error: Optional[str] = None
    out_ids: List[int] = field(default_factory=list)
    finish_reason: str = "stop"
    ttft_ms: float = 0.0
    t_submit: float = field(default_factory=time.perf_counter)
    t_first_tok: float = 0.0
    t_end: float = 0.0

    def push_tok(self, tid: Optional[int]):
        self.tok_q.put(tid)
        if self.async_q is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(self.async_q.put_nowait, tid)
            except RuntimeError:
                pass


@dataclass
class ActiveSlot:
    slot: int
    kv_base: int
    req: GenRequest
    cur_tok: int
    rng: int
    pos: int


class EngineServer:
    def __init__(self, model_dir: str, b70_dir: str, b70_experts: int, ram_slots: int,
                 max_ctx: int, mtp_k: int, default_reasoning_effort: str, run_selftest: bool = False):
        self.model_dir = model_dir
        self.max_ctx = max_ctx
        self.default_reasoning_effort = default_reasoning_effort
        self.lib = ctypes.CDLL(os.path.join(b70_dir, "libglm53.dylib"))

        L = self.lib
        L.g53_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_create.restype  = ctypes.c_void_p
        L.g53_selftest.argtypes = [ctypes.c_void_p]
        L.g53_selftest.restype  = ctypes.c_int
        L.g53_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.g53_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ]
        L.g53_slot_prefill.restype = ctypes.c_int
        L.g53_slots_prefill_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.g53_slots_prefill_multi.restype = ctypes.c_int
        L.g53_generate_mtp_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), TOK_CB, ctypes.c_void_p,
        ]
        L.g53_generate_mtp_stream.restype = ctypes.c_int
        L.g53_step_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.g53_step_multi.restype = ctypes.c_int
        L.g53_step_multi_spec.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.g53_step_multi_spec.restype = ctypes.c_int
        L.g53_teacher_force_logprobs.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        L.g53_teacher_force_logprobs.restype = ctypes.c_int
        L.g53_has_mtp.argtypes     = [ctypes.c_void_p]
        L.g53_has_mtp.restype      = ctypes.c_int
        L.g53_max_slots.argtypes   = [ctypes.c_void_p]
        L.g53_max_slots.restype    = ctypes.c_int
        L.g53_set_mtp_k.argtypes   = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_mtp_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_ngram_k.argtypes  = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_ngram_mtp_conf.argtypes = [ctypes.c_void_p, ctypes.c_float]
        L.g53_set_spec_scratch.argtypes   = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_split_miss_min.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_promo_fix.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_dec_nvme_thr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_pf_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_set_decode_knobs.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        L.g53_set_cache_knobs.argtypes  = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_set_pf_scale_m.argtypes   = [ctypes.c_void_p, ctypes.c_int]
        L.g53_restore_b70_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_restore_b70_step.restype  = ctypes.c_int
        L.g53_pending_b70_restore.argtypes = [ctypes.c_void_p]
        L.g53_pending_b70_restore.restype  = ctypes.c_int
        L.g53_set_s9_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_set_self_spec_knobs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        L.g53_set_s22_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_set_s22b_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.g53_set_ubc_split.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_s25_knobs.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        L.g53_set_s26_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_set_s28_knobs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        L.g53_set_s29_knobs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        L.g53_set_s32b_knobs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        L.g53_set_p2_skip_metal_k.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.g53_set_s33_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        L.g53_set_s34_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.g53_set_s35_knobs.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int]
        L.g53_set_s37_knobs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.g53_adaptive_z_cnt.argtypes = [ctypes.c_void_p]
        L.g53_adaptive_z_cnt.restype  = ctypes.c_int
        L.g53_get_routing_counts.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        L.g53_get_stats.argtypes   = [ctypes.c_void_p, ctypes.POINTER(Glm53Stats)]
        L.g53_reset_stats.argtypes = [ctypes.c_void_p]
        L.g53_b70_experts.argtypes = [ctypes.c_void_p]
        L.g53_b70_experts.restype  = ctypes.c_int
        L.g53_ram_slots.argtypes   = [ctypes.c_void_p]
        L.g53_ram_slots.restype    = ctypes.c_int
        L.g53_destroy.argtypes     = [ctypes.c_void_p]

        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.chat_tpl = load_chat_template(model_dir)

        t0 = time.perf_counter()
        self.eng = L.g53_create(
            os.path.join(b70_dir, "glm53_manifest.bin").encode(),
            find_libusb().encode(),
            b70_experts, ram_slots, max_ctx,
        )
        if not self.eng:
            raise RuntimeError("g53_create failed")
        if run_selftest:
            rc = L.g53_selftest(self.eng)
            if rc != 0:
                raise RuntimeError(f"g53_selftest FAILED (rc={rc})")
        self.startup_s = time.perf_counter() - t0
        self.n_b70 = L.g53_b70_experts(self.eng)
        self.n_ram = L.g53_ram_slots(self.eng)
        self.has_mtp = bool(L.g53_has_mtp(self.eng))
        self.max_slots = int(L.g53_max_slots(self.eng))
        self.slot_kv_cap = (max_ctx // self.max_slots) & ~3
        self.mtp_k = mtp_k
        if self.has_mtp:
            L.g53_set_mtp_k(self.eng, mtp_k)

        self._q_lock = threading.Lock()
        self._q_cv = threading.Condition(self._q_lock)
        self._hw_lock = threading.Lock()  # serializes exclusive /generate teacher_force vs scheduler
        self._pending: List[GenRequest] = []
        self._stop = False
        self._sched_thr = threading.Thread(target=self._sched_loop, name="b70-glm53-sched", daemon=True)
        self._sched_thr.start()

    def submit(self, req: GenRequest):
        with self._q_cv:
            self._pending.append(req)
            self._q_cv.notify()

    def _finish_req(self, req: GenRequest, finish_reason: Optional[str] = None, error: Optional[str] = None):
        if finish_reason is not None:
            req.finish_reason = finish_reason
        if error is not None:
            req.error = error
        req.t_end = time.perf_counter()
        req.push_tok(None)
        req.done_ev.set()

    def _run_single_mtp(self, req: GenRequest) -> Optional[ActiveSlot]:
        arr = (ctypes.c_int * len(req.prompt_ids))(*req.prompt_ids)
        t0 = time.perf_counter()
        nxt = self.lib.g53_slot_prefill(
            self.eng, 0, 0, arr, len(req.prompt_ids),
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
            ctypes.c_int(req.top_k), ctypes.c_uint64(req.seed),
        )
        if nxt < 0:
            self._finish_req(req, error="g53_slot_prefill failed")
            return None
        req.t_first_tok = time.perf_counter()
        req.ttft_ms = (req.t_first_tok - t0) * 1000.0

        preempted = [False]
        pos_est = [len(req.prompt_ids)]
        hit_eos = [False]

        def on_tok(tid: int, _user) -> int:
            req.out_ids.append(tid)
            pos_est[0] += 1
            if tid in EOS_IDS:
                hit_eos[0] = True
                return 1
            if req.cancelled:
                return 1
            req.push_tok(tid)
            if len(req.out_ids) >= req.max_tokens:
                return 1
            if (pos_est[0] + 64 < self.slot_kv_cap):
                now_t = time.perf_counter()
                if any((not p.cancelled) and ((now_t - p.t_submit) >= 0.08) for p in self._pending):
                    preempted[0] = True
                    return 2
            return 0

        cb_fn = TOK_CB(on_tok)
        n_gen = self.lib.g53_generate_mtp_stream(
            self.eng, int(nxt), int(req.max_tokens), 1,
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
            ctypes.c_int(req.top_k), ctypes.c_uint64((req.seed ^ 0xA5A5A5A5) & 0xFFFFFFFFFFFFFFFF),
            None, cb_fn, None,
        )
        if n_gen < 0:
            self._finish_req(req, error="g53_generate_mtp_stream failed")
            return None

        if preempted[0] and not hit_eos[0] and not req.cancelled and len(req.out_ids) < req.max_tokens:
            return ActiveSlot(
                slot=0, kv_base=0, req=req, cur_tok=req.out_ids[-1],
                rng=(req.seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF, pos=pos_est[0],
            )
        fr = "stop" if hit_eos[0] else ("length" if len(req.out_ids) >= req.max_tokens else "stop")
        self._finish_req(req, finish_reason=fr)
        return None

    def _sched_loop(self):
        active: List[ActiveSlot] = []
        while not self._stop:
            if active:
                kept = []
                for a in active:
                    if a.req.cancelled:
                        self._finish_req(a.req, finish_reason="stop")
                    else:
                        kept.append(a)
                active = kept

            with self._q_cv:
                if self._pending:
                    still_p = []
                    for p in self._pending:
                        if p.cancelled:
                            self._finish_req(p, finish_reason="stop")
                        else:
                            still_p.append(p)
                    self._pending = still_p
                while not active and not self._pending and not self._stop:
                    if self.lib.g53_pending_b70_restore(self.eng) > 0:
                        break
                    self._q_cv.wait(timeout=0.5)
                if self._stop:
                    break
                if not active and not self._pending and self.lib.g53_pending_b70_restore(self.eng) > 0:
                    do_bg_restore = True
                else:
                    do_bg_restore = False
                # Brief 35 ms burst-coalesce window when idle with 1 pending short request:
                # catches simultaneous C=2..4 bursts into ONE shared g53_slots_prefill_multi pass!
                if not do_bg_restore and not active and len(self._pending) == 1 and len(self._pending[0].prompt_ids) <= 2048:
                    deadline = time.perf_counter() + 0.035
                    while len(self._pending) < self.max_slots and not self._stop:
                        rem_w = deadline - time.perf_counter()
                        if rem_w <= 0:
                            break
                        self._q_cv.wait(timeout=rem_w)
                if not do_bg_restore and self._pending:
                    still_p = []
                    for p in self._pending:
                        if p.cancelled:
                            self._finish_req(p, finish_reason="stop")
                        else:
                            still_p.append(p)
                    self._pending = still_p
                if do_bg_restore:
                    req = None
                elif not active and not self._pending:
                    continue
                elif not active and len(self._pending) == 1:
                    req = self._pending.pop(0)
                else:
                    req = None

            if do_bg_restore:
                # Opportunistic 16-expert (~0.35 s) idle background B70 tail restore; yields immediately on new request!
                with self._hw_lock:
                    self.lib.g53_restore_b70_step(self.eng, 16)
                continue

            if req is not None:
                if req.cancelled:
                    self._finish_req(req, finish_reason="stop")
                    continue
                with self._hw_lock:
                    promoted = self._run_single_mtp(req)
                if promoted is not None:
                    active.append(promoted)
                continue

            with self._hw_lock:
                if len(active) < self.max_slots:
                    batch_reqs: List[GenRequest] = []
                    long_req: Optional[GenRequest] = None
                    with self._q_cv:
                        tot_toks = 0
                        avail = self.max_slots - len(active)
                        while self._pending and len(batch_reqs) < avail:
                            if self._pending[0].cancelled:
                                self._finish_req(self._pending.pop(0), finish_reason="stop")
                                continue
                            cand = self._pending[0]
                            if len(cand.prompt_ids) + 64 >= self.slot_kv_cap:
                                if not active and not batch_reqs:
                                    long_req = self._pending.pop(0)
                                break
                            if batch_reqs and tot_toks + len(cand.prompt_ids) > 2048:
                                break
                            batch_reqs.append(self._pending.pop(0))
                            tot_toks += len(cand.prompt_ids)

                    if long_req is not None:
                        self._run_single_mtp(long_req)
                    elif len(batch_reqs) >= 2:
                        # True Multi-Request Batched Layer-Major Prefill (reads each cold expert ONCE across all R prompts!)
                        R = len(batch_reqs)
                        used_slots = {a.slot for a in active}
                        sl_list = []
                        kb_list = []
                        all_toks = []
                        len_list = []
                        for r_req in batch_reqs:
                            fsl = next(s for s in range(self.max_slots) if s not in used_slots)
                            used_slots.add(fsl)
                            sl_list.append(fsl)
                            kb_list.append(fsl * self.slot_kv_cap)
                            all_toks.extend(r_req.prompt_ids)
                            len_list.append(len(r_req.prompt_ids))
                        c_sl   = (ctypes.c_int * R)(*sl_list)
                        c_kb   = (ctypes.c_int * R)(*kb_list)
                        c_toks = (ctypes.c_int * len(all_toks))(*all_toks)
                        c_lens = (ctypes.c_int * R)(*len_list)
                        c_tmps = (ctypes.c_float * R)(*[r.temperature for r in batch_reqs])
                        c_tpps = (ctypes.c_float * R)(*[r.top_p for r in batch_reqs])
                        c_tpks = (ctypes.c_int * R)(*[r.top_k for r in batch_reqs])
                        c_sds  = (ctypes.c_uint64 * R)(*[r.seed for r in batch_reqs])
                        c_ftok = (ctypes.c_int * R)()
                        t0 = time.perf_counter()
                        rc_pf = self.lib.g53_slots_prefill_multi(
                            self.eng, R, c_sl, c_kb, c_toks, c_lens,
                            c_tmps, c_tpps, c_tpks, c_sds, c_ftok,
                        )
                        t_first = time.perf_counter()
                        if rc_pf != 0:
                            for r_req in batch_reqs:
                                self._finish_req(r_req, error="g53_slots_prefill_multi failed")
                        else:
                            for idx_r, r_req in enumerate(batch_reqs):
                                ft = int(c_ftok[idx_r])
                                r_req.t_first_tok = t_first
                                r_req.ttft_ms = (t_first - t0) * 1000.0
                                r_req.out_ids.append(ft)
                                if ft in EOS_IDS:
                                    self._finish_req(r_req, finish_reason="stop")
                                    continue
                                r_req.push_tok(ft)
                                if len(r_req.out_ids) >= r_req.max_tokens or r_req.cancelled:
                                    self._finish_req(r_req, finish_reason="length" if len(r_req.out_ids) >= r_req.max_tokens else "stop")
                                    continue
                                active.append(ActiveSlot(
                                    slot=sl_list[idx_r], kv_base=kb_list[idx_r], req=r_req, cur_tok=ft,
                                    rng=((r_req.seed ^ 0x517CC1B727220A95) + sl_list[idx_r] + 1) & 0xFFFFFFFFFFFFFFFF,
                                    pos=len(r_req.prompt_ids),
                                ))
                    elif len(batch_reqs) == 1:
                        nxt_req = batch_reqs[0]
                        used_slots = {a.slot for a in active}
                        free_sl = next(s for s in range(self.max_slots) if s not in used_slots)
                        kv_base = free_sl * self.slot_kv_cap
                        arr = (ctypes.c_int * len(nxt_req.prompt_ids))(*nxt_req.prompt_ids)
                        t0 = time.perf_counter()
                        first_tok = self.lib.g53_slot_prefill(
                            self.eng, free_sl, kv_base, arr, len(nxt_req.prompt_ids),
                            ctypes.c_float(nxt_req.temperature), ctypes.c_float(nxt_req.top_p),
                            ctypes.c_int(nxt_req.top_k), ctypes.c_uint64(nxt_req.seed),
                        )
                        if first_tok < 0:
                            self._finish_req(nxt_req, error="g53_slot_prefill failed")
                        else:
                            nxt_req.t_first_tok = time.perf_counter()
                            nxt_req.ttft_ms = (nxt_req.t_first_tok - t0) * 1000.0
                            nxt_req.out_ids.append(int(first_tok))
                            if int(first_tok) in EOS_IDS:
                                self._finish_req(nxt_req, finish_reason="stop")
                            else:
                                nxt_req.push_tok(int(first_tok))
                                if len(nxt_req.out_ids) >= nxt_req.max_tokens or nxt_req.cancelled:
                                    self._finish_req(nxt_req, finish_reason="length" if len(nxt_req.out_ids) >= nxt_req.max_tokens else "stop")
                                else:
                                    active.append(ActiveSlot(
                                        slot=free_sl, kv_base=kv_base, req=nxt_req, cur_tok=int(first_tok),
                                        rng=((nxt_req.seed ^ 0x517CC1B727220A95) + free_sl + 1) & 0xFFFFFFFFFFFFFFFF,
                                        pos=len(nxt_req.prompt_ids),
                                    ))

                if not active:
                    continue

                M = len(active)
                c_slots = (ctypes.c_int * M)(*[a.slot for a in active])
                c_toks  = (ctypes.c_int * M)(*[a.cur_tok for a in active])
                c_temps = (ctypes.c_float * M)(*[a.req.temperature for a in active])
                c_topps = (ctypes.c_float * M)(*[a.req.top_p for a in active])
                c_topks = (ctypes.c_int * M)(*[a.req.top_k for a in active])
                c_rngs  = (ctypes.c_uint64 * M)(*[a.rng for a in active])
                if (not self.has_mtp) and M >= 2:
                    c_rem  = (ctypes.c_int * M)(*[max(1, min(a.req.max_tokens - len(a.req.out_ids), self.slot_kv_cap - 2 - a.pos)) for a in active])
                    c_outm = (ctypes.c_int * (M * 32))()
                    c_nacc = (ctypes.c_int * M)()
                    rc = self.lib.g53_step_multi_spec(
                        self.eng, M, c_slots, c_toks, c_rem, c_temps, c_topps, c_topks, c_rngs, c_outm, c_nacc
                    )
                    used_multi_spec = True
                else:
                    c_out = (ctypes.c_int * M)()
                    rc = self.lib.g53_step_multi(
                        self.eng, M, c_slots, c_toks, c_temps, c_topps, c_topks, c_rngs, c_out
                    )
                    used_multi_spec = False
            if rc != 0:
                for a in active:
                    self._finish_req(a.req, error="g53_step_multi failed")
                active.clear()
                continue

            still_active = []
            for idx, a in enumerate(active):
                a.rng = int(c_rngs[idx])
                toks_got = [int(c_outm[idx * 32 + j]) for j in range(int(c_nacc[idx]))] if used_multi_spec else [int(c_out[idx])]
                finished = False
                for tid in toks_got:
                    a.cur_tok = tid
                    a.pos += 1
                    a.req.out_ids.append(tid)
                    if tid in EOS_IDS or a.req.cancelled:
                        self._finish_req(a.req, finish_reason="stop")
                        finished = True
                        break
                    a.req.push_tok(tid)
                    if len(a.req.out_ids) >= a.req.max_tokens or a.pos >= self.slot_kv_cap - 1:
                        self._finish_req(a.req, finish_reason="length")
                        finished = True
                        break
                if not finished:
                    still_active.append(a)
            active = still_active

    def teacher_force(self, token_ids: List[int], start_len: int, want_ids: List[int]):
        L = len(token_ids)
        # Positions needed: p = max(0, start_len - 1) .. L - 1
        p0 = max(0, start_len - 1)
        n_pos = L - p0
        n_sup = len(want_ids)
        c_toks = (ctypes.c_int * L)(*token_ids)
        c_sup  = (ctypes.c_int * max(1, n_sup))(*(want_ids if n_sup else [0]))
        out_t20_i = (ctypes.c_int * (n_pos * 20))()
        out_t20_v = (ctypes.c_float * (n_pos * 20))()
        out_sup_v = (ctypes.c_float * (n_pos * max(1, n_sup)))()
        with self._hw_lock:
            rc = self.lib.g53_teacher_force_logprobs(
                self.eng, c_toks, L, p0, c_sup, n_sup, out_t20_i, out_t20_v, out_sup_v
            )
        if rc != 0:
            raise RuntimeError(f"g53_teacher_force_logprobs failed rc={rc}")

        def dist(idx):
            top = [[float(out_t20_v[idx * 20 + k]), int(out_t20_i[idx * 20 + k]), None] for k in range(20)]
            sel = [[float(out_sup_v[idx * n_sup + s]), int(want_ids[s]), None] for s in range(n_sup)] if n_sup else []
            return top, sel

        in_top, in_ids = [], []
        for t in range(start_len, L):
            if t == 0:
                in_top.append(None); in_ids.append(None); continue
            a, b = dist((t - 1) - p0)
            in_top.append(a); in_ids.append(b)
        o_top, o_ids = dist((L - 1) - p0)
        return {
            "input_top_logprobs": in_top,
            "input_token_ids_logprobs": in_ids,
            "output_top_logprobs": [o_top],
            "output_token_ids_logprobs": [o_ids],
            "next_token": int(o_top[0][1]),
        }

    def render_chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
                    enable_thinking: bool = True, reasoning_effort: Optional[str] = None) -> str:
        norm = normalize_messages_for_template(messages)
        re_eff = reasoning_effort or self.default_reasoning_effort
        kwargs: Dict[str, Any] = {
            "messages": norm,
            "add_generation_prompt": True,
        }
        if re_eff in ("low", "high", "max"):
            kwargs["reasoning_effort"] = re_eff
        if tools:
            kwargs["tools"] = tools
        p = self.chat_tpl.render(**kwargs)
        if not enable_thinking and p.endswith("<think>"):
            p += "</think>"
        return p


app = FastAPI()
srv: Optional[EngineServer] = None


class ChatReq(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 0
    seed: Optional[int] = None
    stream: bool = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    stop: Optional[Union[str, List[str]]] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class CompReq(BaseModel):
    model: str = MODEL_ID
    prompt: str
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 0
    seed: Optional[int] = None
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None


def watch_disconnect(req: Request):
    gone = asyncio.Event()
    async def watch():
        while not gone.is_set():
            if await req.is_disconnected():
                gone.set()
                return
            await asyncio.sleep(0.1)
    return gone, asyncio.create_task(watch())


@app.post("/reset_stats")
def reset_stats_ep():
    srv.lib.g53_reset_stats(srv.eng)
    return {"ok": True}


@app.post("/tune")
async def tune_ep(request: Request):
    body = await request.json()
    if "mtp_k" in body:
        srv.mtp_k = int(body["mtp_k"])
        srv.lib.g53_set_mtp_k(srv.eng, srv.mtp_k)
    if "mtp_mode" in body:
        srv.lib.g53_set_mtp_mode(srv.eng, int(body["mtp_mode"]))
    if "ngram_k" in body:
        srv.lib.g53_set_ngram_k(srv.eng, int(body["ngram_k"]))
    if "ngram_mtp_conf" in body:
        srv.lib.g53_set_ngram_mtp_conf(srv.eng, ctypes.c_float(float(body["ngram_mtp_conf"])))
    if "spec_scratch" in body:
        srv.lib.g53_set_spec_scratch(srv.eng, int(body["spec_scratch"]))
    if "split_miss_min" in body:
        srv.lib.g53_set_split_miss_min(srv.eng, int(body["split_miss_min"]))
    if "promo_fix" in body:
        srv.lib.g53_set_promo_fix(srv.eng, int(body["promo_fix"]))
    if "dec_nvme_thr" in body:
        srv.lib.g53_set_dec_nvme_thr(srv.eng, int(body["dec_nvme_thr"]))
    srv.lib.g53_set_pf_knobs(
        srv.eng,
        int(body.get("b70_pct", -1)),
        int(body.get("amx_pct", -1)),
        int(body.get("use_x4", -1)),
    )
    if any(k in body for k in ("mtp_conf", "mtp_conf_thresh", "mtp_cum_conf", "mtp_cum_conf_thresh", "pf_ahead_max", "rec_kda")):
        mc = body.get("mtp_conf", body.get("mtp_conf_thresh", -1.0))
        mcc = body.get("mtp_cum_conf", body.get("mtp_cum_conf_thresh", -1.0))
        srv.lib.g53_set_decode_knobs(
            srv.eng,
            ctypes.c_float(float(mc)),
            ctypes.c_float(float(mcc)),
            int(body.get("pf_ahead_max", -1)),
            int(body.get("rec_kda", -1)),
        )
    if any(k in body for k in ("decode_cache", "dyn_promo", "short_pf_cache_max", "core_pct", "promo_hits")):
        srv.lib.g53_set_cache_knobs(
            srv.eng,
            int(body.get("decode_cache", -1)),
            int(body.get("dyn_promo", -1)),
            int(body.get("short_pf_cache_max", -1)),
            int(body.get("core_pct", -1)),
            int(body.get("promo_hits", -1)),
        )
    if "pf_scale_m" in body:
        srv.lib.g53_set_pf_scale_m(srv.eng, int(body["pf_scale_m"]))
    if any(k in body for k in ("warm_ram_max", "warm_per_layer", "promo_chunk_mb", "defer_restore")):
        srv.lib.g53_set_s9_knobs(
            srv.eng,
            int(body.get("warm_ram_max", -1)),
            int(body.get("warm_per_layer", -1)),
            int(body.get("promo_chunk_mb", -1)),
            int(body.get("defer_restore", -1)),
        )
    if any(k in body for k in ("self_spec_k", "self_spec_mode", "self_spec_conf", "self_spec_cum", "self_spec_prefetch", "self_spec_pf_batch")):
        srv.lib.g53_set_self_spec_knobs(
            srv.eng,
            int(body.get("self_spec_k", -1)),
            int(body.get("self_spec_mode", -1)),
            ctypes.c_float(float(body.get("self_spec_conf", -1.0))),
            ctypes.c_float(float(body.get("self_spec_cum", -1.0))),
            int(body.get("self_spec_prefetch", -1)),
            int(body.get("self_spec_pf_batch", -1)),
        )
    if any(k in body for k in ("ubc_bypass_cold", "oracle_wave", "oracle_ahead")):
        srv.lib.g53_set_s22_knobs(
            srv.eng,
            int(body.get("ubc_bypass_cold", -1)),
            int(body.get("oracle_wave", -1)),
            int(body.get("oracle_ahead", -1)),
        )
    if any(k in body for k in ("nvme_split", "spec_cooldown")):
        srv.lib.g53_set_s22b_knobs(
            srv.eng,
            int(body.get("nvme_split", -1)),
            int(body.get("spec_cooldown", -1)),
        )
    if "ubc_split" in body:
        srv.lib.g53_set_ubc_split(srv.eng, int(body["ubc_split"]))
    if any(k in body for k in ("self_spec_drift", "self_spec_k1_min")):
        srv.lib.g53_set_s25_knobs(
            srv.eng,
            ctypes.c_float(float(body.get("self_spec_drift", -1.0))),
            ctypes.c_float(float(body.get("self_spec_k1_min", -1.0))),
        )
    if any(k in body for k in ("oracle_verify_wave", "oracle_hi_ml", "s26_multi_wave")):
        srv.lib.g53_set_s26_knobs(
            srv.eng,
            int(body.get("oracle_verify_wave", -1)),
            int(body.get("oracle_hi_ml", -1)),
            int(body.get("s26_multi_wave", -1)),
        )
    if any(k in body for k in ("multi_spec_k", "multi_spec_mode", "multi_spec_conf", "multi_spec_cum", "multi_spec_k1_min", "promo_hyst")):
        srv.lib.g53_set_s28_knobs(
            srv.eng,
            int(body.get("multi_spec_k", -1)),
            int(body.get("multi_spec_mode", -1)),
            ctypes.c_float(float(body.get("multi_spec_conf", -1.0))),
            ctypes.c_float(float(body.get("multi_spec_cum", -1.0))),
            ctypes.c_float(float(body.get("multi_spec_k1_min", -1.0))),
            ctypes.c_float(float(body.get("promo_hyst", -1.0))),
        )
    if any(k in body for k in ("decode_tier_policy", "decode_renorm_cap", "decode_use_ubc", "decode_min_res_k")):
        srv.lib.g53_set_s29_knobs(
            srv.eng,
            int(body.get("decode_tier_policy", -1)),
            ctypes.c_float(float(body.get("decode_renorm_cap", -1.0))),
            int(body.get("decode_use_ubc", -1)),
            int(body.get("decode_min_res_k", -1)),
        )
    if any(k in body for k in ("decode_min_res_bnd", "decode_min_res_w", "decode_min_res_wbnd", "bg_filler_mode")):
        srv.lib.g53_set_s32b_knobs(
            srv.eng,
            int(body.get("decode_min_res_bnd", -2)),
            ctypes.c_float(float(body.get("decode_min_res_w", -1.0))),
            ctypes.c_float(float(body.get("decode_min_res_wbnd", -2.0))),
            int(body.get("bg_filler_mode", -2)),
        )
    if "p2_skip_metal_k" in body:
        srv.lib.g53_set_p2_skip_metal_k(srv.eng, int(body["p2_skip_metal_k"]))
    if any(k in body for k in ("zero_usb_mode", "z_b70_dm", "decode_min_res_m0", "p2_skip_metal_w")):
        srv.lib.g53_set_s33_knobs(
            srv.eng,
            int(body.get("zero_usb_mode", -1)),
            int(body.get("z_b70_dm", -1)),
            int(body.get("decode_min_res_m0", -1)),
            ctypes.c_float(float(body.get("p2_skip_metal_w", -1.0))),
        )
    if "q2_adm_per_step" in body:
        srv.lib.g53_set_s34_knobs(srv.eng, int(body.get("dyn_promo", -1)), int(body["q2_adm_per_step"]))
    if any(k in body for k in ("adaptive_z_thresh", "adaptive_z_hyst", "use_rec_hyb_b")):
        srv.lib.g53_set_s35_knobs(
            srv.eng,
            ctypes.c_float(float(body.get("adaptive_z_thresh", -1.0))),
            ctypes.c_float(float(body.get("adaptive_z_hyst", -1.0))),
            int(body.get("use_rec_hyb_b", -1)),
        )
    if any(k in body for k in ("moe_mb4_p", "sh_mb4_p", "p6_promo_kb")):
        srv.lib.g53_set_s37_knobs(
            srv.eng,
            int(body.get("moe_mb4_p", -1)),
            int(body.get("sh_mb4_p", -1)),
            int(body.get("p6_promo_kb", -1)),
        )
    return {"ok": True, "mtp_k": srv.mtp_k}


@app.get("/routing_counts")
def routing_counts_ep():
    arr = (ctypes.c_uint64 * 12096)()
    srv.lib.g53_get_routing_counts(srv.eng, arr)
    return {"counts": [int(x) for x in arr]}


@app.get("/health")
@app.get("/stats")
def health():
    st = Glm53Stats()
    srv.lib.g53_get_stats(srv.eng, ctypes.byref(st))
    tot = max(1, st.b70_hits + st.ram_hits + st.nvme_misses)
    wall_s = max((st.ms_total + st.ms_mtp_draft) / 1000.0, 1e-9)
    t1_s = max((st.ms_b70_attn + st.ms_b70_moe + st.ms_lmhead + (0.0 if srv.has_mtp else st.ms_mtp_draft)) / 1000.0, 1e-9)
    t2_s = max(st.ms_metal_gpu / 1000.0, 1e-9)
    ubc_s = max(st.ms_ubc / 1000.0, 1e-9)
    nvme_s = max(st.ms_t3_nvme / 1000.0, 1e-9)
    usb_s = max(st.ms_usb / 1000.0, 1e-9)
    agg_model_b = st.bytes_t1_vram + st.bytes_t2_metal
    agg_all_b = agg_model_b + st.bytes_t25_ubc + st.bytes_t3_nvme + st.bytes_usb_h2d + st.bytes_usb_d2h
    return {
        "status": "ok",
        "model": MODEL_ID,
        "max_ctx": srv.max_ctx,
        "max_slots": srv.max_slots,
        "b70_experts": srv.n_b70,
        "ram_slots": srv.n_ram,
        "mtp_enabled": srv.has_mtp,
        "mtp_k": srv.mtp_k,
        "mtp_accept_len": round(st.mtp_accepted / st.mtp_steps, 2) if st.mtp_steps > 0 else 0.0,
        "startup_s": round(srv.startup_s, 2),
        "tokens_done": st.tokens_done,
        "b70_hit_pct": round(100.0 * st.b70_hits / tot, 2),
        "ram_hit_pct": round(100.0 * st.ram_hits / tot, 2),
        "nvme_miss_pct": round(100.0 * st.nvme_misses / tot, 2),
        "ubc_hits": st.ubc_hits,
        "nvme_cold_reads": st.nvme_cold_reads,
        "pf_hits": st.pf_hits,
        "b70_promos": st.b70_promos,
        "b70_demotions": st.b70_demotions,
        "adaptive_z_cnt": srv.lib.g53_adaptive_z_cnt(srv.eng),
        "pending_b70_restore": srv.lib.g53_pending_b70_restore(srv.eng),
        "bw": {
            "agg_effective_model_gbs": round(agg_model_b / wall_s / 1e9, 2) if st.ms_total > 0 else 0.0,
            "agg_all_tiers_gbs": round(agg_all_b / wall_s / 1e9, 2) if st.ms_total > 0 else 0.0,
            "t1_vram_compute_gbs": round(st.bytes_t1_vram / t1_s / 1e9, 2) if st.bytes_t1_vram > 0 else 0.0,
            "t1_vram_wall_gbs": round(st.bytes_t1_vram / wall_s / 1e9, 2) if st.ms_total > 0 else 0.0,
            "t2_metal_compute_gbs": round(st.bytes_t2_metal / t2_s / 1e9, 2) if st.bytes_t2_metal > 0 else 0.0,
            "t2_metal_wall_gbs": round(st.bytes_t2_metal / wall_s / 1e9, 2) if st.ms_total > 0 else 0.0,
            "t25_ubc_to_ram_gbs": round(st.bytes_t25_ubc / ubc_s / 1e9, 2) if st.ms_ubc > 0 else 0.0,
            "t3_nvme_to_ram_gbs": round(st.bytes_t3_nvme / nvme_s / 1e9, 2) if st.ms_t3_nvme > 0 else 0.0,
            "usb4_total_wall_mbs": round((st.bytes_usb_h2d + st.bytes_usb_d2h) / wall_s / 1e6, 2) if st.ms_total > 0 else 0.0,
            "usb4_h2d_mb": round(st.bytes_usb_h2d / 1e6, 2),
            "usb4_d2h_mb": round(st.bytes_usb_d2h / 1e6, 2),
            "t1_vram_gb": round(st.bytes_t1_vram / 1e9, 3),
            "t2_metal_gb": round(st.bytes_t2_metal / 1e9, 3),
            "t25_ubc_gb": round(st.bytes_t25_ubc / 1e9, 3),
            "t3_nvme_gb": round(st.bytes_t3_nvme / 1e9, 3),
        },
        "ms": {
            "total": round(st.ms_total, 1),
            "b70_attn": round(st.ms_b70_attn, 1),
            "b70_moe": round(st.ms_b70_moe, 1),
            "metal": round(st.ms_metal, 1),
            "metal_gpu": round(st.ms_metal_gpu, 1),
            "amx": round(st.ms_amx, 1),
            "nvme": round(st.ms_nvme, 1),
            "ubc": round(st.ms_ubc, 1),
            "t3_nvme": round(st.ms_t3_nvme, 1),
            "lmhead": round(st.ms_lmhead, 1),
            "usb": round(st.ms_usb, 1),
            "mtp_draft": round(st.ms_mtp_draft, 1),
            "mtp_verify": round(st.ms_mtp_verify, 1),
            "mtp_rollback": round(st.ms_mtp_rollback, 1),
        },
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_ID,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "sybil-solutions",
            "max_model_len": srv.max_ctx,
        }],
    }


@app.post("/tokenize")
async def tokenize_ep(request: Request):
    body = await request.json()
    text = body.get("prompt")
    if text is None:
        text = body.get("content")
    if text is None:
        text = body.get("text", "")
    ids = srv.tok.encode(text, add_special_tokens=False).ids
    return {"tokens": ids, "count": len(ids)}


@app.post("/generate")
async def generate_ep(request: Request):
    body = await request.json()
    sp = body.get("sampling_params") or {}
    if body.get("input_ids") is not None:
        ids = [int(x) for x in body["input_ids"]]
    else:
        ids = srv.tok.encode(body.get("text", ""), add_special_tokens=False).ids
    if body.get("return_logprob"):
        start_len = int(body.get("logprob_start_len", 0))
        want_ids = [int(x) for x in (body.get("token_ids_logprob") or [])]
        r = await asyncio.to_thread(srv.teacher_force, ids, start_len, want_ids)
        meta = {k: r[k] for k in ("input_top_logprobs", "input_token_ids_logprobs", "output_top_logprobs", "output_token_ids_logprobs")}
        meta["prompt_tokens"] = len(ids)
        meta["completion_tokens"] = 1
        return {"text": srv.tok.decode([r["next_token"]], skip_special_tokens=False), "meta_info": meta}

    greq = GenRequest(
        prompt_ids=ids,
        max_tokens=int(sp.get("max_new_tokens") or 128),
        temperature=float(sp.get("temperature", 0.0)),
        top_p=float(sp.get("top_p", 0.95)),
        top_k=int(sp.get("top_k", 0)),
        seed=_make_seed(sp.get("seed")),
        starts_in_think=False,
        has_tools=False,
    )
    srv.submit(greq)
    await asyncio.to_thread(greq.done_ev.wait)
    if greq.error:
        raise RuntimeError(greq.error)
    clean = [i for i in greq.out_ids if i not in EOS_IDS]
    return {
        "text": srv.tok.decode(clean, skip_special_tokens=False),
        "meta_info": {"prompt_tokens": len(ids), "completion_tokens": len(greq.out_ids)},
    }


def _make_seed(seed: Optional[int]) -> int:
    if seed is not None:
        return int(seed) & 0xFFFFFFFFFFFFFFFF
    return (int(time.time_ns()) ^ (uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


async def _stream_chat_sse(req: GenRequest, http_req: Request, model: str, cmpl_id: str, created: int):
    in_think = req.starts_in_think
    seen_ids: List[int] = []
    emitted_think_len = 0
    emitted_content_len = 0
    content_start_idx = 0
    gone, wtask = watch_disconnect(http_req)
    yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
    try:
        while True:
            if gone.is_set():
                req.cancelled = True
                return
            try:
                tid = await asyncio.wait_for(req.async_q.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            if tid is None:
                break
            seen_ids.append(tid)
            full = srv.tok.decode(seen_ids, skip_special_tokens=False)
            if in_think:
                end_pos = full.find("</think>")
                if end_pos >= 0:
                    if end_pos > emitted_think_len:
                        piece = full[emitted_think_len:end_pos]
                        emitted_think_len = end_pos
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
                    in_think = False
                    after = full[end_pos + len("</think>"):]
                    stripped = after.lstrip("\r\n ")
                    content_start_idx = len(full) - len(stripped)
                    emitted_content_len = content_start_idx
                    if not req.has_tools and len(full) > emitted_content_len:
                        piece = full[emitted_content_len:]
                        emitted_content_len = len(full)
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"
                else:
                    safe_end = max(emitted_think_len, len(full) - 8)
                    if safe_end > emitted_think_len:
                        piece = full[emitted_think_len:safe_end]
                        emitted_think_len = safe_end
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
            else:
                if not req.has_tools:
                    if len(full) > emitted_content_len:
                        piece = full[emitted_content_len:]
                        emitted_content_len = len(full)
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"

        full = srv.tok.decode(seen_ids, skip_special_tokens=False)
        finish_reason = req.finish_reason
        if in_think:
            if len(full) > emitted_think_len:
                piece = full[emitted_think_len:]
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
        elif req.has_tools:
            tail_txt = full[content_start_idx:]
            calls, cleaned = parse_tool_calls(tail_txt, req.tools)
            if cleaned:
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': cleaned}, 'finish_reason': None}]})}\n\n"
            if calls:
                tc_deltas = [{"index": i, **c} for i, c in enumerate(calls)]
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'tool_calls': tc_deltas}, 'finish_reason': None}]})}\n\n"
                finish_reason = "tool_calls"
        elif len(full) > emitted_content_len:
            piece = full[emitted_content_len:]
            yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"

        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}], 'usage': {'prompt_tokens': len(req.prompt_ids), 'completion_tokens': len(req.out_ids), 'total_tokens': len(req.prompt_ids) + len(req.out_ids)}})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        req.cancelled = True
        gone.set()
        wtask.cancel()


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatReq, http_request: Request):
    ctk = req.chat_template_kwargs or {}
    enable_thinking = bool(ctk.get("enable_thinking", True))
    reasoning_effort = req.reasoning_effort or ctk.get("reasoning_effort")
    prompt = srv.render_chat(req.messages, tools=req.tools, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
    prompt_ids = srv.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) >= srv.max_ctx:
        return JSONResponse(status_code=400, content={"error": {"message": f"prompt ({len(prompt_ids)} tokens) exceeds max_ctx ({srv.max_ctx})", "type": "invalid_request_error"}})
    max_toks = req.max_completion_tokens or req.max_tokens or 4096
    max_toks = max(1, min(int(max_toks), max(1, srv.max_ctx - len(prompt_ids))))
    temp = float(req.temperature) if req.temperature is not None else 1.0
    top_p = float(req.top_p) if req.top_p is not None else 0.95
    top_k = int(req.top_k) if req.top_k is not None else 0
    starts_in_think = prompt.endswith("<think>")
    has_tools = bool(req.tools)

    loop = asyncio.get_running_loop()
    greq = GenRequest(
        prompt_ids=prompt_ids,
        max_tokens=max_toks,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=_make_seed(req.seed),
        starts_in_think=starts_in_think,
        has_tools=has_tools,
        tools=req.tools,
        async_q=asyncio.Queue() if req.stream else None,
        loop=loop if req.stream else None,
    )
    srv.submit(greq)

    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    if req.stream:
        return StreamingResponse(
            _stream_chat_sse(greq, http_request, req.model, cmpl_id, created),
            media_type="text/event-stream",
        )

    await asyncio.to_thread(greq.done_ev.wait)
    if greq.error:
        raise RuntimeError(greq.error)
    clean_ids = [i for i in greq.out_ids if i not in EOS_IDS]
    raw_text = srv.tok.decode(clean_ids, skip_special_tokens=False)
    reasoning, content = split_reasoning_and_content(raw_text, starts_in_think)
    tool_calls = []
    finish_reason = greq.finish_reason
    if has_tools:
        tool_calls, content = parse_tool_calls(content, req.tools)
        if tool_calls:
            finish_reason = "tool_calls"

    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls

    dec_s = max(greq.t_end - greq.t_first_tok, 1e-6)
    pf_s = max(greq.ttft_ms / 1000.0, 1e-6)
    return {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(greq.out_ids),
            "total_tokens": len(prompt_ids) + len(greq.out_ids),
        },
        "timings": {
            "ttft_ms": round(greq.ttft_ms, 1),
            "prefill_tok_s": round(len(prompt_ids) / pf_s, 2),
            "decode_tok_s": round((len(greq.out_ids) - 1) / dec_s, 2) if len(greq.out_ids) > 1 else 0.0,
        },
    }


async def _stream_comp_sse(req: GenRequest, http_req: Request, model: str, cmpl_id: str, created: int):
    seen_ids: List[int] = []
    emitted_len = 0
    gone, wtask = watch_disconnect(http_req)
    try:
        while True:
            if gone.is_set():
                req.cancelled = True
                return
            try:
                tid = await asyncio.wait_for(req.async_q.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            if tid is None:
                break
            seen_ids.append(tid)
            full = srv.tok.decode(seen_ids, skip_special_tokens=False)
            if len(full) > emitted_len:
                piece = full[emitted_len:]
                emitted_len = len(full)
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'text_completion', 'created': created, 'model': model, 'choices': [{'index': 0, 'text': piece, 'finish_reason': None}]})}\n\n"
        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'text_completion', 'created': created, 'model': model, 'choices': [{'index': 0, 'text': '', 'finish_reason': req.finish_reason}]})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        req.cancelled = True
        gone.set()
        wtask.cancel()


@app.post("/v1/completions")
async def completions(req: CompReq, http_request: Request):
    prompt_ids = srv.tok.encode(req.prompt, add_special_tokens=False).ids
    if len(prompt_ids) >= srv.max_ctx:
        return JSONResponse(status_code=400, content={"error": {"message": f"prompt ({len(prompt_ids)} tokens) exceeds max_ctx ({srv.max_ctx})", "type": "invalid_request_error"}})
    max_toks = req.max_tokens or 4096
    max_toks = max(1, min(int(max_toks), max(1, srv.max_ctx - len(prompt_ids))))
    temp = float(req.temperature) if req.temperature is not None else 1.0
    top_p = float(req.top_p) if req.top_p is not None else 0.95
    top_k = int(req.top_k) if req.top_k is not None else 0

    loop = asyncio.get_running_loop()
    greq = GenRequest(
        prompt_ids=prompt_ids,
        max_tokens=max_toks,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=_make_seed(req.seed),
        starts_in_think=False,
        has_tools=False,
        async_q=asyncio.Queue() if req.stream else None,
        loop=loop if req.stream else None,
    )
    srv.submit(greq)

    cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    if req.stream:
        return StreamingResponse(
            _stream_comp_sse(greq, http_request, req.model, cmpl_id, created),
            media_type="text/event-stream",
        )

    await asyncio.to_thread(greq.done_ev.wait)
    if greq.error:
        raise RuntimeError(greq.error)
    clean_ids = [i for i in greq.out_ids if i not in EOS_IDS]
    text = srv.tok.decode(clean_ids, skip_special_tokens=False)
    dec_s = max(greq.t_end - greq.t_first_tok, 1e-6)
    pf_s = max(greq.ttft_ms / 1000.0, 1e-6)
    return {
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "text": text, "finish_reason": greq.finish_reason}],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(greq.out_ids),
            "total_tokens": len(prompt_ids) + len(greq.out_ids),
        },
        "timings": {
            "ttft_ms": round(greq.ttft_ms, 1),
            "prefill_tok_s": round(len(prompt_ids) / pf_s, 2),
            "decode_tok_s": round((len(greq.out_ids) - 1) / dec_s, 2) if len(greq.out_ids) > 1 else 0.0,
        },
    }


def main():
    global srv
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-dir", default="/Users/sero/models/glm53-flash-exl3-3.05bpw")
    ap.add_argument("--b70-dir", default="/Users/sero/b70-glm53")
    ap.add_argument("--b70-experts", type=int, default=-1)
    ap.add_argument("--ram-slots", type=int, default=960)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--mtp-k", type=int, default=4)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    srv = EngineServer(
        args.model_dir, args.b70_dir, args.b70_experts, args.ram_slots,
        args.max_ctx, args.mtp_k, args.reasoning_effort, run_selftest=args.selftest,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
