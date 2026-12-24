#!/usr/bin/env python3
"""Collect diverse multi-domain routing statistics via /routing_counts and blend with stats_own_dec.json."""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8090"
MODEL = "glm-5.3-flash"

PROMPTS = [
    ("prose_story", "Write a vivid 150-word story about a watchmaker in a coastal town who discovers a clock that runs backwards."),
    ("cpp_systems", "Write a clean C++17 single-producer single-consumer lock-free ring buffer with acquire/release memory ordering and explain why it is safe."),
    ("python_algo", "Write a Python function to find the longest increasing subsequence in O(n log n) time, including path reconstruction and a quick example."),
    ("math_reason", "Prove that there are infinitely many primes congruent to 3 modulo 4, step by step."),
    ("json_tools", "Given a user asking to book a flight from Tokyo to London on May 12 and check hotel availability, output a structured JSON plan with tool calls and parameters."),
    ("qa_science", "Explain clearly how photosynthesis converts sunlight into chemical energy, distinguishing the light-dependent reactions from the Calvin cycle."),
    ("code_review", "A Python web service leaks memory slowly under concurrent requests using an unbounded dict cache and global list of callbacks. Explain the bugs and how to fix them."),
    ("devops_sh", "Write a defensive bash script that monitors disk usage across mounted filesystems, alerts when above 85%, and safely rotates old logs."),
    ("summary", "Summarize the key architectural trade-offs between LSM-trees and B-trees for write-heavy versus read-heavy database workloads."),
    ("dialogue", "Give three practical tips for debugging intermittent network timeouts in distributed microservices."),
]


def get_json(path):
    with urllib.request.urlopen(URL + path, timeout=60) as r:
        return json.loads(r.read())


def post_json(path, body, timeout=300):
    req = urllib.request.Request(
        URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    base_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/sero/b70-glm53/stats_own_dec.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/Users/sero/b70-glm53/stats_multidomain.json"
    blend_w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.50

    before = get_json("/routing_counts")["counts"]
    assert len(before) == 12096

    t0 = time.perf_counter()
    for name, prompt in PROMPTS:
        tp = time.perf_counter()
        res = post_json("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 110,
            "stream": False,
        })
        u = res.get("usage", {})
        print(f"  [{name:12s}] ptok={u.get('prompt_tokens')} ctok={u.get('completion_tokens')} dt={time.perf_counter()-tp:.1f}s", flush=True)

    after = get_json("/routing_counts")["counts"]
    delta = [max(0, after[i] - before[i]) for i in range(12096)]
    tot_delta = sum(delta)
    print(f"Collected {tot_delta:,} multi-domain expert picks across {len(PROMPTS)} domains in {time.perf_counter()-t0:.1f}s", flush=True)

    base = json.load(open(base_path))
    out = {}
    for li in range(42):
        key = f"model.language_model.layers.{li + 3}.mlp"
        b_arr = [float(x) for x in base[key]]
        d_arr = [float(delta[li * 288 + e]) for e in range(288)]
        sb = sum(b_arr) or 1.0
        sd = sum(d_arr) or 1.0
        # Normalize each layer to probability distribution, blend, and scale cleanly to 100,000
        merged = [((1.0 - blend_w) * (b_arr[e] / sb) + blend_w * (d_arr[e] / sd)) * 100000.0 for e in range(288)]
        out[key] = [round(x, 4) for x in merged]

    with open(out_path, "w") as f:
        json.dump(out, f)

    # Measure top-2653 coverage on multi-domain delta BEFORE vs AFTER blend
    base_scores = [(base[f"model.language_model.layers.{li+3}.mlp"][e], li * 288 + e) for li in range(42) for e in range(288)]
    base_scores.sort(key=lambda x: (-x[0], x[1]))
    base_top = {idx for _, idx in base_scores[:2653]}

    new_scores = [(out[f"model.language_model.layers.{li+3}.mlp"][e], li * 288 + e) for li in range(42) for e in range(288)]
    new_scores.sort(key=lambda x: (-x[0], x[1]))
    new_top = {idx for _, idx in new_scores[:2653]}

    base_cov = 100.0 * sum(delta[i] for i in base_top) / max(1, tot_delta)
    new_cov  = 100.0 * sum(delta[i] for i in new_top) / max(1, tot_delta)
    overlap  = len(base_top & new_top)
    print(f"Wrote {out_path} (blend={blend_w}): top-2653 multi-domain coverage {base_cov:.2f}% -> {new_cov:.2f}% (overlap={overlap}/2653)", flush=True)


if __name__ == "__main__":
    main()
