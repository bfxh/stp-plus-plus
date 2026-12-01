"""Flat / dup / shuffle prefix control.

Question: does the long-context gain come from real information, or just from
"seeing more tokens" (positional warm-up / prefix dilution)?

Target: positions [1536,2048) of each probe block (512 real tokens, held fixed).
Prefix: 1536 tokens, 5 conditions:
  real  - the actual tokens 0..1535
  dup   - first 512 real tokens tiled x3        (realistic text, no long-range info)
  flat  - first 16 real tokens tiled x96        (almost no info)
  const - a single token repeated               (no info at all)
  shuf  - real tokens 0..1535 permuted          (bag of tokens, no order)

If CE(real) ~= CE(dup) the gain is not context use.
"""
from __future__ import annotations

import argparse, json, math, time
import numpy as np, torch, torch.nn.functional as F
from eval_ck_multi import load_arm

TSTART = 1536

def tile(x, n):
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, reps)[:n]

def make_prefix(b, cond, rng):
    if cond == "real":
        return b[:TSTART]
    if cond == "dup":
        return tile(b[:512], TSTART)
    if cond == "flat":
        return tile(b[:16], TSTART)
    if cond == "const":
        return np.full(TSTART, b[0], dtype=b.dtype)
    if cond == "shuf":
        p = b[:TSTART].copy(); rng.shuffle(p); return p
    raise ValueError(cond)

@torch.no_grad()
def target_ce(model, blocks, cond, seed=0):
    tot, n = 0.0, 0
    for i, b in enumerate(blocks):
        rng = np.random.default_rng(seed + i)
        ids = np.concatenate([make_prefix(b, cond, rng), b[TSTART:]]).astype(np.int64)
        t = torch.from_numpy(np.ascontiguousarray(ids)).cuda()[None]
        logits = model(input_ids=t).logits[0][TSTART - 1:TSTART - 1 + 512]
        tgt = t[0, TSTART:TSTART + 512]
        tot += float(F.cross_entropy(logits.float(), tgt, reduction="sum")); n += 512
    return tot / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ctx1024_s7680")
    ap.add_argument("--n", type=int, default=100, help="every 3rd probe block")
    ap.add_argument("--probe", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--ck_root", default="/home/lbx13/ck")
    ap.add_argument("--out", default="runs/big/flat_ctrl.json")
    a = ap.parse_args()

    probe = np.load(f"{a.probe}/test_b512.npy")
    blocks = probe[: a.n]   # 0..99 -> 34 code / 33 chat / 33 zh (balanced)
    print(f"[data] {len(blocks)} blocks x 2048, target=[{TSTART},2048)", flush=True)

    if a.tag == "base":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
        m.eval(); step = -1
    else:
        m, step = load_arm(f"{a.ck_root}/{a.tag}/ck.pt", a.model, 64, 128)

    out = {"tag": a.tag, "step": step, "blocks": len(blocks), "target": [TSTART, 2048]}
    t0 = time.time()
    for cond in ["real", "dup", "flat", "const", "shuf"]:
        ce = target_ce(m, blocks, cond)
        out[cond] = ce
        print(f"[{a.tag}] {cond:5s} target_CE={ce:.4f}", flush=True)
    out["sec"] = round(time.time() - t0, 1)
    # deltas vs real
    out["d_dup"] = out["dup"] - out["real"]
    out["d_flat"] = out["flat"] - out["real"]
    out["d_const"] = out["const"] - out["real"]
    out["d_shuf"] = out["shuf"] - out["real"]
    print(f"[{a.tag}] deltas vs real: dup {out['d_dup']:+.4f} flat {out['d_flat']:+.4f} "
          f"const {out['d_const']:+.4f} shuf {out['d_shuf']:+.4f}  ({out['sec']}s)", flush=True)
    try:
        prev = json.load(open(a.out))
    except Exception:
        prev = {}
    prev[a.tag] = out
    json.dump(prev, open(a.out, "w"), indent=2)
    print(f"[done] -> {a.out}", flush=True)

if __name__ == "__main__":
    main()