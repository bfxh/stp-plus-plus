"""Does a 1B base survive ternary weights?  Pure inference, no training.

BitNet-style abs-mean quantization, per output channel:
    alpha_row = mean(|W_row|)
    W_q      = alpha_row * clamp(round(W_row / alpha_row), -1, 1)

Two variants, measured on the same 200-block ruler as everything else
(`mc_quad/test_b512.npy`, 50 blocks x 4 domains, label = i % 4):

  no_head : every nn.Linear inside model.layers (q k v o gate up down)
  all     : the above + lm_head (note: Llama-3.2-1B ties embeddings, so this
            also ternarizes the input embedding)

Reference is the *stored* per-block NLL of the frozen base
(`runs/big/nll_quad/base_quad.npz`), so the delta is paired block-by-block and
never a difference of two absolute CEs.

Usage:
  python scripts/ternary_probe.py --corpus /mnt/f/aiwork/mc_quad \
      --base_nll runs/big/nll_quad/base_quad.npz --out runs/big/ternary_probe.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from base_ruler_quad import block_nll


def ternarize_linear(mod: nn.Linear, alpha_mode: str = "row") -> tuple[int, int]:
    """In-place abs-mean ternary. Returns (n_zero, n_total)."""
    w = mod.weight.data
    wf = w.float()
    if alpha_mode == "tensor":
        alpha = wf.abs().mean().clamp_min(1e-8)
    else:
        alpha = wf.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    q = torch.clamp(torch.round(wf / alpha), -1.0, 1.0)
    mod.weight.data.copy_((q * alpha).to(w.dtype))
    return int((q == 0).sum()), q.numel()


def ternarize_blocks(model, alpha_mode: str = "row") -> dict:
    stats = {"zeros": 0, "total": 0, "modules": 0}
    for layer in model.model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                z, t = ternarize_linear(m, alpha_mode)
                stats["zeros"] += z
                stats["total"] += t
                stats["modules"] += 1
    return stats


def boot_delta(nll_t, nll_b, ntok, labels, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    doms = [np.where(labels == d)[0] for d in range(int(labels.max()) + 1)]
    vals = np.empty(B)
    for i in range(B):
        idx = np.concatenate([rng.choice(d, size=len(d), replace=True) for d in doms])
        vals[i] = (nll_t[idx].sum() - nll_b[idx].sum()) / ntok[idx].sum()
    return float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/mnt/f/aiwork/mc_quad")
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--ndom", type=int, default=4)
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--base_nll", default="runs/big/nll_quad/base_quad.npz")
    ap.add_argument("--out", default="runs/big/ternary_probe.json")
    ap.add_argument("--nll_dir", default="runs/big/nll_quad")
    ap.add_argument("--alpha", default="row", choices=["row", "tensor"])
    ap.add_argument("--skip_head", action="store_true", help="only measure the block-linears variant")
    a = ap.parse_args()

    t0 = time.time()
    blocks = np.load(f"{a.corpus}/test_b512.npy")[: a.blocks]
    labels = np.array([i % a.ndom for i in range(len(blocks))])

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    print("device:", torch.cuda.get_device_name(0), "tied_embeddings:", tied, flush=True)

    st = np.load(a.base_nll)  # np.savez, not a torch checkpoint
    nll_b = st["nll"].astype(np.float64)
    ntok_b = (st["ntok"] if "ntok" in st else st["ntk"]).astype(np.float64)
    assert len(nll_b) == len(blocks), (len(nll_b), len(blocks))
    ce_b = float(nll_b.sum() / ntok_b.sum())
    print(f"[base] ce={ce_b:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    out = {"base_ce": ce_b, "blocks": int(len(blocks)), "tied_embeddings": tied,
           "quant": f"abs-mean alpha_mode={a.alpha}, clamp(round(w/alpha),-1,1)",
           "variants": {}}

    # ---- variant 1: transformer block linears only
    stats = ternarize_blocks(model, a.alpha)
    nll_t, ntok_t = block_nll(model, blocks, t0)
    ce_t = float(nll_t.sum() / ntok_t.sum())
    mean_d, lo, hi = boot_delta(nll_t, nll_b, ntok_t, labels)
    per_dom = {}
    for d in range(a.ndom):
        idx = labels == d
        per_dom[str(d)] = {
            "ce_base": round(float(nll_b[idx].sum() / ntok_b[idx].sum()), 4),
            "ce_ternary": round(float(nll_t[idx].sum() / ntok_t[idx].sum()), 4),
            "delta": round(float((nll_t[idx].sum() - nll_b[idx].sum()) / ntok_t[idx].sum()), 4),
        }
    out["variants"]["no_head"] = {
        "ce": round(ce_t, 4), "delta": round(ce_t - ce_b, 4),
        "delta_boot": [round(mean_d, 4), round(lo, 4), round(hi, 4)],
        "zero_frac": round(stats["zeros"] / stats["total"], 4),
        "tensors": stats["modules"], "domains": per_dom,
        "sec": round(time.time() - t0, 1),
    }
    np.savez(f"{a.nll_dir}/ternary_no_head_{a.alpha}.npz", nll=nll_t, ntok=ntok_t,
             block=np.arange(len(blocks)))
    print(json.dumps({"variant": "no_head", **{k: v for k, v in out["variants"]["no_head"].items() if k != "domains"}}), flush=True)

    if a.skip_head:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
        print("wrote", a.out, "(skip_head: variant 2 not run)", flush=True)
        return

    # ---- variant 2: + lm_head (tied -> input embedding too)
    zh, th = ternarize_linear(model.lm_head, a.alpha)
    nll_h, ntok_h = block_nll(model, blocks, t0)
    ce_h = float(nll_h.sum() / ntok_h.sum())
    mean_dh, loh, hih = boot_delta(nll_h, nll_b, ntok_h, labels)
    per_dom_h = {}
    for d in range(a.ndom):
        idx = labels == d
        per_dom_h[str(d)] = {
            "ce_base": round(float(nll_b[idx].sum() / ntok_b[idx].sum()), 4),
            "ce_ternary": round(float(nll_h[idx].sum() / ntok_h[idx].sum()), 4),
            "delta": round(float((nll_h[idx].sum() - nll_b[idx].sum()) / ntok_h[idx].sum()), 4),
        }
    out["variants"]["all"] = {
        "ce": round(ce_h, 4), "delta": round(ce_h - ce_b, 4),
        "delta_boot": [round(mean_dh, 4), round(loh, 4), round(hih, 4)],
        "zero_frac": round((stats["zeros"] + zh) / (stats["total"] + th), 4),
        "domains": per_dom_h,
        "sec": round(time.time() - t0, 1),
    }
    np.savez(f"{a.nll_dir}/ternary_all_{a.alpha}.npz", nll=nll_h, ntok=ntok_h,
             block=np.arange(len(blocks)))
    print(json.dumps({"variant": "all", **{k: v for k, v in out["variants"]["all"].items() if k != "domains"}}), flush=True)

    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()


