"""Base-model CE on the rebuilt 4-domain ruler (`mc_quad/test_b512.npy`).

The original ruler (`mc_ctx1024`) has `label = i % 3`; adding wt103 as a 4th domain
breaks that mapping, so the ruler had to be rebuilt. This script measures the only
number that does not depend on any training run: the frozen base model on the new
200-block ruler (50 blocks per domain, `label = i % 4`).

Outputs `runs/big/base_quad.json`:
  ce / nll_sum / n_tok over all 200 blocks, per-domain CE (4 domains),
  per-block nll (so later arms can be paired against the same blocks).

Single normalization by construction: the base model has no second softmax path, so
`model(...).logits` + cross_entropy IS the single-norm view.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

POS_CHUNK = 256


@torch.no_grad()
def block_nll(model, blocks: np.ndarray, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-block (nll_sum, n_tok) over shifted positions, logits chunked by position."""
    nll = np.zeros(len(blocks), dtype=np.float64)
    ntok = np.zeros(len(blocks), dtype=np.int64)
    for i, b in enumerate(blocks):
        if i % 20 == 0:
            print(f"  block {i}/{len(blocks)}  {time.time() - t0:.1f}s", flush=True)
        ids = torch.from_numpy(b.astype(np.int64)).cuda()[None]
        logits = model(input_ids=ids).logits[0]
        tgt = ids[0, 1:]
        T = logits.shape[0] - 1
        for s in range(0, T, POS_CHUNK):
            e = min(s + POS_CHUNK, T)
            nll[i] += float(F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="sum"))
            ntok[i] += e - s
    return nll, ntok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/mnt/f/aiwork/mc_quad")
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--ndom", type=int, default=4)
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--out", default="runs/big/base_quad.json")
    ap.add_argument("--nll_out", default="runs/big/nll/base_quad.npz")
    a = ap.parse_args()

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    print("device:", torch.cuda.get_device_name(0), flush=True)

    blocks = np.load(f"{a.corpus}/test_b512.npy")[: a.blocks]
    nll, ntok = block_nll(model, blocks, t0)
    ce = float(nll.sum() / ntok.sum())
    dom = {}
    for d in range(a.ndom):
        idx = [i for i in range(len(blocks)) if i % a.ndom == d]
        dom[str(d)] = {"blocks": len(idx),
                       "ce": float(nll[idx].sum() / ntok[idx].sum())}

    res = {"corpus": a.corpus, "blocks": int(len(blocks)),
           "n_tok": int(ntok.sum()), "nll_sum": float(nll.sum()),
           "ce": ce, "ppl": math.exp(ce), "domains": dom,
           "sec": round(time.time() - t0, 1)}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    np.savez(a.nll_out, nll=nll, ntok=ntok, block=np.arange(len(blocks)))
    print(json.dumps({"ce": round(ce, 4),
                      "dom": {k: round(v["ce"], 4) for k, v in dom.items()},
                      "tokens": int(ntok.sum()), "sec": res["sec"]}), flush=True)


if __name__ == "__main__":
    main()
