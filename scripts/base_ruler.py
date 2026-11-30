"""Base-model CE on *nested* windows of one text region.

The floor argument in SCALING.md §33.20 rests on two numbers measured with two
different rulers:
  CE_inf = 1.348  (power-law fit on 120k-token contiguous samples per domain)
  c      = 1.313  (coverage-law asymptote on the 300-block test set)
This script puts the base model on the *test* ruler and measures the context
premium with **nested** windows (one 2048 block -> two 1024 halves -> four 512
quarters), so the three windows see byte-identical text and the differences
carry no sampling noise.

Two views:
  anchor : mc_shuf7M/test_b512.npy  first 200 blocks  (exactly the ruler every
           trained arm and the coverage law used)
  probe  : mc_probe2k/test_b512.npy 300 blocks x 2048, viewed at 2048/1024/512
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


@torch.no_grad()
def ce_view(model, blocks: np.ndarray, pos_chunk: int = 256) -> tuple[float, float, int]:
    """Return (ce, nll_sum, n_tok) over shifted positions, chunked over positions."""
    nll, ntok = 0.0, 0
    for b in blocks:
        ids = torch.from_numpy(b.astype(np.int64)).cuda()[None]
        logits = model(input_ids=ids).logits[0]           # (T, V)
        tgt = ids[0, 1:]
        T = logits.shape[0] - 1
        for s in range(0, T, pos_chunk):
            e = min(s + pos_chunk, T)
            l = logits[s:e].float()
            nll += float(F.cross_entropy(l, tgt[s:e], reduction="sum"))
            ntok += e - s
    return nll / ntok, nll, ntok


def per_domain_ce(model, blocks: np.ndarray, dom_of, ndom: int = 3) -> list[float]:
    out = []
    for d in range(ndom):
        sub = blocks[[i for i, b in enumerate(blocks) if dom_of(i) == d]]
        ce, _, _ = ce_view(model, sub)
        out.append(ce)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--anchor", default="/mnt/f/aiwork/mc_shuf7M")
    ap.add_argument("--probe", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--anchor_blocks", type=int, default=200)
    ap.add_argument("--out", default="/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus/runs/big/base_ruler.json")
    a = ap.parse_args()

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    res: dict = {"model": a.model}

    # ---- anchor: the exact ruler of every trained arm --------------------
    anc = np.load(f"{a.anchor}/test_b512.npy")[: a.anchor_blocks]
    ce, _, nt = ce_view(model, anc)
    res["anchor_512"] = {"blocks": int(len(anc)), "ce": ce, "ppl": math.exp(ce),
                         "tokens": nt,
                         "domains": per_domain_ce(model, anc, lambda i: i % 3)}
    print(json.dumps({"stage": "anchor", "ce": round(ce, 4),
                      "domains": [round(x, 4) for x in res["anchor_512"]["domains"]],
                      "elapsed": round(time.time() - t0, 1)}), flush=True)

    # ---- probe: nested 2048 / 1024 / 512 on identical text ----------------
    big = np.load(f"{a.probe}/test_b512.npy")            # (300, 2048)
    views = {
        "2048": (big.reshape(-1, 2048), lambda i: i % 3),
        "1024": (big.reshape(-1, 1024), lambda i: (i // 2) % 3),
        "512": (big.reshape(-1, 512), lambda i: (i // 4) % 3),
    }
    for name, (blocks, dom_of) in views.items():
        ce, _, nt = ce_view(model, blocks)
        res[f"probe_{name}"] = {"blocks": int(len(blocks)), "ce": ce,
                                "ppl": math.exp(ce), "tokens": nt,
                                "domains": per_domain_ce(model, blocks, dom_of)}
        print(json.dumps({"stage": name, "ce": round(ce, 4),
                          "domains": [round(x, 4) for x in res[f"probe_{name}"]["domains"]],
                          "elapsed": round(time.time() - t0, 1)}), flush=True)

    # ---- what the floor argument needs -----------------------------------
    p = {k: res[f"probe_{k}"]["ce"] for k in ("512", "1024", "2048")}
    d = {
        "d_1024_minus_512": p["1024"] - p["512"],
        "d_2048_minus_1024": p["2048"] - p["1024"],
        "d_2048_minus_512": p["2048"] - p["512"],
        "anchor_minus_probe512": res["anchor_512"]["ce"] - p["512"],
    }
    # power law CE(w) = CE_inf + b*w^-gamma, fitted on the three nested points
    w = np.array([512.0, 1024.0, 2048.0])
    y = np.array([p["512"], p["1024"], p["2048"]])
    best = None
    for g in np.arange(0.05, 1.51, 0.005):
        # with gamma fixed, model is linear in (CE_inf, b)
        X = np.stack([np.ones_like(w), w ** (-g)], axis=1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = float(np.sqrt(((X @ coef - y) ** 2).mean()))
        if best is None or r < best[0]:
            best = (r, float(g), float(coef[0]), float(coef[1]))
    rmse, gam, cinf, bb = best
    d.update({
        "gamma": gam, "b": bb, "ce_inf_probe_ruler": cinf,
        "ppl_inf_probe_ruler": math.exp(cinf),
        # shift the probe-ruler asymptote onto the anchor ruler
        "ce_inf_on_anchor_ruler": cinf + d["anchor_minus_probe512"],
        "floor_c_from_coverage_law": 1.3133,
        "coverage_law_c": 3.7179,  # ppl form
    })
    res["delta"] = d
    print(json.dumps({"stage": "delta", **{k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in d.items()},
                      "elapsed": round(time.time() - t0, 1)}, indent=2), flush=True)

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[done] -> {a.out}  {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
