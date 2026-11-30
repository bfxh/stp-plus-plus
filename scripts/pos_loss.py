"""Per-position CE for the base model (or a trained adapter) on 2048-wide blocks.

CE(w) conflates two things: how good the model is at position t, and how many
such positions you average. Averaging over a window hides the shape. This dumps
L(t) = CE at position t with t-1 tokens of context, log-spaced buckets, from a
single forward pass -- no extra cost over one 2048 eval.

  L(t) = L_inf + A * t^-gamma   ==>   CE(w) = L_inf + A*w^-gamma/(1-gamma)
so the CE(w) power law fitted earlier should have the *same* gamma, with a
prefactor inflated by 1/(1-gamma). That is a testable identity.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

BINS = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128),
        (128, 256), (256, 512), (512, 768), (768, 1024), (1024, 1280),
        (1280, 1536), (1536, 1792), (1792, 2048)]


@torch.no_grad()
def run(model, blocks: np.ndarray, pos_chunk: int = 256):
    sums = np.zeros(len(BINS))
    cnts = np.zeros(len(BINS))
    for b in blocks:
        ids = torch.from_numpy(b.astype(np.int64)).cuda()[None]
        logits = model(input_ids=ids).logits[0]
        tgt = ids[0, 1:]
        T = logits.shape[0] - 1
        nll = torch.empty(T)
        for s in range(0, T, pos_chunk):
            e = min(s + pos_chunk, T)
            l = F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="none")
            nll[s:e] = l.float().cpu()
        nll_np = nll.cpu().numpy()
        pos = np.arange(1, T + 1)          # position index = context length + 1
        for k, (lo, hi) in enumerate(BINS):
            m = (pos >= lo) & (pos < hi)
            sums[k] += float(nll_np[m].sum())
            cnts[k] += int(m.sum())
    return sums, cnts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--cache", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--blocks", type=int, default=300)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="runs/big/pos_loss.json")
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0})
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        print(f"[adapter] {a.adapter}", flush=True)
    model.eval()

    arr = np.load(f"{a.cache}/test_b512.npy")[: a.blocks]
    sums, cnts = run(model, arr)
    rows = []
    for (lo, hi), s, c in zip(BINS, sums, cnts):
        if c:
            rows.append({"lo": lo, "hi": hi, "n": int(c), "ce": s / c})
            print(f"t in [{lo:5d},{hi:5d})  n={int(c):6d}  CE={s/c:.4f}", flush=True)

    # fit L(t) = L_inf + A t^-gamma on bin centres (weighted by count)
    tc = np.array([(r["lo"] + r["hi"]) / 2 for r in rows], dtype=float)
    yc = np.array([r["ce"] for r in rows])
    wc = np.array([r["n"] for r in rows], dtype=float)
    best = None
    for g in np.arange(0.02, 1.21, 0.002):
        X = np.stack([np.ones_like(tc), tc ** (-g)], axis=1)
        W = np.sqrt(wc)[:, None]
        coef, *_ = np.linalg.lstsq(X * W, yc * np.sqrt(wc), rcond=None)
        r = float(np.sqrt((((X @ coef - yc) ** 2) * wc).sum() / wc.sum()))
        if best is None or r < best[0]:
            best = (r, float(g), float(coef[0]), float(coef[1]))
    rmse, gam, linf, amp = best
    print(json.dumps({"tag": a.tag, "gamma": gam, "L_inf": linf, "A": amp,
                      "rmse": rmse,
                      "A_over_1mgamma": amp / (1 - gam),
                      "L_at_2048": linf + amp * 2048 ** (-gam),
                      "CE_w2048_pred": linf + amp * 2048 ** (-gam) / (1 - gam)},
                     indent=2), flush=True)

    with open(a.out, "w") as f:
        json.dump({"tag": a.tag, "rows": rows, "fit": {"gamma": gam, "L_inf": linf,
                   "A": amp, "rmse": rmse}}, f, indent=2)
    print(f"[done] -> {a.out}")


if __name__ == "__main__":
    main()
