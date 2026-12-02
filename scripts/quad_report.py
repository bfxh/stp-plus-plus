"""Tabulate the 4-domain ruler (`mc_quad`) and run paired stratified bootstrap.

Inputs (all produced by the re-eval pass, no forward passes here):
  runs/big/ledger_quad.json               tag -> {official_512: {ce, ...}}
  <nll_dir>/<tag>.npz                     nll_official / ntk_official (per block)
  runs/big/nll/base_quad.npz              the frozen base model on the same 200 blocks

Domain of block i is `i % 4` = code / chat / zh / wt103 (the builder's round-robin).
Bootstrap is stratified by domain: resample blocks *within* each domain with the same
draw for both arms, so the domain mix is held fixed across replicates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DOMAINS = ["code", "chat", "zh", "wt103"]


def load(nll_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(nll_dir / f"{tag}.npz")
    return z["nll_official"].astype(np.float64), z["ntk_official"].astype(np.float64)


def ce(nll: np.ndarray, ntk: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        return float(nll.sum() / ntk.sum())
    return float(nll[mask].sum() / ntk[mask].sum())


def paired_bootstrap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray],
                     dom: np.ndarray, ndom: int, B: int, seed: int) -> dict:
    """Δ = CE(a) − CE(b), resampling blocks within each domain (paired)."""
    n = len(dom)
    idx_by_d = [np.where(dom == d)[0] for d in range(ndom)]
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for t in range(B):
        pick = np.concatenate([rng.choice(i, size=len(i), replace=True) for i in idx_by_d])
        d = ce(a[0][pick], a[1][pick]) - ce(b[0][pick], b[1][pick])
        diffs[t] = d
    obs = ce(a[0], a[1]) - ce(b[0], b[1])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": float(obs), "ci": [float(lo), float(hi)],
            "sig": bool(lo > 0 or hi < 0), "B": B}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default="runs/big/ledger_quad.json")
    ap.add_argument("--nll_dir", default="/mnt/f/aiwork/mc_quad/nll")
    ap.add_argument("--base", default="runs/big/nll/base_quad.npz")
    ap.add_argument("--ref", default="ctx1024_s3840")
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--out", default="runs/big/quad_report.json")
    a = ap.parse_args()

    tags = sorted(t for t in json.load(open(a.ledger)) if not t.startswith("_"))
    ndom = len(DOMAINS)
    rows, banks = [], {}
    for tag in tags:
        nll, ntk = load(Path(a.nll_dir), tag)
        dom = np.arange(len(nll)) % ndom
        banks[tag] = (nll, ntk)
        rows.append({"tag": tag, "ce": ce(nll, ntk),
                     "dom": {DOMAINS[d]: ce(nll, ntk, dom == d) for d in range(ndom)}})
    zb = np.load(a.base)
    base_nll, base_ntk = zb["nll"].astype(np.float64), zb["ntok"].astype(np.float64)
    banks["__base__"] = (base_nll, base_ntk)

    print(f"{'tag':24s} {'CE':>7s} " + " ".join(f"{d:>7s}" for d in DOMAINS))
    for r in sorted(rows, key=lambda x: x["ce"]):
        print(f"{r['tag']:24s} {r['ce']:7.4f} " + " ".join(f"{r['dom'][d]:7.4f}" for d in DOMAINS))

    dom = np.arange(len(base_nll)) % ndom
    pairs = {}
    ref = a.ref
    for tag in tags:
        if tag == ref:
            continue
        pairs[f"{tag}-{ref}"] = paired_bootstrap(banks[tag], banks[ref], dom, ndom, a.B, a.seed)
    out = {"ruler": "mc_quad", "blocks": len(base_nll), "domains": DOMAINS,
           "base_ce": ce(base_nll, base_ntk), "rows": rows, "pairs_vs_ref": pairs,
           "ref": ref}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] -> {a.out}")


if __name__ == "__main__":
    main()
