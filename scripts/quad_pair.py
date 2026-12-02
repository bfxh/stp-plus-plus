"""Paired per-domain comparison of two arms on the quad ruler, from stored per-block NLL.

No forward passes: reads `mc_quad/nll/<tag>.npz` (nll_official / ntk_official) written by
`eval_ck_multi.py`, then bootstraps **within each domain** (labels = i % 4), so the domain
mix is fixed across replicates and the CI reflects block-level noise only.

Usage:
    python scripts/quad_pair.py --a ctx1024_quad_s3840 --b ctx1024_s3840
    python scripts/quad_pair.py --a quad_mixwin_s3840 --b ctx1024_quad_s3840 --ref_domains 0
"""
from __future__ import annotations

import argparse

import numpy as np

DOMAINS = ["code", "chat", "zh", "wt103"]


def load(dir_: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(f"{dir_}/{tag}.npz")
    return z["nll_official"].astype(np.float64), z["ntk_official"].astype(np.float64)


def ce(n: np.ndarray, k: np.ndarray, m: np.ndarray | None = None) -> float:
    return float(n.sum() / k.sum()) if m is None else float(n[m].sum() / k[m].sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--dir", default="/mnt/f/aiwork/mc_quad/nll")
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=82)
    a = ap.parse_args()

    na, ka = load(a.dir, a.a)
    nb, kb = load(a.dir, a.b)
    dom = np.arange(len(na)) % 4
    rng = np.random.default_rng(a.seed)

    print(f"{a.a}  CE={ce(na, ka):.4f}")
    print(f"{a.b}  CE={ce(nb, kb):.4f}")
    print(f"{'domain':7s} {'A':>7s} {'B':>7s} {'Δ':>8s}  95% CI            verdict")
    for d in range(4):
        m = dom == d
        idx = np.where(m)[0]
        diffs = np.empty(a.B)
        for t in range(a.B):
            p = rng.choice(idx, size=len(idx), replace=True)
            diffs[t] = na[p].sum() / ka[p].sum() - nb[p].sum() / kb[p].sum()
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        obs = ce(na, ka, m) - ce(nb, kb, m)
        sig = "SIG" if lo > 0 or hi < 0 else "ns"
        print(f"{DOMAINS[d]:7s} {ce(na,ka,m):7.4f} {ce(nb,kb,m):7.4f} {obs:+8.4f}  "
              f"[{lo:+.4f},{hi:+.4f}]  {sig}")

    # 目标三域等权平均（P-45 修正后的判据）
    tri = [ce(na, ka, dom == d) - ce(nb, kb, dom == d) for d in (0, 1, 2)]
    print(f"目标三域平均 Δ = {sum(tri)/3:+.4f}  (code/chat/zh = "
          + ", ".join(f"{x:+.4f}" for x in tri) + ")")


if __name__ == "__main__":
    main()
