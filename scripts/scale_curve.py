"""P-44 k-curve over the four within-trajectory nodes.

k_i = -(CE_{i+1} - CE_i) / (steps_per_segment * bs * block)   [CE per M token]
Paired block-level bootstrap gives the CI of each segment's drop.
"""
import glob, json, os
import numpy as np

D = "runs/big/nll"
TAGS = ["ctx1024_s15360_n3840", "ctx1024_s15360_n7680",
        "ctx1024_s15360_n11520", "ctx1024_s15360_n15360"]
TOK_PER_SEG = 3840 * 2 * 1024 / 1e6   # 7.864M

data = {}
for t in TAGS:
    p = os.path.join(D, t + ".npz")
    if not os.path.exists(p):
        continue
    z = np.load(p)
    data[t] = (z["nll_official"].astype(np.float64), z["ntk_official"].astype(np.float64))
N = len(next(iter(data.values()))[0])
lab = np.arange(N) % 3
names = ["code", "chat", "zh"]

def ce(t, i):
    n, k = data[t]
    return n[i].sum() / k[i].sum()

allidx = np.arange(N)
print(f"{'node':10s}{'tokens(M)':>10s}{'CE':>9s}{'k':>8s}  CI of CE-to-prev")
prev = None
rows = []
for t in TAGS:
    if t not in data:
        continue
    c = ce(t, allidx)
    step = int(t.split("_n")[-1])
    toks = step * 2 * 1024 / 1e6
    if prev is None:
        print(f"{step:>10d}{toks:10.1f}{c:9.4f}{'-':>8s}")
    else:
        d = c - prev
        k = -d / TOK_PER_SEG
        print(f"{step:>10d}{toks:10.1f}{c:9.4f}{k:8.4f}  d={d:+.4f}")
        rows.append({"step": step, "tokens_M": toks, "ce": float(c),
                     "d_ce": float(d), "k": float(k)})
    prev = c

if not rows:
    print("[curve] only one node yet")
else:
    rng = np.random.default_rng(7)
    B = 4000
    boot = np.array([np.concatenate([rng.choice(np.where(lab == g)[0], size=int((lab == g).sum()),
                                                replace=True) for g in range(3)]) for _ in range(B)])
    for i, r in enumerate(rows):
        a, b = TAGS[i], TAGS[i + 1]
        if a not in data or b not in data:
            continue
        d = np.array([ce(a, j) - ce(b, j) for j in boot])
        lo, hi = np.percentile(d, [2.5, 97.5])
        r["ci"] = [float(lo), float(hi)]
        r["k_ci"] = [float(-hi / TOK_PER_SEG), float(-lo / TOK_PER_SEG)]
        r["sig"] = "SIG" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "ns"
        dg = [ce(a, np.where(lab == g)[0]) - ce(b, np.where(lab == g)[0]) for g in range(3)]
        r["per_domain"] = {n: float(x) for n, x in zip(names, dg)}
        print(f"  seg {a.split('_n')[-1]}->{b.split('_n')[-1]}: "
              f"k={r['k']:.4f} CI=[{r['k_ci'][0]:.4f},{r['k_ci'][1]:.4f}] {r['sig']}  "
              + " ".join(f"{n}:{x:+.4f}" for n, x in zip(names, dg)))
    json.dump(rows, open("runs/big/scale_curve.json", "w"), indent=2)
    print("wrote runs/big/scale_curve.json")