"""Stratified paired bootstrap focused on the mixed-window arm (P-43)."""
import glob, json, os
import numpy as np

D = "runs/big/nll"
tags = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D, "*.npz")))
data = {}
for t in tags:
    z = np.load(os.path.join(D, t + ".npz"))
    data[t] = (z["nll_official"].astype(np.float64), z["ntk_official"].astype(np.float64))
N = len(next(iter(data.values()))[0])
names = ["code", "chat", "zh"]
lab = np.arange(N) % 3

def ce(t, idx):
    nll, ntk = data[t]
    return nll[idx].sum() / ntk[idx].sum()

rng = np.random.default_rng(7)
B = 4000
boot = np.array([np.concatenate([rng.choice(np.where(lab == g)[0], size=int((lab == g).sum()),
                                            replace=True) for g in range(3)]) for _ in range(B)])

pairs = [("mixwin_s3840", "ctx1024_s3840"), ("mixwin_s3840", "ctx2048_bs2_s1920"),
         ("mixwin_s3840", "shuf7M_s5760"), ("mixwin_s3840", "ctx1024_s7680")]
out = {}
allidx = np.arange(N)
for a, b in pairs:
    d = np.array([ce(a, i) - ce(b, i) for i in boot])
    lo, hi = np.percentile(d, [2.5, 97.5])
    sig = "SIG" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "ns"
    dg = [ce(a, np.where(lab == g)[0]) - ce(b, np.where(lab == g)[0]) for g in range(3)]
    base = ce(a, allidx) - ce(b, allidx)
    print(f"{a:14s} vs {b:18s} d={base:+.4f} CI=[{lo:+.4f},{hi:+.4f}] {sig}  per-dom "
          + " ".join(f"{n}:{x:+.4f}" for n, x in zip(names, dg)))
    out[f"{a}|{b}"] = {
        "diff": float(base), "lo": float(lo), "hi": float(hi), "sig": sig,
        "per_domain": {n: float(x) for n, x in zip(names, dg)},
    }
json.dump(out, open("runs/big/bootstrap_mix.json", "w"), indent=2)
print("wrote runs/big/bootstrap_mix.json")