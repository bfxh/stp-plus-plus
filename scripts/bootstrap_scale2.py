"""Pairwise bootstrap for the within-trajectory scaling nodes (P-44, partial)."""
import glob, json, os
import numpy as np

D = "runs/big/nll"
data = {}
for p in glob.glob(os.path.join(D, "*.npz")):
    t = os.path.basename(p)[:-4]
    z = np.load(p)
    data[t] = (z["nll_official"].astype(np.float64), z["ntk_official"].astype(np.float64))
N = len(next(iter(data.values()))[0])
lab = np.arange(N) % 3
names = ["code", "chat", "zh"]

def ce(t, i):
    n, k = data[t]
    return n[i].sum() / k[i].sum()

rng = np.random.default_rng(7)
B = 4000
boot = np.array([np.concatenate([rng.choice(np.where(lab == g)[0], size=int((lab == g).sum()),
                                            replace=True) for g in range(3)]) for _ in range(B)])
pairs = [("ctx1024_s15360_n3840", "ctx1024_s15360_n7680"),
         ("ctx1024_s15360_n3840", "ctx1024_s3840"),
         ("ctx1024_s15360_n7680", "ctx1024_s7680")]
out = {}
for a, b in pairs:
    d = np.array([ce(a, i) - ce(b, i) for i in boot])
    lo, hi = np.percentile(d, [2.5, 97.5])
    sig = "SIG" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "ns"
    dg = [ce(a, np.where(lab == g)[0]) - ce(b, np.where(lab == g)[0]) for g in range(3)]
    base = ce(a, np.arange(N)) - ce(b, np.arange(N))
    print(f"{a:22s} vs {b:18s} d={base:+.4f} CI=[{lo:+.4f},{hi:+.4f}] {sig}  "
          + " ".join(f"{n}:{x:+.4f}" for n, x in zip(names, dg)))
    out[f"{a}|{b}"] = {"diff": float(base), "lo": float(lo), "hi": float(hi), "sig": sig,
                       "per_domain": {n: float(x) for n, x in zip(names, dg)}}
json.dump(out, open("runs/big/bootstrap_scale2.json", "w"), indent=2)
print("wrote runs/big/bootstrap_scale2.json")