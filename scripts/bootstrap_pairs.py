import json, glob, os, numpy as np

D = 'runs/big/nll'
def load(tag):
    z = np.load(os.path.join(D, f'{tag}.npz'))
    keys = list(z.keys())
    nll = z['nll_official'].astype(np.float64)
    ntk = z['ntk_official'].astype(np.float64)
    return nll, ntk, keys

tags = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D,'*.npz')))
data = {}
for t in tags:
    data[t] = load(t)

# sanity: same length, same token counts
L = {t: len(data[t][0]) for t in tags}
tk = {t: data[t][1].sum() for t in tags}
print('n tags', len(tags), 'block counts', set(L.values()), 'tokens set', set(int(x) for x in tk.values()))

def ce(t, idx=None):
    nll, ntk, _ = data[t]
    if idx is None:
        return nll.sum()/ntk.sum()
    return nll[idx].sum()/ntk[idx].sum()

B = 4000
rng = np.random.default_rng(20261201)
N = 200
boot_idx = rng.integers(0, N, size=(B, N))

# single-arm SE
print('\n== single-arm CE and bootstrap SE (200 blocks) ==')
res = {}
for t in tags:
    c = ce(t)
    bs = np.array([ce(t, i) for i in boot_idx])
    res[t] = (c, bs.std(ddof=1), np.percentile(bs,2.5), np.percentile(bs,97.5))
    print(f'{t:18s} CE={c:.4f}  SE={bs.std(ddof=1):.4f}  95%[{np.percentile(bs,2.5):.4f},{np.percentile(bs,97.5):.4f}]')

pairs = [
 ('ctx1024_s7680','ctx1024_s5760'),
 ('ctx1024_s7680','ctx1024_s3840'),
 ('ctx1024_s5760','ctx1024_s3840'),
 ('ctx1024_s3840','fix7M_s3840'),
 ('ctx1024_s3840','shuf7M_s5760'),
 ('shuf7M_s3840','zhh_s3840'),
 ('zhh_s3840','shuf3M_s3840'),
 ('shuf3M_s3840','shuf7M_s3840'),
 ('flat7M_s5760','shuf7M_s5760'),
 ('ctx2048_s3840','ctx2048_bs2_s1920'),
 ('ctx2048_bs2_s1920','ctx1024_s3840'),
 ('ctx1024_s7680','ctx2048_bs2_s1920'),
 ('mtp2_s3840','shuf7M_s3840'),
]
print('\n== paired bootstrap: diff = CE(A) - CE(B), negative means A better ==')
out = {}
for a,b in pairs:
    if a not in data or b not in data:
        print('skip', a, b); continue
    d = np.array([ce(a,i) - ce(b,i) for i in boot_idx])
    ca, cb = ce(a), ce(b)
    lo, hi = np.percentile(d,[2.5,97.5])
    p = float((d<0).mean())
    sig = 'SIG' if (lo<0) == (hi<0) else 'ns '
    print(f'{a:18s} vs {b:18s} d={ca-cb:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  p(A<B)={p:.3f}  {sig}')
    out[f'{a}|{b}'] = dict(ce_a=float(ca), ce_b=float(cb), diff=float(ca-cb),
                           lo=float(lo), hi=float(hi), p=float(p), sig=sig)

json.dump(out, open('runs/big/bootstrap_pairs.json','w'), indent=2)
print('\nwrote runs/big/bootstrap_pairs.json')