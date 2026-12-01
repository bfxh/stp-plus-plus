import json, glob, os, numpy as np
D='runs/big/nll'
tags=sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D,'*.npz')))
data={t:(np.load(os.path.join(D,t+'.npz'))['nll_official'].astype(np.float64),
         np.load(os.path.join(D,t+'.npz'))['ntk_official'].astype(np.float64)) for t in tags}
N=len(next(iter(data.values()))[0]); names=['code','chat','zh']
lab=np.arange(N)%3
def ce_of(nll,ntk,idx):
    return nll[idx].sum()/ntk[idx].sum()
def ce(t,idx):
    nll,ntk=data[t]; return ce_of(nll,ntk,idx)

print('== per-domain CE (200 blocks: 67/67/66) ==')
hdr=f'{"arm":18s}'+''.join(f'{n:>9s}' for n in names)+f'{"all":>9s}'
print(hdr)
for t in tags:
    row=f'{t:18s}'
    for g in range(3):
        idx=np.where(lab==g)[0]; row+=f'{ce(t,idx):9.4f}'
    row+=f'{ce(t,np.arange(N)):9.4f}'
    print(row)

rng=np.random.default_rng(7); B=4000
# stratified resample: within each domain, sample with replacement same size
boot=[]
for _ in range(B):
    idx=np.concatenate([rng.choice(np.where(lab==g)[0], size=(lab==g).sum(), replace=True) for g in range(3)])
    boot.append(idx)
boot=np.array(boot)

print('\n== stratified-bootstrap SE of total CE ==')
for t in tags:
    bs=np.array([ce(t,i) for i in boot])
    print(f'{t:18s} CE={ce(t,np.arange(N)):.4f} SE={bs.std(ddof=1):.4f} 95%[{np.percentile(bs,2.5):.4f},{np.percentile(bs,97.5):.4f}]  (unstrat SE was 0.057)')

pairs=[('ctx1024_s7680','ctx1024_s5760'),('ctx1024_s7680','ctx1024_s3840'),
 ('ctx1024_s3840','fix7M_s3840'),('ctx1024_s3840','shuf7M_s5760'),
 ('shuf7M_s3840','zhh_s3840'),('zhh_s3840','shuf3M_s3840'),('shuf3M_s3840','shuf7M_s3840'),
 ('flat7M_s5760','shuf7M_s5760'),('ctx2048_s3840','ctx2048_bs2_s1920'),
 ('ctx2048_bs2_s1920','ctx1024_s3840')]
print('\n== stratified paired bootstrap; d=CE(A)-CE(B), neg = A better ==')
out={}
for a,b in pairs:
    d=np.array([ce(a,i)-ce(b,i) for i in boot])
    lo,hi=np.percentile(d,[2.5,97.5]); p=float((d<0).mean())
    sig='SIG' if lo<0 and hi<0 or lo>0 and hi>0 else 'ns'
    # per-domain diffs
    dg=[ce(a,np.where(lab==g)[0])-ce(b,np.where(lab==g)[0]) for g in range(3)]
    print(f'{a:18s} vs {b:18s} d={ce(a,np.arange(N))-ce(b,np.arange(N)):+.4f} CI=[{lo:+.4f},{hi:+.4f}] {sig}  per-dom '+ ' '.join(f'{n}:{x:+.4f}' for n,x in zip(names,dg)))
    out[f'{a}|{b}']=dict(diff=float(ce(a,np.arange(N))-ce(b,np.arange(N))),lo=float(lo),hi=float(hi),sig=sig,
                         per_domain={n:float(x) for n,x in zip(names,dg)})
json.dump(out,open('runs/big/bootstrap_pairs_strat.json','w'),indent=2)
print('\nwrote runs/big/bootstrap_pairs_strat.json')