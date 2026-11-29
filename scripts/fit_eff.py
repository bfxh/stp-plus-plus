import numpy as np
r16 = [(960,4.177),(1920,4.004),(3840,3.891),(5760,3.8790)]
U = 8.85
def fit(Ts, P, label):
    best=None
    for al in np.arange(0.05,4.0,0.01):
        X=np.stack([np.ones_like(Ts), Ts**(-al)],1)
        coef,_,_,_=np.linalg.lstsq(X,P,rcond=None)
        sse=((X@coef-P)**2).sum()
        if best is None or sse<best[0]: best=(sse,al,coef)
    sse,al,coef=best
    print('%s: alpha=%.2f c=%.4f a=%.3f rmse=%.4f' % (label,al,coef[0],coef[1],np.sqrt(sse/len(Ts))))
    return al,coef[0],coef[1]
T  = np.array([s*2048/1e6 for s,_ in r16]); P=np.array([p for _,p in r16])
Te = U*(1-np.exp(-T/U))
print('raw   T:', np.round(T,3))
print('eff T_eff:', np.round(Te,3))
a1=fit(T,P,'raw T   ')
a2=fit(Te,P,'coverage')
al,c,a = a2
# predict the two shuffled arms (same formula, U differs)
def pred(Ux, Tt, al, c, a):
    te = Ux*(1-np.exp(-Tt/Ux))
    return c + a*te**(-al), te
for name, Ux in (('shuf3M U=9.00', 9.00), ('shuf7M U=17.81', 17.81)):
    v,te = pred(Ux, 7.86, al, c, a)
    print('%s -> T_eff=%.3f M, ppl(旧尺度)=%.4f, CE=%.4f' % (name, te, v, np.log(v)))
v3 = pred(9.00,7.86,al,c,a)[0]; v7 = pred(17.81,7.86,al,c,a)[0]
print('predicted dCE (B-A) = %.4f nats ; measured = -0.0051' % (np.log(v7)-np.log(v3)))
print('predicted dppl(旧尺度) = %.4f' % (v7-v3))