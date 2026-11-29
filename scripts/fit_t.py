import numpy as np
r16 = [(960,4.177),(1920,4.004),(3840,3.891),(5760,3.8790)]
T = np.array([s*2048/1e6 for s,_ in r16]); P = np.array([p for _,p in r16])
best=None
for al in np.arange(0.05,4.0,0.01):
    X = np.stack([np.ones_like(T), T**(-al)],1)
    coef,res,rank,sv = np.linalg.lstsq(X,P,rcond=None)
    pred = X@coef; sse=((pred-P)**2).sum()
    if best is None or sse<best[0]: best=(sse,al,coef,pred)
sse,al,coef,pred = best
c,a = coef
print('best alpha=%.2f c=%.4f a=%.3f rmse=%.4f' % (al,c,a,np.sqrt(sse/len(T))))
print('preds', np.round(pred,4), 'resid', np.round(pred-P,4))
for tq in (7.86, 11.8, 15.8, 26.5, 40, 100):
    print('  T=%6.2fM -> %.4f' % (tq, c+a*tq**(-al)))
print()
print('r64 1920->3840: %.4f ; r16 same span: %.4f' % (3.8661-3.931, 3.891-4.004))
print('r16 curve hits 3.83 at T=%.1fM' % ((a/(3.83-c))**(1/al)))
print('r16 curve hits 3.86 at T=%.1fM' % ((a/(3.86-c))**(1/al)))