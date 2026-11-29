cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
/home/lbx13/stpenv/bin/python - <<'PY'
import json, math
a=json.load(open('runs/big/shuf7M_s3840/run.json'))['eval']
b=json.load(open('runs/big/shuf7M_s5760/run.json'))['eval']
U=17.81
Te=lambda T,U: U*(1-math.exp(-T/U))
c,a_,al=3.7179,0.741,0.84
d_pred = a_*(Te(11.80,U)**(-al) - Te(7.86,U)**(-al))
print('CE 3840=%.4f  5760=%.4f  delta=%.4f' % (a['ce'], b['ce'], b['ce']-a['ce']))
print('predicted delta=%.4f  -> predicted CE=%.4f' % (d_pred, a['ce']+d_pred))
print('residual (meas - pred) = %+.4f nats' % (b['ce']-(a['ce']+d_pred)))
print('ppl 3840=%.4f 5760=%.4f' % (a['ppl'], b['ppl']))
print('domains 3840', {k:round(v['ppl'],3) for k,v in a['domains'].items()})
print('domains 5760', {k:round(v['ppl'],3) for k,v in b['domains'].items()})
PY