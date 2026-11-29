cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
/home/lbx13/stpenv/bin/python - <<'PY'
import json
for t in ('fix3M_s3840','fix7M_s3840'):
    r=json.load(open(f'runs/big/{t}/run.json'))
    e=r['eval']
    print(t)
    print('  ppl=%.4f ce=%.4f blocks=%d wall=%.0fs steps=%d' % (e['ppl'], e['ce'], e['blocks'], r['wall_sec'], r['steps']))
    if 'domains' in e:
        print('  domains:', {k: round(v['ppl'],3) for k,v in e['domains'].items()})
PY