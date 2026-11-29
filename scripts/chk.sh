cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "--- procs ---"; ps -eo pid,etimes,rss,cmd | grep "[s]tpp.pretrain" | awk '{printf "pid=%s %ss rss=%dMB\n",$1,$2,$3/1024}'
echo "--- fixarms ---"; cat fixarms.log
echo "--- steps ---"
/home/lbx13/stpenv/bin/python - <<'PY'
import json
for t in ('fix3M_s3840','fix7M_s3840'):
    try: lines=[json.loads(l) for l in open(f'runs/big/{t}/train.jsonl')]
    except FileNotFoundError: print(t,'no file'); continue
    if lines:
        last=lines[-1]; print(t,'steps',last['step'],'ntp',round(last['ntp'],4),'elapsed',round(last['elapsed'],1),'s/step',round(last['elapsed']/max(1,last['step']),3))
    else: print(t,'empty')
PY