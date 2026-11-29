cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "=== py procs ==="
ps -eo pid,ppid,etimes,rss,cmd | grep -E "[p]ython|[s]tpp" | awk '{printf "pid=%s ppid=%s %ss rss=%dMB cmd=%s %s %s\n",$1,$2,$3,$4/1024,$5,$6,$7}'
echo "=== gpu procs ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "=== free ==="
free -m | head -3
echo "=== results ==="
/home/lbx13/stpenv/bin/python - <<'PY'
import json
for t in ('shuf3M_s3840','shuf7M_s3840'):
    r=json.load(open(f'runs/big/{t}/run.json')); e=r['eval']
    print(t, 'ppl=%.4f ce=%.4f wall=%ds' % (e['ppl'],e['ce'],r['wall_sec']), {k:round(v['ppl'],3) for k,v in e.get('domains',{}).items()})
PY