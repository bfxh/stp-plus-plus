cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
md5sum /mnt/f/aiwork/mc_shuf3M/test_b512.npy /mnt/f/aiwork/mc_shuf7M/test_b512.npy
/home/lbx13/stpenv/bin/python - <<'PY'
import json, numpy as np
for c in ('mc_shuf3M','mc_shuf7M'):
    m=json.load(open(f'/mnt/f/aiwork/{c}/meta.json'))
    print(c, 'train_blocks', m['_total']['train_blocks'], 'test', m['_total'].get('test_blocks'))
a=np.load('/mnt/f/aiwork/mc_shuf3M/test_b512.npy'); b=np.load('/mnt/f/aiwork/mc_shuf7M/test_b512.npy')
print('identical:', np.array_equal(a,b), a.shape)
PY
echo "--- base CE record? ---"
ls -la runs/ | head -5