cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
/home/lbx13/stpenv/bin/python - <<'PY'
import numpy as np, json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/mnt/f/aiwork/models/Llama-3.2-1B-Instruct')
te = np.load('/mnt/f/aiwork/mc_fix3M/test_b512.npy')
print('test shape', te.shape)
# 交错顺序是 [code, chat, zh]：index % 3 -> domain
for d, name in enumerate(('code','chat','zh')):
    idx = [i for i in range(te.shape[0]) if i % 3 == d]
    first = idx[0]; last = idx[-1]
    print(f'--- {name}: {len(idx)} blocks, first#{first} last#{last} ---')
    for j in (first, last):
        txt = tok.decode(te[j][:120])
        print(f'  [{j}] {txt[:180]!r}')
PY