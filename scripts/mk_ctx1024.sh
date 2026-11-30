#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
  --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
  --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
  --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
  --block 1024 --tokens-per-source 7200000 --tokenize-cap 8000000 \
  --test-per-source 100 --shuffle 20261129 --out /mnt/f/aiwork/mc_ctx1024
# 评测尺子：直接把 shuf7M 那份 512 test 拷进来，逐位相同
cp /mnt/f/aiwork/mc_shuf7M/test_b512.npy /mnt/f/aiwork/mc_ctx1024/test_b512.npy
md5sum /mnt/f/aiwork/mc_ctx1024/test_b512.npy
python3 - <<'PY'
import json
m=json.load(open('/mnt/f/aiwork/mc_ctx1024/meta.json'))
print(m['_total'], 'U_tokens=', m['_total']['train_blocks']*1024/1e6)
PY