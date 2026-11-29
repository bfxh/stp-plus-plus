#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
  --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
  --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
  --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
  --tokenize-cap 8000000 --test-per-source 100 --shuffle 20261129 --concat \
  --budget-map code=5990000,chat=3820000,zh=8000000 \
  --out /mnt/f/aiwork/mc_zhheavy
echo "[mc] md5 test:"
md5sum /mnt/f/aiwork/mc_zhheavy/test_b512.npy /mnt/f/aiwork/mc_shuf7M/test_b512.npy
python3 - <<'PY'
import json
m=json.load(open('/mnt/f/aiwork/mc_zhheavy/meta.json'))
print(m['_total'])
PY