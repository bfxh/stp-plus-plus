#!/usr/bin/env bash
set -e
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
BIG=/mnt/f/aiwork/mixed_cache_big
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
echo "[r64_5760] start $(date +%H:%M:%S)"
STPP_MODEL=$M STPP_CACHE_DIR=$BIG STPP_LOGIT_CHUNK=512 STPP_COMPILE=1 STPP_SKIP_SAVE=1 \
/home/lbx13/stpenv/bin/python -m stpp.pretrain \
  --out_dir runs/big/r64_5760_s82 --steps 5760 --bs 4 --block 512 --seed 82 --log_every 480 \
  --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 \
  > runs/big/driver10.log 2>&1 || echo "[r64_5760] FAILED"
echo "[r64_5760] done $(date +%H:%M:%S)"
grep -E '^\[' runs/big/driver10.log | tail -12