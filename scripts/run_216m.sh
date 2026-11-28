#!/usr/bin/env bash
set -e
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
BIG=/mnt/f/aiwork/mixed_cache_big2
echo "[216m] build start $(date +%H:%M:%S)"
STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
  --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
  --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
  --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
  --tokens-per-source 7200000 --out $BIG || exit 1
echo "[216m] build done $(date +%H:%M:%S)"
STEPS=$(STPP_CACHE_DIR=$BIG /home/lbx13/stpenv/bin/python -c "
import numpy as np, os
a=np.load(os.environ['STPP_CACHE_DIR']+'/train_b512.npy'); print(a.shape[0]//4)
")
echo "[216m] steps=$STEPS"
STPP_MODEL=$M STPP_CACHE_DIR=$BIG STPP_LOGIT_CHUNK=512 STPP_COMPILE=1 STPP_SKIP_SAVE=1 \
/home/lbx13/stpenv/bin/python -m stpp.pretrain \
  --out_dir runs/big/r64_e1_216m --steps $STEPS --bs 4 --block 512 --seed 82 --log_every 480 \
  --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 \
  > runs/big/driver11.log 2>&1 || echo "[216m] TRAIN FAILED"
echo "[216m] done $(date +%H:%M:%S)"
grep -E '^\[' runs/big/driver11.log | tail -10