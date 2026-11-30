#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
  --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
  --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
  --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
  --block 2048 --tokens-per-source 7200000 --tokenize-cap 8000000 \
  --test-per-source 100 --shuffle 20261129 --out /mnt/f/aiwork/mc_ctx2048
mv /mnt/f/aiwork/mc_ctx2048/train_b512.npy /mnt/f/aiwork/mc_ctx2048/train_b2048.npy
cp /mnt/f/aiwork/mc_shuf7M/test_b512.npy /mnt/f/aiwork/mc_ctx2048/test_b512.npy
md5sum /mnt/f/aiwork/mc_ctx2048/test_b512.npy