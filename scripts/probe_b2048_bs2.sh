#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
rm -rf runs/big/probe_b2048_bs2
STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_ctx2048 STPP_LOGIT_CHUNK=128 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
/home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
  --out_dir runs/big/probe_b2048_bs2 --steps 40 --bs 2 --block 2048 --eval_block 512 \
  --seed 82 --log_every 20 --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
  --eval_blocks 2 --ckpt_every 0 >> runs/big/probe_b2048_bs2.log 2>&1
echo "[probe2048bs2] rc=$?" >> fixarms.log
grep -E '^\[(0/|20/|done)|out of memory|OutOfMemory' runs/big/probe_b2048_bs2.log | tail -6