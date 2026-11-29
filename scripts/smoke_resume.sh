#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
rm -rf runs/smoke_resume
common="--steps 10 --bs 4 --block 512 --seed 82 --log_every 5 --ckpt_every 5 --lora_r 64 --lora_alpha 128 --domains 3"
echo "=== pass 1 (fresh) ==="
STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_fix3M STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain --out_dir runs/smoke_resume $common 2>&1 | grep -E "^\[|resume|ppl|done"
echo "=== pass 2 (resume) ==="
STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_fix3M STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain --out_dir runs/smoke_resume --resume $common 2>&1 | grep -E "^\[|resume|ppl|done"
echo "=== ckpt ==="
ls -la runs/smoke_resume/ck.pt