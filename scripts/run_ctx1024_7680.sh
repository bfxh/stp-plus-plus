#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
tag=ctx1024_s7680
out=runs/big/$tag
rm -rf "$out" "/home/lbx13/ck/$tag"
echo "[ctx7680] start $(date +%H:%M:%S)" >> fixarms.log
for try in 1 2 3 4 5 6 7 8; do
  echo "[ctx7680] $tag try$try $(date +%H:%M:%S)" >> fixarms.log
  STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_ctx1024 STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
    --out_dir $out --steps 7680 --bs 2 --block 1024 --eval_block 512 --seed 82 --log_every 240 \
    --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
    --resume --ckpt_every 240 --ckpt_dir /home/lbx13/ck/$tag \
    >> runs/big/$tag.log 2>&1
  echo "[ctx7680] $tag try$try rc=$? $(date +%H:%M:%S)" >> fixarms.log
  [ -f "$out/run.json" ] && { echo "[ctx7680] $tag DONE $(date +%H:%M:%S)" >> fixarms.log; break; }
  sleep 20
done