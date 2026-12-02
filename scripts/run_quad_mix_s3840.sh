#!/usr/bin/env bash
# P-43 re-test: same corpus and same compute as ctx1024_quad_s3840, only the window rotates.
# Needs mc_quad/train_b512.npy and train_b2048.npy (both derived from the same 2048 grid),
# otherwise "same text, different view" is not true and the comparison is meaningless.
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
tag=quad_mixwin_s3840
out=runs/big/$tag
mkdir -p $out
echo "[p43r] start $(date +%H:%M:%S)" >> fixarms.log
for try in 1 2 3 4 5 6 7 8; do
  echo "[p43r] $tag try$try $(date +%H:%M:%S)" >> fixarms.log
  STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_quad STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
    --out_dir $out --steps 3840 --bs 2 --block 1024 --eval_block 512 --seed 82 --log_every 480 \
    --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 4 \
    --mix_windows 512,1024,2048 \
    --resume --ckpt_every 3840 --ckpt_dir /home/lbx13/ck/$tag \
    >> runs/big/$tag.log 2>&1
  echo "[p43r] $tag try$try rc=$? $(date +%H:%M:%S)" >> fixarms.log
  [ -f "$out/run.json" ] && { echo "[p43r] $tag DONE $(date +%H:%M:%S)" >> fixarms.log; break; }
  sleep 20
done
