#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
rm -f fixarms.log
run () {   # $1=cache  $2=tag
  cache=$1; tag=$2
  out=runs/big/$tag
  rm -rf "$out" "/home/lbx13/ck/$tag"
  for try in 1 2 3 4 5 6 7 8; do
    echo "[fix] $tag try$try $(date +%H:%M:%S)" >> fixarms.log
    STPP_MODEL=$M STPP_CACHE_DIR=$cache STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
    /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
      --out_dir $out --steps 3840 --bs 4 --block 512 --seed 82 --log_every 240 \
      --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
      --resume --ckpt_every 240 --ckpt_dir /home/lbx13/ck/$tag \
      >> runs/big/$tag.log 2>&1
    rc=$?
    echo "[fix] $tag try$try rc=$rc $(date +%H:%M:%S)" >> fixarms.log
    [ -f "$out/run.json" ] && { echo "[fix] $tag DONE" >> fixarms.log; break; }
    sleep 20
  done
}
run /mnt/f/aiwork/mc_fix3M fix3M_s3840
run /mnt/f/aiwork/mc_fix7M fix7M_s3840
echo "[fix] all done $(date +%H:%M:%S)" >> fixarms.log