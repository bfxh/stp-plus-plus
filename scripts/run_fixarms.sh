#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv:/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
rm -f fixarms.log
sync 2>/dev/null; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
run () {
  echo "[fix] $2 start $(date +%H:%M:%S) chunk=256" >> fixarms.log
  STPP_MODEL=$M STPP_CACHE_DIR=$1 STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
    --out_dir $2 --steps 3840 --bs 4 --block 512 --seed 82 --log_every 480 \
    --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
    >> ${2%/}.log 2>&1
  echo "[fix] $2 rc=$? $(date +%H:%M:%S)" >> fixarms.log
}
run /mnt/f/aiwork/mc_fix3M runs/big/fix3M_s3840
run /mnt/f/aiwork/mc_fix7M runs/big/fix7M_s3840
echo "[fix] all done $(date +%H:%M:%S)" >> fixarms.log