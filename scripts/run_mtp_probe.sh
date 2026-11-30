#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
run() {  # $1=tag $2=weight $3=adapter(1/0)
  tag=$1
  adflag="--no-mtp_adapter"; [ "$3" = 1 ] && adflag="--mtp_adapter"
  rm -rf runs/big/$tag
  echo "[probe] $tag start $(date +%H:%M:%S)" >> fixarms.log
  STPP_MODEL=$M STPP_CACHE_DIR=/mnt/f/aiwork/mc_shuf7M STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
    --out_dir runs/big/$tag --steps 240 --bs 4 --block 512 --seed 82 --log_every 80 \
    --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
    --lr_tail -1 --mtp_k 2 --mtp_weight $2 $adflag --mtp_adapter_r 16 \
    --eval_blocks 30 --ckpt_every 0 \
    >> runs/big/$tag.log 2>&1
  echo "[probe] $tag rc=$? $(date +%H:%M:%S)" >> fixarms.log
}
run probe_mtpA 0.3 1
run probe_mtpB 0.3 0
run probe_mtpC 1.0 1
echo "[probe] all done $(date +%H:%M:%S)" >> fixarms.log