#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for S in 3840 7680; do
  d=/home/lbx13/ck/ctx1024_s15360_n$S
  rm -rf $d; mkdir -p $d
  ln -sf /home/lbx13/ck/ctx1024_s15360/ck_$S.pt $d/ck.pt
done
PYTHONPATH=scripts python3 scripts/eval_ck_multi.py \
  --tags ctx1024_s15360_n3840,ctx1024_s15360_n7680 \
  --views "" --nll_dir runs/big/nll --out runs/big/ledger_scale2.json 2>&1 | grep -v "Loading weights"
date +%H:%M