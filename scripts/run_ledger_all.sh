#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
python3 scripts/eval_ck_multi.py \
  --tags ctx1024_s3840,ctx1024_s5760,ctx1024_s7680,ctx2048_s3840,ctx2048_bs2_s1920,fix7M_s3840,flat7M_s5760,mtp2_s3840,shuf3M_s3840,shuf7M_s3840,shuf7M_s5760,zhh_s3840 \
  --views "" --nll_dir runs/big/nll --out runs/big/ledger_all.json > runs/big/ledger_all.log 2>&1
echo "rc=$?" >> runs/big/ledger_all.log