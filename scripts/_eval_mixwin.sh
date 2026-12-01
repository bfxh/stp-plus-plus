#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
PYTHONPATH=scripts python3 scripts/eval_ck_multi.py --tags mixwin_s3840 \
  --views "" --nll_dir runs/big/nll --out runs/big/ledger_mixwin.json 2>&1 | grep -v "Loading weights"