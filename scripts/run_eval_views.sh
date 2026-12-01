#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
python3 scripts/eval_ck_views.py --ck /home/lbx13/ck/ctx1024_s7680/ck.pt \
  --out runs/big/eval_ctx1024_s7680_views.json > runs/big/eval_views.log 2>&1
echo "rc=$?" >> runs/big/eval_views.log