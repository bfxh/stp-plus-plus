#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for c in /mnt/f/aiwork/mixed_cache_big /mnt/f/aiwork/mixed_cache_big2; do
  /home/lbx13/stpenv/bin/python scripts/eval_base.py --cache $c --blocks 60 --bs 1 2>&1 | tail -1
done