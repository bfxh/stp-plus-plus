#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export STPP_CACHE_DIR=/mnt/f/aiwork/mc_ctx1024
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
python3 scripts/test_ruler_parity.py 2>&1 | grep -Ev "Loading weights|deprecated"