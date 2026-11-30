#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
python3 scripts/pos_loss.py --tag base > runs/big/pos_loss.log 2>&1
echo "rc=$?" >> runs/big/pos_loss.log