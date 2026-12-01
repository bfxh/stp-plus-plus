#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
PYTHONPATH=scripts python3 scripts/doc_probe_eval.py --tag base > runs/big/docprobe_base.log 2>&1
PYTHONPATH=scripts python3 scripts/doc_probe_eval.py --tag ctx1024_s7680 > runs/big/docprobe_7680.log 2>&1
echo ALLDONE >> runs/big/docprobe_base.log