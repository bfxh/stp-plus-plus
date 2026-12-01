#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
while [ ! -f runs/big/mixwin.done ]; do sleep 30; done
sleep 10
PYTHONPATH=scripts python3 scripts/doc_probe_eval.py --tag mixwin_s3840 > runs/big/docprobe_mixwin_s3840.log 2>&1
echo ALLDONE > runs/big/docprobe_mix.done