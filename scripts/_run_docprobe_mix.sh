#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for T in mixwin_s3840; do
  PYTHONPATH=scripts python3 scripts/doc_probe_eval.py --tag $T > runs/big/docprobe_$T.log 2>&1
done
echo ALLDONE > runs/big/docprobe_mix.done