#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for T in shuf7M_s5760 ctx1024_s3840 ctx2048_bs2_s1920; do
  PYTHONPATH=scripts python3 scripts/doc_probe_eval.py --tag $T > runs/big/docprobe_$T.log 2>&1
done
echo ALLDONE > runs/big/docprobe3.done