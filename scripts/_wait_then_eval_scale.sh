#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
while [ ! -f runs/big/s15360.done ]; do sleep 60; done
sleep 10
for S in 3840 7680 11520; do
  d=/home/lbx13/ck/ctx1024_s15360_n$S
  rm -rf $d; mkdir -p $d
  ln -sf /home/lbx13/ck/ctx1024_s15360/ck_$S.pt $d/ck.pt
done
d=/home/lbx13/ck/ctx1024_s15360_n15360
rm -rf $d; mkdir -p $d
ln -sf /home/lbx13/ck/ctx1024_s15360/ck.pt $d/ck.pt
PYTHONPATH=scripts python3 scripts/eval_ck_multi.py \
  --tags ctx1024_s15360_n3840,ctx1024_s15360_n7680,ctx1024_s15360_n11520,ctx1024_s15360_n15360 \
  --views "" --nll_dir runs/big/nll --out runs/big/ledger_scale.json \
  > runs/big/scale_eval.log 2>&1
echo ALLDONE > runs/big/scale_eval.done