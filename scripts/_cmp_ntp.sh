#!/usr/bin/env bash
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for f in ctx1024_s3840 ctx2048_bs2_s1920 shuf7M_s5760 mixwin_s3840; do
  echo "== $f"
  grep -E "^\[(240|480|720|960)/" runs/big/$f.log | grep -v Loading
done