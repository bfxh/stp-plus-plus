#!/usr/bin/env bash
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
date +%H:%M
echo "trainer: $(ps aux | grep '[s]tpp.pretrain' | wc -l)  waiter: $(ps aux | grep '[_]wait_then_eval_scale' | wc -l)"
tail -4 fixarms.log
echo ---
grep -v "Loading weights" runs/big/ctx1024_s15360.log | grep -E "^\[" | tail -3
echo ---
ls -la /home/lbx13/ck/ctx1024_s15360/ 2>/dev/null | tail -6
echo ---
cat runs/big/scale_eval.log 2>/dev/null | tail -8
echo ---
ls runs/big/s15360.done runs/big/scale_eval.done runs/big/ctx1024_s15360/run.json 2>/dev/null || echo NOT_YET