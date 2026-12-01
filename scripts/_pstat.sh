#!/usr/bin/env bash
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "trainer procs: $(ps aux | grep '[s]tpp.pretrain' | wc -l)"
echo "waiter procs:  $(ps aux | grep '[_]wait_then_eval_scale' | wc -l)"
ps aux | grep '[s]tpp.pretrain' | awk '{print $2, $11, $12, $13}'
date +%H:%M
grep -v "Loading weights" runs/big/ctx1024_s15360.log | tail -2