#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
log() { echo "[q2] $* $(date +%H:%M:%S)" >> queue.log; }
log "q2 armed (waits for ctx2048)"
until [ -f runs/big/ctx2048_s3840/run.json ] || ! pgrep -f "stpp.pretrain" >/dev/null 2>&1; do sleep 30; done
log "ctx2048 no longer running (run.json: $([ -f runs/big/ctx2048_s3840/run.json ] && echo yes || echo NO))"
while pgrep -f "stpp.pretrain" >/dev/null 2>&1; do sleep 30; done
log "launch ctx1024_s5760"
bash scripts/run_ctx1024_5760.sh
log "ctx1024_s5760 done (run.json: $([ -f runs/big/ctx1024_s5760/run.json ] && echo yes || echo NO))"