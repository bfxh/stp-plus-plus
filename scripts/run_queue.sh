#!/usr/bin/env bash
# 串行队列：flat(schedule) -> mtp2 -> zhh。任何时刻只有一个训练进程占卡。
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
log() { echo "[queue] $* $(date +%H:%M:%S)" >> queue.log; }

wait_idle() {
  local waited=0
  while pgrep -f "stpp.pretrain" >/dev/null 2>&1; do
    sleep 30; waited=$((waited+30))
    if [ "$waited" -ge 10800 ]; then log "TIMEOUT waiting idle (3h)"; return 1; fi
  done
  return 0
}

log "queue start"
# 1) 等 flat7M_s5760 结束（它已经在跑）
until [ -f runs/big/flat7M_s5760/run.json ] || ! pgrep -f "stpp.pretrain" >/dev/null 2>&1; do
  sleep 30
done
log "flat arm no longer running (run.json: $([ -f runs/big/flat7M_s5760/run.json ] && echo yes || echo NO))"

wait_idle || exit 1
log "launch mtp2"
bash scripts/run_mtp2.sh
log "mtp2 finished; run.json: $([ -f runs/big/mtp2_s3840/run.json ] && echo yes || echo NO)"

wait_idle || exit 1
log "launch zhh"
bash scripts/run_zhh.sh
log "zhh finished; run.json: $([ -f runs/big/zhh_s3840/run.json ] && echo yes || echo NO)"
log "queue done"