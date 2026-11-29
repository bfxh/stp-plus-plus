#!/usr/bin/env bash
set -e
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
CAP=8000000
build () {  # $1=tokens_per_source  $2=out
  STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
    --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
    --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
    --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
    --tokens-per-source $1 --tokenize-cap $CAP --test-per-source 100 --out $2
}
echo "[fix] build 3M start $(date +%H:%M:%S)"; build 3000000 /mnt/f/aiwork/mc_fix3M
echo "[fix] build 7.2M start $(date +%H:%M:%S)"; build 7200000 /mnt/f/aiwork/mc_fix7M
echo "[fix] builds done $(date +%H:%M:%S)"
run () {  # $1=cache $2=out  (same steps -> same compute, only unique data differs)
  STPP_MODEL=$M STPP_CACHE_DIR=$1 STPP_LOGIT_CHUNK=512 STPP_COMPILE=1 STPP_SKIP_SAVE=1 \
  /home/lbx13/stpenv/bin/python -m stpp.pretrain \
    --out_dir $2 --steps 3840 --bs 4 --block 512 --seed 82 --log_every 480 \
    --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
    > ${2%/}.log 2>&1 || echo "[fix] FAILED $2"
}
echo "[fix] arm A (3M) start $(date +%H:%M:%S)"; run /mnt/f/aiwork/mc_fix3M runs/big/fix3M_s3840
echo "[fix] arm B (7.2M) start $(date +%H:%M:%S)"; run /mnt/f/aiwork/mc_fix7M runs/big/fix7M_s3840
echo "[fix] all done $(date +%H:%M:%S)"
grep -hE '^\[|ppl' runs/big/fix3M_s3840.log runs/big/fix7M_s3840.log | tail -12