#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cd "$REPO"
M=/mnt/f/aiwork/models/Llama-3.2-1B-Instruct
SH=20261129
build () {
  STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/build_mixed_corpus.py \
    --src code:/mnt/f/aiwork/raw/code_val.parquet:whole_func_string \
    --src chat:/mnt/f/aiwork/raw/chat_0.parquet:messages \
    --src zh:/mnt/f/aiwork/raw/zh_2.parquet:text \
    --tokens-per-source $1 --tokenize-cap 8000000 --test-per-source 100 \
    --shuffle $SH --out $2
}
echo "[shuf] build 3M $(date +%H:%M:%S)"; build 3000000 /mnt/f/aiwork/mc_shuf3M
echo "[shuf] build 7M $(date +%H:%M:%S)"; build 7200000 /mnt/f/aiwork/mc_shuf7M
echo "[shuf] builds done $(date +%H:%M:%S)"
/home/lbx13/stpenv/bin/python - <<'PY'
import numpy as np, json
a=np.load('/mnt/f/aiwork/mc_shuf3M/test_b512.npy'); b=np.load('/mnt/f/aiwork/mc_shuf7M/test_b512.npy')
print('shuf test identical:', np.array_equal(a,b), a.shape)
for c in ('mc_shuf3M','mc_shuf7M'):
    m=json.load(open(f'/mnt/f/aiwork/{c}/meta.json'))
    print(c,'train_blocks',m['_total']['train_blocks'])
PY
echo "[shuf] base CE $(date +%H:%M:%S)"
STPP_MODEL=$M /home/lbx13/stpenv/bin/python scripts/eval_base.py --cache /mnt/f/aiwork/mc_shuf3M --blocks 60 --bs 1 2>&1 | tail -5
run () {
  cache=$1; tag=$2; out=runs/big/$tag
  rm -rf "$out" "/home/lbx13/ck/$tag"
  for try in 1 2 3 4 5 6 7 8; do
    echo "[shuf] $tag try$try $(date +%H:%M:%S)" >> fixarms.log
    STPP_MODEL=$M STPP_CACHE_DIR=$cache STPP_LOGIT_CHUNK=256 STPP_COMPILE=0 STPP_SKIP_SAVE=1 \
    /home/lbx13/stpenv/bin/python -u -m stpp.pretrain \
      --out_dir $out --steps 3840 --bs 4 --block 512 --seed 82 --log_every 240 \
      --lora_dropout 0.05 --lora_r 64 --lora_alpha 128 --domains 3 \
      --resume --ckpt_every 240 --ckpt_dir /home/lbx13/ck/$tag \
      >> runs/big/$tag.log 2>&1
    echo "[shuf] $tag try$try rc=$? $(date +%H:%M:%S)" >> fixarms.log
    [ -f "$out/run.json" ] && { echo "[shuf] $tag DONE" >> fixarms.log; break; }
    sleep 20
  done
}
run /mnt/f/aiwork/mc_shuf3M shuf3M_s3840
run /mnt/f/aiwork/mc_shuf7M shuf7M_s3840
echo "[shuf] all done $(date +%H:%M:%S)" >> fixarms.log