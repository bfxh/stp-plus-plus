#!/usr/bin/env bash
export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
cd /mnt/f/aiwork
for f in mc_ctx1024/test_b512.npy mc_probe2k/test_b512.npy mc_shuf7M/test_b512.npy; do
  echo "== $f"
  stat -c '%s bytes  %y' "$f"
  md5sum "$f" | cut -c1-32
  python3 - <<'PY' "$f"
import sys, numpy as np
a = np.load(sys.argv[1]); print("shape", a.shape, "dtype", a.dtype)
PY
done