"""Build the mixed-window corpus: one token stream, three aligned granularities.

train_b2048.npy is the 2048-cut stream (mc_ctx2048). 1024/512 are obtained by
reshaping the SAME array, so a 2048 sample contains exactly the two 1024 samples
and four 512 samples that the other arms would see. Aligned at 2048 boundaries.
"""
from __future__ import annotations
import os, shutil
import numpy as np

SRC = "/mnt/f/aiwork/mc_ctx2048/train_b2048.npy"
OUT = "/mnt/f/aiwork/mc_mix"
os.makedirs(OUT, exist_ok=True)
a = np.load(SRC)
print("src", a.shape, a.dtype, flush=True)
np.save(f"{OUT}/train_b2048.npy", a)
np.save(f"{OUT}/train_b1024.npy", a.reshape(-1, 1024))
np.save(f"{OUT}/train_b512.npy", a.reshape(-1, 512))
shutil.copyfile("/mnt/f/aiwork/mc_ctx1024/test_b512.npy", f"{OUT}/test_b512.npy")
print("out", sorted(os.listdir(OUT)), flush=True)
for f in ("train_b512.npy", "train_b1024.npy", "train_b2048.npy"):
    z = np.load(f"{OUT}/{f}", mmap_mode="r")
    print(f, z.shape, flush=True)