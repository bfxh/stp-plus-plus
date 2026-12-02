"""Strip optimizer state from finished-arm checkpoints, keeping eval-usable weights.

Why: a ck.pt is 517 MB = model (fp32, 180 MB) + Adam exp_avg/exp_avg_sq (~330 MB).
zstd on the whole file only wins 8.6% (bf16/fp32 weights are near-incompressible),
so the only real lever is dropping `opt` (and the empty `reg` dict).
Model tensors are copied verbatim (fp32, bit-exact) so re-evaluation after a ruler
change still reproduces the published numbers; only resume-training is lost.

Verification before the atomic replace: every model tensor in the new file must be
torch.equal to the original, otherwise the original is left untouched.

Usage:
  python scripts/slim_ck.py --root /home/lbx13/ck --min-mb 300
  python scripts/slim_ck.py /home/lbx13/ck/ctx1024_s3840/ck.pt
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

KEEP = ("step", "epoch", "bstart", "model", "tau", "gen")


def slim(path, manifest):
    t0 = time.time()
    size0 = os.path.getsize(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    kept = {k: ck[k] for k in ck.keys() if k in KEEP}
    dropped = {k: (len(v) if isinstance(v, dict) else 1)
               for k, v in ck.items() if k not in KEEP}
    if "model" not in kept:
        print(f"[skip] {path}: no model key")
        return 0
    tmp = path + ".slim.tmp"
    torch.save(kept, tmp)
    again = torch.load(tmp, map_location="cpu", weights_only=False)
    bad = 0
    for k, v in kept["model"].items():
        w = again["model"][k]
        if v.shape != w.shape or not torch.equal(v, w):
            bad += 1
    if bad:
        os.remove(tmp)
        print(f"[FAIL] {path}: {bad} tensors not bit-exact, original kept")
        return -1
    size1 = os.path.getsize(tmp)
    os.replace(tmp, path)
    manifest.append({
        "path": path, "bytes_before": size0, "bytes_after": size1,
        "dropped": dropped, "verified_bit_exact": True,
        "seconds": round(time.time() - t0, 1),
    })
    print(f"[ok] {path}: {size0/1e6:.0f} -> {size1/1e6:.0f} MB "
          f"({size0/size1:.2f}x) dropped={list(dropped)}")
    return size0 - size1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--root", default="/home/lbx13/ck")
    ap.add_argument("--min-mb", type=float, default=300,
                    help="only files at least this large (already slim ones skip)")
    ap.add_argument("--manifest", default="/home/lbx13/ck/SLIMMED.json")
    a = ap.parse_args()

    todo = list(a.paths) or sorted(glob.glob(os.path.join(a.root, "*", "ck.pt")))
    todo = [p for p in todo if os.path.getsize(p) / 1e6 >= a.min_mb]
    print(f"{len(todo)} checkpoint(s) to slim")
    man, saved = [], 0
    for p in todo:
        r = slim(p, man)
        if r > 0:
            saved += r
    if man:
        old = []
        if os.path.exists(a.manifest):
            old = json.load(open(a.manifest)).get("files", [])
        json.dump({"note": "opt/reg stripped; model fp32 bit-exact; eval-only",
                   "files": old + man}, open(a.manifest, "w"), indent=1)
    print(f"done: saved {saved/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
