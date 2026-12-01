"""Score every historical arm from ck.pt on the canonical ruler(s), single pass.

official_512 : mc_ctx1024/test_b512.npy[:200]   (the ruler every arm used)
probe w      : mc_probe2k 300x2048 -> nested 512/1024/2048 on identical text

Also dumps per-block NLL (nll/ntk) so any two arms can be compared **paired** on the
same blocks later, without re-running forward passes.

Per-domain CE comes from per-block sums (no second pass).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def block_nll(model, blocks: np.ndarray, pos_chunk: int = 512):
    nll = np.zeros(len(blocks), dtype=np.float64)
    ntk = np.zeros(len(blocks), dtype=np.float64)
    for i, b in enumerate(blocks):
        ids = torch.from_numpy(np.ascontiguousarray(b, dtype=np.int64)).cuda()[None]
        logits = model(input_ids=ids).logits[0]
        tgt = ids[0, 1:]
        T = logits.shape[0] - 1
        s = 0
        while s < T:
            e = min(s + pos_chunk, T)
            nll[i] += float(F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="sum"))
            s = e
        ntk[i] = T
    return nll, ntk


def ce_of(nll, ntk, mask=None):
    if mask is None:
        return float(nll.sum() / max(ntk.sum(), 1.0))
    return float(nll[mask].sum() / max(ntk[mask].sum(), 1.0))


def load_arm(ck, mpath, r, alpha):
    m = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, device_map={"": 0})
    m = get_peft_model(m, LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", use_rslora=False, target_modules=TARGETS))
    st = torch.load(ck, map_location="cpu", weights_only=False)
    sd = st["model"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    n_lora_missing = len([k for k in missing if "lora_" in k])
    print(f"[ck] {ck} step={st.get('step')} tensors={len(sd)} "
          f"lora_missing={n_lora_missing} unexpected={len(unexpected)}", flush=True)
    if n_lora_missing:
        raise SystemExit("LoRA weights missing - refusing to score")
    m.eval()
    return m, int(st.get("step") or -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--ck_root", default="/home/lbx13/ck")
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--off_cache", default="/mnt/f/aiwork/mc_ctx1024")
    ap.add_argument("--probe", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--off_blocks", type=int, default=200)
    ap.add_argument("--views", default="")
    ap.add_argument("--nll_dir", default="")
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--out", default="runs/big/ledger.json")
    a = ap.parse_args()

    big = np.load(f"{a.off_cache}/test_b512.npy")[: a.off_blocks]
    probe = np.load(f"{a.probe}/test_b512.npy")
    views = {
        "512": (probe.reshape(-1, 512), lambda i: (i // 4) % 3),
        "1024": (probe.reshape(-1, 1024), lambda i: (i // 2) % 3),
        "2048": (probe.reshape(-1, 2048), lambda i: i % 3),
    }
    ledger = {}
    if os.path.exists(a.out):
        try:
            ledger = json.load(open(a.out))
        except Exception:
            ledger = {}
    for tag in [t.strip() for t in a.tags.split(",") if t.strip()]:
        t0 = time.time()
        model, step = load_arm(f"{a.ck_root}/{tag}/ck.pt", a.model, a.r, a.alpha)
        nll, ntk = block_nll(model, big)
        bank = {"official": (nll, ntk)}
        ce = ce_of(nll, ntk)
        e = {"step": step, "official_512": {"blocks": len(big), "ce": ce,
                                           "ppl": math.exp(ce), "tokens": int(ntk.sum())}}
        print(f"[{tag}] official_512 ce={ce:.4f} ppl={math.exp(ce):.3f}", flush=True)
        for name in [v.strip() for v in a.views.split(",") if v.strip()]:
            blocks, dom_of = views[name]
            nll, ntk = block_nll(model, blocks)
            bank[name] = (nll, ntk)
            idx = np.arange(len(blocks))
            per = [ce_of(nll, ntk, idx[[dom_of(int(i)) == d for i in idx]]) for d in range(3)]
            ce = ce_of(nll, ntk)
            e[name] = {"blocks": int(len(blocks)), "ce": ce, "ppl": math.exp(ce),
                       "tokens": int(ntk.sum()), "domains": per}
            print(f"[{tag}] probe_{name} ce={ce:.4f} dom={[round(x,4) for x in per]}", flush=True)
        e["sec"] = round(time.time() - t0, 1)
        ledger[tag] = e
        with open(a.out, "w") as f:
            json.dump(ledger, f, indent=2)
        if a.nll_dir:
            os.makedirs(a.nll_dir, exist_ok=True)
            np.savez(f"{a.nll_dir}/{tag}.npz",
                     **{f"nll_{k}": v[0] for k, v in bank.items()},
                     **{f"ntk_{k}": v[1] for k, v in bank.items()})
        print(f"[{tag}] done {e['sec']}s", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()