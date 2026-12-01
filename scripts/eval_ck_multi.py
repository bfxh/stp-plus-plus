"""Re-score historical arms from ck.pt on TWO rulers: official 512 (200 blocks) and
probe2k multi-window. One base load per tag; results appended to a JSON ledger."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from scripts.base_ruler import ce_view  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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
    ap.add_argument("--views", default="512,1024,2048")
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
    for tag in [t.strip() for t in a.tags.split(",") if t.strip()]:
        t0 = time.time()
        ck = f"{a.ck_root}/{tag}/ck.pt"
        model, step = load_arm(ck, a.model, a.r, a.alpha)
        off_ce, _, off_nt = ce_view(model, big)
        e = {"step": step, "official_512": {"blocks": len(big), "ce": off_ce,
                                            "ppl": math.exp(off_ce), "tokens": off_nt}}
        print(f"[{tag}] official_512 ce={off_ce:.4f} ppl={math.exp(off_ce):.3f}", flush=True)
        for name in [v.strip() for v in a.views.split(",") if v.strip()]:
            blocks, dom_of = views[name]
            ce, _, nt = ce_view(model, blocks)
            per = []
            for d in range(3):
                sub = blocks[[i for i in range(len(blocks)) if dom_of(i) == d]]
                c2, _, _ = ce_view(model, sub)
                per.append(c2)
            e[name] = {"blocks": int(len(blocks)), "ce": ce, "ppl": math.exp(ce),
                       "tokens": nt, "domains": per}
            print(f"[{tag}] probe_{name} ce={ce:.4f} ppl={math.exp(ce):.3f} "
                  f"dom={[round(x,4) for x in per]}", flush=True)
        e["sec"] = round(time.time() - t0, 1)
        ledger[tag] = e
        print(f"[{tag}] done in {e['sec']}s", flush=True)
        with open(a.out, "w") as f:
            json.dump(ledger, f, indent=2)
        del model
        torch.cuda.empty_cache()
    print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()