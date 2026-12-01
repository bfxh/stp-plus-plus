"""Evaluate a trained arm at several windows, rebuilding the adapter from ck.pt.

pretrain.py does not save adapter dirs by default, but every ckpt carries the
full LoRA state (224 tensors for r=64 over 7 projections). This loads base +
fresh LoRA shell, drops the ckpt weights in, and scores the *same nested views*
that base_ruler.py used, so trained-vs-base comparisons need no ruler correction.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from scripts.base_ruler import ce_view  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", required=True)
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--cache", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--views", default="512,1024,2048")
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", use_rslora=False,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    st = torch.load(a.ck, map_location="cpu", weights_only=False)
    sd = st["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ck] step={st.get('step')}  tensors={len(sd)}  "
          f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if len([k for k in missing if "lora_" in k]):
        print("  !! lora keys missing:", [k for k in missing if "lora_" in k][:3], flush=True)
    model.eval()

    big = np.load(f"{a.cache}/test_b512.npy")
    views = {
        "512": (big.reshape(-1, 512), lambda i: (i // 4) % 3),
        "1024": (big.reshape(-1, 1024), lambda i: (i // 2) % 3),
        "2048": (big.reshape(-1, 2048), lambda i: i % 3),
    }
    res = {"ck": a.ck, "step": st.get("step")}
    for name in [v.strip() for v in a.views.split(",") if v.strip()]:
        blocks, dom_of = views[name]
        ce, _, nt = ce_view(model, blocks)
        per = []
        for d in range(3):
            sub = blocks[[i for i in range(len(blocks)) if dom_of(i) == d]]
            c2, _, _ = ce_view(model, sub)
            per.append(c2)
        res[name] = {"blocks": int(len(blocks)), "ce": ce, "ppl": math.exp(ce),
                     "tokens": nt, "domains": per}
        print(json.dumps({"view": name, "ce": round(ce, 4), "ppl": round(math.exp(ce), 3),
                          "domains": [round(x, 4) for x in per]}), flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
