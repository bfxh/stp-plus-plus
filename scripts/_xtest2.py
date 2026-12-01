import os, sys
import numpy as np, torch
os.environ.setdefault("STPP_CACHE_DIR", "/mnt/f/aiwork/mc_ctx1024")
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from stpp.pretrain import evaluate_ppl, build_blocks
from stpp.train import get_body_and_head

T = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
M = "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
tag = "ctx1024_s3840"
blk = build_blocks(None, "test", 512)

def build(kind):
    if kind == "torch_dtype":                       # exactly what the trainer calls
        m = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
    elif kind == "dtype_bf16":
        m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0})
    else:
        m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, device_map={"": 0})
    m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                                     task_type="CAUSAL_LM", use_rslora=False, target_modules=T))
    return m

for kind in ["torch_dtype", "dtype_bf16", "fp32"]:
    m = build(kind)
    sd = torch.load(f"/home/lbx13/ck/{tag}/ck.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"], strict=False)
    body, head = get_body_and_head(m)
    dt = torch.bfloat16 if next(m.parameters()).dtype == torch.bfloat16 else torch.float32
    out = evaluate_ppl(m, blk, body, head, "cuda", dt, 200)
    print("%-12s param_dtype=%-16s ce=%.4f" % (kind, str(next(m.parameters()).dtype), out["ce"]), flush=True)
    del m; torch.cuda.empty_cache()