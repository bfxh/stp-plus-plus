"""Score the same ck.pt through the trainer's own evaluate_ppl path."""
import os, sys, math
import numpy as np, torch
os.environ.setdefault("STPP_CACHE_DIR", "/mnt/f/aiwork/mc_ctx1024")
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from stpp.pretrain import evaluate_ppl, build_blocks
from stpp.train import get_body_and_head

T = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
tag = sys.argv[1]
m = AutoModelForCausalLM.from_pretrained("/mnt/f/aiwork/models/Llama-3.2-1B-Instruct",
                                          torch_dtype=torch.bfloat16, device_map=None).to("cuda")
m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                                 task_type="CAUSAL_LM", use_rslora=False, target_modules=T))
sd = torch.load(f"/home/lbx13/ck/{tag}/ck.pt", map_location="cpu", weights_only=False)
r = m.load_state_dict(sd["model"], strict=False)
print("ckstep", sd.get("step"), "lora_missing", len([k for k in r.missing_keys if "lora_" in k]), flush=True)
body, head = get_body_and_head(m)
blk = build_blocks(None, "test", 512)
print("blocks", blk.shape, flush=True)
out = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 200)
print("TRAINER_PATH ce=%.4f ppl=%.3f tokens=%d" % (out["ce"], out["ppl"], out["tokens"]), flush=True)