"""A/B evidence for the double-RMSNorm bug in evaluate_ppl (SCALING.md 33.44).

Same ck, same blocks, three ways to get CE:
  single  : patched evaluate_ppl(double_norm=False)   -> the correct LM path
  double  : legacy evaluate_ppl(double_norm=True)     -> what every run.json before 2026-12-01 used
  ce_view : scripts/base_ruler.py (independent implementation), should equal single
Plus a 20-block mechanism table: norm once / twice / three times.
"""
import sys, os, json, math
import numpy as np, torch, torch.nn.functional as F
os.environ.setdefault("STPP_CACHE_DIR", "/mnt/f/aiwork/mc_ctx1024")
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from stpp.pretrain import evaluate_ppl, build_blocks
from stpp.train import get_body_and_head
from scripts.base_ruler import ce_view

T = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
M = "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
CK = "/home/lbx13/ck/ctx1024_s7680/ck.pt"
blk = build_blocks(None, "test", 512)[:200]

m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0})
m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                                 task_type="CAUSAL_LM", use_rslora=False, target_modules=T))
sd = torch.load(CK, map_location="cpu", weights_only=False)
m.load_state_dict(sd["model"], strict=False)
body, head = get_body_and_head(m)
print("norm.weight mean = %.4f" % float(body.norm.weight.float().mean()), flush=True)

res = {"ck": CK, "ck_step": sd.get("step"), "blocks": int(blk.shape[0]),
       "norm_weight_mean": float(body.norm.weight.float().mean())}
res["single"] = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 200, False)
res["double"] = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 200, True)
ce3, _, n3 = ce_view(m, blk)
res["ce_view"] = {"ce": ce3, "ppl": math.exp(ce3), "tokens": n3}
res["delta_double_minus_single"] = res["double"]["ce"] - res["single"]["ce"]
res["delta_ceview_minus_single"] = res["ce_view"]["ce"] - res["single"]["ce"]

std = {"once": 0.0, "twice": 0.0, "thrice": 0.0}
c = 0
lm = m.model.model
for i in range(20):
    ids = torch.as_tensor(blk[i:i+1], device="cuda")
    tgt = ids[0, 1:].long()
    with torch.no_grad():
        h1 = lm(input_ids=ids).last_hidden_state
        l1 = head(h1[:, :-1]).float()[0]
        l2 = head(body.norm(h1)[:, :-1]).float()[0]
        l3 = head(body.norm(body.norm(h1))[:, :-1]).float()[0]
    for k, l in (("once", l1), ("twice", l2), ("thrice", l3)):
        std[k] += float(F.cross_entropy(l, tgt, reduction="sum"))
    c += int(tgt.numel())
res["mechanism_20_blocks"] = {k: v / c for k, v in std.items()}

print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}, indent=2), flush=True)
with open("/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus/runs/big/eval_norm_ab.json", "w") as f:
    json.dump(res, f, indent=2)
print("[done] -> runs/big/eval_norm_ab.json", flush=True)