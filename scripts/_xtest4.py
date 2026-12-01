import os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from stpp.train import get_body_and_head

T = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
M = "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
blk = np.load("/mnt/f/aiwork/mc_ctx1024/test_b512.npy")[:20]
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0})
m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                                 task_type="CAUSAL_LM", use_rslora=False, target_modules=T))
sd = torch.load("/home/lbx13/ck/ctx1024_s3840/ck.pt", map_location="cpu", weights_only=False)
m.load_state_dict(sd["model"], strict=False)
m.eval()
body, head = get_body_and_head(m)
lm = m.model.model
print("norm w mean=%.4f" % float(body.norm.weight.float().mean()), flush=True)

tot = {"model_path": 0.0, "norm_once": 0.0, "norm_twice": 0.0}
c = 0
for i in range(len(blk)):
    ids = torch.as_tensor(blk[i:i+1], device="cuda")
    tgt = ids[0, 1:].long()
    with torch.no_grad():
        l0 = m(input_ids=ids).logits[0, :-1].float()
        h1 = lm(input_ids=ids).last_hidden_state
        l1 = head(h1[:, :-1]).float()[0]
        l2 = head(body.norm(h1)[:, :-1]).float()[0]
    tot["model_path"] += float(F.cross_entropy(l0, tgt, reduction="sum"))
    tot["norm_once"]  += float(F.cross_entropy(l1, tgt, reduction="sum"))
    tot["norm_twice"] += float(F.cross_entropy(l2, tgt, reduction="sum"))
    c += int(tgt.numel())
for k, v in tot.items():
    print("%-11s ce=%.4f" % (k, v / c), flush=True)

ids = torch.as_tensor(blk[0:1], device="cuda")
with torch.no_grad():
    h1 = lm(input_ids=ids).last_hidden_state
    hn = body.norm(h1)
print("maxdiff_l0_l1=%.5f  h1_rms=%.4f  norm_h1_absmean=%.4f  h1_absmean=%.4f" % (
    float((l0 - l1).abs().max()),
    float(h1.pow(2).mean(-1).sqrt().mean()),
    float(hn.abs().mean()),
    float(h1.abs().mean())), flush=True)