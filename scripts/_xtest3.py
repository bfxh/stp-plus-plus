import os, sys
import numpy as np, torch
os.environ.setdefault("STPP_CACHE_DIR", "/mnt/f/aiwork/mc_ctx1024")
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from stpp.pretrain import evaluate_ppl, build_blocks
from stpp.train import get_body_and_head
from scripts.base_ruler import ce_view

T = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
M = "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
blk = build_blocks(None, "test", 512)[:200]
print("blocks", blk.shape, blk.dtype, flush=True)

m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0})
m = get_peft_model(m, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
                                 task_type="CAUSAL_LM", use_rslora=False, target_modules=T))
sd = torch.load("/home/lbx13/ck/ctx1024_s3840/ck.pt", map_location="cpu", weights_only=False)
m.load_state_dict(sd["model"], strict=False)
m.eval()
body, head = get_body_and_head(m)

ce_a, nll_a, n_a = ce_view(m, blk)
print("ce_view       ce=%.4f nll=%.1f ntok=%d" % (ce_a, nll_a, n_a), flush=True)
out = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 200)
print("evaluate_ppl  ce=%.4f tokens=%d" % (out["ce"], out["tokens"]), flush=True)

# manual single-block check: same block, both paths
ids = torch.as_tensor(blk[0:1], device="cuda")
lg1 = m(input_ids=ids).logits[0, :-1].float()
h = body(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
lg2 = head(body.norm(h)[:, :-1]).float()[0]
tgt = ids[0, 1:]
print("block0 ce_full=%.4f  ce_split=%.4f  maxdiff=%.5f" % (
    float(torch.nn.functional.cross_entropy(lg1, tgt)),
    float(torch.nn.functional.cross_entropy(lg2, tgt)),
    float((lg1 - lg2).abs().max())), flush=True)