"""Ruler parity test (guards SCALING.md 33.44).

Invariants that must hold on the same blocks:
  A. evaluate_ppl(double_norm=False)  - correct LM path
  B. scripts/base_ruler.ce_view       - independent implementation
     -> A and B must agree to within bf16 reduction noise (0.01 CE)
  C. evaluate_ppl(double_norm=True)   - legacy path
     -> must move CE by >= 0.02. The *sign* is model-dependent: on the fine-tuned
        Llama-3.2-1B+LoRA it was -0.078 (optimistic), on the raw base it is +0.063
        (pessimistic). So the test asserts magnitude only, and prints the sign.

Exit code 0 = pass, 1 = fail. Run with scripts/run_parity.sh.
"""
import os, sys
import numpy as np, torch
os.environ.setdefault("STPP_CACHE_DIR", "/mnt/f/aiwork/mc_ctx1024")
sys.path.insert(0, "/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus")
from transformers import AutoModelForCausalLM
from stpp.pretrain import evaluate_ppl, build_blocks
from stpp.train import get_body_and_head
from scripts.base_ruler import ce_view

M = "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
TOL_AGREE = 0.010
MIN_SHIFT = 0.020

blk = build_blocks(None, "test", 512)[:4]
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0})
m.eval()
body, head = get_body_and_head(m)

single = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 4, False)
double = evaluate_ppl(m, blk, body, head, "cuda", torch.bfloat16, 4, True)
cv, _, _ = ce_view(m, blk)

shift = single["ce"] - double["ce"]
checks = [
    ("A~B  evaluate_ppl(single) vs ce_view", abs(single["ce"] - cv) <= TOL_AGREE,
     f"{single['ce']:.4f} vs {cv:.4f}  d={single['ce']-cv:+.4f}"),
    ("C   double_norm visibly shifts CE", abs(shift) >= MIN_SHIFT,
     f"{double['ce']:.4f}  shift={shift:+.4f} ({'optimistic' if shift > 0 else 'pessimistic'} on this model)"),
]

fail = 0
for name, ok, detail in checks:
    print(("PASS  " if ok else "FAIL  ") + name + "   " + detail)
    fail += 0 if ok else 1
print("[parity] " + ("OK" if not fail else f"{fail} CHECK(S) FAILED"))
sys.exit(1 if fail else 0)