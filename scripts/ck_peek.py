"""Peek inside a ck.pt: does it still hold LoRA weights we could re-eval?"""
import sys, torch

p = sys.argv[1]
st = torch.load(p, map_location="cpu", weights_only=False)
print("top keys:", list(st.keys()))
md = st["model"]
print("n params:", len(md), " step:", st.get("step"))
lora = [k for k in md if "lora_" in k]
print("lora keys:", len(lora))
for k in lora[:4]:
    print("  ", k, tuple(md[k].shape), md[k].dtype)
print("any non-lora:", [k for k in md if "lora_" not in k][:5])
