"""Diagnose why only part of the ckpt state dict loads into a fresh LoRA shell."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.from_pretrained("/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
base = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
m = get_peft_model(base, LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    use_rslora=False,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]))
mk = set(m.state_dict().keys())
sd = torch.load("/home/lbx13/ck/ctx1024_s7680/ck.pt", map_location="cpu",
                weights_only=False)["model"]
ck = set(sd.keys())
print("model keys:", len(mk), " ckpt keys:", len(ck))
print("ckpt-only:", len(ck - mk), " model-only:", len(mk - ck))
for k in sorted(ck - mk)[:6]:
    print("  ckpt-only:", k)
for k in sorted(mk - ck)[:6]:
    print("  model-only:", k)
