"""Pretraining-regime harness: full next-token supervision, no assistant span, no collapse.

Why this exists
---------------
Every arm in the fine-tuning matrix lives in a regime where 500 examples / 8 epochs
drives training CE to ~0.009 — the task is *memorised*, so any auxiliary objective
can only steal capacity from it.  The STP paper's own framing, though, is a
Chinchilla-style pretraining claim.  This harness puts the same arms in that regime:
all tokens are supervised, the corpus is ~10x larger than a step budget can consume,
and CE never comes close to zero.  Success is measured as held-out perplexity.

Usage:
    python -m stpp.pretrain --geom_kind stp_random_span --lbd 0.02 --steps 300 --seed 82
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .geometry import GeomConfig, GeometricRegularizer
from .optim import build_optimizer
from .train import HiddenTap, chunked_ce, get_body_and_head, get_layers

DS = Path(os.environ.get("STPP_DATA_DIR", "data/llm-jepa/datasets"))
CACHE = Path(os.environ.get("STPP_CACHE_DIR", "cache"))


# --------------------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------------------
def _contents(path: Path, max_rows: int = 200_000) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            try:
                msgs = json.loads(line)["messages"]
            except Exception:
                continue
            for m in msgs:
                c = (m.get("content") or "").strip()
                if c:
                    out.append(c)
    return out


def build_blocks(tok, split: str, block: int = 512) -> np.ndarray:
    """Tokenise every *_<split>.jsonl into one stream, then cut it into fixed blocks."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_f = CACHE / f"{split}_b{block}.npy"
    if cache_f.exists():
        return np.load(cache_f)

    files = sorted(DS.glob(f"*_{split}.jsonl"))
    texts = []
    for f in files:
        if f.stat().st_size > 40 * 1024 * 1024:      # paraphrase_train: cap it
            texts += _contents(f, max_rows=60_000)
        else:
            texts += _contents(f)
    print(f"[corpus] {split}: {len(files)} files, {len(texts)} segments", flush=True)

    eos = tok.eos_token_id
    ids: list[int] = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        ids.append(eos)
    arr = np.asarray(ids, dtype=np.int32)
    n = (len(arr) // block) * block
    blocks = arr[:n].reshape(-1, block)
    np.save(cache_f, blocks)
    print(f"[corpus] {split}: {len(arr)/1e6:.1f}M tokens -> {len(blocks)} blocks of {block}",
          flush=True)
    return blocks


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
@dataclass
class PreConfig:
    model: str = field(
        default_factory=lambda: os.environ.get("STPP_MODEL", "unsloth/Llama-3.2-1B-Instruct")
    )
    out_dir: str = "runs/pretrain/run"
    steps: int = 300
    bs: int = 4
    block: int = 512
    # 数据选择实验：只在这些 block 上训练。给一个 .npy（int 索引列表）；空 = 全量。
    train_ids: str = ""
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    # >0 时改用「前 (1-lr_tail) 恒定、最后 lr_tail 余弦退火」，用来让不同总步数的
    # 段拿到可比的学习率面积（默认 0 = 原来的全程余弦）。
    lr_tail: float = 0.0
    seed: int = 82
    lora_r: int = 16
    lora_alpha: int = 32
    # rsLoRA：缩放改成 alpha/sqrt(r)，高秩时不会因 alpha/r 变小而削弱增量分支。
    rslora: bool = False
    lora_dropout: float = 0.05
    grad_ckpt: bool = True
    bf16: bool = True
    # fp16 + GradScaler + 低精度累加。Ada 上 fp16 累加的张量吞吐是 fp32 累加的约 1.8x
    # （实测 prec_probe：同一形状 17.4 -> 33.5 TFLOPS）。默认关，bf16 路径完全不变。
    fp16: bool = False
    # 优化器：adamw（基线）/ muon（动量 + Newton-Schulz 正交化，RMS 对齐到 Adam）/
    # ademamix（beta1=0.9 + beta3=0.9999 双 EMA 混合）。见 stpp/optim.py 与 docs/SCALING.md。
    optim: str = "adamw"
    muon_lr_scale: float = 1.0
    ademamix_alpha: float = 5.0
    ademamix_beta3: float = 0.9999
    log_every: int = 20
    # 断点续跑：每 ckpt_every 步存一次（LoRA+优化器+正则器+位置），崩溃后 --resume 从该处续。
    ckpt_every: int = 240
    resume: bool = False
    ckpt_dir: str = ""
    # 逗号分隔的步数节点（如 "3840,7680,11520"）：命中时在 ck.pt 之外另存 ck_<step>.pt 快照。
    # 用于在同一条训练轨迹上取多个量级点测 k，避免跨臂横截面带来的 seed/语料差异。
    ckpt_keep: str = ""
    geom_kind: str = "none"
    lbd: float = 0.02
    geom_layers: str = "-1"
    whiten: bool = False
    tau: float = 0.15
    tau_adaptive: bool = True
    repulsion: float = 0.0
    adaptive_lambda: str = "none"
    target_ratio: float = 0.15
    eval_blocks: int = 200
    # 评测窗口可以独立于训练窗口：训练 1024 / 评测 512 才能和所有历史臂共用同一把尺子
    # （否则「换块长」= 换尺子，跟 block256 那次一样不可比）。0 = 跟 block 一致。
    eval_block: int = 0
    # 混合窗训练：每步从 mix_windows（如 "512,1024,2048"）轮换取一个窗长，三种切法
    # 对齐到同一份 token 流（都从 2048 边界切）。用于检验"短窗擅长冷启动、长窗擅长
    # 长上下文"这两个互斥收益能否在同一组权重上叠加。步数口径与单窗臂相同，
    # token 数会随平均窗长变化（预注册里写明）。
    mix_windows: str = ""
    # 历史兼容：2026-12-01 之前 evaluate_ppl 对已归一化的 hidden 又套了一次 RMSNorm，
    # 等于把有效温度调低，CE 系统性偏乐观 0.07-0.08。默认 False（正确路径）；
    # 复现旧臂的 run.json 数字时打开。
    eval_double_norm: bool = False
    # 8-bit 基座：这台机器 WDDM 的显存预算被主机内存压低到 ~2.6-3.0GB，bf16 权重
    # (2.5GB) 一个人就顶满。8-bit 只给对照实验用（读取的是"测法有没有分辨力"，
    # 不是绝对数值），所有臂在同一子协议下比较。
    load_8bit: bool = False
    # CE 只监督 1/ce_stride 的 token（其余位置交给 latent 目标）—— 用于"替换式"实验
    ce_stride: int = 1
    # 多 token 预测（MTP）：除了 t+1，还让 h_t 直接预测 t+2..t+mtp_k。
    # 共用 lm_head（不新增参数），是"信息型"目标的正例候选：它确实把更长前缀
    # 的信息压进同一个位置。用于校准 ce_stride 缺口测试是否真的能检出信息。
    mtp_k: int = 0
    mtp_weight: float = 1.0
    # t+2..t+mtp_k 走独立的低秩残差适配器（head 不新增参数，但表征不再逼主干共用）。
    # 实测共用表征 + weight 1.0 时训练 ntp 全程卡在 2.55–2.84（学不动），
    # 因为 h_t 被要求同时做 t+1 和 t+2 的充分统计量。
    mtp_adapter: bool = False
    mtp_adapter_r: int = 16
    # 分域评测：混合语料是 round-robin 交错的，测试块 i%domains 属于同一域。
    # 大于 1 时额外报告每域 ppl，用来把"选数据"与"改域配比"解耦。
    domains: int = 1
    domain_names: str = ""
    # 解冻所有 1-D 参数（RMSNorm 的逐通道缩放）。低秩 ΔW=BA 只有 r 个方向，
    # 要表示"逐通道缩放"这个对角算子需要 d 个自由度（d=2048 >> r）；
    # 直接给 norm 权重就是把这部分容量从 rank 预算里摘出来，几乎是免费的。
    train_norms: bool = False


def parse_layers(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


@torch.no_grad()
def evaluate_ppl(model, blocks, body, head, device, dtype, limit: int,
                 double_norm: bool = False) -> dict:
    model.eval()
    total, count = 0.0, 0.0
    for i in range(min(limit, len(blocks))):
        ids = torch.as_tensor(blocks[i:i + 1], device=device)
        attn = torch.ones_like(ids)
        with torch.autocast(device_type="cuda", dtype=dtype,
                            enabled=(dtype in (torch.bfloat16, torch.float16))):
            hidden = body(input_ids=ids, attention_mask=attn).last_hidden_state
            # LlamaModel.forward 已经在最后做了一次 RMSNorm，这里再套一次不是恒等：
            # norm.weight 均值 2.35，双归一化等于改有效温度，实测把 CE 压低 0.083
            # （同模型同 20 块：单归一化 1.9782 / 双归一化 1.8953）。默认改正；
            # 要 1:1 复现 2026-12-01 之前的所有历史臂数字，传 double_norm=True。
            h = body.norm(hidden) if (double_norm and hasattr(body, "norm")) else hidden
            logits = head(h[:, :-1]).float()
            tgt = ids[:, 1:].long()
            total += float(F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum"))
            count += float(tgt.numel())
    model.train()
    ce = total / max(count, 1.0)
    return {"ppl": math.exp(min(ce, 20.0)), "ce": ce, "tokens": int(count), "blocks": min(limit, len(blocks))}


class MTPAdapter(torch.nn.Module):
    """h + up(down(h))：零初始化上投影 → 起点等价于恒等，训练中长成"往前一位"的残差。"""

    def __init__(self, d: int, r: int = 16):
        super().__init__()
        self.down = torch.nn.Linear(d, r, bias=False)
        self.up = torch.nn.Linear(r, d, bias=False)
        torch.nn.init.normal_(self.down.weight, std=0.02)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, h):
        return h + self.up(self.down(h)).to(h.dtype)


def chunked_offsets(hidden: torch.Tensor, head: torch.nn.Module,
                    terms: list[tuple[torch.Tensor, int]], chunk: int = 64,
                    adapters: list = None) -> list[torch.Tensor]:
    """One lm_head pass per chunk, several label/offset pairs read off the same logits.

    terms = [(labels, offset), ...]; position s is scored against labels[:, s+offset].
    Numerically identical to calling chunked_ce on each offset separately, but keeps a
    single logits tensor alive instead of one per offset (which is what blew up 8 GB).
    """
    B, T, _ = hidden.shape
    sums = [hidden.new_zeros((), dtype=torch.float32) for _ in terms]
    counts = [0.0 for _ in terms]
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        # 保持 bf16：fp32 上采样会让每个偏移都留一份 4*511*128256*4B ≈ 1GB 的
        # logits + softmax 在反向图上，三个偏移就 3GB —— 8GB 卡直接 OOM。
        hb = hidden[:, s:e]
        logits_base = head(hb)
        for i, (lab, off) in enumerate(terms):
            tgt = lab[:, s + off:e + off]
            k = min(tgt.shape[1], e - s)
            if k <= 0:
                continue
            ad = None if adapters is None else adapters[i]
            # 有独立适配器时，这个偏移走自己的低秩残差 + 同一个 head：
            # 让 t+2 目标在**自己的子空间**里学"往前挪一位"，而不是逼主干把
            # h_t 同时优化成 t+1 和 t+2 两个互相冲突的充分统计量
            # （实测共用表征时训练 ntp 全程卡在 2.55–2.84，学不动）。
            logits = logits_base if ad is None else head(ad(hb))
            lg = logits[:, :k]
            sums[i] = sums[i] + F.cross_entropy(
                lg.reshape(-1, lg.size(-1)), tgt[:, :k].reshape(-1),
                ignore_index=-100, reduction="sum",
            )
            counts[i] += float((tgt[:, :k] != -100).sum())
    return [sums[i] / max(counts[i], 1.0) for i in range(len(terms))]


def main() -> None:
    ap = argparse.ArgumentParser()
    inst = PreConfig()                                # 取真实值：default_factory 字段的 .default 是 MISSING
    for f in PreConfig.__dataclass_fields__:          # type: ignore[attr-defined]
        v = getattr(inst, f)
        if isinstance(v, bool):
            ap.add_argument(f"--{f}", action=argparse.BooleanOptionalAction, default=v)
        else:
            ap.add_argument(f"--{f}", type=type(v), default=v)
    cfg = PreConfig(**vars(ap.parse_args()))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    device = "cuda"
    dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else torch.float32)
    if cfg.fp16 and not cfg.bf16:
        # Ada 的 fp16 张量核在"低精度累加"下才跑满；这开关只影响 fp16 路径。
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cudnn.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(cfg.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if cfg.load_8bit:
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": 0},
        )
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.grad_ckpt)
        model.config.use_cache = False
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model, torch_dtype=dtype, device_map=None,
        ).to(device)
        model.config.use_cache = False
        if cfg.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

    if os.environ.get("STPP_GEMM16") in ("1", "2"):
        # 1 = ctypes 版（Windows 可用，但反传有拷贝）；2 = 零拷贝 C++ 扩展（需 Linux）。
        if os.environ.get("STPP_GEMM16") == "2":
            from .gemm16_ext import patch_linear
            patch_linear()
            print("[gemm16] zero-copy C++ extension enabled for all fp16 linear layers", flush=True)
        else:
            from .gemm16 import linear16
            import torch.nn.functional as _F
            _orig_linear = _F.linear

            def _lin16(x, w, b=None):
                if x.dim() >= 2 and w.dim() == 2 and x.shape[-1] == w.shape[-1] and x.dtype == torch.float16:
                    return linear16(x, w, b)
                return _orig_linear(x, w, b)

            torch.nn.functional.linear = _lin16
            print("[gemm16] ctypes 16F GEMM enabled for all linear layers", flush=True)

    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", task_type="CAUSAL_LM", use_rslora=cfg.rslora,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    ))
    if cfg.train_norms:
        n_norm = 0
        for _name, p in model.named_parameters():
            if p.ndim == 1:               # LlamaRMSNorm 的 weight（Llama 无 bias）
                p.requires_grad_(True)
                n_norm += p.numel()
        print(f"[norms] unfroze {n_norm/1e6:.3f}M 1-D params (per-channel scales)", flush=True)
    model.print_trainable_parameters()
    if os.environ.get("STPP_FUSE_MLP") == "1":
        from .fuse_mlp import fuse_mlp
        n_fused = fuse_mlp(model)
        print(f"[fuse-mlp] gate+up fused in {n_fused} layers (one 2*d_ff wide GEMM)", flush=True)

    train_blocks = build_blocks(tok, "train", cfg.block)
    eval_blocks = build_blocks(tok, "test", cfg.eval_block or cfg.block)
    if cfg.train_ids:
        sel = np.load(cfg.train_ids)
        print(f"[select] {len(sel)} / {len(train_blocks)} blocks from {cfg.train_ids}", flush=True)
        train_blocks = train_blocks[sel]

    layers = get_layers(model)
    n_layers = len(layers)
    li = [x if x >= 0 else n_layers + x for x in parse_layers(cfg.geom_layers)]
    if os.environ.get("STPP_FP8") == "1":
        # 冻结的 base linear 走 e4m3（我们自己的 Triton 核，(N,K) 天然布局，量化融进 kernel）
        from .fp8 import patch_fp8
        n_fp8, b_fp8 = patch_fp8(model)
        print(f"[fp8] patched {n_fp8} frozen linears ({b_fp8/1e9:.2f} GB fp8, 2 copies)", flush=True)
    body, head = get_body_and_head(model)
    if os.environ.get("STPP_COMPILE") == "1":
        # 把 3800+ 次 elementwise launch 交给 inductor 融合；形状是静态的（bs/block 固定）。
        torch._dynamo.config.cache_size_limit = 64
        body = torch.compile(body, mode=os.environ.get("STPP_COMPILE_MODE", "default"))
    d_model = model.config.hidden_size

    gcfg = GeomConfig(
        kind=cfg.geom_kind, lbd=cfg.lbd, whiten=cfg.whiten, layers=tuple(li),
        tau=cfg.tau, tau_adaptive=cfg.tau_adaptive, repulsion=cfg.repulsion,
        adaptive_lambda=None if cfg.adaptive_lambda == "none" else cfg.adaptive_lambda,
        target_ratio=cfg.target_ratio, anchors="random",  # whole-sequence span
    )
    reg = GeometricRegularizer(d_model, gcfg).to(device)

    # 多偏移的独立适配器：挂在 model 上，这样断点续跑按 named_parameters 存取也能覆盖到。
    mtp_ads = None
    if cfg.mtp_k > 1 and cfg.mtp_adapter:
        model.mtp_ads = torch.nn.ModuleList(
            [MTPAdapter(d_model, cfg.mtp_adapter_r) for _ in range(cfg.mtp_k - 1)]).to(device)
        mtp_ads = [None] + list(model.mtp_ads)     # terms[0] 是 t+1，保持共享恒等
        print(f"[mtp] adapter r={cfg.mtp_adapter_r} x{cfg.mtp_k - 1}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable += [p for p in reg.parameters() if p.requires_grad]
    total_steps = cfg.steps
    opt = build_optimizer(trainable, cfg.optim, cfg.lr, cfg.weight_decay,
                          betas=(0.9, 0.95), muon_lr_scale=cfg.muon_lr_scale,
                          ademamix_alpha=cfg.ademamix_alpha,
                          ademamix_beta3=cfg.ademamix_beta3,
                          t_alpha=max(1, total_steps // 2))
    scaler = torch.amp.GradScaler("cuda") if (cfg.fp16 and not cfg.bf16) else None
    warmup = max(1, int(total_steps * cfg.warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup:
            return cfg.lr * step / warmup
        # 恒定段 + 末端余弦：余弦按 total_steps 拉伸时，新增步数只能拿到很小的一段
        # 学习率面积（§33.8 实测 0.031 vs 0.091）。tail>0 时改成「前 (1-tail) 恒定、
        # 最后 tail 余弦退火」，让每一段的 lr 面积可比。
        if cfg.lr_tail < 0:              # <0 = 全程恒定（只用于短探针，和长跑第 N 步的 lr 对齐）
            return cfg.lr
        if cfg.lr_tail > 0:
            start = int(total_steps * (1.0 - cfg.lr_tail))
            if step <= start:
                return cfg.lr
            q = (step - start) / max(1, total_steps - start)
            return cfg.lr * 0.5 * (1 + math.cos(math.pi * q))
        p = (step - warmup) / max(1, total_steps - warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * p))

    tap = HiddenTap(layers, li)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed)
    # ---- 断点续跑：本机 WSL 的 GPU 上下文会被 WDDM 在 20-30 分钟后重置
    # （cudaErrorUnknown），所以必须能从中断处续上，而不是每次从头赌一遍。
    ck_dir = Path(cfg.ckpt_dir) if cfg.ckpt_dir else out_dir
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck_path = ck_dir / "ck.pt"
    step = 0
    start_epoch = 0
    start_bstart = -1
    if cfg.resume and ck_path.exists():
        st = torch.load(ck_path, map_location="cpu", weights_only=False)
        step = int(st["step"])
        start_epoch = int(st["epoch"])
        start_bstart = int(st["bstart"])
        sd, rsd = st["model"], st.get("reg", {})
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in sd:
                    p.data.copy_(sd[n].to(p.device))
            for n, p in reg.named_parameters():
                if p.requires_grad and n in rsd:
                    p.data.copy_(rsd[n].to(p.device))
        if st.get("opt") is not None:
            opt.load_state_dict(st["opt"])
        if st.get("tau") is not None:
            try:
                reg._tau_ema = float(st["tau"])
            except Exception:
                pass
        if st.get("gen") is not None:
            gen.set_state(st["gen"])
        print(f"[resume] step={step} from (epoch={start_epoch}, bstart={start_bstart})", flush=True)
    log = open(out_dir / "train.jsonl", "a" if step else "w", encoding="utf-8")
    print(f"[cfg] geom={cfg.geom_kind} lbd={cfg.lbd} layers={li} whiten={cfg.whiten} "
          f"steps={total_steps} bs={cfg.bs} block={cfg.block} "
          f"train_blocks={len(train_blocks)}", flush=True)

    model.train()
    t0 = time.time()
    running = {"ntp": 0.0, "aux": 0.0, "mtp": 0.0, "n": 0}
    done = False
    order = np.random.default_rng(cfg.seed).permutation(len(train_blocks))
    mix_Ts: list[int] = []
    mix_blocks: dict[int, np.ndarray] = {}
    mix_order: dict[int, np.ndarray] = {}
    mix_cur: dict[int, int] = {}
    if cfg.mix_windows:
        mix_Ts = [int(x) for x in cfg.mix_windows.split(",") if x.strip()]
        for t in mix_Ts:
            mix_blocks[t] = build_blocks(tok, "train", t)
            mix_order[t] = np.random.default_rng(cfg.seed + t).permutation(len(mix_blocks[t]))
            mix_cur[t] = 0
        print(f"[mix] windows={mix_Ts} blocks="
              + " ".join(f"{t}:{len(mix_blocks[t])}" for t in mix_Ts), flush=True)
    prof_on = os.environ.get("STPP_PROFILE") == "1"
    prof = None
    prof_steps = 0

    for epoch in range(start_epoch, 999):
        for bstart in range(0, len(order), cfg.bs):
            if done:
                break
            if epoch == start_epoch and bstart <= start_bstart:
                continue
            if mix_Ts:
                t_cur = mix_Ts[step % len(mix_Ts)]
                src = mix_blocks[t_cur]
                cur = mix_cur[t_cur]
                if cur + cfg.bs > len(mix_order[t_cur]):
                    mix_order[t_cur] = np.random.default_rng(
                        cfg.seed + t_cur + 17 * epoch).permutation(len(src))
                    cur = 0
                idx = mix_order[t_cur][cur:cur + cfg.bs]
                mix_cur[t_cur] = cur + cfg.bs
                ids = torch.as_tensor(src[idx], device=device)
            else:
                idx = order[bstart:bstart + cfg.bs]
                ids = torch.as_tensor(train_blocks[idx], device=device)
            if prof_on:
                if step == 2:
                    prof = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA])
                    prof.start()
                elif step == 5:
                    prof.stop()
                    ka = prof.key_averages()
                    total = sum(e.self_device_time_total for e in ka) / 3.0
                    print(f"[prof] 3 steps, per-step CUDA time = {total/1000:.1f} ms "
                          f"(sum over 3 steps = {total*3/1000:.1f} ms)", flush=True)
                    print(ka.table(sort_by="self_cuda_time_total", row_limit=30), flush=True)
                    log.close()
                    raise SystemExit(0)
            attn = torch.ones_like(ids)
            labels = ids.clone().long()

            for g in opt.param_groups:
                g["lr"] = lr_at(step)

            with torch.autocast(device_type="cuda", dtype=dtype,
                            enabled=(dtype in (torch.bfloat16, torch.float16))):
                tap.store.clear()
                with tap:
                    hidden = body(input_ids=ids, attention_mask=attn).last_hidden_state
                h_last = body.norm(hidden) if hasattr(body, "norm") else hidden
                if li and li[-1] == n_layers - 1:
                    tap.store[li[-1]] = h_last

                T = h_last.shape[1]
                spans = [(0, T)] * h_last.shape[0]
                # "替换式"：CE 只在每 ce_stride 个 token 上监督，其余位置没有任何
                # token 级目标 —— 这些位置的信息只能由 latent 目标去补。
                labels_ce = labels
                if cfg.ce_stride > 1:
                    keep = (torch.arange(T - 1, device=device) % cfg.ce_stride) == 0
                    labels_ce = labels.clone()
                    labels_ce[:, 1:] = labels[:, 1:].masked_fill(~keep.unsqueeze(0), -100)

                # CE（可能带 stride 掩码）+ MTP 多个偏移，共用同一次 lm_head 前向。
                # 分开调 chunked_ce 会让每份 logits 都留在反向图上 -> 8GB 直接 OOM。
                terms = [(labels_ce, 1)]
                if cfg.mtp_k > 1:
                    terms += [(labels, j) for j in range(2, cfg.mtp_k + 1)]
                # 多偏移时把 chunk 减半：每个 chunk 的 logits 与 CE 中间量都小一倍，
                # 8GB / WDDM 下才稳得住（数值不变，只是切法不同）。
                chunk = int(os.environ.get("STPP_LOGIT_CHUNK",
                                           32 if cfg.mtp_k > 1 else 64))
                ces = chunked_offsets(h_last, head, terms, chunk=chunk, adapters=mtp_ads)
                ntp = ces[0]
                if cfg.mtp_k > 1:
                    mtp = sum(ces[1:]) / (cfg.mtp_k - 1)
                else:
                    mtp = h_last.new_zeros((), dtype=torch.float32)

                pooled = torch.stack([h_last[i, T - 1] for i in range(h_last.shape[0])])
                aux, stats = reg(tap.store, spans, generator=gen, ntp_loss=ntp,
                                 pooled_end=pooled)
                lam = reg.lam(ntp, aux)
                loss = (ntp + cfg.mtp_weight * mtp + lam * aux) / 1.0

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)

            running["ntp"] += float(ntp.detach())
            running["aux"] += float(aux.detach())
            running["mtp"] += float(mtp.detach())
            running["n"] += 1

            if step % cfg.log_every == 0:
                rec = {"step": step, "epoch": epoch,
                       "ntp": running["ntp"] / max(1, running["n"]),
                       "aux": running["aux"] / max(1, running["n"]),
                       "mtp": running["mtp"] / max(1, running["n"]),
                       "lam": float(lam), "lr": lr_at(step),
                       "elapsed": round(time.time() - t0, 1),
                       **{k: round(v, 5) for k, v in stats.items() if isinstance(v, float)},
                       "tau": float(reg._tau_ema)}
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                running = {"ntp": 0.0, "aux": 0.0, "mtp": 0.0, "n": 0}
                print(f"[{step}/{total_steps}] ntp={rec['ntp']:.4f} aux={rec['aux']:.4f} "
                      f"lam={rec['lam']:.4f} {int(rec['elapsed'])}s", flush=True)

            step += 1
            if cfg.ckpt_every and (step % cfg.ckpt_every == 0 or step >= total_steps):
                lsd = {n: p.detach().float().cpu() for n, p in model.named_parameters()
                       if p.requires_grad}
                regsd = {n: p.detach().float().cpu() for n, p in reg.named_parameters()
                         if p.requires_grad}
                st = {"step": step, "epoch": epoch, "bstart": bstart, "model": lsd,
                      "reg": regsd, "opt": opt.state_dict(),
                      "tau": float(getattr(reg, "_tau_ema", 0.0)), "gen": gen.get_state()}
                tmp = ck_path.with_suffix(".tmp")
                torch.save(st, tmp)
                os.replace(tmp, ck_path)
                if cfg.ckpt_keep and str(step) in {x.strip() for x in cfg.ckpt_keep.split(",")}:
                    import shutil as _sh
                    _sh.copyfile(ck_path, ck_dir / f"ck_{step}.pt")
                    print(f"[ck] snapshot ck_{step}.pt", flush=True)
            if step >= total_steps:
                done = True
                break
        if done:
            break

    ppl = evaluate_ppl(model, eval_blocks, body, head, device, dtype, cfg.eval_blocks,
                       cfg.eval_double_norm)
    if cfg.domains > 1:
        names = [s.strip() for s in cfg.domain_names.split(",") if s.strip()] or \
                [f"g{g}" for g in range(cfg.domains)]
        ppl["domains"] = {}
        for g, name in enumerate(names[:cfg.domains]):
            sub = eval_blocks[g::cfg.domains]
            r = evaluate_ppl(model, sub, body, head, device, dtype, cfg.eval_blocks,
                             cfg.eval_double_norm)
            ppl["domains"][name] = {"ppl": r["ppl"], "ce": r["ce"], "blocks": r["blocks"]}
    # Adapters are ~50 MB per run and are not needed for the reported metrics
    # (ppl is computed in-process above). Keep them only when explicitly asked,
    # or when the sentinel file exists; otherwise skip to spare the disk.
    keep = os.environ.get("STPP_SAVE_ADAPTER", "") == "1" or \
        (Path(__file__).resolve().parent.parent / "runs" / ".keep_adapter").exists()
    if keep:
        model.save_pretrained(out_dir / "adapter")
        tok.save_pretrained(out_dir / "adapter")
    if reg.predictor is not None:
        torch.save(reg.predictor.state_dict(), out_dir / "predictor.pt")
    meta = {"config": asdict(cfg), "steps": step, "wall_sec": round(time.time() - t0, 1),
            "n_train_blocks": int(len(train_blocks)), "eval": ppl}
    (out_dir / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    log.close()
    print(f"[done] {step} steps in {meta['wall_sec']}s -> ppl={ppl['ppl']:.3f} "
          f"ce={ppl['ce']:.4f}", flush=True)
    if "domains" in ppl:
        print("[domains] " + "  ".join(f"{k}={v['ppl']:.3f}" for k, v in ppl["domains"].items()),
              flush=True)


if __name__ == "__main__":
    main()
