"""Per-position CE bands for base / ck arms on the 2048 probe blocks.

Same loader as eval_ck_multi (single-normalisation path) so numbers are comparable
with the ledger. Bands answer: is the "cold-start tax" smaller after fine-tuning?
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from eval_ck_multi import load_arm

BANDS = [(1, 128), (128, 512), (512, 1024), (1024, 1536), (1536, 2048)]
FINE = [(1,2),(2,4),(4,8),(8,16),(16,32),(32,64),(64,128),(128,256),(256,512),
        (512,768),(768,1024),(1024,1280),(1280,1536),(1536,1792),(1792,2048)]

@torch.no_grad()
def run(model, blocks, pos_chunk=256):
    sb = np.zeros(len(BANDS)); cb = np.zeros(len(BANDS))
    sf = np.zeros(len(FINE)); cf = np.zeros(len(FINE))
    for b in blocks:
        ids = torch.from_numpy(np.ascontiguousarray(b, dtype=np.int64)).cuda()[None]
        logits = model(input_ids=ids).logits[0]
        tgt = ids[0, 1:]; T = logits.shape[0] - 1
        nll = torch.empty(T)
        for s in range(0, T, pos_chunk):
            e = min(s + pos_chunk, T)
            nll[s:e] = F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="none").float().cpu()
        n = nll.numpy(); pos = np.arange(1, T + 1)
        for k, (lo, hi) in enumerate(BANDS):
            m = (pos >= lo) & (pos < hi); sb[k] += n[m].sum(); cb[k] += m.sum()
        for k, (lo, hi) in enumerate(FINE):
            m = (pos >= lo) & (pos < hi); sf[k] += n[m].sum(); cf[k] += m.sum()
    return sb, cb, sf, cf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--blocks", type=int, default=300)
    ap.add_argument("--probe", default="/mnt/f/aiwork/mc_probe2k")
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--ck_root", default="/home/lbx13/ck")
    ap.add_argument("--out", default="runs/big/pos_bands.json")
    a = ap.parse_args()
    blocks = np.load(f"{a.probe}/test_b512.npy")[: a.blocks]
    if a.tag == "base":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}); m.eval()
    else:
        m, _ = load_arm(f"{a.ck_root}/{a.tag}/ck.pt", a.model, 64, 128)
    t0 = time.time()
    sb, cb, sf, cf = run(m, blocks)
    rows = [{"lo": lo, "hi": hi, "n": int(c), "ce": float(s / c)} for (lo, hi), s, c in zip(BANDS, sb, cb)]
    fine = [{"lo": lo, "hi": hi, "n": int(c), "ce": float(s / c)} for (lo, hi), s, c in zip(FINE, sf, cf)]
    for r in rows:
        print(f"[{a.tag}] [{r['lo']:5d},{r['hi']:4d}) n={r['n']:6d} CE={r['ce']:.4f}", flush=True)
    tax = rows[0]["ce"] - rows[4]["ce"]
    print(f"[{a.tag}] cold-start tax (band1 - band5) = {tax:+.4f}   ({time.time()-t0:.0f}s)", flush=True)
    try: prev = json.load(open(a.out))
    except Exception: prev = {}
    prev[a.tag] = {"tag": a.tag, "blocks": int(len(blocks)), "bands": rows, "fine": fine, "tax": tax,
                   "sec": round(time.time() - t0, 1)}
    json.dump(prev, open(a.out, "w"), indent=2)
    print(f"[done] -> {a.out}")

if __name__ == "__main__":
    main()