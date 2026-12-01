"""Fresh-sequence CE at 512/1024/2048 + position bands, on the document-aligned probe.

Why "fresh": in eval_ck_multi the nested views reshape 300x2048 into 1200x512, so each
512 row starts a new sequence with zero context. Reproducing that here means 4 fresh
512 windows / 2 fresh 1024 / 1 2048 per document -- not slicing per-position NLL of the
2048 pass (that half would carry context it does not have).
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from eval_ck_multi import load_arm

BANDS = [(1, 128), (128, 512), (512, 1024), (1024, 1536), (1536, 2048)]

@torch.no_grad()
def ce_seq(model, row, start, w, pos_chunk=256):
    ids = torch.from_numpy(np.ascontiguousarray(row[start:start + w], dtype=np.int64)).cuda()[None]
    logits = model(input_ids=ids).logits[0]
    tgt = ids[0, 1:]
    tot = 0.0
    for s in range(0, logits.shape[0] - 1, pos_chunk):
        e = min(s + pos_chunk, logits.shape[0] - 1)
        tot += float(F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="sum"))
    return tot, logits.shape[0] - 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--probe", default="/mnt/f/aiwork/mc_probe_doc")
    ap.add_argument("--model", default="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
    ap.add_argument("--ck_root", default="/home/lbx13/ck")
    ap.add_argument("--out", default="runs/big/doc_probe.json")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    meta = json.load(open(f"{a.probe}/meta.json"))
    doms = meta["domains"]; nd = len(doms)
    rows = np.load(f"{a.probe}/test_b512.npy")
    if a.tag == "base":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}); m.eval()
    else:
        m, _ = load_arm(f"{a.ck_root}/{a.tag}/ck.pt", a.model, 64, 128)
    t0 = time.time()
    out = {"tag": a.tag, "domains": doms, "n": int(len(rows))}
    for w in (512, 1024, 2048):
        per = np.zeros(nd); pern = np.zeros(nd)
        for rep in range(2048 // w):
            for i, row in enumerate(rows):
                nll, n = ce_seq(m, row, rep * w, w)
                per[i % nd] += nll; pern[i % nd] += n
        ec = per / pern
        out[f"ce_{w}"] = float(per.sum() / pern.sum())
        out[f"dom_{w}"] = [float(x) for x in ec]
        print(f"[{a.tag}] fresh CE@{w} = {out[f'ce_{w}']:.4f}  per-domain "
              + " ".join(f"{d}:{x:.4f}" for d, x in zip(doms, ec)), flush=True)
    sb = np.zeros(len(BANDS)); cb = np.zeros(len(BANDS))
    torch.set_grad_enabled(False)
    for row in rows:
        ids = torch.from_numpy(np.ascontiguousarray(row, dtype=np.int64)).cuda()[None]
        logits = m(input_ids=ids).logits[0]
        tgt = ids[0, 1:]; T = logits.shape[0] - 1
        nll = torch.empty(T)
        for s in range(0, T, 256):
            e = min(s + 256, T)
            nll[s:e] = F.cross_entropy(logits[s:e].float(), tgt[s:e], reduction="none").float().cpu()
        n = nll.detach().numpy(); pos = np.arange(1, T + 1)
        for k, (lo, hi) in enumerate(BANDS):
            msk = (pos >= lo) & (pos < hi); sb[k] += n[msk].sum(); cb[k] += msk.sum()
    out["bands"] = [{"lo": lo, "hi": hi, "n": int(c), "ce": float(s / c)} for (lo, hi), s, c in zip(BANDS, sb, cb)]
    for r in out["bands"]:
        print(f"[{a.tag}] band [{r['lo']:5d},{r['hi']:4d}) CE={r['ce']:.4f}", flush=True)
    out["tax"] = out["bands"][0]["ce"] - out["bands"][4]["ce"]
    out["d_1024_512"] = out["ce_1024"] - out["ce_512"]
    out["d_2048_1024"] = out["ce_2048"] - out["ce_1024"]
    out["d_2048_512"] = out["ce_2048"] - out["ce_512"]
    out["sec"] = round(time.time() - t0, 1)
    print(f"[{a.tag}] tax={out['tax']:+.4f} d512->1024={out['d_1024_512']:+.4f} "
          f"d1024->2048={out['d_2048_1024']:+.4f}  ({out['sec']}s)", flush=True)
    try: prev = json.load(open(a.out))
    except Exception: prev = {}
    prev[a.tag] = out
    json.dump(prev, open(a.out, "w"), indent=2)
    print(f"[done] -> {a.out}")

if __name__ == "__main__":
    main()