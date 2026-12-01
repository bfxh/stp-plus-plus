import json
base = json.load(open("runs/big/ledger_all.json"))
new = json.load(open("runs/big/ledger_mixwin.json"))
print("ledger_all keys sample:", list(base.keys())[:3])
print("mixwin entry:", json.dumps(new.get("mixwin_s3840"), ensure_ascii=False)[:300])
print("doc_probe tags:", sorted(json.load(open("runs/big/doc_probe.json")).keys()))
d = json.load(open("runs/big/doc_probe.json"))
for k in sorted(d):
    v = d[k]
    g = v.get("gain", v.get("ce_512", 0) - v.get("ce_2048", 0))
    print(f"{k:16s} 512={v['ce_512']:.4f} 1024={v['ce_1024']:.4f} 2048={v['ce_2048']:.4f} "
          f"gain={g:+.4f} rel={g/v['ce_512']*100:5.1f}% tax={v['tax']:+.4f}")
print("-- per-domain @2048 --")
for k in sorted(d):
    v = d[k]
    pdm = v.get("per_domain_2048") or v.get("dom") or {}
    print(k, json.dumps(pdm, ensure_ascii=False))