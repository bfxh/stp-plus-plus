import json
d = json.load(open("runs/big/doc_probe.json"))
print(list(d["mixwin_s3840"].keys()))
base = json.load(open("runs/big/ledger_all.json"))
new = json.load(open("runs/big/ledger_mixwin.json"))
base["mixwin_s3840"] = new["mixwin_s3840"]
json.dump(base, open("runs/big/ledger_all.json", "w"), indent=2)
print("ledger_all now", len(base), "arms:", " ".join(sorted(base)))