import json
d = json.load(open("runs/big/doc_probe.json"))["mixwin_s3840"]
print("dom_2048:", d["dom_2048"], "| dom_512:", d["dom_512"])
print("bands:", d["bands"])
r = json.load(open("runs/big/doc_probe.json"))["ctx1024_s3840"]
print("ref dom_2048:", r["dom_2048"], "| bands:", r["bands"])