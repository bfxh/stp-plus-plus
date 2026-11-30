import json
d=json.load(open("runs/big/ctx1024_s3840/run.json"))
print(json.dumps(d["eval"], indent=1))