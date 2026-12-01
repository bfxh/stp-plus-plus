"""Document-aligned 2048 probe: each row = first 2048 tokens of ONE document.

mc_probe2k blocks are cut from a cross-document token stream, so a block can hold
several document boundaries at arbitrary offsets -> position-band CE then measures
"distance since last document switch", not context length.

Streams parquet by row-group (WSL has only 4GB -> read_table OOMs on chat_0).
Only domains with >=60 documents of >=2048 tokens can supply this.
"""
from __future__ import annotations
import json, os
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

L, PER, MIN_DOCS, MAX_SCAN = 2048, 100, 60, 40000
SRC = [("code", "/mnt/f/aiwork/raw/code_val.parquet", "whole_func_string"),
       ("chat", "/mnt/f/aiwork/raw/chat_0.parquet", "messages"),
       ("zh",   "/mnt/f/aiwork/raw/zh_2.parquet", "text")]
OUT = "/mnt/f/aiwork/mc_probe_doc"
tok = AutoTokenizer.from_pretrained(os.environ["STPP_MODEL"])

kept, info = {}, {}
for name, path, field in SRC:
    pf = pq.ParquetFile(path)
    arrs, scanned = [], 0
    for batch in pf.iter_batches(batch_size=256, columns=[field]):
        for t in batch.column(0).to_pylist():
            scanned += 1
            if not isinstance(t, str) or not t.strip():
                continue
            ids = tok(t, add_special_tokens=False)["input_ids"]
            if len(ids) < L:
                continue
            arrs.append(np.asarray(ids[:L], dtype=np.int32))
            if len(arrs) >= PER:
                break
        if len(arrs) >= PER or scanned >= MAX_SCAN:
            break
    info[name] = {"rows_scanned": scanned, "usable": len(arrs)}
    print(f"[{name}] rows_scanned={scanned} usable={len(arrs)}", flush=True)
    if len(arrs) >= MIN_DOCS:
        kept[name] = arrs

names = list(kept)
n = min(len(kept[nm]) for nm in names) if names else 0
print(f"[domains kept] {names} per_domain={n}", flush=True)
test = np.stack([kept[names[i % len(names)]][i // len(names)] for i in range(n * len(names))])
os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/test_b512.npy", test)
json.dump({"domains": names, "per_domain": n, "block": L, "shape": list(test.shape),
           "info": info, "note": "row = first 2048 tokens of one document; domain = i%len(domains)"},
          open(f"{OUT}/meta.json", "w"), indent=2)
print(f"[done] shape={test.shape} -> {OUT}", flush=True)