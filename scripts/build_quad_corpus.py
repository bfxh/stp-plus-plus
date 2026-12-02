"""Build the 4-domain corpus (`mc_quad`): code / chat / zh / wt103 (English prose).

Recipe inherited from `mc_ctx1024` (per-domain token stream -> blocks -> interleave),
with two deliberate changes:

1. One stream per domain is tokenized ONCE and cut twice: `test_b512.npy` takes the
   tail (50 blocks per domain = 200 blocks, label = i % 4) and `train_b1024.npy` takes
   the head at 1024-token granularity. Same stream, so train/test never overlap and the
   ruler does not shift when a budget changes.
2. Train interleave is PROPORTIONAL, not equal-per-domain (equalizing would silently
   change the 3-domain mix while pretending to only "add a 4th domain").

Inherited defect (documented in RESULTS §8): blocks are cut from a concatenated token
stream, so a block may straddle a document boundary. The doc-aligned ruler
(`mc_probe_doc`) exists separately for mechanism work; this builder keeps the old
convention so re-evaluated old arms stay comparable.

Example:
    python scripts/build_quad_corpus.py --out /mnt/f/aiwork/mc_quad
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

SRC = {
    "code": ("/mnt/f/aiwork/raw/code_val.parquet", "whole_func_string"),
    "chat": ("/mnt/f/aiwork/raw/chat_0.parquet", "messages"),
    "zh": ("/mnt/f/aiwork/raw/zh_2.parquet", "text"),
    "wt103": ("/mnt/f/aiwork/raw/wt103_0.parquet", "text"),
}


def texts_from(path: str, field: str):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256, columns=[field]):   # 4GB WSL: 必须流式
        for v in batch.column(0).to_pylist():
            if v is None:
                continue
            if field == "messages":
                parts = []
                for m in v if isinstance(v, list) else []:
                    if isinstance(m, dict) and m.get("content"):
                        parts.append(str(m["content"]))
                yield "\n\n".join(parts)
            else:
                yield str(v)


def build_stream(tok, domain: str, want_tokens: int) -> np.ndarray:
    path, field = SRC[domain]
    ids: list[int] = []
    for t in texts_from(path, field):
        t = t.strip()
        if not t:
            continue
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        ids.append(tok.eos_token_id)
        if len(ids) >= want_tokens:
            break
    return np.asarray(ids, dtype=np.int32)


def proportional_interleave(blocks: list[np.ndarray]) -> np.ndarray:
    """Merge per-domain block arrays so that each domain advances at its own rate."""
    keys = []
    for i, b in enumerate(blocks):
        n = len(b)
        keys.extend([(k / n, i, k) for k in range(n)])
    keys.sort()
    return np.stack([blocks[i][k] for _, i, k in keys])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/f/aiwork/mc_quad")
    ap.add_argument("--budget-m", default="code=6.0,chat=8.0,zh=8.0,wt103=4.0",
                    help="每域 train token 预算（百万）")
    ap.add_argument("--test-per-domain", type=int, default=50,
                    help="每域 test 块数（512 token/块）")
    ap.add_argument("--block-test", type=int, default=512)
    ap.add_argument("--block-train", type=int, default=1024)
    ap.add_argument("--model", default=os.environ.get(
        "STPP_MODEL", "/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"))
    a = ap.parse_args()

    budgets = {}
    for kv in a.budget_m.split(","):
        k, v = kv.split("=", 1)
        budgets[k.strip()] = int(float(v) * 1_000_000)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    test_tokens = a.block_test * a.test_per_domain
    streams, meta = {}, {}
    for d in SRC:
        want = budgets.get(d, 0) + test_tokens + a.block_train
        s = build_stream(tok, d, want)
        streams[d] = s
        meta[d] = {"stream_tokens": int(len(s)), "budget_tokens": int(budgets.get(d, 0))}
        print(f"[{d}] stream={len(s)/1e6:.2f}M budget={budgets.get(d,0)/1e6:.2f}M", flush=True)

    names = list(SRC)
    # ---- test: 每域自己的尾部 50 块 × 512，round-robin 交错 → label = i % 4 ----
    te = []
    for d in names:
        avail = len(streams[d]) // a.block_test
        if avail < a.test_per_domain:
            raise SystemExit(f"{d}: only {avail} test blocks available")
        te.append(streams[d][-a.test_per_domain * a.block_test:].reshape(-1, a.block_test))
    test = np.stack([te[i % 4][i // 4] for i in range(a.test_per_domain * 4)])

    # ---- train: 各域头部按各自预算，先在 2048 网格上切，再派生 1024 / 512 ----
    # 三种粒度必须是同一条 2048 网格的劈分，否则 mix_windows 的"同一段文本换窗长"不成立。
    tr, per, per2048 = [], {}, {}
    for d in names:
        body = streams[d][: len(streams[d]) - test_tokens]
        nb = min(budgets.get(d, 0) // a.block_train, len(body) // a.block_train)
        nb = (nb // 2) * 2                       # 保证 2048 可整除
        if nb < 2:
            raise SystemExit(f"{d}: no train blocks")
        big = body[: nb * a.block_train].reshape(-1, a.block_train)
        tr.append(big)
        per[d] = int(nb)
        per2048[d] = int(nb // 2)
        print(f"[{d}] train_blocks={nb} ({nb*a.block_train/1e6:.2f}M tok)", flush=True)
    train = proportional_interleave(tr)

    # 比例交错后再劈分：交错顺序与粒度无关，b1024/b512 就是 b2048 的劈分
    train2048 = train.reshape(-1, a.block_train * 2)
    train1024 = train2048.reshape(-1, a.block_train)
    train512 = train2048.reshape(-1, a.block_train // 2)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_b1024.npy", train)
    np.save(out / "train_b2048.npy", train2048)
    np.save(out / "train_b512.npy", train512)
    np.save(out / "test_b512.npy", test)
    meta["_total"] = {
        "domains": names,
        "test_blocks": int(len(test)), "test_per_domain": a.test_per_domain,
        "test_block": a.block_test,
        "train_blocks": int(len(train)), "train_block": a.block_train,
        "train_blocks_per_domain": per,
        "train_blocks_per_domain_2048": per2048,
        "train_tokens": int(len(train) * a.block_train),
        "mix_share": {d: round(per[d] / sum(per.values()), 4) for d in names},
        "granularities": {"b2048": int(len(train2048)), "b1024": int(len(train1024)),
                          "b512": int(len(train512))},
        "note": "test labels = i % 4 == " + "/".join(names)
                + "; train interleave = proportional; 512/1024/2048 是同一条 2048 网格的劈分",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] train={train.shape} test={test.shape} -> {out}", flush=True)


if __name__ == "__main__":
    main()
