"""Build a *heterogeneous* 512-token block cache from several parquet sources.

Each source is tokenized separately, cut into 512-token blocks, and the blocks are
then interleaved round-robin, so any random subset keeps the same domain mix. That
is the point of this cache: a selector only has headroom when the corpus actually
contains dissimilar material.

Example:
    python scripts/build_mixed_corpus.py \
        --src code:F:/aiwork/raw/code_val.parquet:whole_func_string \
        --src chat:F:/aiwork/raw/chat_0.parquet:messages \
        --src zh:F:/aiwork/raw/zh_2.parquet:text \
        --tokens-per-source 1200000 --out F:/aiwork/mixed_cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def texts_from(path: str, field: str):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=512, columns=[field]):
        col = batch.column(0).to_pylist()
        for v in col:
            if v is None:
                continue
            if field == "messages":
                parts = []
                for m in v:
                    c = m.get("content") if isinstance(m, dict) else None
                    if c:
                        parts.append(str(c))
                yield "\n\n".join(parts)
            else:
                yield str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True,
                    help="name:parquet_path:text_field")
    ap.add_argument("--tokens-per-source", type=int, default=1_200_000)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--test-blocks", type=int, default=300)
    ap.add_argument("--test-per-source", type=int, default=100,
                    help="每个域从自己的尾部固定切出的 test 块数（跨预算共享同一把尺子）")
    ap.add_argument("--tokenize-cap", type=int, default=0,
                    help="每域 tokenize 到的固定上限；默认由 tokens_per_source 推出。"
                         "固定它才能让不同预算的语料共享同一段尾部 test")
    ap.add_argument("--shuffle", type=int, default=0,
                    help="非 0 = 用该种子对每域 block 做确定性打散后再切 test/train。"
                         "打散后 test 才是 i.i.d. 留出集，不会退化成某个话题族")
    ap.add_argument("--out", default="F:/aiwork/mixed_cache")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(
        __import__("os").environ.get("STPP_MODEL", "unsloth/Llama-3.2-1B-Instruct"))

    per_source: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    cap = a.tokenize_cap or (a.tokens_per_source + 512 * a.test_per_source + 512)
    for spec in a.src:
        name, rest = spec.split(":", 1)
        path, field = rest.rsplit(":", 1)
        ids: list[int] = []
        for t in texts_from(path, field):
            t = t.strip()
            if not t:
                continue
            ids.extend(tok(t, add_special_tokens=False)["input_ids"])
            ids.append(tok.eos_token_id)
            if len(ids) >= cap:          # 固定 cap：不同 token 预算共享同一段流、同一个尾部
                break
        arr = np.asarray(ids, dtype=np.int32)
        n = (len(arr) // a.block) * a.block
        blocks = arr[:n].reshape(-1, a.block)
        if a.shuffle:                    # 先确定性打散：避免「尾部 test = 某个话题族」，
                                         # 否则训练到更靠后的语料会因话题邻近而虚高
            blocks = blocks[np.random.default_rng(a.shuffle).permutation(len(blocks))]
        per_source[name] = blocks
        meta[name] = {"blocks": int(len(blocks)), "tokens": int(n)}
        print(f"[{name}] tokens={n/1e6:.2f}M blocks={len(blocks)}", flush=True)

    n = min(len(b) for b in per_source.values())
    names = list(per_source)
    # 关键：test 从*每个域自己的尾部*固定切，且从 train 里排除。
    # 这样不同 token 预算的语料（3M / 7.2M）共享同一批 test 块，ppl 才跨语料可比。
    # 用 merged[-300:] 会把 test 绑在"本语料的截断位置"，换预算就换尺子（实测基座 CE
    # 1.678 vs 2.348，差 0.67 nats）。
    tp = min(a.test_per_source, n // 4)
    # 预算：每域 train 最多取 tokens_per_source 块，且不得侵入尾部 test 区
    keep = a.tokens_per_source // a.block
    tr = [b[:min(keep, len(b) - tp)] for b in per_source.values()]
    te = [b[-tp:] for b in per_source.values()]      # 每域尾部 tp 块 = test
    m = min(len(b) for b in tr)
    train = np.stack([tr[i % len(tr)][i // len(tr)] for i in range(m * len(tr))])
    test = np.stack([te[i % len(te)][i // len(te)] for i in range(tp * len(te))])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_b512.npy", train)
    np.save(out / "test_b512.npy", test)
    meta["_total"] = {"train_blocks": int(len(train)), "test_blocks": int(len(test)),
                      "sources": names}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] train={len(train)} test={len(test)} sources={names} -> {out}", flush=True)


if __name__ == "__main__":
    main()
