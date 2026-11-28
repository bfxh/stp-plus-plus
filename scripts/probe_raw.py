import pyarrow.parquet as pq
def rep(name, n, chars):
    print(f"{name:20s} rows={n:>8,} chars={chars/1e6:9.1f}M  ~tok={chars/3.6/1e6:7.2f}M")

f="/mnt/f/aiwork/raw/code_val.parquet"
v=pq.read_table(f, columns=["whole_func_string"])["whole_func_string"].to_pylist()
rep("code_val", len(v), sum(len(x) for x in v if x))

f="/mnt/f/aiwork/raw/zh_2.parquet"
v=pq.read_table(f, columns=["text"])["text"].to_pylist()
rep("zh_2", len(v), sum(len(x) for x in v if x))

f="/mnt/f/aiwork/raw/wt103_0.parquet"
v=pq.read_table(f, columns=["text"])["text"].to_pylist()
rep("wt103", len(v), sum(len(x) for x in v if x))

f="/mnt/f/aiwork/raw/chat_0.parquet"
t=pq.read_table(f, columns=["messages"])
ch=0
for m in t["messages"].to_pylist():
    if m:
        for turn in m:
            c=turn.get("content") if isinstance(turn, dict) else None
            ch += len(c) if c else 0
rep("chat_0", t.num_rows, ch)