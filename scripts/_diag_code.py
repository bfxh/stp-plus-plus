import pyarrow.parquet as pq, numpy as np, os
from transformers import AutoTokenizer
p="/mnt/f/aiwork/raw/code_val.parquet"
t=pq.read_table(p)
print("cols:", t.column_names, "rows:", t.num_rows)
col=t.column("whole_func_string").to_pylist()
print("first 5 types:", [type(x).__name__ for x in col[:5]])
strs=[x for x in col if isinstance(x,str) and x.strip()]
print("nonempty strings:", len(strs), "mean chars:", np.mean([len(x) for x in strs[:2000]]) if strs else 0)
tok=AutoTokenizer.from_pretrained(os.environ["STPP_MODEL"])
lens=[len(tok(s, add_special_tokens=False)["input_ids"]) for s in strs[:2000]]
a=np.array(lens); print("tok p50/p90/max:", int(np.percentile(a,50)), int(np.percentile(a,90)), int(a.max()),
      ">=1024:", int((a>=1024).sum()), ">=2048:", int((a>=2048).sum()))