import numpy as np, pyarrow.parquet as pq, os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ["STPP_MODEL"])
SRC=[("code","/mnt/f/aiwork/raw/code_val.parquet","whole_func_string"),
     ("chat","/mnt/f/aiwork/raw/chat_0.parquet","messages"),
     ("zh","/mnt/f/aiwork/raw/zh_2.parquet","text")]
for name,path,field in SRC:
    col = pq.read_table(path, columns=[field]).column(field).to_pylist()
    lens=[]
    for i,t in enumerate(col):
        if i>=3000: break
        if not isinstance(t,str) or not t.strip(): continue
        lens.append(len(tok(t, add_special_tokens=False)["input_ids"]))
    a=np.array(lens)
    print(f"{name:5s} n={len(a):5d} total_rows={len(col):6d} mean={a.mean():7.1f} p50={np.percentile(a,50):7.1f} "
          f"p90={np.percentile(a,90):7.1f} max={a.max():7d}  >=1024:{int((a>=1024).sum())} >=2048:{int((a>=2048).sum())}", flush=True)