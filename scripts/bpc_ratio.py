import pyarrow.parquet as pq, json, sys
from transformers import AutoTokenizer
M="/mnt/f/aiwork/models/Llama-3.2-1B-Instruct"
tok=AutoTokenizer.from_pretrained(M)
SRC={"code":("/mnt/f/aiwork/raw/code_val.parquet","whole_func_string"),
     "chat":("/mnt/f/aiwork/raw/chat_0.parquet","messages"),
     "zh":("/mnt/f/aiwork/raw/zh_2.parquet","text")}
def get_text(row,col):
    v=row[col]
    if col=="messages":
        try:
            import pyarrow as pa
            parts=[m["content"] for m in v if isinstance(m,dict) and m.get("content")]
            return "\n".join(parts)
        except Exception:
            return ""
    return str(v)
res={}
for name,(path,col) in SRC.items():
    pf=pq.ParquetFile(path)
    n_tok=0; n_char=0; rows=0
    for batch in pf.iter_batches(batch_size=200, columns=[col]):
        d=batch.to_pylist()
        for row in d:
            t=get_text(row,col)
            if not t: continue
            n_char+=len(t); n_tok+=len(tok.encode(t,add_special_tokens=False)); rows+=1
        if rows>=1500: break
    res[name]={"rows":rows,"tokens":n_tok,"chars":n_char,"tok_per_char":round(n_tok/n_char,4)}
    print(name, res[name], flush=True)
json.dump(res, open("/mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus/runs/big/tok_per_char.json","w"), indent=1)