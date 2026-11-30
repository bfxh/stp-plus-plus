import os, math, torch, numpy as np, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
M=os.environ.get("STPP_MODEL","/mnt/f/aiwork/models/Llama-3.2-1B-Instruct")
tok=AutoTokenizer.from_pretrained(M)
model=AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).to("cuda").eval()
SRC={"code":("/mnt/f/aiwork/raw/code_val.parquet","whole_func_string"),
     "chat":("/mnt/f/aiwork/raw/chat_0.parquet","messages"),
     "zh":("/mnt/f/aiwork/raw/zh_2.parquet","text")}
def rows(path,col,limit=400):
    pf=pq.ParquetFile(path)
    out=[]
    for b in pf.iter_batches(batch_size=64, columns=[col]):
        for r in b.to_pylist():
            v=r[col]
            if col=="messages":
                t="\n".join(m["content"] for m in v if isinstance(m,dict) and m.get("content"))
            else:
                t=str(v)
            if t.strip(): out.append(t)
            if len(out)>=limit: return out
    return out

@torch.no_grad()
def ce_windows(ids, win, bs=1):
    tot=0.0; cnt=0.0
    n=(len(ids)//win)*win
    ids=ids[:n].reshape(-1,win)
    for i in range(0,len(ids),bs):
        x=torch.as_tensor(ids[i:i+bs],device="cuda")
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            out=model(input_ids=x).logits.float()
        lg=out[:,:-1]; tg=x[:,1:]
        tot+=float(torch.nn.functional.cross_entropy(lg.reshape(-1,lg.size(-1)),tg.reshape(-1),reduction="sum"))
        cnt+=float(tg.numel())
    return tot/cnt

for name,(path,col) in SRC.items():
    ids=[]
    for t in rows(path,col,400):
        ids.extend(tok(t,add_special_tokens=False)["input_ids"]); ids.append(tok.eos_token_id)
        if len(ids)>=120000: break
    ids=np.asarray(ids[:120000], dtype=np.int64)
    r={}
    for win in (256,512,1024):
        r[win]=ce_windows(ids,win)
    print(f"[ctx] {name} ce256={r[256]:.4f} ce512={r[512]:.4f} ce1024={r[1024]:.4f} d(1024-512)={r[1024]-r[512]:+.4f}", flush=True)