"""Put the ruler metadata INSIDE the ledger files, so no one can cite a number without
its ruler.

Two ledgers now coexist:
  runs/big/ledger_all.json    -> mc_ctx1024, label = i % 3, no wt103, easier zh tail (HISTORICAL)
  runs/big/ledger_quad.json   -> mc_quad,    label = i % 4, includes wt103

Absolute numbers from the two rulers are NOT comparable (RESULTS §10.1: overall base
2.2879 vs 2.5513, and the zh component moved ~0.9). The `_meta` blocks below say that
in the file itself; readers that iterate tags must skip keys starting with `_`.

Idempotent: run it again after a re-eval to refresh counts/timestamps.
"""
from __future__ import annotations

import json
import time

OLD = "runs/big/ledger_all.json"
NEW = "runs/big/ledger_quad.json"


def inject(path: str, meta: dict) -> None:
    d = json.load(open(path))
    tags = [k for k in d if not k.startswith("_")]
    meta = dict(meta, tags=len(tags), updated=time.strftime("%Y-%m-%d %H:%M"))
    d["_meta"] = meta
    with open(path, "w") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    print(f"{path}: {len(tags)} tags + _meta")


inject(OLD, {
    "ruler": "mc_ctx1024",
    "label": "domain = i % 3 (code/chat/zh), no wt103",
    "status": "HISTORICAL / superseded",
    "why": "四域尺 mc_quad 上线后同一批臂的数字全部变化；本文件只用于回溯旧结论",
    "comparable_with": "ledger_quad.json 的绝对数字禁止与本文件并列",
    "view": "单归一化 official_512[:200]",
})

inject(NEW, {
    "ruler": "mc_quad",
    "label": "domain = i % 4 (code/chat/zh/wt103), 50 blocks each",
    "blocks": 200,
    "view": "单归一化 official_512[:200], 102200 token",
    "base_ce": 2.5513,
    "produced_by": "scripts/eval_ck_multi.py --off_cache /mnt/f/aiwork/mc_quad --views ''",
    "report": "runs/big/quad_report.json (per-domain CE + paired stratified bootstrap)",
    "status": "CURRENT",
})
