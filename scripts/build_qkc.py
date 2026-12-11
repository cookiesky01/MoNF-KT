"""构建题目→叶子 KC 的映射（题目元数据，冷题也有），供 MoNF-KC 使用。

主来源：metadata/questions.json 的 kc_routes（题目完整 KC 路径）
        + metadata/kc_routes_map.json（叶子 KC id → 路径字符串）反查得到叶子 KC id。
输出 data/xes3g5m/features/qkc.npz：q2kc [7652, MAXK] int32（-1 padding）、nkc [7652]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MNF_DATA_ROOT", str(ROOT / "data" / "xes3g5m")))
OUT = DATA / "features" / "qkc.npz"
NQ = 7652
MAXK = 5


def main() -> None:
    questions = json.loads((DATA / "metadata" / "questions.json").read_text())
    route2id = {v: int(k) for k, v in json.loads((DATA / "metadata" / "kc_routes_map.json").read_text()).items()}
    q2kc = np.full((NQ, MAXK), -1, dtype=np.int32)
    missing = 0
    for qid_str, meta in questions.items():
        q = int(qid_str)
        if q >= NQ:
            continue
        routes = meta.get("kc_routes") or []
        if isinstance(routes, str):
            routes = [routes]
        kcs = []
        for r in routes:
            kid = route2id.get(r)
            if kid is None:  # 尝试用最后一段匹配
                tail = r.split("----")[-1]
                kid = next((i for p, i in route2id.items() if p.split("----")[-1] == tail), None)
            if kid is not None and kid not in kcs:
                kcs.append(kid)
        if not kcs:
            missing += 1
            continue
        for i, k in enumerate(kcs[:MAXK]):
            q2kc[q, i] = k
    nkc = (q2kc >= 0).sum(1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, q2kc=q2kc, nkc=nkc)
    print(f"questions with kc {int((nkc>0).sum())}/{NQ} (missing {missing}); mean kc {nkc.mean():.2f}; max {nkc.max()}")
    print("example:", q2kc[:3].tolist())


if __name__ == "__main__":
    main()
