"""题目冷启动划分（C1 协议）。

定义：按训练集题目支持度（support）分层，每层随机抽 20% 的题目作为"冷题"（seed=42）。
冷题的交互在训练序列中被**整段删除**（不是替换成 UNK token），这样模型从未见过这些题目，
评测时它们只能靠内容/邻居信息泛化——这就是 inductive cold-item 设定。

复刻 scripts/prepare_xes3g5m.py 中的分层逻辑，保证与 stats.json 里
cold_candidate_20pct_seed42 一致（1,531 题 / item-level 测试交互 226,818 条）。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import polars as pl
import torch

from harness.data import DATA_ROOT, SeqSet

SPLIT_PATH = DATA_ROOT / "cold_split_20pct_seed42.json"


def compute_support(level: str = "kc") -> dict[int, int]:
    """题目在 train+valid 中出现的交互数（support）。

    level="kc" 用 train_valid_kc.parquet（含 is_repeat 行，比 que 级多约 15%）——历史口径，
    现有冷题划分与 content_*.npz 就是按它生成的；level="que" 与训练序列一致，是更严格的口径。
    两者都不含 test，因此不构成泄漏；差异只影响门控/bucket 边界（约 4.6% 的题会换桶）。
    """
    df = pl.read_parquet(DATA_ROOT / "parquet" / f"train_valid_{level}.parquet")
    support: dict[int, int] = {}
    if "selectmasks" in df.columns:
        for qs, ms in zip(df["questions"].to_list(), df["selectmasks"].to_list()):
            for q, m in zip(qs, ms):
                if m != -1:
                    support[q] = support.get(q, 0) + 1
    else:  # 某些数据集的 parquet 不带 padding/selectmasks（如没有 padding 列的数据集），直接数出现次数
        for qs in df["questions"].to_list():
            for q in qs:
                support[q] = support.get(q, 0) + 1
    return support


def bucket(s: int) -> str:
    if s == 0:
        return "0"
    if s < 5:
        return "1-4"
    if s < 20:
        return "5-19"
    if s < 100:
        return "20-99"
    if s < 500:
        return "100-499"
    return "500+"


def _default_num_questions() -> int:
    """从 DATA_ROOT/stats.json 读题目数（多数据集时不用手改 7652）。"""
    stats = DATA_ROOT / "stats.json"
    if stats.exists():
        d = json.loads(stats.read_text())
        return int(d.get("num_questions", d.get("questions", 7652)))
    return 7652


def build_cold_set(num_questions: int | None = None, frac: float = 0.2, seed: int = 42,
                   level: str = "kc") -> dict:
    if num_questions is None:
        num_questions = _default_num_questions()
    support = compute_support(level)
    by_bucket: dict[str, list[int]] = {}
    for qid in range(num_questions):
        by_bucket.setdefault(bucket(support.get(qid, 0)), []).append(qid)
    rng = random.Random(seed)
    cold: list[int] = []
    per_bucket = {}
    for b, qids in by_bucket.items():
        rng.shuffle(qids)
        take = qids[: max(1, round(frac * len(qids)))]
        per_bucket[b] = len(take)
        cold.extend(take)
    return {
        "seed": seed,
        "frac": frac,
        "support_level": level,
        "n_questions": len(cold),
        "questions": sorted(cold),
        "per_bucket": per_bucket,
        "bucket_order": list(by_bucket.keys()),
    }


def ensure_cold_split(path: Path = SPLIT_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    meta = build_cold_set()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))
    return meta


def ensure_cold_split_frac(frac: float, seed: int = 42) -> dict:
    """任意冷题比例的分层划分（用于冷题占比扫描），按比例缓存到 data/ 下。"""
    pct = int(round(frac * 100))
    path = DATA_ROOT / f"cold_split_{pct}pct_seed{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    meta = build_cold_set(frac=frac, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))
    return meta


def apply_cold(seqset: SeqSet, cold_set: set[int]) -> SeqSet:
    """删除序列中冷题对应的交互（保持相对顺序，重新 padding）。"""
    n, S = seqset.qseqs.shape
    keep_rows = []
    for i in range(n):
        L = int(seqset.smask[i].sum())
        q = seqset.qseqs[i, :L]
        keep = torch.tensor([int(x) not in cold_set for x in q.tolist()], dtype=torch.bool)
        keep_rows.append(keep)
    pad_len = S
    new = {
        "q": torch.full((n, pad_len), -1, dtype=torch.long),
        "c": torch.full((n, pad_len), -1, dtype=torch.long),
        "r": torch.full((n, pad_len), -1, dtype=torch.long),
        "s": torch.zeros((n, pad_len), dtype=torch.bool),
    }
    for i, keep in enumerate(keep_rows):
        L = int(seqset.smask[i].sum())
        q = seqset.qseqs[i, :L][keep]
        c = seqset.cseqs[i, :L][keep]
        r = seqset.rseqs[i, :L][keep]
        m = min(len(q), pad_len)
        new["q"][i, :m] = q[:m]
        new["c"][i, :m] = c[:m]
        new["r"][i, :m] = r[:m]
        new["s"][i, :m] = True
    return SeqSet(qseqs=new["q"], cseqs=new["c"], rseqs=new["r"], smask=new["s"], fold=seqset.fold)


def ensure_cold_kc_split(fraction: float = 0.15, seed: int = 42, min_items: int = 3) -> dict:
    """C2 概念冷启动划分：随机抽 fraction 比例的叶子 KC（只从题目数 >= min_items 的 KC 里抽），
    所有含这些 KC 的题都视为冷题。写 data/xes3g5m/cold_kc_split_{pct}pct_seed{seed}.json。

    注意：一个题可能同时含冷 KC 与热 KC；为严格起见，只要含冷 KC 就整题算冷。
    """
    import json
    from pathlib import Path

    import numpy as np

    from harness.data import DATA_ROOT
    from harness.monf import load_qkc

    q2kc, num_kc = load_qkc()
    counts = np.zeros(num_kc + 1, dtype=np.int64)
    for q in range(q2kc.shape[0]):
        for k in q2kc[q].tolist():
            if k >= 0:
                counts[k] += 1
    eligible = [int(k) for k in range(num_kc + 1) if counts[k] >= min_items]
    rng = np.random.RandomState(seed)
    n_pick = max(1, int(round(fraction * len(eligible))))
    picked = sorted(int(k) for k in rng.choice(eligible, size=n_pick, replace=False))
    picked_set = set(picked)
    questions = [q for q in range(q2kc.shape[0]) if any(int(k) in picked_set for k in q2kc[q].tolist() if k >= 0)]
    meta = {
        "protocol": "C2_kc_cold",
        "fraction": fraction,
        "seed": seed,
        "min_items": min_items,
        "eligible_kcs": len(eligible),
        "picked_kcs": picked,
        "n_questions": len(questions),
        "questions": questions,
    }
    out = DATA_ROOT / f"cold_kc_split_{int(round(fraction * 100))}pct_seed{seed}.json"
    Path(out).write_text(json.dumps(meta))
    return meta
