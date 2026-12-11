"""KT 数据加载（question-level / kc-level 统一接口）。

数据集根目录默认 data/xes3g5m，可用环境变量 MNF_DATA_ROOT 覆盖（如 data/mooccubex）。

官方数据由 scripts/prepare_xes3g5m.py 转成 parquet，列：fold, uid, questions, concepts,
responses, timestamps, selectmasks；序列列已是 List(Int64)，未填充部分用 -1 补齐。

对外接口：
  - load_split(level, folds, split) -> SeqSet
  - SeqSet.batches(batch_size, shuffle)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch

PAD = -1
SEQ_LEN = 200
MAX_SEQ_LEN = 1024  # 测试集最长序列 841
DATA_ROOT = Path(
    os.environ.get("MNF_DATA_ROOT")
    or (Path(__file__).resolve().parents[1] / "data" / "xes3g5m")
)

LEVELS = {
    "que": {
        "train": DATA_ROOT / "parquet" / "train_valid_que.parquet",
        "test": DATA_ROOT / "parquet" / "test_que.parquet",
    },
    "kc": {
        "train": DATA_ROOT / "parquet" / "train_valid_kc.parquet",
        "test": DATA_ROOT / "parquet" / "test_kc.parquet",
    },
}


@dataclass
class SeqSet:
    qseqs: torch.Tensor  # [N, S] long，pad=-1
    cseqs: torch.Tensor  # [N, S] long
    rseqs: torch.Tensor  # [N, S] long
    smask: torch.Tensor  # [N, S] bool
    fold: torch.Tensor | None = None

    @property
    def n(self) -> int:
        return self.qseqs.shape[0]

    def subsample(self, frac: float, seed: int = 42) -> "SeqSet":
        """按序列（学生）抽样一部分，用于数据效率曲线（frac=0.25 表示只用 25% 训练序列）。"""
        if frac >= 1.0:
            return self
        n = max(1, int(round(self.n * frac)))
        g = torch.Generator().manual_seed(seed)
        sel = torch.randperm(self.n, generator=g)[:n].sort().values
        return SeqSet(
            qseqs=self.qseqs[sel],
            cseqs=self.cseqs[sel],
            rseqs=self.rseqs[sel],
            smask=self.smask[sel],
            fold=self.fold[sel] if self.fold is not None else None,
        )

    def batches(self, batch_size: int, shuffle: bool = False, generator=None):
        idx = torch.randperm(self.n, generator=generator) if shuffle else torch.arange(self.n)
        for start in range(0, self.n, batch_size):
            sel = idx[start : start + batch_size]
            yield {
                "qseqs": self.qseqs[sel],
                "cseqs": self.cseqs[sel],
                "rseqs": self.rseqs[sel],
                "smask": self.smask[sel],
            }


def _pad2d(rows: list[list[int]], pad_len: int = SEQ_LEN) -> torch.Tensor:
    """右侧补 PAD；序列过长时保留**前** pad_len 个交互。

    注：旧的 utils/data_process/data_source.py 保留**后** 200 个；XES3G5M 的训练序列恰好
    ≤200（test 用 pad_len=1024、最长 841），所以两种做法在本论文的数据上等价。换数据集时
    要显式决定截断方向，否则前/后截断会给出不同的序列。
    """
    out = torch.full((len(rows), pad_len), PAD, dtype=torch.long)
    for i, row in enumerate(rows):
        n = min(len(row), pad_len)
        if n:
            vals = [PAD if x is None else int(x) for x in row[:n]]
            out[i, :n] = torch.tensor(vals, dtype=torch.long)
    return out


def load_split(level: str, folds: list[int] | None, split: str = "train", pad_len: int = SEQ_LEN) -> SeqSet:
    """split='train' 读 train_valid_*.parquet（按 fold 过滤）；'test' 读 test_*.parquet。"""
    path = LEVELS[level][split]
    df = pl.read_parquet(path)
    if split == "train" and folds is not None:
        df = df.filter(pl.col("fold").is_in(folds))

    q_rows = df["questions"].to_list()
    c_rows = df["concepts"].to_list()
    r_rows = df["responses"].to_list()
    has_mask = "selectmasks" in df.columns
    s_rows = df["selectmasks"].to_list() if has_mask else [[1] * len(r) for r in r_rows]

    # 注意：_pad2d 用 PAD=-1 填充，必须用 `> 0` 而不是 `.bool()` 生成掩码——`.bool()` 会把
    # -1 变成 True，使 padding 位置永远不被 mask（旧实现在没有 selectmasks 列的 test 上
    # 让 smask 恒为全 True，L 恒等于 pad_len，窗口数多出 3.8 倍且末尾对齐窗错位）。
    return SeqSet(
        qseqs=_pad2d(q_rows, pad_len),
        cseqs=_pad2d(c_rows, pad_len),
        rseqs=_pad2d(r_rows, pad_len),
        smask=_pad2d(s_rows, pad_len) > 0,
        fold=torch.tensor(df["fold"].to_list(), dtype=torch.long) if "fold" in df.columns else None,
    )


def load_metadata() -> dict:
    with open(DATA_ROOT / "stats.json") as f:
        return json.load(f)
