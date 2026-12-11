"""窗口化测试评测。

XES3G5M 的官方测试序列长度远超 200（均值 305，最长 841），不能像训练/验证那样
直接截断到 200。这里用与 pyKT "window" 评测等价的朴素做法：

  对每条测试序列，用长度 200 的滑窗（stride 100）覆盖全部作答位置；
  每个绝对位置只保留"上下文最长"的窗口预测（local index 最大的窗口；
  最后一个窗口的末尾落在序列末尾，因此尾部位置的历史最充分）。

代价约 2 倍单次前向，远低于 pyKT 逐位置窗口（那要 n 次前向）。
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from harness.data import SeqSet, PAD
from harness.models import forward_logits

SEQ_LEN = 200
STRIDE = 100


def build_windows(seqset: SeqSet, seq_len: int = SEQ_LEN, stride: int = STRIDE):
    """返回 (q_win, r_win, smask_win, seq_idx, pos, local, c_win) 七个 [M, seq_len] 张量。

    注意 c_win 必须来自 seqset.cseqs（概念/技能序列）。早期版本在评测时把 q_win 当成
    cseqs 传进模型，对 AKT 这类只用 q 的模型无害，但 SAINT/HDHKT 这类需要概念输入的
    模型会拿到越界索引（SAINT 直接 CUDA assert），故单独切出来。
    """
    q_all, r_all, s_all, c_all = [], [], [], []
    idx_all, pos_all, loc_all = [], [], []
    for i in range(seqset.n):
        L = int(seqset.smask[i].sum())
        if L <= 0:
            continue
        if L <= seq_len:
            starts = [0]
        else:
            starts = list(range(0, L - seq_len + 1, stride))
            if starts[-1] + seq_len < L:
                starts.append(L - seq_len)
        for st in starts:
            length = min(seq_len, L - st)
            qw = torch.full((seq_len,), PAD, dtype=torch.long)
            rw = torch.full((seq_len,), PAD, dtype=torch.long)
            sw = torch.zeros(seq_len, dtype=torch.bool)
            cw = torch.full((seq_len,), PAD, dtype=torch.long)
            pq = torch.full((seq_len,), -1, dtype=torch.long)
            pl = torch.full((seq_len,), -1, dtype=torch.long)
            qw[:length] = seqset.qseqs[i, st : st + length]
            rw[:length] = seqset.rseqs[i, st : st + length]
            sw[:length] = seqset.smask[i, st : st + length]
            cw[:length] = seqset.cseqs[i, st : st + length]
            pq[:length] = torch.arange(st, st + length)
            pl[:length] = torch.arange(0, length)
            q_all.append(qw)
            r_all.append(rw)
            c_all.append(cw)
            s_all.append(sw)
            idx_all.append(torch.full((seq_len,), i, dtype=torch.long))
            pos_all.append(pq)
            loc_all.append(pl)
    if not q_all:  # 空测试集：返回 [0, seq_len] 空张量，避免 stack 报错
        e = torch.zeros((0, seq_len), dtype=torch.long)
        return e, e.clone(), torch.zeros((0, seq_len), dtype=torch.bool), e.clone(), e.clone(), e.clone(), e.clone()
    return (
        torch.stack(q_all),
        torch.stack(r_all),
        torch.stack(s_all),
        torch.stack(idx_all),
        torch.stack(pos_all),
        torch.stack(loc_all),
        torch.stack(c_all),
    )


BUCKETS = [(0, 0), (1, 4), (5, 19), (20, 99), (100, 499), (500, 10**9)]


def windowed_test_metrics(model, seqset: SeqSet, batch_size: int = 256, device: str = "cuda",
                          cold_set: set[int] | None = None, support: np.ndarray | None = None) -> dict:
    """在长序列测试集上计算逐交互 AUC/ACC/NLL；给 cold_set 时额外返回冷题/热题子集指标。

    选窗规则：每个被评位置（序列内位置 >= 1）只保留"上下文最长"的窗口，即 local index
    最大的那个窗。选窗在所有窗口前向完成后统一做一次 `scatter_reduce(amax)`，因此与
    eval batch_size 无关、可复现（旧实现依赖批内重复索引赋值，结果随 batch 变化）。
    """
    q_win, r_win, s_win, i_win, p_win, l_win, c_win = build_windows(seqset)
    max_len = int(seqset.smask.sum(1).max())
    n = seqset.n

    preds_all = []
    model.eval()
    with torch.no_grad():
        for st in range(0, q_win.shape[0], batch_size):
            sl = slice(st, st + batch_size)
            batch = {"qseqs": q_win[sl], "rseqs": r_win[sl], "smask": s_win[sl], "cseqs": c_win[sl]}
            preds_all.append(forward_logits(model, batch, device).float().cpu())
    pred_all = (torch.cat(preds_all, 0) if preds_all
                else torch.zeros((0, q_win.shape[1]), dtype=torch.float))

    # 位置 0 没有历史（定义上不可评）；sel 同时兜底 padding 位置
    sel = s_win & (l_win >= 1) & (r_win != PAD)
    flat = sel.reshape(-1)
    keys = (i_win.reshape(-1) * (max_len + 1) + p_win.reshape(-1))[flat]
    locs = l_win.reshape(-1)[flat]
    pred = pred_all.reshape(-1)[flat].numpy()
    label = r_win.reshape(-1)[flat].long().numpy()
    qid = q_win.reshape(-1)[flat].numpy()

    best = torch.full((n * (max_len + 1),), -1, dtype=torch.long)
    best.scatter_reduce_(0, keys, locs, reduce="amax", include_self=True)
    is_best = (locs == best[keys]).numpy()
    pred, label, qid = pred[is_best], label[is_best], qid[is_best]

    if pred.size == 0:  # 退化测试集（所有序列长度 <= 1）：返回空指标而不是让下游崩
        return {"auc": float("nan"), "acc": float("nan"), "nll": float("nan"),
                "n_interactions": 0, "n_sequences": n, "windows": int(q_win.shape[0]),
                "n_pos0_excluded": int((seqset.smask.sum(1) > 0).sum()), "n_missing": 0,
                **({"cold": {}, "warm": {}} if cold_set is not None else {})}

    out = _metrics(pred, label)
    # 丢位统计：序列内位置 0 天然不可评；其余不应再丢。两者都记进 metrics，便于复核。
    expected = int((seqset.smask.sum(1) - 1).clamp_min(0).sum())
    out.update({
        "n_sequences": n,
        "windows": int(q_win.shape[0]),
        "n_pos0_excluded": int((seqset.smask.sum(1) > 0).sum()),
        "n_missing": int(expected - pred.size),
    })
    # support 数组可能比实际 num_q 短（部分数据集的冻结特征只覆盖有文本的题），
    # 直接按 qid 索引会越界；统一补齐到 max(qid)+1，缺失位置视为 support=0。
    # 注意：补齐必须放在 cold 分支之外，否则 cold_set=None 时下面的 buckets 会越界。
    if support is not None:
        support = np.asarray(support)
        if support.size and support.shape[0] <= int(qid.max()):
            sup_full = np.zeros(int(qid.max()) + 1, dtype=support.dtype)
            sup_full[: support.shape[0]] = support
            support = sup_full
    if cold_set is not None:
        is_cold = np.isin(qid, np.fromiter(cold_set, dtype=np.int64))
        # warm 只算"有训练支持度且非冷题"的位置；support=0 且不在冷题集里的题（test-only）
        # 单独作为 unseen 统计，避免被算进 warm 把热题指标拉低。
        if support is not None:
            is_warm = (~is_cold) & (support[qid] > 0)
        else:
            is_warm = ~is_cold
        out["cold"] = _metrics(pred[is_cold], label[is_cold]) if is_cold.any() else {}
        out["warm"] = _metrics(pred[is_warm], label[is_warm]) if is_warm.any() else {}
        if support is not None:
            is_unseen = (~is_cold) & (support[qid] == 0)
            if is_unseen.any():
                out["unseen"] = _metrics(pred[is_unseen], label[is_unseen])
    if support is not None:
        sup = support[qid]
        out["buckets"] = {}
        for lo, hi in BUCKETS:
            m = (sup >= lo) & (sup <= hi)
            if m.any():
                out["buckets"][f"{lo}-{hi if hi < 10**9 else '+'}"] = _metrics(pred[m], label[m])
    return out


def _metrics(pred: np.ndarray, label: np.ndarray) -> dict:
    if pred.size == 0 or len(set(label.tolist())) < 2:
        return {"auc": float("nan"), "acc": float("nan"), "bacc": float("nan"),
                "nll": float("nan"), "n_interactions": int(pred.size)}
    auc = roc_auc_score(label, pred)
    hard = (pred > 0.5).astype(float)
    acc = float((hard == label).mean())
    pos = label == 1
    neg = ~pos
    # 均衡 ACC（宏平均召回）：正类召回与负类召回的均值；不平衡测试集上比 ACC 稳定。
    # 常数 0.5 预测时 TPR=TNR=0 → bacc=0.5，而 ACC 会退化成正/负例比例。
    tpr = float(hard[pos].mean()) if pos.any() else float("nan")
    # TNR = 负例中被判为负的比例 = 1 - (负例中被判为正的比例)
    tnr = 1.0 - float(hard[neg].mean()) if neg.any() else float("nan")
    bacc = float((tpr + tnr) / 2) if pos.any() and neg.any() else float("nan")
    eps = 1e-7
    p = np.clip(pred, eps, 1 - eps)
    nll = float(-(label * np.log(p) + (1 - label) * np.log(1 - p)).mean())
    return {
        "auc": float(auc),
        "acc": acc,
        "bacc": bacc,
        "nll": nll,
        "n_interactions": int(pred.size),
        "n_positive": int(pos.sum()),
    }
