"""模型工厂：统一 batch 接口。

约定（已验证）：
  模型输入完整 question/response 序列（长度 S，pad 位置 clamp 到 0），
  输出 preds[t] 表示"看到 q_0..q_t 与 r_0..r_{t-1} 后，预测第 t 步作答正确"的概率，
  因此评测/训练用 preds[:, 1:] 对齐 r[:, 1:]。
"""

from __future__ import annotations

import torch
from torch import nn

# pyKT 中部分模型只支持 concept-level（cseqs），question-level 通过把 qid 当 concept 用。


def build_model(name: str, num_q: int, num_c: int, emb_size: int = 256, dropout: float = 0.1,
                train_set=None, **_):
    name = name.lower()
    if name == "akt":
        from pykt.models.akt import AKT

        return AKT(
            n_question=num_q,
            n_pid=0,
            d_model=emb_size,
            n_blocks=4,
            dropout=dropout,
            d_ff=1024,
            kq_same=1,
            final_fc_dim=512,
            num_attn_heads=8,
        )
    if name == "akt_c":
        from pykt.models.akt import AKT

        return AKT(
            n_question=num_c,
            n_pid=num_q,
            d_model=emb_size,
            n_blocks=4,
            dropout=dropout,
            d_ff=1024,
            kq_same=1,
            final_fc_dim=512,
            num_attn_heads=8,
        )
    if name == "dkt":
        from pykt.models.dkt import DKT

        # pyKT DKT 输出的是 [B,S,num_q] 的概念分布；用"下一步题目 id"gather 出标量概率。
        class DKTNextItem(nn.Module):
            def __init__(self):
                super().__init__()
                self.core = DKT(num_q, emb_size, dropout)

            def forward(self, q, r):
                y = self.core(q, r)  # y[t] = P(第 t+1 步作答 | 第 t 步及之前), 在每个题目上
                nxt = torch.zeros_like(q)
                nxt[:, :-1] = q[:, 1:]
                p = y.gather(2, nxt.unsqueeze(-1)).squeeze(-1)  # p[t] = P(r[t+1]=1)
                out = torch.zeros_like(p)
                out[:, 1:] = p[:, :-1]  # 对齐 harness：preds[t] = P(r[t]=1)
                return out

        return DKTNextItem()
    if name == "saint":
        from pykt.models.saint import SAINT

        # SAINT 需要 (question, concept, response)；解码器输入 [start]+r，输出长 S+1，res[t]=P(r[t])。
        class SAINTAdapter(nn.Module):
            needs_cat = True

            def __init__(self):
                super().__init__()
                self.core = SAINT(num_q, num_c, 200, emb_size, num_attn_heads=8,
                                  dropout=dropout, n_blocks=1, emb_type="qid")

            def forward(self, q, r, c):
                # 解码器输入 [start]+r，故只喂 r[:, :-1]，输出长度 S，out[t]=P(r[t])
                return self.core(q, c, r[:, :-1])

        return SAINTAdapter()

    if name == "dkvmn":
        from pykt.models.dkvmn import DKVMN

        return DKVMN(num_q, 64, 20, dropout)
    if name == "hdhkt":
        from harness.hdhkt import HDHKTHarness
        from harness.monf import load_qkc

        q2kc, _ = load_qkc()
        return HDHKTHarness(num_q, num_c, train_set, q2kc, emb_size=emb_size, dropout=dropout)
    if name == "qdkt":
        raise NotImplementedError("qDKT 的 pyKT 实现要求 data['qshft'] 等内部字段，暂未接入；用 dkt 代替")
    raise ValueError(f"unknown model {name}")


def forward_logits(model, batch: dict, device: str) -> torch.Tensor:
    """返回 [B, S] 的逐位置正确概率（位置 t 用 q_<=t, r_<t）。"""
    q = batch["qseqs"].to(device).clamp_min(0)
    r = batch["rseqs"].to(device)
    r_in = r.clamp_min(0)
    if getattr(model, "needs_mask", False):
        out = model(q, r_in, batch["smask"].to(device))
    elif getattr(model, "needs_cat", False):
        out = model(q, r_in, batch["cseqs"].to(device).clamp_min(0))
    else:
        out = model(q, r_in)
    pred = out[0] if isinstance(out, tuple) else out
    return pred


def masked_bce_loss(pred: torch.Tensor, batch: dict, device: str) -> tuple[torch.Tensor, int]:
    """pred[t] 对齐 r[t]；只统计 t>=1 且 r[t-1], r[t] 均有效的位置。"""
    r = batch["rseqs"].to(device)
    sm = batch["smask"].to(device)
    y = pred[:, 1:]
    t = r[:, 1:].float()
    mask = sm[:, 1:] & sm[:, :-1] & (r[:, 1:] != -1)
    y = y[mask]
    t = t[mask]
    return nn.functional.binary_cross_entropy(y, t), int(mask.sum())


def collect_predictions_q(model, seqset, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """同 collect_predictions，但额外返回每个有效位置的题目 id（用于模拟冷验证子集）。"""
    preds, labels, qids = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in seqset.batches(batch_size):
            pred = forward_logits(model, batch, device)
            r = batch["rseqs"]
            sm = batch["smask"]
            q = batch["qseqs"]
            mask = sm[:, 1:] & sm[:, :-1] & (r[:, 1:] != -1)
            preds.append(pred[:, 1:][mask].float().cpu())
            labels.append(r[:, 1:][mask].float().cpu())
            qids.append(q[:, 1:][mask].cpu())
    return torch.cat(preds), torch.cat(labels), torch.cat(qids)


def collect_predictions(model, seqset, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """一次前向遍历，返回展平后的 (pred, label)，只保留有效位置。"""
    preds, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in seqset.batches(batch_size):
            pred = forward_logits(model, batch, device)
            r = batch["rseqs"]
            sm = batch["smask"]
            mask = sm[:, 1:] & sm[:, :-1] & (r[:, 1:] != -1)
            preds.append(pred[:, 1:][mask].float().cpu())
            labels.append(r[:, 1:][mask].float().cpu())
    return torch.cat(preds), torch.cat(labels)
