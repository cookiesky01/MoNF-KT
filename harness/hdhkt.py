"""HDHKT 适配器：把本仓 model/HDHKT 下的官方实现接进 harness 的统一 batch 接口。

官方代码：model/HDHKT/HDHKT_model.py（HeteroGNN(HGTConv) + 难度加权超图 HGNNConv +
MoE 融合 + LSTM + HistoryRecap + GeneralInteraction）。

适配要点
1. XES3G5M 没有 assignment（作业）/ template（模板）字段，因此这两类节点被退化成
   各 1 个节点 + 自环，并用 flag 在文档里说明（不改变模型结构，只是元数据缺失）。
2. 官方 forward 的 logits[t] 预测的是 r[t+1]（position t 的下一题），
   而 harness 约定 preds[t] 预测 r[t]，所以这里做一次右移对齐。
3. 难度加权超图：每个叶子 KC 内的题目按"训练集错误率"（少样本向 0.5 收缩，
   同官方 utils/net_data.py）排序切 3 段，每段一条超边，权重 = 段内平均难度。
   与官方超参的差异（已在论文附录注明）：官方用 k-means 且 num_difficulty_clusters
   默认 5、hidden_dim 默认 250；本适配器用等分三段、hidden_dim = 256（与其它骨干
   一致）、epoch/patience = 40/10（与其它基线一致）。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


def _question_stats(seqset) -> tuple[np.ndarray, np.ndarray]:
    """统计训练集每道题出现次数与答对次数（pad=-1 忽略）。"""
    r = seqset.rseqs.numpy()
    q = seqset.qseqs.numpy()
    valid = (r != -1) & (q >= 0)
    nq = int(q.max()) + 1
    counts = np.bincount(q[valid], minlength=nq)
    correct = np.bincount(q[valid], weights=(r[valid] == 1).astype(np.float64), minlength=nq)
    return counts.astype(np.int64), correct


def _difficulty(seqset, num_q: int) -> np.ndarray:
    """每道题的训练错误率，按题目 id 对齐（未出现的题用 0.5）。

    注意：counts/correct 是按 id 索引的数组，seen 是其中的布尔掩码；必须用
    diff[seen] = ... 写回，若先把正确率压成紧凑数组再写 diff[:n_seen]，从第一个
    未出现的 id 起所有难度都会错位（HDHKT 的难度加权超图会因此整片错乱）。
    """
    counts, correct = _question_stats(seqset)
    n = len(counts)  # = 训练集里最大题号 + 1，可能小于 num_q（不同折的最大题号不同）
    seen = counts > 0
    err = np.zeros(n, dtype=np.float32)
    err[seen] = 1.0 - correct[seen] / np.maximum(counts[seen], 1)
    # 与官方 utils/net_data.py::calculate_question_difficulty 一致：少样本题向 0.5 收缩
    # （confidence = min(count/10, 1)），否则 count=1 的题会被当成 0/1 的极端难度。
    conf = np.zeros(n, dtype=np.float32)
    conf[seen] = np.minimum(counts[seen] / 10.0, 1.0)
    diff_seen = err * conf + 0.5 * (1.0 - conf)
    diff = np.full(num_q, 0.5, dtype=np.float32)
    m = int(min(n, num_q))
    diff[:m] = diff_seen[:m].astype(np.float32)
    return diff


class HDHKTHarness(nn.Module):
    """把官方 HDHKT 包成 harness 可用的 (q, r, mask) -> preds 接口。"""

    needs_mask = True

    def __init__(
        self,
        num_q: int,
        num_c: int,
        train_set,
        q2kc: torch.Tensor,
        emb_size: int = 256,
        dropout: float = 0.1,
        num_difficulty_clusters: int = 3,
        n_hop: int = 4,
        heads: int = 1,
        history_neighbour: int = 5,
        att_bound: float = 0.1,
    ) -> None:
        super().__init__()
        from dhg import Hypergraph
        from torch_geometric.data import HeteroData

        from model.HDHKT.HDHKT_model import HDHKT

        q2kc_np = q2kc.numpy()
        n_kc = int(num_c)
        diff = _difficulty(train_set, num_q)

        # ---- 题目-技能关联矩阵 [Q, K+1]（最后一列是"无 KC"占位）----
        qsm = np.zeros((num_q, n_kc + 1), dtype=np.float32)
        for qi in range(min(num_q, q2kc_np.shape[0])):
            for k in q2kc_np[qi]:
                if k >= 0:
                    qsm[qi, int(k)] = 1.0
        self.question_skill_matrix = torch.from_numpy(qsm)

        # ---- 异构图：question <-> skill，assignment/template 退化为自环 ----
        rows, cols = np.nonzero(qsm)
        graph = HeteroData()
        graph["question"].num_nodes = num_q
        graph["skill"].num_nodes = n_kc + 1
        graph["assignment"].num_nodes = 1
        graph["template"].num_nodes = 1
        for ntype, ncount in (
            ("question", num_q),
            ("skill", n_kc + 1),
            ("assignment", 1),
            ("template", 1),
        ):
            graph[ntype].x = torch.arange(ncount).view(-1, 1).float()
        q_idx = torch.from_numpy(rows).long()
        s_idx = torch.from_numpy(cols).long()
        graph["question", "has", "skill"].edge_index = torch.stack([q_idx, s_idx])
        graph["skill", "rev_has", "question"].edge_index = torch.stack([s_idx, q_idx])
        loop = torch.zeros(2, 1, dtype=torch.long)
        graph["assignment", "self", "assignment"].edge_index = loop
        graph["template", "self", "template"].edge_index = loop
        self.hetero_graph = graph

        # ---- 难度加权超图：每个 KC 内的题目按难度切段成超边 ----
        e_list, e_weight = [], []
        for k in range(n_kc):
            items = np.nonzero(qsm[:, k])[0]
            if len(items) == 0:
                continue
            order = items[np.argsort(diff[items], kind="stable")]
            n_cluster = min(num_difficulty_clusters, len(order))
            for chunk in np.array_split(order, n_cluster):
                if len(chunk) == 0:
                    continue
                e_list.append(chunk.tolist())
                e_weight.append(float(np.clip(diff[chunk].mean(), 0.05, 0.99)))
        self.hypergraph = Hypergraph(num_v=num_q, e_list=e_list, e_weight=e_weight)

        # ---- 官方模型 ----
        args = SimpleNamespace(
            hidden_dim=emb_size,
            lstm_layers=1,
            dropout=dropout,
            n_hop=n_hop,
            heads=heads,
            history_neighbour=history_neighbour,
            att_bound=att_bound,
        )
        metadata = {
            "num_questions": num_q,
            "num_skills": n_kc + 1,
            "num_assignments": 1,
            "num_templates": 1,
        }
        self.core = HDHKT(args, metadata, graph.metadata())

    def to(self, *args, **kwargs):
        """把图结构/关联矩阵一起搬到目标设备（dhg.Hypergraph 与 HeteroData 不是 nn 模块）。"""
        out = super().to(*args, **kwargs)
        dev = next(self.parameters()).device
        self.hetero_graph = self.hetero_graph.to(dev)
        self.hypergraph = self.hypergraph.to(dev)
        self.question_skill_matrix = self.question_skill_matrix.to(dev)
        return out

    def forward(self, q: torch.Tensor, r: torch.Tensor, smask: torch.Tensor) -> torch.Tensor:
        """q/r/smask: [B, S]；返回 preds[t] = P(r[t]=1 | history < t)，与 harness 约定一致。"""
        logits = self.core(q, r, smask, self.hetero_graph, self.hypergraph, self.question_skill_matrix)
        # 官方：logits[t] 预测 r[t+1] -> 右移一位得到 harness 约定
        out = torch.zeros_like(logits)
        out[:, 1:] = logits[:, :-1]
        return torch.sigmoid(out)  # 官方 forward 输出 raw logits，harness 用 BCE 需要概率
