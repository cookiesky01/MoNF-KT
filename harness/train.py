"""XES3G5M 轻量训练/评测 harness（Phase 0/1 用）。

用法示例（fold 0 = valid fold 0，train 用其余 4 折）：
  python -m harness.train --model akt --level que --fold 0 \
      --epochs 30 --batch 128 --lr 1e-3 --out runs/harness/akt_que_f0

产物：<out>/metrics.json、<out>/best.pt、<out>/train.log
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from harness.data import DATA_ROOT, MAX_SEQ_LEN, load_split
from harness.cold import apply_cold, ensure_cold_split
from harness.eval import windowed_test_metrics
from harness.models import (build_model, collect_predictions, collect_predictions_q,
                            forward_logits, masked_bce_loss)

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    return build_parser().parse_args()


def n_interactions(seqset) -> int:
    """与训练/评测 mask 同口径的可评交互数（位置 >=1 且相邻两位有效）。"""
    return int(((seqset.smask[:, 1:] & seqset.smask[:, :-1]) & (seqset.rseqs[:, 1:] != -1)).sum())


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="akt")
    p.add_argument("--level", default="que", choices=["que", "kc"])
    p.add_argument("--fold", type=int, default=0, help="验证折；训练用其余 4 折")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--valid_batch", type=int, default=0, help="0 = 2*batch")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--emb_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--train_frac", type=float, default=1.0, help="用多少训练序列（数据效率曲线）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None)
    p.add_argument("--cold_kc", action="store_true", help="用 C2 概念冷启动协议（抽 15%% 叶子 KC 的所有题当冷题）")
    p.add_argument("--eval_only", action="store_true", help="跳过训练，加载 <out>/best.pt 直接评测（用于训练成功但评测 OOM 的情况）")
    p.add_argument("--limit", type=int, default=0, help="调试用：只取前 N 条序列")
    p.add_argument("--tag", default="")
    p.add_argument("--cold", action="store_true", help="C1 题目冷启动协议：训练序列删除冷题交互")
    p.add_argument("--cold_frac", type=float, default=0.2, help="C1 冷题占比（默认 0.2；用于 10/30/50%% 扫描）")
    p.add_argument("--sim_cold_frac", type=float, default=0.0, help="模拟冷验证：从 warm 题中留出该比例，只从 train 删除、保留在 valid 上选模")
    p.add_argument("--sim_cold_seed", type=int, default=42)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam", help="优化器（默认 adam；sgd 用于机制对照）")
    p.add_argument("--log_cold_norm", action="store_true", help="逐 epoch 记录 DKT 输出层冷/热题行范数（机制分析）")
    p.add_argument("--no_kc", action="store_true", help="MoNF 不使用题目 KC 先验")
    p.add_argument("--metric", action="store_true", help="学习型低秩度量替代固定余弦邻居权重（v3）")
    p.add_argument("--metric_rank", type=int, default=64, help="学习型度量的低秩维度")
    p.add_argument("--metric_w", type=float, default=0.1, help="KC 弱监督对比损失权重")
    p.add_argument("--aux_w", type=float, default=0.0, help="预测分支的蒸馏辅助损失权重（MSE 回归 ID 表征）")
    p.add_argument("--no_scale", action="store_true", help="消融：关闭内容分支到 ID 范数的尺度对齐")
    p.add_argument("--item_drop", type=float, default=0.1, help="MoNF 训练时的 item dropout 概率")
    p.add_argument("--s0", type=float, default=50.0, help="MoNF 门控的支撑度转折点（M4）")
    p.add_argument("--gate_T", type=float, default=0.5, help="MoNF 门控温度（M4）")
    p.add_argument("--feats", default=None, help="MoNF 内容特征 npz（默认温启动 content.npz，冷协议 content_warm.npz）")
    p.add_argument("--content_head", action="store_true", help="M6：输出侧（按题索引输出头）也换成内容预测行，如 DKT 的 out_layer（默认关）")
    p.add_argument("--no_input_content", action="store_true", help="反向消融：输入站点保持纯 ID（冷题行不内容化），只内容化输出站点")
    p.add_argument("--qkc_path", default=None, help="覆盖题目→KC 映射（KC 噪声实验用）")
    p.add_argument("--forecast", default="none", choices=["none", "shrink", "knn", "fuse", "kcmean", "zonly"], help="MoNF 冷题表征预测方式")
    p.add_argument("--shuffle_labels", action="store_true", help="健全性检查：打乱训练/验证标签（测试集不动），预期冷题 AUC≈0.5")
    p.add_argument("--keep_valid_cold", action="store_true",
                   help="复现旧口径：valid 保留冷题交互参与早停选模（默认删掉，与 protocol 的 "
                        "'cold set is never used for early stopping' 一致）")
    return p


def evaluate_auc_sim(model, seqset, batch_size, device, sim_set: set[int]) -> tuple[float, float, float]:
    pred, label, qid = collect_predictions_q(model, seqset, batch_size, device)
    if label.numel() == 0 or len(torch.unique(label)) < 2:
        return float("nan"), 0.0, float("nan")
    auc = roc_auc_score(label.numpy(), pred.numpy())
    acc = float(((pred > 0.5).float() == label).float().mean())
    sim_auc = float("nan")
    if sim_set:
        m = torch.isin(qid, torch.tensor(sorted(sim_set), dtype=torch.long))
        if int(m.sum()) > 10 and len(torch.unique(label[m])) == 2:
            sim_auc = roc_auc_score(label[m].numpy(), pred[m].numpy())
    return auc, acc, sim_auc


def evaluate_auc(model, seqset, batch_size, device) -> tuple[float, float]:
    pred, label = collect_predictions(model, seqset, batch_size, device)
    if label.numel() == 0 or len(torch.unique(label)) < 2:
        return float("nan"), 0.0
    auc = roc_auc_score(label.numpy(), pred.numpy())
    acc = float(((pred > 0.5).float() == label).float().mean())
    return auc, acc


def main():
    args = parse_args()
    # eval_only 用 <out>/args.json 恢复当初的训练参数（否则 --model 默认 akt 会加载错结构）
    if args.eval_only and args.out:
        _ap = Path(args.out) / "args.json"
        if _ap.exists():
            _stored = json.loads(_ap.read_text())
            # 旧 run 的 args.json 缺少后来新增的键（cold_frac/s0/gate_T/optimizer/...），
            # 直接 Namespace(**_stored) 会 AttributeError；用当前代码的默认值补齐。
            _defaults = vars(build_parser().parse_args([]))
            _merged = {**_defaults, **_stored}
            _merged.update({"eval_only": True, "out": args.out, "device": args.device,
                            "batch": args.batch, "limit": args.limit})
            print(f"[eval_only] 恢复 {_ap} 的运行参数（缺失键用默认值补齐）")
            args = argparse.Namespace(**_merged)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)

    train_folds = [f for f in range(5) if f != args.fold]
    t0 = time.time()
    train = load_split(args.level, train_folds, "train")
    valid = load_split(args.level, [args.fold], "train")
    test = load_split(args.level, None, "test", pad_len=MAX_SEQ_LEN)
    if args.limit:
        train.qseqs, train.cseqs, train.rseqs, train.smask = (
            train.qseqs[: args.limit], train.cseqs[: args.limit], train.rseqs[: args.limit], train.smask[: args.limit]
        )
        valid.qseqs, valid.cseqs, valid.rseqs, valid.smask = (
            valid.qseqs[: args.limit], valid.cseqs[: args.limit], valid.rseqs[: args.limit], valid.smask[: args.limit]
        )
    print(f"[data] train={train.n} valid={valid.n} test={test.n} load={time.time()-t0:.1f}s", flush=True)

    out = Path(args.out or f"runs/harness/{args.model}_{args.level}_f{args.fold}{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    _append = log_path.exists() and log_path.stat().st_size > 0
    log = open(log_path, "a")

    def note(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    if _append:
        note(f"\n=== [resume] {time.strftime('%Y-%m-%d %H:%M:%S')} 追加运行，参数见 args.json ===")

    cold_set = None
    if args.cold:
        from harness.cold import ensure_cold_kc_split, ensure_cold_split_frac
        if args.cold_kc:
            meta = ensure_cold_kc_split()
        elif abs(args.cold_frac - 0.2) > 1e-9:
            meta = ensure_cold_split_frac(args.cold_frac)
        else:
            meta = ensure_cold_split()
        cold_set = set(meta["questions"])
        n_before = n_interactions(train)
        train = apply_cold(train, cold_set)
        n_after = n_interactions(train)
        tag = "C2(concept)" if args.cold_kc else "C1(question)"
        note(f"[cold] {tag} questions={len(cold_set)} train interactions {n_before} -> {n_after}")
        if args.keep_valid_cold:
            note("[warn] --keep_valid_cold: 冷题将留在 valid 中参与早停选择（旧口径，会泄漏）；"
                 "已发布结果均未使用该开关")
        if not args.keep_valid_cold:
            # 与 protocol 一致：冷题交互不能出现在 valid 里，否则 best_epoch 是用被删掉的
            # 那部分（含冷题）选出来的，等于用冷题做早停（旧实现就是这样，S3）。
            v_before = n_interactions(valid)
            valid = apply_cold(valid, cold_set)
            note(f"[cold] valid interactions {v_before} -> {n_interactions(valid)} "
                 f"(cold questions excluded from early stopping; "
                 f"pass --keep_valid_cold to reproduce the old protocol)")

    sim_set: set[int] = set()
    if args.sim_cold_frac > 0 and args.cold:
        # 关键：sim_set 必须在 eval_only 下也能确定性地重建出来 —— 它决定
        # (a) valid 选模口径、(b) 被留出的暖题要从邻居池里剔除（rebuild_pool）。
        # 旧实现把这一步挡在 `not args.eval_only` 里，导致 --eval_only 复评时
        # nb_idx 里又出现 sim 题、gate 不对，复评口径与训练口径不一致。
        from harness.monf import FEATS_COLD, load_features
        feat_path = Path(args.feats) if args.feats else FEATS_COLD
        sup = load_features(feat_path)["support"]
        cand = np.array([i for i in np.where(sup > 0)[0].tolist() if i not in cold_set], dtype=np.int64)
        rng_sim = np.random.default_rng(args.sim_cold_seed)
        n_sim = max(1, int(round(args.sim_cold_frac * len(cand))))
        sim_set = set(int(x) for x in rng_sim.choice(cand, size=n_sim, replace=False))
        if not args.eval_only:
            train = apply_cold(train, sim_set)
            n_valid_sim = int(np.isin(valid.qseqs.numpy(), np.fromiter(sim_set, dtype=np.int64)).sum())
            note(f"[sim-cold] held out {len(sim_set)} warm questions from train; "
                 f"valid interactions on them={n_valid_sim} (used for model selection only)")
        else:
            note(f"[sim-cold] rebuilt sim_set for --eval_only ({len(sim_set)} questions); "
                 f"neighbour pool excluded, gate/sim selection restored")

    if getattr(args, "shuffle_labels", False):
        g = torch.Generator().manual_seed(args.seed + 7)

        def _permute(ss):
            m = ss.smask & (ss.rseqs != -1)
            vals = ss.rseqs[m]
            ss.rseqs[m] = vals[torch.randperm(vals.numel(), generator=g)]

        _permute(train)
        _permute(valid)
        note("[sanity] train/valid labels shuffled (test untouched)")

    if args.train_frac < 1.0:
        train = train.subsample(args.train_frac, seed=args.seed)
        note(f"[train] subsampled to {train.n} sequences (frac={args.train_frac})")

    # 注意必须把验证折也算进来：fold 2 的验证折里有题目 id 7651，而 train∪test 最大只有 7649，
    # 只按 train∪test 建表会让 embedding 越界（CUDA 上表现为 device-side assert）。
    num_q = int(max(train.qseqs.max(), valid.qseqs.max(), test.qseqs.max())) + 1
    num_c = int(max(train.cseqs.max(), valid.cseqs.max(), test.cseqs.max())) + 1
    if args.forecast != "none" or args.model == "akt_cf":
        from harness.monf import build_akt_content, build_dkt_content, build_saint_content

        from harness.monf import FEATS, FEATS_COLD
        from pathlib import Path as _P

        if args.feats:
            feats_path = _P(args.feats)
        elif args.cold:
            feats_path = FEATS_COLD
        else:
            feats_path = FEATS
        note(f"[feats] {feats_path.name} ({'exists' if feats_path.exists() else 'MISSING'})")
        builder = {"dkt": build_dkt_content, "saint": build_saint_content}.get(
            args.model, build_akt_content)
        note(f"[builder] {builder.__name__}")
        kw = dict(mode=args.forecast, feats_path=feats_path, item_drop=args.item_drop,
                  use_kc=not args.no_kc, aux_w=args.aux_w, metric=args.metric, no_scale=args.no_scale,
                  s0=args.s0, gate_t=args.gate_T,
                  metric_rank=args.metric_rank, metric_w=args.metric_w)
        if args.model == "dkt":
            kw["head_site"] = args.content_head  # M6 只对"按题索引输出头"的骨干有意义
            kw["input_site"] = not args.no_input_content  # 反向消融：只内容化输出侧
        if args.model == "akt" and args.qkc_path:
            kw["qkc_path"] = _P(args.qkc_path)
        if sim_set:
            # 模拟冷启动选模：被留出的 warm 题不能继续当别人的邻居，否则 ê 平均的是
            # 从未拿到梯度的随机行，模拟冷题难度被低估（S4）。
            kw["exclude_pool"] = set(sim_set)
        model_cold = (set(cold_set) | sim_set) if cold_set else set(sim_set)
        if args.model == "saint":
            model = builder(num_q, num_c, args.emb_size, args.dropout, model_cold, **kw).to(args.device)
        else:
            model = builder(num_q, args.emb_size, args.dropout, model_cold, **kw).to(args.device)
    else:
        model = build_model(args.model, num_q, num_c, args.emb_size, args.dropout,
                            train_set=train).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                              weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

    note(f"[model] {args.model} params={n_params/1e6:.2f}M device={args.device} folds={train_folds}->{args.fold}")
    if not args.eval_only:  # eval_only 不覆盖原始运行参数，避免把 args.json 写坏
        (out / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    best_auc, best_epoch, best_state = -1.0, -1, None
    best_sim_auc, best_sim_epoch, best_sim_state = -1.0, -1, None
    if args.eval_only:
        ckpt = out / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"eval_only: {ckpt} not found")
        model.load_state_dict(torch.load(ckpt, map_location=args.device))
        meta = out / "best_meta.json"
        if meta.exists():
            best_epoch = json.loads(meta.read_text()).get("best_epoch", -1)
            best_auc = json.loads(meta.read_text()).get("best_auc", float("nan"))
        note(f"[eval_only] loaded {ckpt} (best_epoch={best_epoch})")
    epoch = 0
    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, steps = 0.0, 0
            t_ep = time.time()
            for batch in train.batches(args.batch, shuffle=True, generator=rng):
                pred = forward_logits(model, batch, args.device)
                loss, n = masked_bce_loss(pred, batch, args.device)
                if args.aux_w > 0 and hasattr(model, "item_emb"):
                    loss = loss + args.aux_w * model.item_emb.aux_loss()
                if args.metric and args.metric_w > 0 and hasattr(model, "item_emb"):
                    loss = loss + args.metric_w * model.item_emb.metric_loss()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.item()
                steps += 1
            sched.step()
            vb = args.valid_batch or args.batch * 2
            if sim_set:
                vauc, vacc, vsim = evaluate_auc_sim(model, valid, vb, args.device, sim_set)
            else:
                vauc, vacc = evaluate_auc(model, valid, vb, args.device)
                vsim = float("nan")
            extra = f" sim_auc {vsim:.4f}" if sim_set else ""
            note(
                f"epoch {epoch:3d} loss {total/max(steps,1):.4f} valid_auc {vauc:.4f} valid_acc {vacc:.4f}{extra} "
                f"lr {opt.param_groups[0]['lr']:.2e} {time.time()-t_ep:.0f}s"
            )
            if vauc > best_auc:
                best_auc, best_epoch = vauc, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, out / "best.pt")
                (out / "best_meta.json").write_text(json.dumps({"best_epoch": epoch, "best_auc": best_auc}))
            elif epoch - best_epoch >= args.patience and not sim_set:
                note(f"[early-stop] no valid improvement for {args.patience} epochs")
                break
            if sim_set and vsim > best_sim_auc:
                best_sim_auc, best_sim_epoch = vsim, epoch
                best_sim_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_sim_state, out / "best_simcold.pt")
                note(f"[sim-best] epoch {epoch} sim_auc {best_sim_auc:.4f}")
            if args.log_cold_norm and args.cold and args.model == "dkt" and args.forecast == "none":
                W = model.core.out_layer.weight.detach()
                cold_ids = torch.tensor(sorted(cold_set), dtype=torch.long, device=W.device)
                warm_mask = torch.ones(W.shape[0], dtype=torch.bool, device=W.device)
                warm_mask[cold_ids] = False
                cn = W[cold_ids].norm(dim=1).mean().item()
                wn = W[warm_mask].norm(dim=1).mean().item()
                note(f"[norm] epoch {epoch:3d} cold_row_norm {cn:.4f} warm_row_norm {wn:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    support = None
    feat_file = Path(args.feats) if args.feats else (
        DATA_ROOT / "features" / ("content_warm.npz" if args.cold else "content.npz")
    )
    if feat_file.exists():
        support = np.load(feat_file)["support"]
    if support is not None:
        # 特征文件可能只覆盖部分题（ASSISTments 的 support 数组比 num_q 短）：桶统计与
        # warm 子集都按 qid 直接索引，长度不够会在 eval 里 IndexError，这里先补齐。
        st = json.loads((DATA_ROOT / "stats.json").read_text())
        nq = int(st.get("num_questions") or st.get("questions") or len(support))
        if len(support) < nq:
            from harness.cold import compute_support
            sup = compute_support("kc")
            full = np.zeros(nq, dtype=np.int64)
            for q, c in sup.items():
                if q < nq:
                    full[q] = c
            note(f"[support] feature support covers {len(support)} < num_q {nq}; "
                 f"recomputed from train_valid_kc.parquet")
            support = full
    if support is not None and cold_set:
        want = {q for q in cold_set if q < len(support)}
        not_zeroed = {q for q in want if support[q] > 0}
        if not_zeroed:
            # 特征文件不是按当前冷题集构建的（10/30/50%% 扫描、C2 等）：support 里没有把这些
            # 题零化，bucket 会把冷题算成热题。用 parquet 现算 support 再显式零化当前冷题集
            # （口径与 content_*.npz 一致：kc 级 train+valid 计数）。
            from harness.cold import compute_support
            sup = compute_support("kc")
            support = np.zeros(max(sup.keys()) + 1, dtype=np.int64)
            for q, c in sup.items():
                support[q] = c
            support[sorted(want)] = 0
            note(f"[support] recomputed from train_valid_kc.parquet: {len(not_zeroed)} cold "
                 f"questions not zeroed in {feat_file.name}")
    try:
        tm = windowed_test_metrics(model, test, min(args.batch, 64), args.device,
                                   cold_set=cold_set, support=support)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        note("[warn] eval OOM, retry with batch 16")
        tm = windowed_test_metrics(model, test, 16, args.device, cold_set=cold_set, support=support)
    test_auc, test_acc = tm["auc"], tm["acc"]
    note(f"[test-window] auc {tm['auc']:.4f} acc {tm['acc']:.4f} nll {tm['nll']:.4f} "
         f"interactions {tm['n_interactions']} windows {tm['windows']}")
    if "cold" in tm:
        note(f"[test-cold]   auc {tm['cold'].get('auc', float('nan')):.4f} n={tm['cold'].get('n_interactions')} "
             f"| warm auc {tm['warm'].get('auc', float('nan')):.4f} n={tm['warm'].get('n_interactions')}")
    if "buckets" in tm:
        note("[test-buckets] " + " | ".join(
            f"{k}: {v['auc']:.4f} (n={v['n_interactions']})" for k, v in tm["buckets"].items()))
    metrics = {
        "model": args.model,
        # 旧实现这里写死 "akt"，MoNF-on-DKT 的 metrics 也标成 akt，容易误读（S9）。
        "method": ("monf" if (args.forecast != "none" or args.model == "akt_cf")
                   else (f"dkt+{args.model}" if getattr(args, "content_head", False)
                         or getattr(args, "no_input_content", False) else args.model)),
        "run_name": out.name,
        "level": args.level,
        "fold": args.fold,
        "train_folds": train_folds,
        "best_epoch": best_epoch,
        "valid_auc": best_auc,
        "test_auc": test_auc,
        "test_acc": test_acc,
        "test_nll": tm["nll"],
        "test_interactions": tm["n_interactions"],
        "test_windows": tm.get("windows"),
        "test_missing": tm.get("n_missing"),
        "test_unseen": tm.get("unseen"),
        "test_cold": tm.get("cold"),
        "test_warm": tm.get("warm"),
        "test_buckets": tm.get("buckets"),
        "cold_protocol": bool(args.cold),
        "forecast": args.forecast,
        "epochs_run": epoch,
        "params_m": round(n_params / 1e6, 3),
        "args": vars(args),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if sim_set and best_sim_state is not None:
        model.load_state_dict(best_sim_state)
        torch.cuda.empty_cache()
        try:
            tm_sim = windowed_test_metrics(model, test, min(args.batch, 64), args.device,
                                           cold_set=cold_set, support=support)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tm_sim = windowed_test_metrics(model, test, 16, args.device, cold_set=cold_set, support=support)
        metrics["sim_select"] = {
            "sim_epoch": best_sim_epoch,
            "sim_valid_auc": best_sim_auc,
            "sim_test_cold_auc": (tm_sim.get("cold") or {}).get("auc"),
            "warm_epoch": best_epoch,
            "warm_test_cold_auc": (tm.get("cold") or {}).get("auc"),
            "n_sim_questions": len(sim_set),
        }
        note(f"[sim-select] warm-epoch {best_epoch} cold {metrics['sim_select']['warm_test_cold_auc']:.4f} | "
             f"sim-epoch {best_sim_epoch} cold {metrics['sim_select']['sim_test_cold_auc']:.4f}")

    if args.eval_only and (out / "metrics.json").exists():
        # eval_only 只是重评：保留原来训练阶段的耗时/轮数，别把报表写坏
        try:
            _old = json.loads((out / "metrics.json").read_text())
            metrics["elapsed_s"] = _old.get("elapsed_s", metrics["elapsed_s"])
            metrics["epochs_run"] = _old.get("epochs_run", metrics["epochs_run"])
        except Exception:
            pass
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    note(f"[done] valid_auc {best_auc:.4f} test_auc {test_auc:.4f} test_acc {test_acc:.4f} -> {out}")
    log.close()


if __name__ == "__main__":
    main()
