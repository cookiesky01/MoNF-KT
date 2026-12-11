"""Aggregate multi-fold runs by configuration and write a markdown table.

Usage: python scripts/report.py [--runs-dir runs/harness] [--out docs/results.md]
Runs are grouped by directory name with the trailing "_f<digit>" suffix removed.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import re

ROOT = Path(__file__).resolve().parents[1]


def load_runs(runs_dir: Path):
    groups: dict[str, dict[int, dict]] = {}
    for p in sorted(runs_dir.glob("*/metrics.json")):
        if p.parent.name.startswith("fix_"):
            continue  # 重训副本，下面按同名规则择优读取
        fixed = p.parent.parent / ("fix_" + p.parent.name) / "metrics.json"
        if fixed.exists():
            p = fixed
        m = json.loads(p.read_text())
        name = p.parent.name[4:] if p.parent.name.startswith("fix_") else p.parent.name
        # `_f\d+` 只剥"折号"后缀（fold 必须紧跟最后一个 _fN），数据比例后缀 _f25/_f50 保留，
        # 否则 akt_que_f0_cold_f25 与 _f50 会折叠成同一行、互相覆盖。
        mm = re.match(r"^(?P<base>.+?)_f(?P<fold>\d+)(?P<rest>_cold)?(?P<ns>_noscale)?$", name)
        if not mm:
            cfg, fold = name, int(m["fold"])
        else:
            fold = int(mm.group("fold"))
            if fold != int(m["fold"]):  # 不是折号后缀（如 _f25 数据比例）→ 保留原名
                cfg = name
            else:
                cfg = mm.group("base") + (mm.group("rest") or "") + (mm.group("ns") or "")
        # 与 paper_tables.py 相同的别名：适配器 run 用 monf_head_dkt/monf_saint 前缀
        cfg = {"monf_head_dkt_cold": "dkt_head_cold", "monf_saint_cold": "saint_monf_cold",
               "monf_head_dkt": "dkt_head", "monf_saint": "saint_monf"}.get(cfg, cfg)
        groups.setdefault(cfg, {})[fold] = m
    return groups


def agg(vals):
    vals = [v for v in vals if v is not None and v == v]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{st.mean(vals):.4f} ± {st.stdev(vals):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs" / "harness"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "results.md"))
    args = ap.parse_args()

    groups = load_runs(Path(args.runs_dir))
    rows = []
    for cfg, folds in sorted(groups.items()):
        ms = list(folds.values())
        cold_proto = any(m.get("cold_protocol") for m in ms)
        rows.append({
            "config": cfg,
            "folds": len(ms),
            "protocol": "C1 cold" if cold_proto else "P0 warm",
            "test_auc": agg([m.get("test_auc") for m in ms]),
            "acc": agg([m.get("test_acc") for m in ms]),
            "cold_acc": agg([(m.get("test_cold") or {}).get("acc") for m in ms]),
            "cold_bacc": agg([(m.get("test_cold") or {}).get("bacc") for m in ms]),
            "cold_nll": agg([(m.get("test_cold") or {}).get("nll") for m in ms]),
            "cold_auc": agg([(m.get("test_cold") or {}).get("auc") for m in ms]),
            "warm_auc": agg([(m.get("test_warm") or {}).get("auc") for m in ms]),
            "params": f"{ms[0].get('params_m', 0):.2f}M",
        })

    lines = ["| config | protocol | folds | test AUC | ACC | cold AUC | cold ACC | cold bACC | cold NLL | warm AUC | params |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['protocol']} | {r['folds']} | {r['test_auc']} | {r['acc']} "
                     f"| {r['cold_auc']} | {r['cold_acc']} | {r['cold_bacc']} | {r['cold_nll']} "
                     f"| {r['warm_auc']} | {r['params']} |")
    # Per-support-bucket table
    blines = ["", "| config | 0 | 1-4 | 5-19 | 20-99 | 100-499 | 500+ |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for cfg, folds in sorted(groups.items()):
        ms = list(folds.values())
        if not any(m.get("test_buckets") for m in ms):
            continue
        cells = []
        keys = ["0-0", "1-4", "5-19", "20-99", "100-499", "500-+"]
        for k in keys:
            cells.append(agg([(m.get("test_buckets") or {}).get(k, {}).get("auc") for m in ms]))
        blines.append(f"| {cfg} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n" + ("\n".join(blines) + "\n" if len(blines) > 2 else "")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
