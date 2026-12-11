"""Latency/parameter overhead of the MoNF layer (no training).

Builds each backbone with and without the layer, runs a dummy forward on GPU,
and reports parameters (M) and ms per batch at batch 1 and 128. The kNN forecast
is materialised per item before inference, so this measures the added forward
cost only, not retrieval.

Usage: python scripts/latency.py [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from harness.data import DATA_ROOT
from harness.models import build_model, forward_logits
from harness.monf import build_akt_content, build_dkt_content, build_saint_content

_STATS = json.loads((DATA_ROOT / "stats.json").read_text())
# Use the counts of the dataset actually trained on: XES3G5M has 7,652 questions
# and 865 *leaf* KCs.  Hard-coding 1,175 previously inflated SAINT by 310x256
# parameters (3.37M vs the 3.29M in metrics.json) and made Table 14/15 disagree.
NQ = int(_STATS["questions"])
NC = int(_STATS["kc_leaves"])
L = 200
OUT = Path(__file__).resolve().parents[1] / "docs" / "refs" / "latency.json"


def n_params(m) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


def bench(m, batch: int, iters: int = 40, warmup: int = 10, device: str = "cuda") -> float:
    m.eval()
    q = torch.randint(0, NQ, (batch, L), device=device)
    r = torch.randint(0, 2, (batch, L), device=device)
    c = torch.randint(0, NC, (batch, L), device=device)
    smask = torch.ones(batch, L, dtype=torch.bool, device=device)
    b = {"qseqs": q, "rseqs": r, "cseqs": c, "smask": smask}
    with torch.no_grad():
        for _ in range(warmup):
            forward_logits(m, b, device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
            t0.record()
            for _ in range(iters):
                forward_logits(m, b, device)
            t1.record()
            torch.cuda.synchronize()
            return t0.elapsed_time(t1) / iters
        import time
        t0 = time.perf_counter()
        for _ in range(iters):
            forward_logits(m, b, device)
        return (time.perf_counter() - t0) * 1e3 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    torch.manual_seed(42)
    builders = {
        "AKT-ID": lambda: build_model("akt", NQ, NC, 256, 0.1),
        "AKT+MoNF": lambda: build_akt_content(NQ, 256, 0.1, None),
        "DKT-ID": lambda: build_model("dkt", NQ, NC, 256, 0.1),
        "DKT+M6": lambda: build_dkt_content(NQ, 256, 0.1, None, head_site=True),
        "SAINT-ID": lambda: build_model("saint", NQ, NC, 256, 0.1),
        "SAINT+MoNF": lambda: build_saint_content(NQ, NC, 256, 0.1, None),
    }
    rows = []
    for name, fn in builders.items():
        m = fn().to(args.device)
        row = {"model": name, "params_m": round(n_params(m), 2)}
        for b in (1, 128):
            vals = [bench(m, b, device=args.device) for _ in range(3)]
            row[f"ms_b{b}"] = round(statistics.median(vals), 2)
        rows.append(row)
        print(row, flush=True)
        del m
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
