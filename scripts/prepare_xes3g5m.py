"""Convert the raw XES3G5M csv files into parquet + build dataset statistics.

The raw tarball is downloaded by scripts/fetch_xes3g5m.sh.
Run from the repository root:

    python scripts/prepare_xes3g5m.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MNF_DATA_ROOT", str(ROOT / "data" / "xes3g5m")))
OUT = DATA / "parquet"


def _split_seq(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .str.split(",")
        .list.eval(pl.element().cast(pl.Int64, strict=False))
        .alias(col)
    )


def load_sequences(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, infer_schema_length=10000)
    int_cols = [c for c in ("questions", "concepts", "responses", "timestamps", "selectmasks", "is_repeat", "cidxs", "qidxs", "rest", "orirow") if c in df.columns]
    for c in int_cols:
        df = df.with_columns(_split_seq(c))
    if "uid" in df.columns:
        df = df.with_columns(pl.col("uid").cast(pl.Int64))
    if "fold" in df.columns:
        df = df.with_columns(pl.col("fold").cast(pl.Int64))
    return df


def support_from_sequences(df: pl.DataFrame, mask_col: str | None = "selectmasks") -> dict[int, int]:
    """Number of scored interactions per question id."""
    support: dict[int, int] = {}
    for row in df.iter_rows(named=True):
        qs = row["questions"]
        ms = row.get(mask_col) if mask_col else None
        if ms is None:
            for q in qs:
                support[q] = support.get(q, 0) + 1
        else:
            for q, m in zip(qs, ms):
                if m != -1:
                    support[q] = support.get(q, 0) + 1
    return support


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "train_valid_kc": DATA / "kc_level" / "train_valid_sequences.csv",
        "test_kc": DATA / "kc_level" / "test.csv",
        "train_valid_que": DATA / "question_level" / "train_valid_sequences_quelevel.csv",
        "test_que": DATA / "question_level" / "test_quelevel.csv",
    }
    frames = {}
    for name, path in files.items():
        df = load_sequences(path)
        df.write_parquet(OUT / f"{name}.parquet", compression="zstd")
        frames[name] = df
        print(f"{name}: {df.shape} -> {(OUT / (name + '.parquet')).stat().st_size / 2**20:.1f} MB")

    train = frames["train_valid_kc"]
    test = frames["test_kc"]
    support = support_from_sequences(train)
    test_support = support_from_sequences(test, mask_col=None)

    meta = json.loads((DATA / "metadata" / "questions.json").read_text())
    kc_map = json.loads((DATA / "metadata" / "kc_routes_map.json").read_text())
    images = sorted((DATA / "metadata" / "images").glob("*.png"))
    img_qids = {int(p.name.split("-image_")[0].removeprefix("question_")) for p in images if p.name.startswith("question_")}

    n_kc_route = [len(v["kc_routes"]) for v in meta.values()]
    type_counts: dict[str, int] = {}
    for v in meta.values():
        type_counts[v["type"]] = type_counts.get(v["type"], 0) + 1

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

    buckets: dict[str, int] = {}
    for qid in range(len(meta)):
        buckets[bucket(support.get(qid, 0))] = buckets.get(bucket(support.get(qid, 0)), 0) + 1

    # stratified 20% cold-question candidate split (seed 42)
    import random

    rng = random.Random(42)
    by_bucket: dict[str, list[int]] = {}
    for qid in range(len(meta)):
        by_bucket.setdefault(bucket(support.get(qid, 0)), []).append(qid)
    cold: list[int] = []
    for b, qids in by_bucket.items():
        rng.shuffle(qids)
        cold.extend(qids[: max(1, round(0.2 * len(qids)))])
    cold_set = set(cold)
    cold_test_inter = sum(1 for r in test.iter_rows(named=True) for q in r["questions"] if q in cold_set)
    # scored positions exclude the first question of every sequence (never predicted)
    cold_test_scored = sum(1 for r in test.iter_rows(named=True) for q in r["questions"][1:] if q in cold_set)

    stats = {
        "questions": len(meta),
        "kc_leaves": len(set(kc_map.values())),
        "kc_routes": {
            "one": sum(1 for x in n_kc_route if x == 1),
            "two": sum(1 for x in n_kc_route if x == 2),
            "three_plus": sum(1 for x in n_kc_route if x >= 3),
        },
        "question_types": type_counts,
        "images": {"files": len(images), "questions_with_image": len(img_qids)},
        "train_valid_kc_rows": train.height,
        "train_valid_que_rows": frames["train_valid_que"].height,
        "train_valid_interactions": sum(support.values()),
        "test_rows": test.height,
        "test_interactions": sum(test_support.values()),
        "question_support_buckets": buckets,
        "questions_with_any_support": sum(1 for v in support.values() if v > 0),
        "cold_candidate_20pct_seed42": {
            "n_questions": len(cold_set),
            "n_test_interactions_incl_seq_start": cold_test_inter,
            "n_test_interactions_scored": cold_test_scored,
            "share_of_test": round(cold_test_scored / sum(test_support.values()), 4),
        },
    }
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
