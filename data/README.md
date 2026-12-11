# Data

No dataset is shipped with this repository. All reported numbers are produced on
**XES3G5M** (NeurIPS 2023 D&B), downloaded from a public mirror by
`scripts/fetch_xes3g5m.sh` and verified against a SHA-256 checksum.

Everything below is run **from the repository root**.

## Quick start

```bash
bash scripts/fetch_xes3g5m.sh          # ~356 MB tarball -> data/xes3g5m/
python scripts/prepare_xes3g5m.py      # csv -> parquet, stats.json, C1 cold split
python scripts/build_qkc.py            # qkc.npz + C2 cold split

# warm-start (P0) features: the published P0 numbers use the original row scaling
python scripts/build_content_features.py --legacy-block-norm

# C1 cold-start features (cold questions removed from the neighbour pool)
python scripts/build_content_features.py --exclude-cold
```

Set `MNF_DATA_ROOT=/path/to/xes3g5m` to use a tree outside the repository; the
harness and the feature builders all read it. `data/xes3g5m` is the default.

`fetch_xes3g5m.sh` downloads the GitHub-release mirror of the official archive
(SHA-256 `62d145bd995248f78726a0b6ab69612cf418e3118d0fe01bfe6f4c61b5072f73`),
falls back to a GitHub proxy if direct access fails, and skips the multi-GB
`*window_sequences*` files during extraction. Pass `--keep-tar` to keep the
archive.

## What lands here

```
data/xes3g5m/
├── XES3G5M.tar.gz                  # only with --keep-tar
├── kc_level/                       # train_valid_sequences.csv, test.csv
├── question_level/                 # ..._quelevel.csv
├── metadata/                       # questions.json, kc_routes_map.json,
│                                   # embeddings/, images/
├── parquet/
│   ├── train_valid_que.parquet
│   ├── train_valid_kc.parquet
│   ├── test_que.parquet
│   └── test_kc.parquet
├── features/
│   ├── qkc.npz                     # question -> leaf KC ids
│   ├── content.npz                 # warm-start (P0) content features
│   └── content_warm.npz            # C1 features (cold removed from the pool)
├── stats.json
├── cold_split_20pct_seed42.json    # C1: 1,531 cold questions
├── cold_split_{10,30,50}pct_seed42.json  # sweep splits (optional)
└── cold_kc_split_15pct_seed42.json # C2: 74 cold KCs, 1,205 questions
```

Approximate footprint: ~0.7 GB of raw csv/json/image files (plus 0.36 GB if you
keep the tarball), 60 MB of parquet, and ~43 MB per content-feature file.

## Dataset facts

| item | value |
|---|---|
| questions | 7,652 |
| leaf KCs (used by MoNF-KT) | 865 |
| KC routes per question | 5,543 one / 1,780 two / 329 three or more |
| train/valid que-level rows | 30,965 |
| train/valid interactions | 5,139,044 |
| test sequences | 3,613 |
| test interactions, KC-level | 1,274,309 |
| scored test interactions, que-level | 1,099,197 |
| questions with training support | 7,618 |
| C1 cold questions | 1,531 (20% per support stratum) |
| C1 cold test interactions (scored / raw) | 226,818 / 227,491 |
| C2 cold KCs / questions | 74 / 1,205 |

## Optional feature files

```bash
# K = 5 neighbours (the default is K = 10)
python scripts/build_content_features.py --exclude-cold --k 5 --out-name content_warm_k5.npz

# control: replace content vectors with fixed random gaussian vectors
python scripts/build_content_features.py --exclude-cold --random-content   # content_rand_warm.npz

# C2 concept-cold features
python scripts/build_content_features.py --exclude-cold-kc                # content_c2_warm.npz

# cold-bank sweep: 10/30/50% splits and matching features
python - <<'PY'
from harness.cold import ensure_cold_split_frac
for f in (0.1, 0.3, 0.5):
    ensure_cold_split_frac(f)
PY
for p in 10 30 50; do
  python scripts/build_content_features.py --exclude-cold \
      --cold-split "data/xes3g5m/cold_split_${p}pct_seed42.json" \
      --out-name "content_warm_${p}pct.npz"
done
```

Image features (text + image control) additionally need CLIP:

```bash
python scripts/build_image_features.py                                   # downloads CLIP (~600 MB)
python scripts/build_content_features.py --exclude-cold --with-image     # content_mm_warm.npz
```

Set `HF_ENDPOINT=https://hf-mirror.com` before the CLIP download if
huggingface.co is slow or blocked.

## Feature scaling

The text vectors are frozen RoBERTa average-word embeddings from the official
XES3G5M `metadata/embeddings/` files: 768-d stem + 768-d solution, L2-normalised
per part. The published P0 numbers were produced before the per-block normaliser
was added, so their `content.npz` rows have norm `sqrt(2)`; rebuilding P0
features with `--legacy-block-norm` reproduces those numbers. C1 features were
built after the change and use unit-norm rows.

## License

XES3G5M is distributed for research use. This repository ships **no** dataset
files; check the upstream terms before any non-research use.
