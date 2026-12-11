# MoNF-KT

> **Note.** This paper is currently under review. This repository is a
> framework-only release: the MoNF forecast layer (`harness/monf.py`) will be
> completed once the paper is accepted. The results below were obtained with the
> full internal implementation and are not reproducible from this snapshot; the
> complete code will be added to this repository afterwards.

Official PyTorch implementation of *Forecasting Question Representations from
Content: Site-Coverage Cold-Start Knowledge Tracing*.

MoNF (Multi-signal Neural Forecast) is a drop-in layer for knowledge tracing: it
replaces a backbone's learned question embedding with a support-conditioned blend
of that embedding and a **forecast** of it, computed from a frozen text encoder
of the question (stem + solution, optionally + figure) and the item's KC prior.
A gate conditioned on training support forces questions with no training support
to rely entirely on the forecast, and item-level dropout plus norm matching make
the forecast branch trainable without disturbing warm items.

On XES3G5M with 20% of questions held out (C1), MoNF raises cold-question AUC
from **0.694 to 0.737 (+4.2, five folds)** while warm-question AUC is unchanged
(0.826 → 0.829). The same layer transfers to DKT only when its item-indexed
output site is contentised as well (0.500 → 0.706).

The repository contains the MoNF layer, the AKT/DKT/DKVMN/SAINT training harness,
the data-preparation and feature-extraction pipeline for XES3G5M, and the
scripts that reproduce the paper's XES3G5M tables and ablations.

## Project Structure

```
MoNF-KT/
├── harness/                     # training / evaluation harness
│   ├── monf.py                  # MoNF layer: forecast, gate, scale alignment,
│   │                            #   item-level dropout, feature loading
│   ├── models.py                # backbone factories (akt, akt_c, dkt, dkvmn,
│   │                            #   saint, hdhkt); wraps the backbone's item
│   │                            #   embedding with MoNF when --forecast is set
│   ├── train.py                 # CLI: data loading, optimiser, cold protocol,
│   │                            #   metrics, checkpoint + metrics.json
│   ├── cold.py                  # cold-question split (C1) and cold-KC split (C2)
│   ├── data.py                  # parquet -> sequence tensors
│   ├── eval.py                  # AUC / ACC / bACC / NLL, cold-warm breakdown
│   └── hdhkt.py                 # optional HDHKT baseline wrapper
├── scripts/
│   ├── fetch_xes3g5m.sh         # download + checksum + extract the dataset
│   ├── prepare_xes3g5m.py       # csv -> parquet, stats.json, C1 split
│   ├── build_qkc.py             # question -> leaf KC map, C2 split
│   ├── build_content_features.py# frozen RoBERTa text features (P0 / C1 / C2)
│   ├── build_image_features.py  # optional CLIP image features (text + image)
│   ├── verify_monf.py           # 9 self-checks of the MoNF layer
│   ├── run_experiments.sh       # full experiment matrix (C1 / P0 / ablations)
│   ├── report.py                # aggregate runs/*/metrics.json -> results.md
│   └── latency.py               # per-batch latency of the forecast path
├── data/README.md               # data pipeline details, expected files
├── docs/protocol.md             # splits, hyper-parameters, metric definitions
└── docs/figs/monf_architecture.png
```

## Environment

Python 3.10, PyTorch 2.0.1 (CUDA 11.7), one GPU (all runs in the paper use an
A100 80 GB; a 24 GB card is enough at the default batch size).

```bash
conda create -n monf python=3.10 -y
conda activate monf

# torch first, matching your driver
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117

pip install -r requirements.txt
```

Check the environment:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from pykt.models import DKT, DKVMN, SAINT; print('pykt ok')"
```

`pyKT` pulls in `wandb` as a dependency; no account or login is needed.

## Data Preparation

The dataset is not shipped. `scripts/fetch_xes3g5m.sh` downloads and verifies the
public XES3G5M archive, then extracts everything except the multi-GB
`*window_sequences*` files:

```bash
bash scripts/fetch_xes3g5m.sh
python scripts/prepare_xes3g5m.py
python scripts/build_qkc.py

# warm-start (P0) features — the published P0 numbers use the original row scaling
python scripts/build_content_features.py --legacy-block-norm

# C1 cold-start features (cold questions removed from the neighbour pool)
python scripts/build_content_features.py --exclude-cold
```

After this, `data/xes3g5m/` holds the parquet tables, `stats.json`, the C1/C2
split files and the feature files. See [data/README.md](data/README.md) for the
full file list, optional feature sets (K=5, random-content control, C2, sweep,
CLIP images) and the note on `--legacy-block-norm`.

## Training

Single run — the default MoNF-KT (no neighbour pool):

```bash
python -m harness.train \
    --model akt --level que --fold 0 --cold \
    --forecast zonly --item_drop 0.1 \
    --out runs/harness/monf_zonly_f0_cold
```

The neighbour-augmented variant MoNF-N:

```bash
python -m harness.train \
    --model akt --level que --fold 0 --cold \
    --forecast knn --item_drop 0.1 \
    --out runs/harness/monf_kc_f0_cold
```

`--forecast` also supports `shrink` (constant content-free forecast), `kcmean`
(KC-mean fill), `fuse` (early fusion) and `none` (plain ID backbone). Use
`--model dkt|dkvmn|saint` for the other backbones. Every run writes
`metrics.json` (overall / cold / warm / per-support-bucket metrics) and
`best.pt` under `--out`.

## Reproduce

```bash
# C1, five folds: AKT-ID, MoNF-KT and MoNF-N
bash scripts/run_experiments.sh c1

# warm start (P0) rows, all backbones
bash scripts/run_experiments.sh p0

# fold-0 ablations
bash scripts/run_experiments.sh ablations

# aggregate everything
bash scripts/run_experiments.sh report     # -> docs/results.md
```

Run names, splits, hyper-parameters and metric definitions are documented in
[docs/protocol.md](docs/protocol.md). The runner skips a run whose
`metrics.json` already exists; set `SKIP_EXISTING=0` to force a rerun,
`FOLDS="0"` for a quick pass and `EXTRA_ARGS="--epochs 1 --limit 64"` for a
smoke test.

### Main results (XES3G5M, five folds)

C1 cold protocol — 20% of questions held out, cold questions absent from
training:

| Method | Overall AUC | Cold AUC | Warm AUC |
|---|---|---|---|
| AKT-ID (baseline) | 0.7924 | 0.6945 | 0.8264 |
| **MoNF-KT (default, ours)** | **0.8117** | **0.7366** | **0.8291** |
| MoNF-N (neighbour variant, ours) | 0.8095 | 0.7258 | 0.8289 |

P0 warm start — every question is visible during training, so this table reports
overall AUC and accuracy rather than a cold split:

| Method | AUC (P0) | ACC |
|---|---|---|
| AKT-ID | 0.8283 | 0.8320 |
| MoNF-N | **0.8301** | **0.8331** |
| DKT | 0.8204 | 0.8296 |
| DKVMN | 0.8193 | 0.8286 |
| SAINT | 0.8083 | 0.8240 |

The default model removes the neighbour pool because on XES3G5M the neighbours
are a net negative (0.7366 → 0.7258). MoNF-N remains the better choice on
MOOCCubeX, where its neighbours are cleaner.

### Ablations (fold 0, C1, neighbour variant)

| Variant | Cold AUC |
|---|---|
| MoNF-N | 0.7281 |
| w/o item-level dropout | 0.6892 |
| item dropout 0.2 | 0.7214 |
| K = 5 neighbours | 0.7141 |
| w/o KC prior | 0.7144 |
| learned metric instead of cosine | 0.7211 |
| w/o scale alignment | 0.7201 |
| gate s0 = 10 / 200 | 0.7265 / 0.7209 |
| gate T = 0.25 / 1.0 | 0.7213 / 0.7269 |
| constant content-free forecast (`shrink`) | 0.7235 |
| KC-only fill (`kcmean`) | 0.7158 |
| early content fusion (`fuse`) | 0.7053 |
| random content (control) | 0.7055 |
| **MoNF-KT (default)** | **0.7378** |

Item-level dropout is the enabling ingredient (−3.9 cold AUC when removed); the
text forecast contributes about +1.4 over a constant forecast, on top of the
+3.0 that the gate/dropout framework recovers by itself.

### Beyond AKT on XES3G5M

| Setting | Cold AUC |
|---|---|
| DKT, ID only | 0.5000 |
| DKT + MoNF at output site only (M6) | 0.7062 ± 0.0029 |
| DKT + MoNF at both sites | 0.7091 ± 0.0025 |
| SAINT + MoNF-N | 0.7173 ± 0.0035 |

DKT has two item-indexed sites; contentising only its input leaves the cold rows
of the output classifier without any data gradient, and cold AUC stays exactly at
chance. Contentising the output site recovers the failure.

### Cross-dataset

| Dataset | AKT-ID | MoNF | Warm AUC (AKT → MoNF) |
|---|---|---|---|
| XES3G5M (C1) | 0.6945 | **0.7366** (MoNF-KT) | 0.8264 → 0.8291 |
| MOOCCubeX | 0.8636 ± 0.0035 | **0.8868 ± 0.0012** (MoNF-N) | 0.917 → 0.918 |

MOOCCubeX numbers are five-fold means from the paper (this release ships the
XES3G5M pipeline); the neighbour variant wins there (+2.3 points, positive on
5/5 folds). On the ASSISTments releases the same output-site contentisation of
DKT transfers with smaller positive gains.

## Troubleshooting

- **`No module named pykt`** — `pip install pykt-toolkit==0.0.38`; the package
  imports as `pykt`.
- **`data/.../features/content_warm.npz` missing** — run the two
  `build_content_features.py` commands above (the runner tells you which file is
  missing before starting).
- **P0 numbers a few tenths off** — rebuild `content.npz` with
  `--legacy-block-norm`; the default per-block normaliser changes P0 only.
- **HDHKT row is skipped** — the upstream HDHKT code is not bundled. Download it
  and place the package under `model/HDHKT/` (see LICENSE); the wrapper
  `harness/hdhkt.py` imports `model.HDHKT.HDHKT_model.HDHKT` lazily.
- **CUDA out of memory** — lower `--batch`.

## Citation

```bibtex
@article{monf2026,
  title   = {Forecasting Question Representations from Content:
             Site-Coverage Cold-Start Knowledge Tracing},
  author  = {Anonymous},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the MIT License (see [LICENSE](LICENSE)). The dataset is not
distributed here; XES3G5M is for research use only. The optional HDHKT baseline
is not bundled — obtain it from the upstream authors and follow their licence.

## Acknowledgements

This work builds on [pyKT](https://github.com/pykt-team/pykt-toolkit) (DKT,
DKVMN, SAINT), [AKT](https://github.com/arghosh/AKT) and
[HDHKT](https://github.com/szhhwh/HDHKT), and uses the
[XES3G5M](https://github.com/tianyuanzoe/XES3G5M) benchmark. We thank the
maintainers for releasing their code and data.
