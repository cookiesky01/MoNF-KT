# Evaluation protocol

This note documents the exact protocol implemented by `harness/`. The published
numbers were produced with this code; `scripts/verify_monf.py` checks the model
plumbing on CPU in a few seconds.

## Splits

XES3G5M ships a user-level `fold` column. For a run with `--fold k`:

- **validation** = fold `k` of `train_valid_que.parquet`;
- **training** = the other four folds;
- **test** = the full official test set, which is never used for model selection.

Sequences are stored right-padded with a boolean mask (`smask = index < length`),
so padded positions are never scored; the test set allows up to 1024 steps and
average 305 interactions. Test sequences are much longer than the 200-step
training window, so test evaluation uses a sliding window.

`metrics.json` records the accounting explicitly: `test_interactions` (scored
positions), `test_windows` (number of forward windows), `test_missing` (scored
positions lost relative to `sum(length-1)`; zero in the fixed harness) and, for
cold runs, `test_unseen` for test-only questions that have no training support.
For the XES3G5M test set, 1,102,810 interactions minus one unscorable position
per sequence (3,613) gives the 1,099,197 scored interactions (0.33% dropped).

## Next-interaction prediction

For a sequence of interactions `(q_0, r_0), ..., (q_T, r_T)` the model outputs
`pred[t] = P(r_t = 1 | q_0..q_t, r_0..r_{t-1})`. Position 0 has no history and is
excluded; training and validation align `pred[:, 1:]` with `r[:, 1:]`.

Test evaluation (`harness/eval.py`):

- windows of length 200, stride 100, with a final window ending at the sequence
  end;
- every scored position is predicted from the longest available context (the
  window where that position has the largest local index);
- metrics are computed over all scored test positions (micro average):
  **AUC**, **accuracy**, **NLL**, and, for cold protocols, the same metrics on
  the cold subset plus balanced accuracy when both classes exist.

## Cold-question protocols

### C1: item cold (main protocol)

`scripts/prepare_xes3g5m.py` computes each question's training support
(number of scored interactions in train+valid), buckets questions by support
(`0`, `1-4`, `5-19`, `20-99`, `100-499`, `500+`), and samples 20% of each bucket
with seed 42. This yields **1,531 cold questions** and **226,818 cold test
interactions** (20.6% of scored test interactions).

At training time (`--cold`), every interaction on a cold question is **deleted**
from the training sequences (and sequences are re-padded). The validation fold is
treated the same way — its cold interactions are deleted too — so model
selection never sees a cold interaction (`--keep_valid_cold` reproduces the older
behaviour where only training sequences were filtered). At test time nothing is
masked; cold questions are scored like any other question.

The C1 feature file `content_warm.npz` is built with `--exclude-cold`: cold
questions are removed from the KNN neighbour pool and their support is set to 0.
The gate therefore routes them through the content path, not the ID path.

### Cold-fraction sweep

`--cold_frac f` uses the same stratified sampler with a different fraction.
Because `content_warm.npz` is built for the 20% set, the harness recomputes the
support vector from the parquet files when the current cold set is not the one
the feature file was built for (so the support buckets of the sweep stay
correct); the log then prints `[support] recomputed ...`.
`harness/cold.py:ensure_cold_split_frac` caches the split as
`cold_split_<pct>pct_seed42.json`; `scripts/build_content_features.py
--cold-split <json>` builds the matching warm-only features. The splits are
nested (the 10% set is a subset of the 20% set, and so on), so absolute cold AUC
is not comparable across fractions; compare MoNF-N and AKT-ID within a column.

### Simulated-cold model selection

A real cold validation split does not exist at training time. As a check,
`--sim_cold_frac 0.05` removes 5% of warm questions from the training sequences
(305 questions, ~35k validation interactions) and selects the epoch by AUC on
those questions. The model is still evaluated on the real C1 test set. Both
checkpoints are kept (`best.pt`, `best_simcold.pt`) and `metrics.json` records
`sim_select` with the warm-selected and sim-selected cold-test AUC.

### C2: concept cold (ablation)

`scripts/build_qkc.py` picks 15% of leaf KCs that have at least 3 questions
(74 of 491 KCs) with seed 42; all **1,205 questions** containing a picked KC
become cold. Training uses `--cold --cold_kc`, features use
`--exclude-cold-kc` (`content_c2_warm.npz`).

## Support buckets

The bucket table reports AUC by training support, i.e. how much ID evidence the
model has for that question. Cold questions are exactly bucket `0`; the table
shows how quickly the method recovers as support grows.

## Hyperparameters

| run | epochs | patience | batch | other |
|---|---|---|---|---|
| AKT-ID, C1 | 30 | 8 | 128 | `--cold` |
| AKT-ID, P0 | 30 | 8 | 128 | — |
| MoNF-KT, C1 | 20 | 6 | 128 | `--cold --forecast zonly --item_drop 0.1` |
| MoNF-N, C1 | 20 | 6 | 128 | `--cold --forecast knn --item_drop 0.1` |
| MoNF-N, P0 | 30 | 8 | 128 | `--forecast knn --item_drop 0.1` |
| DKT / DKVMN / SAINT / HDHKT | 40 | 10 | 128 | `--cold` |
| ablations (fold 0) | 20 | 6 | 128 | see `scripts/run_experiments.sh` |
| DKT + M6 / output-only | 30 | 6 | 128 | `--cold --content_head [--no_input_content] --forecast knn --item_drop 0.1` |
| simulated cold | 20 | 6 | 128 | as C1, plus `--sim_cold_frac 0.05` |
| cold-fraction sweep (fold 0) | 20–30 | 6–8 | 128 | `--cold_frac {0.1,0.3,0.5}` and matching `--feats` |

Common: Adam, lr `1e-3`, weight decay `1e-5`, StepLR (step 10, gamma 0.5),
gradient clip 5, embedding size 256, dropout 0.1, seed 42. The checkpoint with
the best validation AUC is kept. The MoNF gate uses `s0 = 50`, `T = 0.5`, and
`K = 10` content neighbours (`tau = 0.07`) for the neighbour variant MoNF-N; the default MoNF-KT uses only the item's own content and the KC prior.

The content pathway is trained end-to-end through the gate and the forecast head;
the auxiliary distillation loss is **off** in every reported number
(`--aux_w 0`, the default; setting it to 0.1 changes fold-0 cold AUC by
< 0.001). Content encoders are not trained by the harness: `content_*.npz`
stores pre-computed frozen features (RoBERTa-base sentence embeddings of stem and
solution, 2 x 768 dims), and all variants share the same feature file, so the
ablation compares *how* the content pathway is wired, not the encoder.

## Reporting

`scripts/report.py` aggregates all `runs/harness/*/metrics.json` into
`docs/results.md` (mean ± population std over folds, plus the bucket table).
Pass `--runs-dir <dir>` to report on a different run root.

## Cost

On one A100-40GB, a single C1 run takes roughly 1 h for AKT/MoNF-KT, 1.5 h for
HDHKT, and 12 min for DKT. The full 5-fold C1 + P0 + baseline suite is about
40–45 GPU-hours; the fold-0 ablation, backbone-transfer, output-site-only,
simulated-cold and cold-fraction suites add about 15 GPU-hours. Memory: AKT,
DKT, DKVMN and SAINT fit in 12–16 GB;
HDHKT builds per-batch graphs and benefits from more headroom on long test
sequences (the reported runs used a 40 GB card).
