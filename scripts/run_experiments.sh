#!/usr/bin/env bash
# Reproduce the XES3G5M experiment matrix from the paper.
#
#   bash scripts/run_experiments.sh c1            # C1 cold: AKT-ID + MoNF-KT + MoNF-N, 5 folds
#   bash scripts/run_experiments.sh p0            # warm start (P0): AKT-ID, MoNF-N, DKT/DKVMN/SAINT
#   bash scripts/run_experiments.sh baselines     # DKT / DKVMN / SAINT under C1, 5 folds
#   bash scripts/run_experiments.sh ablations     # fold-0 ablations
#   bash scripts/run_experiments.sh generalization  # DKT + M6 and SAINT + MoNF-N, 5 folds
#   bash scripts/run_experiments.sh outonly       # DKT output-site-only content, 5 folds
#   bash scripts/run_experiments.sh simcv         # simulated-cold model selection, 5 folds
#   bash scripts/run_experiments.sh sweep         # cold-fraction sweep 10/30/50%, fold 0
#   bash scripts/run_experiments.sh all           # everything above (sweep if features exist)
#   bash scripts/run_experiments.sh report        # aggregate runs -> docs/results.md
#
# Environment overrides:
#   PYTHON=python3.10     interpreter (default: python)
#   FOLDS="0 1 2 3 4"     folds to run
#   SKIP_EXISTING=1       skip a run whose metrics.json already exists (default 1)
#   MNF_DATA_ROOT=...     data tree; defaults to data/xes3g5m
#   EXTRA_ARGS="--limit 64 --epochs 1"   appended to every training command (smoke tests)
set -euo pipefail
cd "$(dirname "$0")/.."

SUITE="${1:-all}"
PY="${PYTHON:-python}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DATA="${MNF_DATA_ROOT:-data/xes3g5m}"
EXTRA=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA <<< "$EXTRA_ARGS"
fi

run() {
  local name="$1"; shift
  local out="runs/harness/$name"
  if [[ "$SKIP_EXISTING" == "1" && -f "$out/metrics.json" ]]; then
    echo "[skip] $name (metrics.json exists)"
    return 0
  fi
  echo "[run] $name"
  if ((${#EXTRA[@]})); then
    "$PY" -m harness.train --out "$out" "$@" "${EXTRA[@]}"
  else
    "$PY" -m harness.train --out "$out" "$@"
  fi
}

need() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "missing feature file: $f" >&2
    echo "build the data/features first, see data/README.md" >&2
    exit 1
  fi
}

suite_c1() {
  need "${DATA}/features/content_warm.npz"
  for f in $FOLDS; do
    run "akt_que_f${f}_cold"      --model akt --level que --fold "$f" --cold --epochs 30 --batch 128
    # MoNF-KT (default, no neighbour pool)
    run "monf_zonly_f${f}_cold"   --model akt --level que --fold "$f" --cold --forecast zonly \
        --item_drop 0.1 --epochs 20 --patience 6 --batch 128
    # MoNF-N (optional neighbour-augmented variant)
    run "monf_kc_f${f}_cold"      --model akt --level que --fold "$f" --cold --forecast knn \
        --item_drop 0.1 --epochs 20 --patience 6 --batch 128
  done
}

suite_p0() {
  need "${DATA}/features/content.npz"
  for f in $FOLDS; do
    run "akt_que_f${f}"  --model akt --level que --fold "$f" --epochs 40 --patience 8 --batch 128
    run "monf_kc_f${f}"  --model akt --level que --fold "$f" --forecast knn \
        --item_drop 0.1 --epochs 30 --batch 128
    for m in dkt dkvmn saint; do
      run "${m}_que_f${f}" --model "$m" --level que --fold "$f" \
          --epochs 40 --patience 10 --batch 128
    done
  done
}

suite_baselines() {
  for f in $FOLDS; do
    for m in dkt dkvmn saint; do
      run "${m}_que_f${f}_cold" --model "$m" --level que --fold "$f" --cold \
          --epochs 40 --patience 10 --batch 128
    done
    if [[ -f "model/HDHKT/HDHKT_model.py" ]]; then
      run "hdhkt_que_f${f}_cold" --model hdhkt --level que --fold "$f" --cold \
          --epochs 40 --patience 10 --batch 128
    else
      echo "[skip] hdhkt_que_f${f}_cold (add the upstream HDHKT code under model/HDHKT, see LICENSE)"
    fi
  done
}

suite_ablations() {
  need "${DATA}/features/content_warm.npz"
  need "${DATA}/features/content_warm_k5.npz"
  need "${DATA}/features/content_rand_warm.npz"
  need "${DATA}/features/content_c2_warm.npz"

  local base=(--model akt --level que --fold 0 --cold --epochs 20 --patience 6 --batch 128)
  local knn=(--forecast knn --item_drop 0.1)

  run monf_kc_f0_cold      "${base[@]}" "${knn[@]}"
  run monf_zonly_f0_cold   "${base[@]}" --forecast zonly --item_drop 0.1
  run monf_nodrop_f0_cold  "${base[@]}" --forecast knn --item_drop 0
  run monf_drop02_f0_cold  "${base[@]}" --forecast knn --item_drop 0.2
  run monf_k5_f0_cold      "${base[@]}" "${knn[@]}" --feats "${DATA}/features/content_warm_k5.npz"
  run monf_nokc_f0_cold    "${base[@]}" "${knn[@]}" --no_kc
  run monf_rand_f0_cold    "${base[@]}" "${knn[@]}" --feats "${DATA}/features/content_rand_warm.npz"
  run monf_kcmean_f0_cold  "${base[@]}" --forecast kcmean
  run monf_shrink_f0_cold  "${base[@]}" --forecast shrink
  run monf_noscale_f0_cold "${base[@]}" "${knn[@]}" --no_scale
  run monf_aux_f0_cold     "${base[@]}" "${knn[@]}" --aux_w 0.1
  run monf_metric_f0_cold  "${base[@]}" "${knn[@]}" --metric
  run monf_s0_10_f0_cold   "${base[@]}" "${knn[@]}" --s0 10
  run monf_s0_200_f0_cold  "${base[@]}" "${knn[@]}" --s0 200
  run monf_T_025_f0_cold   "${base[@]}" "${knn[@]}" --gate_T 0.25
  run monf_T_1_f0_cold     "${base[@]}" "${knn[@]}" --gate_T 1.0
  run dkt_content_f0_cold  --model dkt --level que --fold 0 --cold --forecast knn \
      --item_drop 0.1 --epochs 30 --patience 6 --batch 128
  run akt_c2_f0_cold       --model akt --level que --fold 0 --cold --cold_kc --epochs 30 --batch 128
  run monf_c2_f0_cold      --model akt --level que --fold 0 --cold --cold_kc "${knn[@]}" \
      --epochs 20 --patience 6 --batch 128 --feats "${DATA}/features/content_c2_warm.npz"

  if [[ -f "${DATA}/features/content_mm_warm.npz" ]]; then
    run monf_mm_f0_cold "${base[@]}" "${knn[@]}" --feats "${DATA}/features/content_mm_warm.npz"
  else
    echo "[skip] monf_mm_f0_cold (content_mm_warm.npz not built; needs CLIP, see data/README.md)"
  fi
}

suite_generalization() {
  need "${DATA}/features/content_warm.npz"
  for f in $FOLDS; do
    run "dkt_head_f${f}_cold" --model dkt --level que --fold "$f" --cold \
        --content_head --forecast knn --item_drop 0.1 --epochs 30 --patience 6 --batch 128
    run "saint_monf_f${f}_cold" --model saint --level que --fold "$f" --cold \
        --forecast knn --item_drop 0.1 --epochs 40 --patience 10 --batch 128
  done
}

suite_outonly() {
  need "${DATA}/features/content_warm.npz"
  # DKT indexes questions in its output row: contentise that site only.
  for f in $FOLDS; do
    run "monf_head_dkt_outonly_f${f}_cold" --model dkt --level que --fold "$f" --cold \
        --content_head --no_input_content --forecast knn --item_drop 0.1 \
        --epochs 30 --patience 6 --batch 128
  done
}

suite_simcv() {
  need "${DATA}/features/content_warm.npz"
  # Hold 5% of warm questions out of training and select the epoch on their AUC.
  for f in $FOLDS; do
    run "monf_kc_f${f}_cold_simcv" --model akt --level que --fold "$f" --cold \
        --forecast knn --item_drop 0.1 --sim_cold_frac 0.05 \
        --epochs 20 --patience 6 --batch 128
  done
}

suite_sweep() {
  local p
  for p in 10 30 50; do
    need "${DATA}/cold_split_${p}pct_seed42.json"
    need "${DATA}/features/content_warm_${p}pct.npz"
    run "akt_que_f0_cold${p}" --model akt --level que --fold 0 --cold \
        --cold_frac "0.${p}" --epochs 30 --batch 128
    run "monf_kc_f0_cold${p}" --model akt --level que --fold 0 --cold \
        --cold_frac "0.${p}" --forecast knn --item_drop 0.1 \
        --feats "${DATA}/features/content_warm_${p}pct.npz" \
        --epochs 20 --patience 6 --batch 128
  done
}

suite_report() {
  "$PY" scripts/report.py
  echo "[report] docs/results.md"
}

case "$SUITE" in
  c1)        suite_c1 ;;
  p0)        suite_p0 ;;
  baselines) suite_baselines ;;
  ablations) suite_ablations ;;
  generalization) suite_generalization ;;
  outonly)   suite_outonly ;;
  simcv)     suite_simcv ;;
  sweep)     suite_sweep ;;
  all)
    suite_c1
    suite_p0
    suite_baselines
    suite_ablations
    suite_generalization
    suite_outonly
    suite_simcv
    if [[ -f "${DATA}/features/content_warm_10pct.npz" && \
          -f "${DATA}/features/content_warm_30pct.npz" && \
          -f "${DATA}/features/content_warm_50pct.npz" ]]; then
      suite_sweep
    else
      echo "[skip] sweep (build the 10/30/50% feature files first, see data/README.md)"
    fi
    ;;
  report)    suite_report ;;
  *)
    echo "usage: bash scripts/run_experiments.sh [c1|p0|baselines|ablations|generalization|outonly|simcv|sweep|all|report]" >&2
    exit 2
    ;;
esac
