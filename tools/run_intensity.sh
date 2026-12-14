#!/usr/bin/env bash
# ---------------------------------------------------------------- intensity_perception
# Five 500-round runs of the expert strength calibration study, two per GPU:
#   GPU 0 : A  -> C2
#   GPU 1 : B1 -> C1
#   GPU 2 : B2
# Every run uses the fixed recipe (m=100, frac=10, T=500, seed 77) and keeps
# expert_rho_mode=sample_count so only the new calibration switches vary.
# Launch with:  tmux new-session -d -s intensity 'bash tools/run_intensity.sh'
# ------------------------------------------------------------------------------------
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/data1/hmw/envs/craft-repro/bin/python
CFG=cfgs/cifar10_switch_vit_m100_craftdiag.yaml
LOG_DIR=logs/intensity
mkdir -p "$LOG_DIR"

run () {  # gpu tag power weight
  local gpu=$1 tag=$2 power=$3 weight=$4
  echo "[$(date '+%F %T')] start  $tag  gpu=$gpu power=$power weight=$weight"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u main_train.py \
    --cfg "$CFG" \
    --alg expert_craft \
    --expert_rho_mode sample_count \
    --expert_strength_power "$power" \
    --expert_strength_weight "$weight" \
    --craft_diagnostics false \
    --tag "$tag" \
    > "$LOG_DIR/$tag.log" 2>&1
  echo "[$(date '+%F %T')] finish $tag  exit=$?"
}

queue0 () {
  run 0 intensity_A_seed77  0.0 sample_count
  run 0 intensity_C2_seed77 1.0 activation_count
  touch "$LOG_DIR/.queue0_done"
}

queue1 () {
  run 1 intensity_B1_seed77 0.5 sample_count
  run 1 intensity_C1_seed77 1.0 sample_count
  touch "$LOG_DIR/.queue1_done"
}

queue2 () {
  run 2 intensity_B2_seed77 0.5 activation_count
  touch "$LOG_DIR/.queue2_done"
}

queue0 & p0=$!
queue1 & p1=$!
queue2 & p2=$!
wait $p0 $p1 $p2

echo "[$(date '+%F %T')] ALL DONE"
touch "$LOG_DIR/.all_done"
