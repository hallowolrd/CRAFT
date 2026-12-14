#!/usr/bin/env bash
# ---------------------------------------------------------------- intensity_perception
# Second half of the study, started directly (no queue) once the first three runs
# were confirmed to fit in memory:
#   GPU 0 : C2   (joins A)
#   GPU 1 : C1   (joins B1)
# Memory per training process is ~1.8 GB, so two runs per card is safe.
# Launch with: tmux new-session -d -s intensity_par 'bash tools/run_intensity_parallel.sh'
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

run 0 intensity_C2_seed77 1.0 activation_count &
run 1 intensity_C1_seed77 1.0 sample_count &
wait
echo "[$(date '+%F %T')] parallel half done"
touch "$LOG_DIR/.parallel_done"
