#!/usr/bin/env bash
# Re-run of B1 (square-root calibration + sample-count weighting).
# The first attempt was killed by the host right after round 499, so this run
# repeats the full deterministic 500 rounds (seed 77 reproduces rounds 0-499)
# to obtain the missing round-500 evaluation.
# Launch with: tmux new-session -d -s b1rerun 'bash tools/run_intensity_b1.sh'
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/data1/hmw/envs/craft-repro/bin/python
LOG_DIR=logs/intensity
mkdir -p "$LOG_DIR"

CUDA_VISIBLE_DEVICES=0 "$PY" -u main_train.py \
  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \
  --alg expert_craft \
  --expert_rho_mode sample_count \
  --expert_strength_power 0.5 \
  --expert_strength_weight sample_count \
  --craft_diagnostics false \
  --tag intensity_B1_seed77 \
  > "$LOG_DIR/intensity_B1_seed77_rerun.log" 2>&1
echo "[$(date '+%F %T')] B1 rerun exit=$?" >> "$LOG_DIR/intensity_B1_seed77_rerun.log"
touch "$LOG_DIR/.b1_rerun_done"
