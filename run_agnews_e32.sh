#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for alg in expert_fedavg expert_craft expert_manifold; do
    lr=0.1
    if [[ "$alg" == expert_fedavg ]]; then lr=1.0; fi
    python -u "algorithms/$alg.py" --cfg cfgs/agnews_e32_sgd.yaml \
        --server_lr "$lr" --shared_server_lr 1.0 --run_name "$alg"
done
