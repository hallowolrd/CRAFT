# Routing-aware variance reduction: three diagnostic experiments

Base: `comprehensive_diagnostics` (`bcb77fd48583cf94c7f55178c71eaaf55b000a01`).
This is **not** a new training/aggregation algorithm. All three experiments
run on the same original expert CRAFT trajectory. No candidate is applied to
it, and there is no additional validation split. The official 50k/10k data
protocol, client selection and local SGD configuration are unchanged.

## Run

After checking out `routing_variance_diagnostics` in the normal PyTorch/CUDA
training environment, first run the unit tests and short end-to-end smoke:

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python -u main_train_moe.py \
  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \
  --alg expert_craft --expert_rho_mode sample_count --expert_strength_power 0 \
  --comprehensive_diagnostics true --craft_diagnostics true \
  --route_vr_diagnostics true --route_vr_scope fc2 \
  --route_vr_pair_interval 1 --route_vr_probe_rounds 1 --route_vr_repeats 2 \
  --seed 77 --frac 10 --T 2 --tag ExpertCRAFT_route_vr_smoke
```

One formal run completes R1, R2 and R3:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u main_train_moe.py \
  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \
  --alg expert_craft --expert_rho_mode sample_count --expert_strength_power 0 \
  --comprehensive_diagnostics true --craft_diagnostics true \
  --diagnostic_interval 25 --diagnostic_folds 5 --diagnostic_memory 20 \
  --route_vr_diagnostics true --route_vr_scope fc2 --route_vr_beta 0.9 \
  --route_vr_pair_interval 5 --route_vr_probe_rounds 100,250,400 \
  --route_vr_repeats 30 --route_vr_probe_lr 1.0 \
  --seed 77 --frac 10 --T 500 --tag ExpertCRAFT_route_vr_s77 \
  > ExpertCRAFT_route_vr_s77.log 2>&1 &
```

Settings are opt-in. `--route_vr_scope all` enables both FC1 and FC2 incl.
weights and biases; the default `fc2` is the proposed first experiment. Set
`--route_vr_probe_rounds ""` to run only R1/R2. The expensive R1 geometry
is evaluated every 5 rounds by default (also 0, 1, final); use 1 for every
round. R2 predictions, decomposition, exposures and temporal statistics are
recorded every round. `--route_vr_beta` uses the same default 0.9 decay for
both expert-wide and pair-specific sufficient statistics, not CRAFT momentum.
The exact decomposition requires plain SGD without momentum/weight decay.
The implementation is for SwitchViT Top-2 with the official CIFAR-10 protocol.

The probes add 100 shadow local trainings per checkpoint (300 in total) and
5 x 30 full-test evaluations per checkpoint plus a full-population reference.
They are deliberately expensive, but do not increase real round participation.
FC2 scope (3.15M dims) needs roughly 3.8 GB of CPU cache when all 100 clients
have been seen (last delta + two anchor vectors each); oracle delta storage is
another ~1.26 GB, plus temporary candidate arrays, model uploads, and existing
comprehensive diagnostics. Complete expert scope roughly doubles these terms.
Consider available RAM/GPU memory and run the smoke before the full job. The
smoke still trains all 100 shadow clients at round 1, but only evaluates two
cohorts. No log-size cap has been added.

## R1: routed pair update geometry and correctness

A local SGD delta is defined as **local parameter minus initial global
parameter**, opposite sign to the CRAFT internal descent vector convention.
At each executed expert linear layer, detached backward hooks accumulate
`-lr * grad_output.T @ input` and `-lr * grad_output.sum(0)` by the other
selected expert. These are true token contributions to the classification
loss, including the gate multiplication and minibatch loss reduction already
in the autograd gradient. Gradients are not reweighted by the gate again.
With plain SGD the pair deltas sum to the actual uploaded expert delta modulo
floating-point summation/SGD parameter-rounding differences (check the logs;
zero-norm relative errors/cosines are NaN).

Route exposure is `sum_steps lr * sum_token(gate) / batch_size`; task exposure
uses only tokens whose FC2 output gradient is nonzero. This distinguishes
routed but task-irrelevant patch tokens in the last CLS-classification layer.
The predictor uses task-bearing exposure. Both all-token and task-bearing
counts/gate/exposure are logged; this choice is a proposed diagnostic design,
not a claim that it is the optimal intensity proxy. In `all` scope the same
FC2 task mask measures the paired FC1/FC2 expert's exposure.

Geometry compares cross-client same-partner vs different-partner and
within-client different-partner update cosines, ignoring zero norm rows. It
also correlates both raw gate and task exposure profile cosine with actual
expert update cosine. `template_temporal` compares fresh aggregate templates
at successive available observations (the lag is recorded), as well as the
EMA statistics. The correlations are descriptive, not causal evidence.

## R2: strictly prequential missing-client prediction

For each expert, the server keeps the latest client delta, its exposure vector,
last visit round, and two template anchor vectors. Shared expert-wide and
per-partner templates are EMA of weighted numerator and exposure denominator:
`v = EMA(sum p_i delta_i) / EMA(sum p_i exposure_i)`, with pair contributions
in place of the whole delta for pair templates. Zero support yields zero.
At t, all predictors use only history through t-1; no current upload or oracle
update may affect them before scoring. Unseen clients get identical zero
proxies. After all selected predictions are scored, only real participants
update the template/cache. Template anchors at the last visit include that
visit, so a same-state re-prediction equals the last actual delta.

- `cache_last` (A): last real client delta.
- `expert_drift` (B): last delta + last total exposure * (current prior expert
  template - template at last visit).
- `pair_drift` (C): last delta + sum over partner of last exposure * (current
  prior pair template - pair template at last visit).

Actual current routing is unknown for missing clients. Old exposure is a
proxy, not recovered ground truth. Cold-start rows and age bins are explicit.
`prediction_summary` pools vector errors across observations by age/method;
`residual_summary` includes raw and proxy residual dispersion on the real
sample (not exact population variance). Inverse sample count normalization is
not used for the residuals: `N*p_i` accounts for unequal dataset sizes.

## R3: finite population checkpoint experiment

Before real aggregation at 100/250/400, freeze the current global state and
all pre-round proxies. Save the initial model in `checkpoints/`. Retrain each
of the 100 clients once in an isolated Python/NumPy/PyTorch RNG stream from
that exact model, using the same round's optimizer settings/data. The oracle
is a fixed population of local SGD updates, not the true global gradient.
These uploads are never used to update any live model, CRAFT history, or
control variate. Save the same deterministic uniform-without-replacement
30 cohorts of size 10 for all methods. Complete the oracle before scoring;
all predictions are from the earlier cache, not learned from the oracle.

Use fixed population data weights `p_i` (not selected renormalization) and
`g = sum_i p_i b_i + N/m sum_(i in S) p_i (delta_i-b_i)`.
The exact conditional trace covariance under uniform sampling without
replacement is `(1-m/N)/m * sum_i ||N*p_i*(delta_i-b_i)-mean||^2/(N-1)`.
All four HT estimators are unbiased for the full-population raw mean given
the frozen updates/proxies; variance can increase if proxies are inaccurate.

Methods: `ht_raw` (A, zero proxy), `cache_last` (B, FedVARP-style),
`expert_drift` (C), `pair_drift` (D). `sample_fedavg` is an additional control
using ordinary selected-sample renormalization (not generally unbiased for
unequal dataset sizes; exact covariance column NA). `population_reference`
is the one full-population raw mean model.

The shadow accuracy experiment holds **every parameter outside the selected
expert scope fixed** to the same full-population raw FedAvg update. Within
the target scope use the candidate raw delta at the common
`route_vr_probe_lr` (1 by default). This isolates the effect of expert sampling.
It does not evaluate a complete CRAFT candidate or use CRAFT's normalized
server step, and does not imply a CRAFT accuracy improvement. Report official
test accuracy/loss and per-class accuracy as read-only diagnostics, not as
hyperparameter-selection data. The full-population raw mean is a reference,
not an upper bound on accuracy. The model/RNG/loader state for real training
is kept separate. The saved pre-aggregation model is useful for inspection;
full proxy caches and all oracle uploads are not persisted in this version.

## Files

All new tables in `<dir_res>/diagnostics/route_variance/`:

| File | Experiment | Meaning |
|---|---|---|
| `combinations.csv` | R1 | Per client, expert, partner: routed/task count, gate/exposure, SGD delta norm |
| `decomposition.csv` | R1 | Sum of route parts vs actual delta, absolute/relative error and cosine |
| `combination_similarity.csv` | R1 | Same/different pair alignment, negative fraction, profile-update Pearson |
| `client_similarity.csv` | R1 | Per client pair: gate/task-route profile and raw update cosine |
| `template_temporal.csv` | R1 | Fresh/EMA template temporal similarity, norm and exposure |
| `prediction.csv` | R2 | A/B/C paired prediction errors, age, correction norm and exposure drift |
| `prediction_summary.csv` | R2 | Pooled error/cosine by age and method, separate cold start |
| `residual_summary.csv` | R2 | Raw and control-variate sample residual variance |
| `probe_subsets.csv` | R3 | Exact shared client cohorts |
| `sampling_updates.csv` | R3 | Per cohort and expert/scope: MSE, norm, relative error, cosine vs full mean |
| `sampling_summary.csv` | R3 | Exact and empirical trace variance and MSE per expert and pooled scope |
| `sampling_performance.csv` | R3 | Per candidate test accuracy and loss (accuracy is a fraction) |
| `sampling_performance_summary.csv` | R3 | Mean, sample std, min/max accuracy and loss |
| `sampling_classes.csv`, `sampling_class_summary.csv` | R3 | Per-class accuracy, class-level mean and sample std |
| `checkpoints/round_<t>_pre_aggregate.pt` | R3 | Frozen starting global model |

The previous D1–D8 logs remain available; the regular `server_test.csv` and
`0_rounds.csv` still refer only to the actual CRAFT trajectory. Confirm the
same initial digest, client sampling and accuracy against the previous
baseline, allowing for numeric nondeterminism. Do not compare `ht_raw` and
CRAFT's final normalized update as if they had the same units. To justify a
new method, require (1) valid decomposition, (2) same-pair structure and
better C than A/B prequential predictions, (3) smaller conditional variance
and no loss of mean shadow accuracy. Only then design and test an actual
CRAFT/variance-reduction algorithm. The three diagnostics by themselves do
not establish any accuracy improvement in real training.
