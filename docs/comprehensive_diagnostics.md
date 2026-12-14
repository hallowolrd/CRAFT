# Comprehensive diagnostics (expert CRAFT, SwitchViT)

## Purpose and reproduction

This branch is based on `intensity_perception`. The added diagnostics **do not**
change the aggregation objective, update magnitude, client selection, local
optimizer, data partition, model architecture, or the official test protocol.
The real training path still aggregates all selected clients; the 80/20 fit/held
client splits below are shadow calculations on the same uploaded updates.
The 50,000 original training images and 10,000 official test images remain
unchanged. No extra validation set or test-set-based candidate selection is used.

Run a short smoke test in the existing training environment:

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=0 python main_train_moe.py \
  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \
  --alg expert_craft --expert_rho_mode sample_count --expert_strength_power 0 \
  --comprehensive_diagnostics true --craft_diagnostics true \
  --diagnostic_interval 1 --diagnostic_folds 5 --T 2 --tag ExpertCRAFT_diag_smoke
```

Formal diagnostic run (same baseline, seed=77, alpha=0.1, 100 clients,
10 participants/round, 500 rounds, local SGD as in the original configuration):

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u main_train_moe.py \
  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \
  --alg expert_craft --expert_rho_mode sample_count --expert_strength_power 0 \
  --comprehensive_diagnostics true --craft_diagnostics true \
  --diagnostic_interval 25 --diagnostic_folds 5 --diagnostic_memory 20 \
  --seed 77 --frac 10 --T 500 --tag ExpertCRAFT_comprehensive_s77 \
  > ExpertCRAFT_comprehensive_s77.log 2>&1 &
```

All normal diagnostics are still written to the original locations. New scalar
metrics are written every round, including per-client, per-class, per-group
and pairwise detail. Expensive held-out probes run at rounds 0, 1, 25, 50, ...,
and the last round, for compute reasons; use `--diagnostic_interval 1` to
run them at every round. The default five folds each hold out two of ten
participants, covering all ten exactly once. There is no random sampling or
selection based on the test set. `--diagnostic_folds 1` reduces compute if
desired. History stores up to 20 valid fresh FP32 vectors per group on CPU
(about 0.5 GB for the original 6.3M expert parameters; additional temporary
memory is needed). No candidate model or training history is updated by the
diagnostics.

## D1–D8

| Diagnostic | Files (under diagnostics/comprehensive/) | Interpretation |
|---|---|---|
| D1 history effectiveness | groups.csv, candidate_geometry.csv, heldout_updates.csv, heldout_summary.csv | CRAFT decomposition, history scale 0/0.5/1/1.5; native and matched norm comparisons |
| D2 historical transfer | history_lags.csv, candidate_geometry.csv, heldout_summary.csv | Fresh history at lags 1,2,3,5,10,20; latest, mean and semantic retrieval controls |
| D3 class routing/coverage | routing.csv, expert_classes.csv, class_coverage.csv, client_classes.csv | Per-client expert CLS/patch token counts/gate mass by class; class-expert specialization, missing classes, historical class deficit |
| D4 semantics vs update | pairs.csv, groups.csv, history_lags.csv | Expert-class JS distance vs update cosine, client-level JS control/partial correlation, temporal shift |
| D5 conflict and magnitude | groups.csv, group_clients.csv, experts.csv, layers.csv, existing craft_group_diagnostics.csv | Weighted cancellation, negative pairs, effective rank, raw/solved/actual server-step norms, relative parameter update, pinv tolerance candidate |
| D6 CE relevance | gradients.csv, routing.csv, experts.csv, group_clients.csv | CE gradient norm mean/RMS per group, whole expert, router, head, nonzero batches, total gradient mass and routing |
| D7 alignment targets | alignment_weights.csv, candidate_geometry.csv, heldout_summary.csv | Sample, uniform, token activation, total gate mass, CLS activation, CLS gate, group CE gradient, whole-expert CE gradient |
| D8 localization | heldout_summary.csv, heldout_clients.csv, proxy_splits.csv | Whole-expert-model, layer, whole expert and fc1/fc2; freeze all experts, keep only one layer, omit one layer/expert, fit/held IDs |

All layer identifiers are 1-based in explicit layer columns and scope names;
parameter paths retain zero-based model block indices. Experts are zero-based.

### Geometry

For two or more nonzero client rows, the actual solver uses normalized rows
U and its PyTorch default pseudo-inverse P. Let h be the normalized previous
official CRAFT solution: `v=P rho`, `r=h-P(Uh)`, and `g=v+r`.
The retained history is a residual outside the *retained numerical row
subspace*, not necessarily the exact mathematical nullspace when pinv truncates
singular values. Existing rank diagnostics remain the reference for numerical
rank and pinv rank. `decomposition_relative_error` checks equality against
the actual solver. For zero/one nonzero client, the original special case is
preserved, history residual is zero, and inapplicable alignment errors are NaN.
Zero vectors give NaN cosine (not an arbitrary zero); no target mass uses
uniform fallback among usable clients, explicitly marked in alignment_weights.

For semantic history, reference q is the mean of prior valid routed class
distributions in the history buffer. Prior fresh directions are retrieved via
cosine between current deficit [q-p]_+ and prior historical surplus [p_old-p]_+.
History never includes the current round at retrieval time. A global-label
deficit retrieval, closest expert distribution (JS), recent fresh history,
mean fresh history, and specific time lags serve as controls. Unavailable
candidates are absent at group granularity; summary tables fall back to the
fit-only baseline for those groups and expose explicit_groups. The historical
directions are updates from earlier model states, not per-class gradients.

The classification loss is CE only (as in the branch). Gradient mean and RMS
are weighted by batch sample count; gradient mass is sum(batch-size times
batch CE gradient norm). This is not the sum of per-example gradient norms and
does not imply functional importance on its own. The router and head are
measured but not modified. Gate mass uses raw executed top-k softmax weights.
Routing class labels are image labels attributed to each dispatched token.
Jensen-Shannon distance columns use the divergence in bits (larger = more
different). The partial Pearson correlation regresses both variables on
client-label JS before correlating residuals. Correlations with too few
pairs/zero variance are NaN.

### Held-out client update proxy

Each fold builds a candidate using only fit-client updates and their current
routing/class statistics. The historical reference comes from previous
rounds, as in actual CRAFT. Target is the sample-weighted mean raw update of
the held current clients. Per-held-client comparisons are also recorded.
This is not independent held-out **data**: a client can have participated in
past rounds. The held-out target approximates a descent direction and may
include local training drift. A better proxy score does not guarantee test
accuracy improvement. No candidate is applied to the live model.

- cosine: directional compatibility, larger is better.
- native_dot: actual candidate magnitude times held-update compatibility;
  larger is better under the proxy's sign convention.
- equal_norm_dot: match each group's norm to the fit-only baseline first,
  then compute dot product, isolating direction from magnitude.
- *_delta: difference from that same fold's fit-only unmodified CRAFT baseline.
- no_expert: zero expert update, a geometric reference, not a trained model.
- Only/without layer/expert: use baseline on the retained groups and zero on
  ablated groups. Non-expert update is identical and not part of this proxy.
- The summary uses concatenated-vector dot products and squared norms instead
  of averaging group cosines. Compare like-for-like within scope and fold.

Recommended analysis: compare matched-norm cosine/dot and their fold
dispersion by training stage; only then decide whether history retrieval,
conflict constraints, alignment targets, or expert-specific magnitude
modification deserve a separate actual training experiment. Join round with
server_test.csv phase=post_aggregate for observational time-series analysis;
do not select hyperparameters by repeatedly evaluating candidates on the test.

