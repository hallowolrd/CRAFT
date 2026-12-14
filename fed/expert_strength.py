"""Energy-preserving allocation of a MoE layer's CRAFT expert steps."""

import numpy as np


def compute_strength_scales(local_norms, solved_norms, client_weights, power):
    """Return relative strengths and post-CRAFT scales for one MoE layer.

    local_norms: [clients, experts], norm of each full expert's raw delta.
    solved_norms: [experts], norm of each full expert's CRAFT solution.
    client_weights: [clients], common sample weights, before expert filtering.
    power: 0 disables calibration, 0.5 is mild, 1 is direct.
    """
    local = np.asarray(local_norms, dtype=np.float64)
    solved = np.asarray(solved_norms, dtype=np.float64)
    weights = np.asarray(client_weights, dtype=np.float64)
    if local.ndim != 2 or solved.shape != (local.shape[1],) or weights.shape != (local.shape[0],):
        raise ValueError("Incompatible expert strength shapes.")
    if local.shape[1] == 0 or not np.isfinite(power) or power < 0 or power > 1:
        raise ValueError("expert_strength_power must be in [0, 1].")
    if any(not np.all(np.isfinite(x) & (x >= 0)) for x in (local, solved, weights)):
        raise ValueError("Expert norms and client weights must be finite and nonnegative.")

    scales = np.ones_like(solved)
    means = local.mean(axis=1)
    active = means > 0
    if not active.any():
        return np.zeros_like(solved), scales

    # Retain zero entries for inactive experts; exclude only clients with
    # no update in the entire layer. Renormalize one common set of weights.
    w = weights[active]
    if w.sum() == 0:
        w = np.ones_like(w)
    w = w / w.sum()
    relative = local[active] / means[active, None]
    strength = w @ relative
    if power == 0:
        return strength, scales

    a = strength ** power
    energy = solved ** 2
    denom = np.dot(a ** 2, energy)
    total = energy.sum()
    if total > 0 and denom > 0:
        scales = a * np.sqrt(total / denom)
    return strength, scales
