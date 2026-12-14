"""Energy-preserving allocation of a MoE layer's CRAFT expert steps.

The allocation is estimated from how strongly each client moved each whole
expert (``fc1`` weights/bias + ``fc2`` weights/bias) relative to its own average
expert step, so a client that trained harder cannot dominate the estimate.

Two weighting schemes decide how the clients are mixed into one server-side
strength per expert:

``sample_count``
    every client votes with its number of training images (the historical rule).
``activation_count``
    every client votes with the number of tokens its router actually sent to
    that expert this round.  Each expert normalises its own counts, so a client
    that never routed to an expert cannot pull its strength towards zero.  A
    client that did train the expert but routed zero tokens to it is an
    inconsistency; it falls back to its sample count for that expert.
"""

import numpy as np

# Weighting schemes for the server-side expert strength.
EXPERT_STRENGTH_WEIGHTS = ("sample_count", "activation_count")


def _weight_matrix(client_weights, num_clients, num_experts):
    """Broadcast ``[clients]`` weights to ``[clients, experts]``."""
    weights = np.asarray(client_weights, dtype=np.float64)
    if weights.ndim == 1:
        if weights.shape != (num_clients,):
            raise ValueError("client_weights must hold one entry per client.")
        return np.repeat(weights[:, None], num_experts, axis=1)
    if weights.ndim != 2 or weights.shape != (num_clients, num_experts):
        raise ValueError("client_weights must be [clients] or [clients, experts].")
    return weights


def compute_strength_scales(
    local_norms, solved_norms, client_weights, power, fallback_weights=None, stats=None
):
    """Return relative strengths and post-CRAFT scales for one MoE layer.

    local_norms: [clients, experts], norm of each full expert's raw delta.
    solved_norms: [experts], norm of each full expert's CRAFT solution.
    client_weights: [clients] common weights (sample counts) or
        [clients, experts] per-expert weights (activation counts).
    power: 0 disables calibration, 0.5 is mild, 1 is direct.
    fallback_weights: [clients] used when a client has a nonzero update of an
        expert but a zero weight for it; ``None`` disables the fallback.
    stats: optional dict, updated with anomaly counters.
    """
    local = np.asarray(local_norms, dtype=np.float64)
    solved = np.asarray(solved_norms, dtype=np.float64)
    if local.ndim != 2 or solved.shape != (local.shape[1],):
        raise ValueError("Incompatible expert strength shapes.")
    num_clients, num_experts = local.shape
    if num_experts == 0 or not np.isfinite(power) or power < 0 or power > 1:
        raise ValueError("expert_strength_power must be in [0, 1].")
    weights = _weight_matrix(client_weights, num_clients, num_experts)
    fallback = None
    if fallback_weights is not None:
        fallback = np.asarray(fallback_weights, dtype=np.float64)
        if fallback.shape != (num_clients,):
            raise ValueError("fallback_weights must hold one entry per client.")
        if not np.all(np.isfinite(fallback) & (fallback >= 0)):
            raise ValueError("fallback_weights must be finite and nonnegative.")
    if any(not np.all(np.isfinite(x) & (x >= 0)) for x in (local, solved, weights)):
        raise ValueError("Expert norms and client weights must be finite and nonnegative.")

    info = {
        "fallback_weights": 0,
        "zero_weight_experts": 0,
        "zero_update_experts": int((local.sum(axis=0) == 0).sum()),
    }

    scales = np.ones_like(solved)
    strength = np.zeros(num_experts, dtype=np.float64)
    means = local.mean(axis=1)
    active = means > 0
    if not active.any():
        if stats is not None:
            stats.update(info)
        return strength, scales

    # Retain zero entries for inactive experts; exclude only clients with no
    # update in the entire layer. Each expert mixes its own weights, so the
    # activation variant can normalise every expert independently.
    relative = local[active] / means[active, None]
    for expert in range(num_experts):
        column = np.array(weights[active, expert], dtype=np.float64)
        if fallback is not None:
            # Zero activation but a nonzero update of this expert: fall back to
            # the client's sample count and count the inconsistency.
            missing = (column <= 0) & (local[active, expert] > 0)
            if missing.any():
                column[missing] = fallback[active][missing]
                info["fallback_weights"] += int(missing.sum())
        total = column.sum()
        if total <= 0:
            if fallback is not None:
                # Nothing activated this expert: no information about it, so its
                # strength stays 0 and its energy is redistributed below.
                if local[active, expert].sum() > 0:
                    info["zero_weight_experts"] += 1
                continue
            # Historical behaviour: all sample weights zero -> uniform clients.
            column = np.ones_like(column)
            total = column.sum()
        strength[expert] = float((column / total) @ relative[:, expert])

    if stats is not None:
        stats.update(info)
    if power == 0:
        return strength, scales

    a = strength ** power
    energy = solved ** 2
    denom = np.dot(a ** 2, energy)
    total = energy.sum()
    if total > 0 and denom > 0:
        scales = a * np.sqrt(total / denom)
    return strength, scales
