"""Geometry and routing primitives for the R5/R6/R7 expert experiments."""
from __future__ import annotations

from itertools import combinations
import math

import torch

EPS = 1e-12
TOL = 1e-5
PAIRS = tuple(combinations(range(4), 2))


class Sphere:
    """A CRAFT solution and its fixed-projection, fixed-norm history sphere."""

    def __init__(self, U, rho, h):
        self.U = U
        self.pinv = torch.linalg.pinv(U)
        self.q = self.null(h)
        self.radius = float(self.q.norm())
        # Match base.py's evaluation order even when pinv truncates small singular values.
        self.d = h + self.pinv @ (rho - U @ h)

    def null(self, x):
        return x - self.pinv @ (self.U @ x)

    def tangent(self, x):
        if self.radius <= EPS:
            return torch.zeros_like(x)
        y = self.null(x)
        return y - self.q * ((y @ self.q) / self.q.square().sum())

    def rotate(self, unit_tangent, angle):
        if angle == 0:
            return self.d
        return (self.d + (math.cos(angle) - 1) * self.q
                + (self.radius * math.sin(angle)) * unit_tangent)

    def errors(self, d):
        drift = float((self.U @ (d - self.d)).norm())
        relative = float((d.norm() - self.d.norm()).abs()) / max(float(self.d.norm()), EPS)
        return drift, relative

    def valid(self, d):
        drift, relative = self.errors(d)
        return drift <= TOL and relative <= TOL


def independent_step(sphere, history, weights, cap, mean=False, random_seed=None,
                     replay=None):
    """One R5 step. A random control copies the accepted angle, not the objective."""
    scores = history @ sphere.d

    def loss(s):
        return float(weights @ s.clamp_max(0).square())

    before = loss(scores)
    angle, status = 0., "no_descent"
    candidate = sphere.d
    if replay is not None:
        angle = replay
        status = "replay_zero"
    else:
        # For the squared negative part, -grad is proportional to this weighted sum.
        coeff = weights if mean else weights * (-scores).clamp_min(0)
        tangent = sphere.tangent(coeff @ history)
        size = float(tangent.norm())
        if size <= EPS:
            status = "zero_tangent"
        else:
            unit = tangent / size
            for k in range(6):
                a = cap / (2 ** k)
                proposal = sphere.rotate(unit, a)
                trial = history @ proposal
                improves = (float(weights @ (trial - scores)) > 0 if mean
                            else loss(trial) < before)
                if improves and sphere.valid(proposal):
                    candidate, angle, status = proposal, a, "ok"
                    break
    if random_seed is not None and angle > 0:
        # Keep the control stream distinct even when a caller uses the model seed.
        gen = torch.Generator(device=scores.device).manual_seed(random_seed ^ 0x523544)
        raw = torch.randn(sphere.q.shape, dtype=scores.dtype, device=scores.device,
                          generator=gen)
        tangent = sphere.tangent(sphere.tangent(raw))
        if tangent.norm() <= EPS:
            return sphere.d, 0., "random_fallback", before, before
        candidate = sphere.rotate(tangent / tangent.norm(), angle)
        if not sphere.valid(candidate):
            return sphere.d, 0., "random_fallback", before, before
        status = "ok"
    return candidate, angle, status, before, loss(history @ candidate)


def row_basis(U):
    """Rank-revealing SVD of the small QR factor. Never allocate a d by d basis."""
    Q, R = torch.linalg.qr(U.T, mode="reduced")
    A, s, _ = torch.linalg.svd(R, full_matrices=False)
    keep = s > s[0] * (max(U.shape) * torch.finfo(U.dtype).eps)
    return Q @ A[:, keep]


def transport(old, new, q):
    """Minimum principal-plane rotation on the old orthogonal complement.

    Let A,B be the principal vectors with A.T @ B = diag(cos(theta)).
    On ker(A.T), the rotation is I - (A+B) diag(1/(1+cos(theta))) B.T.
    This form also works for coincident principal vectors.
    """
    if old.shape != new.shape or not old.size(1):
        raise ValueError("Transport needs equal nonzero subspace ranks")
    left, s, right_t = torch.linalg.svd(old.T @ new, full_matrices=False)
    s = s.clamp(0, 1)
    q = q - old @ (old.T @ q)
    coeff = (right_t @ (new.T @ q)) / (1 + s)
    moved = q - old @ (left @ coeff) - new @ (right_t.T @ coeff)
    return moved, float((1 - s.square()).mean().sqrt())


def subspace_step(sphere, old, new, previous_q, mode, cap):
    if old.size(1) != new.size(1):
        return sphere.d, 0., "rank_change", None
    moved, distance = transport(old, new, previous_q)
    target = sphere.null(previous_q if mode == "R7-A" else moved)
    tangent = sphere.tangent(target)
    size = float(tangent.norm())
    if size <= 1e-6 * max(float(target.norm()), EPS):
        return sphere.d, 0., "degenerate_target", distance
    theta = math.atan2(size, float(target @ sphere.q) / sphere.radius)
    fraction = 4 * distance * (1 - distance) if mode == "R7-C" else 1.
    angle = fraction * min(cap, theta)
    d = sphere.rotate(tangent / size, angle)
    if not sphere.valid(d):
        return sphere.d, 0., "numerical_fallback", distance
    return d, angle, "ok" if angle else "zero_angle", distance


def shuffle_pairs(counts, rng):
    """Random alternative integer edge counts with the same four vertex degrees.

    Opposite edges form three perfect matchings: (01,23), (02,13), (03,12).
    Moving one whole matching preserves all four marginal counts.
    """
    result = list(counts)
    movable = [min(result[i], result[5-i]) for i in range(3)]
    total = sum(movable)
    if total:
        # Draw a different weak composition by sampling the two separators.
        while True:
            a, b = sorted(rng.sample(range(total + 2), 2))
            new = [a, b-a-1, total+1-b]
            if new != movable:
                break
        for i in range(3):
            delta = new[i] - movable[i]
            result[i] += delta
            result[5-i] += delta
    return result


def pair_objective(dots, scales, mask, weights):
    """Joint scores on two experts (both FCs), and negative derivative w.r.t. dots.

    dots[i,g] = <cached unit direction, proposed step>. scales are the original
    update norms. mask[p,g] indicates membership of group g in pair p.
    """
    denom = (scales.square() @ mask.T).sqrt()
    inv = torch.where(denom > 0, denom.reciprocal(), 0.)
    negative = (((dots * scales) @ mask.T) * inv).clamp_max(0.)
    loss = (weights * negative.square()).sum()
    coeff = -2 * ((weights * negative * inv) @ mask) * scales
    return loss, coeff


def joint_step(spheres, baseline, histories, scales, experts, weights, cap):
    """R6 product-sphere gradient with a common backtracking step across a block."""
    mask = scales.new_tensor([[float(e in pair) for e in experts] for pair in PAIRS])

    def dots(vectors):
        return torch.stack([u.to(d) @ d for u, d in zip(histories, vectors)], dim=1)

    start = dots(baseline)
    before, coeff = pair_objective(start, scales, mask, weights)
    before = float(before)
    zeros = [0.] * len(spheres)
    if before == 0:
        return baseline, zeros, "no_conflict", before, before
    units, speeds = [], []
    for j, sphere in enumerate(spheres):
        d = baseline[j]
        if sphere is None or sphere.radius <= EPS:
            units.append(torch.zeros_like(d))
            speeds.append(0.)
            continue
        v = sphere.tangent(coeff[:, j] @ histories[j].to(d))
        length = float(v.norm())
        units.append(v / length if length > EPS else torch.zeros_like(v))
        speeds.append(length / sphere.radius if length > EPS else 0.)
    if max(speeds) == 0:
        return baseline, zeros, "zero_tangent", before, before
    # Reuse the two sets of inner products in all line-search trials.
    q = [s.q if s is not None else torch.zeros_like(d) for s, d in zip(spheres, baseline)]
    along = dots(q)
    across = dots([u * (s.radius if s else 0.) for u, s in zip(units, spheres)])
    for k in range(6):
        angles = [cap * (speed / max(speeds)) / (2 ** k) for speed in speeds]
        a = scales.new_tensor(angles)
        trial = start + (a.cos() - 1) * along + a.sin() * across
        if float(pair_objective(trial, scales, mask, weights)[0]) >= before:
            continue
        steps = [s.rotate(u, angle) if s else d for s, u, angle, d
                 in zip(spheres, units, angles, baseline)]
        if all(s is None or s.valid(d) for s, d in zip(spheres, steps)):
            after = float(pair_objective(dots(steps), scales, mask, weights)[0])
            if after < before:
                return steps, angles, "ok", before, after
    return baseline, zeros, "no_descent", before, before

