"""Sphere geometry, R5 negative-conflict optimization and D2-D4 controls."""
from __future__ import annotations

import math

import torch

EPS = 1e-12
TOL = 1e-5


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


def independent_step(sphere, history, weights, cap):
    """Backtrack along the sphere until negative conflict strictly decreases."""
    scores = history @ sphere.d

    def loss(s):
        return float(weights @ s.clamp_max(0).square())

    before = loss(scores)
    angle, status = 0., "no_descent"
    candidate = sphere.d
    coeff = weights * (-scores).clamp_min(0)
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
            if loss(trial) < before and sphere.valid(proposal):
                candidate, angle, status = proposal, a, "ok"
                break
    return candidate, angle, status, before, loss(history @ candidate)


def mean_alignment_step(sphere, history, weights, cap):
    """D2 uses weighted mean alignment for both direction and acceptance."""
    scores = history @ sphere.d
    before = float(weights @ scores.clamp_max(0).square())
    tangent = sphere.tangent(weights @ history)
    size = float(tangent.norm())
    if size <= EPS:
        return sphere.d, 0., "zero_tangent", before, before
    unit = tangent / size
    for k in range(6):
        angle = cap / 2**k
        proposal = sphere.rotate(unit, angle)
        trial = history @ proposal
        if float(weights @ (trial - scores)) > 0 and sphere.valid(proposal):
            after = float(weights @ trial.clamp_max(0).square())
            return proposal, angle, "ok", before, after
    return sphere.d, 0., "no_descent", before, before


def random_sphere_step(sphere, angle, seed):
    """D3 never consults the cached directions or the historical loss."""
    if angle == 0:
        return sphere.d, 0., "replay_zero"
    gen = torch.Generator(device=sphere.d.device).manual_seed(seed)
    noise = torch.randn(sphere.d.shape, dtype=sphere.d.dtype,
                        device=sphere.d.device, generator=gen)
    tangent = sphere.tangent(noise)
    size = float(tangent.norm())
    if size <= EPS:
        return sphere.d, 0., "zero_tangent"
    proposal = sphere.rotate(tangent / size, angle)
    if not torch.isfinite(proposal).all() or not sphere.valid(proposal):
        return sphere.d, 0., "invalid_projection_or_norm"
    return proposal, angle, "ok"


def euclidean_step(sphere, history, weights, angle):
    """D4 matches the angle of q but allows its length to grow by sec(angle)."""
    if angle == 0:
        return sphere.d, 0., "replay_zero"
    coeff = weights * (-(history @ sphere.d)).clamp_min(0)
    tangent = sphere.tangent(coeff @ history)
    size = float(tangent.norm())
    if size <= EPS:
        return sphere.d, 0., "zero_tangent"
    proposal = sphere.d + (sphere.radius * math.tan(angle)) * (tangent / size)
    if not torch.isfinite(proposal).all() or not sphere.errors(proposal)[0] <= TOL:
        return sphere.d, 0., "invalid_projection"
    return proposal, angle, "ok"


GEOMETRY = ("M1", "M2", "M3", "M4")


def geometry_step(sphere, history, weights, cap, mode):
    """Match the A6 chord budget, then apply only the selected constraints.

    The returned angle is the accepted *budget*, not a measured rotation.
    """
    if mode not in GEOMETRY:
        raise ValueError(mode)
    scores = history @ sphere.d
    before = float(weights @ scores.clamp_max(0).square())
    v = (weights * (-scores).clamp_min(0)) @ history
    if mode == "M3":
        v = sphere.tangent(v)
    elif mode != "M1":
        v = sphere.null(v)
    length = float(v.norm())
    if length <= EPS or sphere.radius <= EPS:
        return sphere.d, 0., "zero_direction", before, before
    unit = v / length
    for k in range(6):
        budget = cap / 2**k
        delta = (2 * sphere.radius * math.sin(budget / 2)) * unit
        if mode == "M4":
            raw = sphere.q + delta
            size = float(raw.norm())
            if size <= EPS:
                continue
            delta = raw * (sphere.radius / size) - sphere.q
        proposal = sphere.d + delta
        if not torch.isfinite(proposal).all():
            continue
        if mode != "M1":
            drift, relative = sphere.errors(proposal)
            if drift > TOL or (mode == "M4" and relative > TOL):
                continue
        after = float(weights @ (history @ proposal).clamp_max(0).square())
        if after < before:
            return proposal, budget, "ok", before, after
    return sphere.d, 0., "no_descent", before, before
