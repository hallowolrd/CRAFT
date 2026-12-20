"""Fixed-projection sphere and negative-conflict step for R5-B and R5-C."""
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
