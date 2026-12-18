"""Conflict-aware projection for nonzero client updates."""
import torch
MODES = ('original', 'soft', 'fixed', 'adaptive_ref', 'full')


def project(g, p, h, mode, tau, original=None):
    """p is normalized sample mass. original is the unmodified baseline result."""
    if mode not in MODES or tau <= 0:
        raise ValueError((mode, tau))
    norms = torch.linalg.norm(g, 2, 1)
    U = g / norms[:, None]
    gram = U @ U.T
    pairs = torch.triu(p[:, None] * p[None, :], 1)
    mass = pairs.sum()
    negative = torch.clip(-gram, 0., 1.)
    C = (pairs * negative).sum() / torch.clip(mass, 1e-30, None)
    a = p @ g
    size = torch.linalg.norm(a)
    scale = p @ norms
    valid = size > 1e-6 * scale
    consensus = torch.where(valid, a / torch.clip(size, 1e-30, None), h)
    gate = C / (C + tau)
    alpha = {'soft': 1., 'fixed': .5}.get(mode, gate)
    mu = 1. + 18. * gate if mode == 'full' else 10.
    if mode == 'original':
        if original is None:
            raise ValueError('missing baseline')
        d = original
        alpha, mu = 1., None
    else:
        v = (1. - alpha) * consensus + alpha * h
        lhs = gram.clone()

        lhs.diagonal().add_(1. / mu)
        d = v + U.T @ torch.linalg.solve(lhs, p - U @ v)
    length = torch.linalg.norm(d)
    cosine = (a @ d) / torch.clip(size * length, 1e-30, None)
    stats = dict(C=C, A=1.-size/scale, neg_fraction=(pairs*(gram < 0)).sum()/torch.clip(mass,1e-30,None),
                 gate=gate, alpha=alpha, mu=mu, norm=length,
                 cos_avg=torch.clip(cosine,-1.,1.) if valid and length > 0 else None,
                 residual=torch.linalg.norm(U @ d - p))
    return d, stats
