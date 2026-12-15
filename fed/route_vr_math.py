"""CPU-side, sample-weighted control-variate diagnostics (no model mutation)."""
import numpy as np

METHODS = ('ht_raw', 'cache_last', 'expert_drift', 'pair_drift')
PREDICTORS = METHODS[1:]
EPS = 1e-12


def norm(x):
    return float(np.sqrt(np.einsum('i,i->', x, x, dtype=np.float64)))


def cosine(a, b):
    den = norm(a) * norm(b)
    return float(np.dot(a, b) / den) if den > EPS else float('nan')


def errors(pred, actual):
    a, b = norm(pred), norm(actual)
    err = norm(pred - actual)
    return dict(pred_norm=a, actual_norm=b, error_norm=err,
                squared_error=err**2,
                relative_error=err/b if b > EPS else float('nan'),
                norm_relative_error=abs(a-b)/b if b > EPS else float('nan'),
                cosine=cosine(pred, actual))


def finite_population_variance(residual, p, m):
    """Trace covariance of HT sample mean of residuals under SRSWOR."""
    n = len(p)
    if not 1 <= m <= n:
        raise ValueError('sample size outside population')
    if n == 1 or m == n:
        return 0.0
    x = residual * (n*np.asarray(p, dtype=np.float32))[:, None]
    x -= x.mean(axis=0)
    ss = np.einsum('ij,ij->', x, x, dtype=np.float64)
    return float((1-m/n)*ss/(m*(n-1)))


def ht_estimates(actual, proxy, p, subsets):
    """Identical uniform without-replacement subsets for every estimator.

    p is the fixed *population* mass, not selected-client renormalization.
    The predictions must have been frozen before the current draw.
    """
    p = np.asarray(p, dtype=np.float32)
    n, d = actual.shape
    if proxy.shape != actual.shape or len(p) != n:
        raise ValueError('invalid population arrays')
    residual = actual - proxy
    base = p @ proxy
    out = np.empty((len(subsets), d), dtype=np.float32)
    for j, ids in enumerate(subsets):
        ids = np.asarray(ids, dtype=np.int64)
        out[j] = base + (p[ids] * (n/len(ids))) @ residual[ids]
    return out, finite_population_variance(residual, p, len(subsets[0]))


def sample_fedavg(actual, p, subsets):
    out = np.empty((len(subsets), actual.shape[1]), dtype=np.float32)
    for j, ids in enumerate(subsets):
        ids = np.asarray(ids, dtype=np.int64)
        mass = p[ids].sum()
        if mass <= 0:
            raise ValueError('sample has zero data mass')
        out[j] = (p[ids]/mass) @ actual[ids]
    return out


class RouteCache:
    """One expert. History updated only after scoring the current round.

    Store last raw delta, exposure vector, and the two anchor predictions at
    the client's last visit; no per-client per-pair large-vector cache.
    Templates are exposure-normalized EMA of numerator and denominator.
    """
    def __init__(self, dim, partners, beta=.9):
        if not 0 <= beta < 1:
            raise ValueError('route_vr_beta must be in [0,1)')
        self.dim, self.partners, self.beta = dim, tuple(partners), beta
        self.mass = np.zeros(len(partners)+1, dtype=np.float64)
        self.num = np.zeros((len(partners)+1, dim), dtype=np.float32)
        self.last = {}
        self.round = -1

    def templates(self):
        out = np.zeros_like(self.num)
        np.divide(self.num, self.mass[:, None], out=out, where=self.mass[:, None]>EPS)
        return out

    def predict(self, cid, v=None):
        if cid not in self.last:
            z = np.zeros(self.dim, dtype=np.float32)
            return dict(cache_last=z, expert_drift=z, pair_drift=z)
        old = self.last[cid]
        v = self.templates() if v is None else v
        a = old['exposure'].astype(np.float32)
        return dict(cache_last=old['delta'],
                    expert_drift=old['delta'] + (a.sum()*v[0]-old['anchor_expert']),
                    pair_drift=old['delta'] + (a@v[1:]-old['anchor_pair']))

    def update(self, t, records, p):
        """records: cid -> {'delta','parts','exposure',...}. Only real participants."""
        if t <= self.round:
            raise ValueError('cache rounds must strictly increase')
        old = self.templates()
        self.mass *= self.beta
        self.num *= self.beta
        gain = 1-self.beta
        for cid, r in records.items():
            a, d, parts = r['exposure'], r['delta'], r['parts']
            w = gain*float(p[cid])
            self.mass[0] += w*a.sum()
            self.mass[1:] += w*a
            self.num[0] += w*d
            self.num[1:] += w*parts
        v = self.templates()
        for cid, r in records.items():
            a = r['exposure'].astype(np.float32, copy=True)
            self.last[cid] = dict(round=t, delta=r['delta'].copy(), exposure=a,
                                  anchor_expert=(a.sum()*v[0]), anchor_pair=(a@v[1:]))
        self.round = t
        return old, v
