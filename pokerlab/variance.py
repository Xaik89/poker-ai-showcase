"""Control variates supplied by the experimenter, fitted on disjoint deals."""

import math

import numpy as np


def se_of(xs, clusters=None):
    """Cluster-robust SE of a row-weighted mean, in the original units."""
    xs = np.asarray(xs, dtype=float)
    if xs.ndim != 1 or len(xs) < 2 or not np.isfinite(xs).all():
        raise ValueError("Need at least two finite observations")
    if clusters is not None:
        if np.shape(clusters) != xs.shape:
            raise ValueError("One deal ID per observation required")
        keys, inv = np.unique(clusters, return_inverse=True)
        if len(keys) < 2:
            raise ValueError("Need at least two independent deals")
        sums = np.bincount(inv, weights=xs)
        cnt = np.bincount(inv)
        m = xs.mean()
        return float(math.sqrt(((sums - cnt * m) ** 2).sum()) / len(xs)
                     * math.sqrt(len(keys) / (len(keys) - 1)))
    return float(xs.std(ddof=1) / math.sqrt(len(xs)))


def cross_fit(payouts, controls, deal_ids):
    """Fit centered OLS on the other half. Keep all rotations of a deal together.

    Controls must have known mean zero. Centering is used to estimate the slope
    only. Do not subtract a fitted intercept from the held-out payouts.
    """
    y = np.asarray(payouts, dtype=float)
    x = np.asarray(controls, dtype=float)
    ids = np.asarray(deal_ids)
    if y.ndim != 1 or ids.shape != y.shape or x.ndim != 2 or len(x) != len(y):
        raise ValueError("Expected N payouts, N x K controls and N deal IDs")
    if not x.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or non-finite observations")
    if ids.dtype.kind not in "iu" or (ids < 0).any():
        raise ValueError("Use nonnegative integer deal IDs")
    out = np.empty_like(y)
    betas = {}
    for fold in (0, 1):
        test = ids % 2 == fold
        train = ~test
        if len(np.unique(ids[train])) < x.shape[1] + 1:
            raise ValueError("Too few independent training deals per fold")
        design = x[train] - x[train].mean(axis=0)
        target = y[train] - y[train].mean()
        beta, _, rank, _ = np.linalg.lstsq(design, -target, rcond=None)
        if rank < x.shape[1]:
            raise ValueError("Control columns are not independent")
        betas[fold] = beta
        out[test] = y[test] + x[test] @ beta
    return out, betas
