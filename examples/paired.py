"""Paired bootstrap for scores in [0, 1]. Each key is an independent case."""

from collections.abc import Mapping
from math import fsum, isclose
from random import Random
from statistics import quantiles


def paired(baseline, candidate, *, margin, resamples=5000, seed=0):
    """Compare {case_id: score} mappings. Higher is better.

    The effect is candidate minus baseline. A margin of 0.02 means two
    percentage points. Aggregate dependent repeats before calling this.
    Percentile intervals can be misleading for small or constant samples.
    """
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("expected two mappings")
    if baseline.keys() != candidate.keys() or len(baseline) < 2:
        raise ValueError("need identical keys and at least two pairs")
    if type(margin) not in (int, float) or not 0 <= margin <= 1:
        raise ValueError("margin must be a number in [0, 1]")
    if type(resamples) is not int or resamples < 1000:
        raise ValueError("resamples must be an integer >= 1000")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")

    def score(x):
        if type(x) not in (bool, int, float) or not 0 <= x <= 1:
            raise ValueError("scores must be numbers in [0, 1] or booleans")
        return x

    # Pair first. Sorting removes any dependency on mapping insertion order.
    diffs = sorted(score(candidate[k]) - score(baseline[k]) for k in baseline)
    n = len(diffs)
    rng = Random(seed)
    draws = (fsum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    cuts = quantiles(draws, n=40, method="inclusive")
    lo, hi = cuts[0], cuts[-1]
    verdict = "inconclusive"
    if lo > margin and not isclose(lo, margin, rel_tol=0, abs_tol=1e-15):
        verdict = "improved"
    elif hi < -margin and not isclose(hi, -margin, rel_tol=0, abs_tol=1e-15):
        verdict = "regressed"
    return {"n": n, "delta": fsum(diffs) / n, "ci95": (lo, hi),
            "margin": margin, "verdict": verdict}
