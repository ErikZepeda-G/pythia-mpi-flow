"""Metrics for per-event posteriors over the (integer) number of MPI.

Every probabilistic model is evaluated through the same object: a matrix `pmf`
of shape (n_events, K_MAX) where pmf[i, k] = p(nmpi = k | observables of event i).
A sample-based model (e.g. a normalizing flow) is converted with `pmf_from_samples`.
"""

import numpy as np


def pmf_from_samples(samples, k_max):
    """samples: (n_samples, n_events) real-valued draws of the dequantised target
    (nmpi + u, u ~ U(0,1)). Returns the (n_events, k_max) probability matrix."""
    k = np.clip(np.floor(samples).astype(np.int64), 0, k_max - 1)
    n_samples, n_events = k.shape
    pmf = np.zeros((n_events, k_max))
    np.add.at(pmf, (np.tile(np.arange(n_events), n_samples), k.ravel()), 1.0)
    return pmf / n_samples


def nll(pmf, y, eps=1e-12):
    """Mean negative log-likelihood of the true values (lower is better)."""
    return float(-np.mean(np.log(pmf[np.arange(len(y)), y] + eps)))


def quantiles(pmf, qs=(0.16, 0.5, 0.84)):
    """Per-event quantiles of a discrete posterior (smallest k with CDF >= q)."""
    cdf = np.cumsum(pmf, axis=1)
    return {q: np.argmax(cdf >= q - 1e-9, axis=1) for q in qs}


def posterior_mean(pmf):
    return pmf @ np.arange(pmf.shape[1])


def randomized_pit(pmf, y, seed=0):
    """Randomised probability integral transform for discrete targets:
    u = F(y-1) + v * p(y), v ~ U(0,1). If the posteriors are calibrated, u ~ U(0,1)."""
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(pmf, axis=1)
    idx = np.arange(len(y))
    below = np.where(y > 0, cdf[idx, np.maximum(y - 1, 0)], 0.0)
    return below + rng.uniform(size=len(y)) * pmf[idx, y]


def coverage_curve(pit, levels=np.linspace(0.05, 0.95, 19)):
    """Empirical coverage of central credible intervals vs nominal level.
    A calibrated model lies on the diagonal."""
    return levels, np.array([np.mean(np.abs(pit - 0.5) <= a / 2) for a in levels])


def coverage_at(pit, level):
    return float(np.mean(np.abs(pit - 0.5) <= level / 2))


def binned_profile(x, values, bins):
    """Mean and standard deviation of `values` in bins of `x` (empty bins -> NaN)."""
    which = np.digitize(x, bins) - 1
    n_bins = len(bins) - 1
    mean = np.full(n_bins, np.nan)
    std = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = which == b
        count[b] = sel.sum()
        if count[b] >= 20:
            mean[b] = values[sel].mean()
            std[b] = values[sel].std()
    return mean, std, count


def summary(pmf, y, name):
    """Scalar metrics for one model, as a JSON-serialisable dict."""
    pit = randomized_pit(pmf, y)
    q = quantiles(pmf)
    return {
        "model": name,
        "nll": nll(pmf, y),
        "coverage_68": coverage_at(pit, 0.68),
        "coverage_95": coverage_at(pit, 0.95),
        "mean_width_68": float(np.mean(q[0.84] - q[0.16])),
        "rmse_posterior_mean": float(np.sqrt(np.mean((posterior_mean(pmf) - y) ** 2))),
        "bias": float(np.mean(posterior_mean(pmf) - y)),
        "spread": float(np.std(posterior_mean(pmf) - y)),
    }
