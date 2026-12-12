"""Conditional normalizing flows for the hidden event variables.

Target space (what the flow models), before standardisation:
    t0 = log(nmpi + u),  u ~ U(0, 1)   dequantised and log-transformed number of MPI
    t1 = bmpi                           impact parameter (2D flow only)

Dequantisation: the flow density integrated over [k, k+1) in nmpi + u is exactly
p(nmpi = k), so discrete probabilities are recovered without approximation.
The log keeps the long tail of nmpi inside the range where the splines act.
"""

import copy
import ctypes
import gc
import sys
from dataclasses import dataclass

import numpy as np
import torch
import zuko


try:
    _LIBC = ctypes.CDLL("libc.so.6") if sys.platform.startswith("linux") else None
except OSError:
    _LIBC = None


def release_memory():
    """Free unreachable objects now and return freed memory to the operating system
    (Linux/glibc). Without this, the many short-lived tensors created while sampling
    fragment the heap and the process keeps growing."""
    gc.collect()
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


def make_targets(nmpi, bmpi=None, rng=None):
    """Raw hidden variables -> flow target space (not yet standardised)."""
    rng = rng or np.random.default_rng()
    cols = [np.log(nmpi + rng.uniform(size=len(nmpi)))]
    if bmpi is not None:
        cols.append(bmpi)
    return np.stack(cols, axis=1)


@dataclass
class TargetScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, t):
        return cls(t.mean(axis=0), t.std(axis=0))

    def __call__(self, t):
        return ((t - self.mean) / self.std).astype(np.float32)

    def inverse(self, s):
        return s * self.std + self.mean


def build_flow(n_targets, n_context=3, transforms=4, hidden=(128, 128), bins=8):
    return zuko.flows.NSF(features=n_targets, context=n_context, transforms=transforms,
                          hidden_features=list(hidden), bins=bins)


def train_flow(flow, x_train, nmpi_train, x_val, t_val, scaler, bmpi_train=None,
               epochs=40, batch_size=4096, lr=1e-3, patience=6, seed=0, verbose=True):
    """Maximum likelihood training. Fresh dequantisation noise every epoch;
    the validation targets `t_val` are fixed so the validation loss is comparable."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(x_train)
    xv, tv = torch.from_numpy(x_val), torch.from_numpy(t_val)

    best, best_state, bad = np.inf, None, 0
    for epoch in range(epochs):
        flow.train()
        tt = torch.from_numpy(scaler(make_targets(nmpi_train, bmpi_train, rng)))
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch_size):
            b = perm[i:i + batch_size]
            loss = -flow(xt[b]).log_prob(tt[b]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
        sched.step()
        val = evaluate_nll(flow, xv, tv)
        if verbose:
            print(f"  epoch {epoch + 1:3d}  val NLL (standardised space) = {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(flow.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    flow.load_state_dict(best_state)
    return flow


@torch.no_grad()
def evaluate_nll(flow, x, t, batch_size=65536):
    flow.eval()
    total = 0.0
    for i in range(0, len(x), batch_size):
        total += -flow(x[i:i + batch_size]).log_prob(t[i:i + batch_size]).sum().item()
    return total / len(x)


@torch.no_grad()
def pmf_1d(flow, x, scaler, k_max, max_points=50_000):
    """Exact p(nmpi = k | x) for a 1D flow.
    A 1D flow is a monotonic map y -> z, so CDF(y) = Phi(z(y)) (or 1 - Phi if decreasing)
    and p(k) = CDF(log(k + 1)) - CDF(log k)."""
    flow.eval()
    edges = np.log(np.arange(1, k_max, dtype=np.float64))          # log 1 ... log(k_max - 1)
    e = torch.from_numpy(((edges - scaler.mean[0]) / scaler.std[0]).astype(np.float32))
    normal = torch.distributions.Normal(0.0, 1.0)
    batch_size = max(1, max_points // len(edges))  # bounds memory: batch_size * n_edges points
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i:i + batch_size])
        dist = flow(xb)
        y = e.view(-1, 1, 1).expand(-1, len(xb), 1)                 # (n_edges, batch, 1)
        z = dist.transform(y)[..., 0]                               # (n_edges, batch)
        if (z[-1] - z[0]).mean() < 0:                               # decreasing map
            z = -z
        cdf = normal.cdf(z).T.double().numpy()                      # (batch, n_edges)
        pmf = np.empty((len(xb), k_max))
        pmf[:, 0] = cdf[:, 0]                                       # mass below nmpi = 1
        pmf[:, 1:k_max - 1] = np.diff(cdf, axis=1)
        pmf[:, k_max - 1] = 1.0 - cdf[:, -1]
        out.append(np.clip(pmf, 0.0, None).astype(np.float32))
        del dist, y, z
        release_memory()
    pmf = np.concatenate(out).astype(np.float64)
    return pmf / pmf.sum(axis=1, keepdims=True)


@torch.no_grad()
def summarize_2d(flow, x, scaler, nmpi_true, b_true, k_max, n_samples=500, max_points=20_000,
                 keep=(), seed=4, progress=None):
    """Evaluate a 2D flow event by event without keeping all posterior samples in memory.

    For each event: the nmpi marginal as a pmf, the PIT and 68% interval of b, the posterior
    mean of b, and the HPD rank of the true point (fraction of posterior samples with a higher
    density than the true value; uniform if the joint posterior is calibrated).
    Samples are kept only for the events listed in `keep` (for plots)."""
    from metrics import pmf_from_samples

    flow.eval()
    n_events = len(x)
    batch = max(1, max_points // n_samples)
    out = {"pmf": np.zeros((n_events, k_max)), "pit_b": np.empty(n_events),
           "b_q16": np.empty(n_events), "b_q84": np.empty(n_events),
           "b_mean": np.empty(n_events), "hpd_rank": np.empty(n_events), "samples": {}}
    t_true = scaler(make_targets(nmpi_true.astype(np.float64), b_true, np.random.default_rng(seed)))
    keep = set(int(k) for k in keep)
    n_batches = -(-n_events // batch)
    for ib, i in enumerate(range(0, n_events, batch)):
        sl = slice(i, min(i + batch, n_events))
        dist = flow(torch.from_numpy(x[sl]))
        s = dist.sample((n_samples,))                              # (S, batch, 2)
        lp_s = dist.log_prob(s).numpy()
        lp_t = dist.log_prob(torch.from_numpy(t_true[sl])).numpy()
        t = scaler.inverse(s.double().numpy())
        n_deq, b = np.exp(t[..., 0]), t[..., 1].copy()
        out["pmf"][sl] = pmf_from_samples(n_deq, k_max)
        out["pit_b"][sl] = np.mean(b < b_true[sl], axis=0)
        out["b_q16"][sl], out["b_q84"][sl] = np.quantile(b, [0.16, 0.84], axis=0)
        out["b_mean"][sl] = b.mean(axis=0)
        out["hpd_rank"][sl] = np.mean(lp_s > lp_t, axis=0)
        for j in keep.intersection(range(sl.start, sl.stop)):
            out["samples"][j] = (n_deq[:, j - sl.start].copy(), b[:, j - sl.start].copy())
        del dist, s, lp_s, lp_t, t, n_deq, b
        release_memory()
        if progress is not None and (ib < 3 or (ib + 1) % max(1, n_batches // 10) == 0):
            progress(ib + 1, n_batches)
    return out


def _summarize_chunk(args):
    """Worker: rebuild the 2D flow from its weights and evaluate one chunk of events."""
    state, scaler, x, nmpi_true, b_true, k_max, n_samples, max_points, keep, seed, threads = args
    torch.set_num_threads(threads)
    flow = build_flow(2)
    flow.load_state_dict(state)
    return summarize_2d(flow, x, scaler, nmpi_true, b_true, k_max, n_samples=n_samples,
                        max_points=max_points, keep=keep, seed=seed)


def summarize_2d_isolated(flow, x, scaler, nmpi_true, b_true, k_max, n_samples=500,
                          max_points=20_000, keep=(), seed=4, chunk=2000, threads=4,
                          progress=None):
    """Same output as `summarize_2d`, but each chunk of events is evaluated in a fresh
    process that exits afterwards. Whatever memory the sampling leaks or fragments on a
    given machine is returned to the system after every chunk, so the peak stays bounded."""
    import multiprocessing as mp

    state = {k: v.detach().cpu() for k, v in flow.state_dict().items()}
    tasks, starts = [], []
    for c, i in enumerate(range(0, len(x), chunk)):
        j = min(i + chunk, len(x))
        tasks.append((state, scaler, x[i:j], nmpi_true[i:j], b_true[i:j], k_max, n_samples,
                      max_points, [k - i for k in keep if i <= k < j], seed + c, threads))
        starts.append(i)
    parts = []
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for n_done, part in enumerate(pool.imap(_summarize_chunk, tasks), start=1):
            parts.append(part)
            if progress is not None:
                progress(n_done, len(tasks))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "samples"}
    out["samples"] = {start + j: v for start, p in zip(starts, parts) for j, v in p["samples"].items()}
    return out


@torch.no_grad()
def log_prob(flow, x, t, batch_size=65536):
    flow.eval()
    return np.concatenate([flow(torch.from_numpy(x[i:i + batch_size]))
                           .log_prob(torch.from_numpy(t[i:i + batch_size])).numpy()
                           for i in range(0, len(x), batch_size)])
