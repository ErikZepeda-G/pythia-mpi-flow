"""Train and evaluate the conditional normalizing flows.

    python src/run_flows.py

Two flows, both conditioned on (Nch, <pT>, N_fwd):
  Flow 1D  p(nmpi | x)        validation: must match the MLP classifier
  Flow 2D  p(nmpi, b | x)     joint posterior of the number of MPI and the impact parameter

Run src/run_baselines.py first: the comparison with the classifier reuses its predictions.

Outputs:
    results/flow1d.pt, results/flow2d.pt   trained models with their scalers
    results/metrics_flows.json             metrics per model and sample
    figures/flow_examples.png              posteriors of three events: classifier vs flows
    figures/flow2d_posteriors.png          joint posteriors (nmpi, b) of the same events
    figures/flow_calibration.png           calibration of nmpi, of b and of the joint posterior
    figures/flow2d_information.png         how much the observables constrain nmpi and b
"""

import ctypes
import sys

if sys.platform.startswith("linux"):
    # Fewer malloc arenas: with many CPU threads, glibc keeps one heap per thread and memory
    # fragments quickly while sampling. Must run before torch starts its threads.
    try:
        ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX = 2
    except OSError:
        pass

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import dataset as ds  # noqa: E402
import flows as F  # noqa: E402
import metrics as m  # noqa: E402
import plotting as pl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/monash_13TeV.parquet")
    ap.add_argument("--shifted", default="data/monash_13TeV_CRoff.parquet")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=20000,
                    help="events per sample used for the sample-based 2D evaluation")
    ap.add_argument("--n-samples", type=int, default=500, help="posterior samples per event (2D)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-points", type=int, default=20_000,
                    help="posterior samples processed at once (lower = less memory)")
    ap.add_argument("--load", action="store_true",
                    help="skip training and load results/flow1d.pt and results/flow2d.pt")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                    help="CPU threads for torch (more threads also use more memory)")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    df = ds.load_events(args.data)
    if "bmpi" not in df.columns:
        raise SystemExit("The data has no 'bmpi' column: regenerate it with the current src/generate.py")
    train, val, test = ds.split(df)
    samples = {"test": test}
    if os.path.exists(args.shifted):
        samples["shifted"] = ds.load_events(args.shifted)
    print(f"train {len(train)} | val {len(val)} | " +
          " | ".join(f"{k} {len(v)}" for k, v in samples.items()) + f" | memory {mem()}")

    xs = ds.Scaler.fit(ds.transform(train, ds.FEATURES_ALL))
    x = {k: xs(ds.transform(d, ds.FEATURES_ALL)) for k, d in
         ({"train": train, "val": val} | samples).items()}
    n_tr = train["nmpi"].to_numpy(dtype=np.float64)
    b_tr = train["bmpi"].to_numpy(dtype=np.float64)
    results, store = [], {}

    # ---------------- Flow 1D: p(nmpi | x) ----------------
    ts1 = F.TargetScaler.fit(F.make_targets(n_tr, rng=np.random.default_rng(1)))
    tv1 = ts1(F.make_targets(val["nmpi"].to_numpy(float), rng=np.random.default_rng(2)))
    flow1 = train_or_load(F.build_flow(1), "results/flow1d.pt", args.load, "Flow 1D",
                          lambda f: F.train_flow(f, x["train"], n_tr, x["val"], tv1, ts1,
                                                 epochs=args.epochs, seed=args.seed),
                          ts1, xs)
    for s, d in samples.items():
        t0 = time.time()
        pmf = F.pmf_1d(flow1, x[s], ts1, ds.K_MAX)
        print(f"Flow 1D evaluation on {s}: {time.time() - t0:.0f} s | memory {mem()}", flush=True)
        store[f"Flow 1D|{s}"] = pmf
        results.append(m.summary(pmf, ds.target(d), "Flow 1D") | {"sample": s})

    # ---------------- Flow 2D: p(nmpi, b | x) ----------------
    ts2 = F.TargetScaler.fit(F.make_targets(n_tr, b_tr, np.random.default_rng(1)))
    tv2 = ts2(F.make_targets(val["nmpi"].to_numpy(float), val["bmpi"].to_numpy(float),
                             np.random.default_rng(2)))
    flow2 = train_or_load(F.build_flow(2), "results/flow2d.pt", args.load, "Flow 2D",
                          lambda f: F.train_flow(f, x["train"], n_tr, x["val"], tv2, ts2,
                                                 bmpi_train=b_tr, epochs=args.epochs, seed=args.seed),
                          ts2, xs)

    rng = np.random.default_rng(3)
    for s, d in samples.items():
        idx = np.sort(rng.choice(len(d), size=min(args.n_eval, len(d)), replace=False))
        keep = pick_examples(d, idx) if s == "test" else []
        t0 = time.time()
        y = ds.target(d.iloc[idx])
        b_true = d["bmpi"].to_numpy(float)[idx]
        ev = F.summarize_2d_isolated(
            flow2, x[s][idx], ts2, y, b_true, ds.K_MAX, n_samples=args.n_samples,
            max_points=args.max_points, keep=keep, threads=args.threads,
            progress=lambda i, n: print(f"    {s}: chunk {i}/{n} done | memory {mem()}", flush=True))

        # nmpi marginal (same metrics as every other model)
        r = m.summary(ev["pmf"], y, "Flow 2D") | {"sample": s, "n_events": len(idx)}
        # A pmf estimated from a finite number of samples biases the NLL upwards:
        # report it under another name so it is not compared with the exact NLLs.
        r["nll_from_samples"] = r.pop("nll")
        results.append(r)
        # b marginal (continuous: PIT = fraction of samples below the true value)
        results.append({
            "model": "Flow 2D (b)", "sample": s, "n_events": len(idx),
            "coverage_68": m.coverage_at(ev["pit_b"], 0.68),
            "coverage_95": m.coverage_at(ev["pit_b"], 0.95),
            "mean_width_68": float(np.mean(ev["b_q84"] - ev["b_q16"])),
            "bias": float(np.mean(ev["b_mean"] - b_true)),
            "spread": float(np.std(ev["b_mean"] - b_true)),
            "prior_width_68": float(np.subtract(*np.quantile(b_tr, [0.84, 0.16]))),
        })
        # joint: HPD coverage from the rank of the true point's density
        results.append({
            "model": "Flow 2D (joint HPD)", "sample": s, "n_events": len(idx),
            "coverage_68": float(np.mean(ev["hpd_rank"] <= 0.68)),
            "coverage_95": float(np.mean(ev["hpd_rank"] <= 0.95)),
        })
        store |= {f"idx|{s}": idx, f"Flow 2D|{s}": ev["pmf"], f"pit_b|{s}": ev["pit_b"],
                  f"hpd|{s}": ev["hpd_rank"], f"wb|{s}": ev["b_q84"] - ev["b_q16"]}
        if s == "test":
            store["examples"] = ev["samples"]
        print(f"Flow 2D evaluation on {s}: {time.time() - t0:.0f} s | memory {mem()}", flush=True)

    with open("results/metrics_flows.json", "w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    baselines = (dict(np.load("results/predictions_baselines.npz"))
                 if os.path.exists("results/predictions_baselines.npz") else {})
    make_figures(samples, store, baselines, train)


def mem():
    """Resident memory of this process in GB (Linux), for progress messages."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return f"{int(line.split()[1]) / 1e6:.1f} GB"
    except OSError:
        pass
    return "n/a"


def train_or_load(flow, path, load, name, train_fn, target_scaler, x_scaler):
    """Train and save a flow, or load it from a previous run (--load)."""
    if load:
        ckpt = torch.load(path, weights_only=False)
        flow.load_state_dict(ckpt["state"])
        print(f"{name}: loaded from {path}")
        return flow
    print(name)
    t0 = time.time()
    flow = train_fn(flow)
    print(f"{name}: trained in {time.time() - t0:.0f} s")
    torch.save({"state": flow.state_dict(), "target_scaler": target_scaler, "x_scaler": x_scaler},
               path)
    return flow


def pick_examples(d, idx):
    """Three events from the evaluated subset: low, typical and very high multiplicity."""
    nch = d["nch_mid"].to_numpy()[idx]
    targets = [5, 20, np.quantile(nch, 0.995)]
    return [int(np.argmin(np.abs(nch - t) + 1e-6 * np.arange(len(nch)))) for t in targets]


def hpd_level(h, mass=0.68):
    """Density threshold of the highest-density region holding `mass` of a 2D histogram."""
    v = np.sort(h.ravel())[::-1]
    c = np.cumsum(v) / v.sum()
    return v[np.searchsorted(c, mass)]


def make_figures(samples, store, baselines, train):
    import matplotlib.pyplot as plt
    pl.setup()
    test = samples["test"]
    idx = store["idx|test"]
    ex = pick_examples(test, idx)                      # positions inside the evaluated subset
    k = np.arange(ds.K_MAX)

    def title(j):
        r = test.iloc[idx[j]]
        return (f"$N_{{ch}}$ = {int(r.nch_mid)}, $\\langle p_T\\rangle$ = {r.meanpt_mid:.2f} GeV, "
                f"$N_{{fwd}}$ = {int(r.n_fwd)}")

    # Figure 1: posteriors of three events, classifier vs flows
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=False)
    for ax, j in zip(axes, ex):
        i = idx[j]
        if "MLP classifier|test" in baselines:
            ax.bar(k, baselines["MLP classifier|test"][i], width=0.9, alpha=0.35,
                   color=pl.COLORS["MLP classifier"], label="MLP classifier")
        ax.plot(k, store["Flow 1D|test"][i], "o-", ms=3.5, color=pl.COLORS["Flow 1D"], label="Flow 1D")
        ax.plot(k, store["Flow 2D|test"][j], "s--", ms=3, lw=1.2, color=pl.COLORS["Flow 2D"],
                label="Flow 2D (marginal)")
        ax.axvline(test["nmpi"].iloc[i], color=pl.TEXT, lw=1, ls=":", label="true $N_{MPI}$")
        ax.set(xlabel="$N_{\\mathrm{MPI}}$", xlim=(0, 35), title=title(j))
        ax.title.set_fontsize(8.5)
    axes[0].set_ylabel("posterior probability")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("figures/flow_examples.png")
    plt.close(fig)

    # Figure 2: joint posteriors (nmpi, b) of the same events, prior as reference
    bins = [np.arange(0.5, 36.5, 1.0), np.linspace(0, 2.6, 40)]
    h_prior, _, _ = np.histogram2d(train["nmpi"], train["bmpi"], bins=bins)
    cx, cy = 0.5 * (bins[0][1:] + bins[0][:-1]), 0.5 * (bins[1][1:] + bins[1][:-1])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, j in zip(axes, ex):
        i = idx[j]
        n_s, b_s = store["examples"][j]
        h, _, _ = np.histogram2d(np.floor(n_s), b_s, bins=bins)
        ax.pcolormesh(bins[0], bins[1], h.T, cmap="Purples", shading="flat")
        ax.contour(cx, cy, h_prior.T, levels=[hpd_level(h_prior)], colors=pl.MUTED,
                   linewidths=1, linestyles="--")
        ax.plot(test["nmpi"].iloc[i], test["bmpi"].iloc[i], marker="X", ms=9, color="#f47230",
                markeredgecolor="white", markeredgewidth=0.8, ls="none", label="true value")
        ax.set(xlabel="$N_{\\mathrm{MPI}}$", xlim=(0, 35), ylim=(0, 2.6), title=title(j))
        ax.title.set_fontsize(8.5)
        ax.grid(False)
    axes[0].set_ylabel("impact parameter $b$ (units of $\\langle b\\rangle$)")
    axes[0].plot([], [], color=pl.MUTED, ls="--", label="prior, 68% region")
    axes[0].legend(loc="upper right")
    fig.text(0.5, -0.04, "Shading: posterior samples of the 2D flow for each event.",
             ha="center", fontsize=7.5, color=pl.MUTED)
    fig.tight_layout()
    fig.savefig("figures/flow2d_posteriors.png")
    plt.close(fig)

    # Figure 3: calibration of the nmpi marginal, of b and of the joint posterior
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    styles = [("test", "-", "Monash (test)"), ("shifted", "--", "CR off (shifted)")]
    styles = [s for s in styles if f"hpd|{s[0]}" in store]
    for s, ls, label in styles:
        sub = store[f"idx|{s}"]
        y = ds.target(samples[s].iloc[sub])
        for name, pmf in [("MLP classifier", baselines.get(f"MLP classifier|{s}")),
                          ("Flow 1D", store.get(f"Flow 1D|{s}")), ("Flow 2D", store[f"Flow 2D|{s}"])]:
            if pmf is None:
                continue
            pmf = pmf if name == "Flow 2D" else pmf[sub]
            lv, cov = m.coverage_curve(m.randomized_pit(pmf.astype(float), y))
            axes[0].plot(lv, cov, ls=ls, color=pl.COLORS[name], label=f"{name}" if s == "test" else None)
        axes[1].hist(store[f"pit_b|{s}"], bins=20, range=(0, 1), density=True, histtype="step",
                     lw=1.5, ls=ls, color=pl.COLORS["Flow 2D"], label=label)
        lv = np.linspace(0.05, 0.95, 19)
        axes[2].plot(lv, [np.mean(store[f"hpd|{s}"] <= a) for a in lv], ls=ls,
                     color=pl.COLORS["Flow 2D"], label=label)
    for ax in (axes[0], axes[2]):
        pl.diagonal(ax, 0, 1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="nominal credibility", ylabel="empirical coverage")
    axes[0].set_title("$N_{\\mathrm{MPI}}$: coverage (solid Monash, dashed CR off)")
    axes[0].title.set_fontsize(9)
    axes[0].legend(loc="upper left")
    axes[1].axhline(1.0, color=pl.MUTED, lw=1, ls=":")
    axes[1].set(xlim=(0, 1), xlabel="PIT of $b$", ylabel="density", title="$b$: PIT (flat = calibrated)")
    axes[1].legend(loc="upper right")
    axes[2].set_title("Joint ($N_{\\mathrm{MPI}}$, $b$): HPD coverage")
    fig.tight_layout()
    fig.savefig("figures/flow_calibration.png")
    plt.close(fig)

    # Figure 4: what the observables tell us, versus multiplicity
    nch = test["nch_mid"].to_numpy()[idx]
    edges = np.array([1, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 70, 100])
    centers = 0.5 * (edges[1:] + edges[:-1])
    q = m.quantiles(store["Flow 2D|test"])
    w_n = (q[0.84] - q[0.16]).astype(float)
    prior_n = np.subtract(*np.quantile(train["nmpi"], [0.84, 0.16]))
    prior_b = np.subtract(*np.quantile(train["bmpi"], [0.84, 0.16]))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    for ax, w, prior, lab in [(axes[0], w_n, prior_n, "$N_{\\mathrm{MPI}}$"),
                              (axes[1], store["wb|test"], prior_b, "$b$")]:
        mean, _, _ = m.binned_profile(nch.astype(float), w, edges)
        ax.plot(centers, mean, "o-", color=pl.COLORS["Flow 2D"], label="posterior")
        ax.axhline(prior, color=pl.MUTED, ls="--", lw=1, label="prior")
        ax.set(xscale="log", xlabel="$N_{ch}$ (|$\\eta$| < 0.8)", ylabel=f"68% interval width of {lab}",
               title=f"Uncertainty on {lab} vs multiplicity", ylim=(0, None))
        ax.set_xticks([2, 5, 10, 20, 50, 100], labels=["2", "5", "10", "20", "50", "100"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig("figures/flow2d_information.png")
    plt.close(fig)
    print("Figures saved in figures/")


if __name__ == "__main__":
    main()
