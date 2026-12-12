"""Train and evaluate the baselines.

    python src/run_baselines.py --data data/monash_13TeV.parquet \
        --shifted data/monash_13TeV_CRoff.parquet

Outputs:
    results/metrics_baselines.json   scalar metrics per model and sample
    results/predictions_baselines.npz test-set predictions (reused by the flow comparison)
    figures/baselines_profile.png    point predictions vs true nmpi, and the reverse view
    figures/baselines_calibration.png coverage curve and PIT histogram of the classifier
"""

import argparse
import json
import os
import time

import numpy as np

import dataset as ds
import metrics as m
import plotting as pl
from baselines import classifier_pmf, train_bdt, train_classifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/monash_13TeV.parquet")
    ap.add_argument("--shifted", default="data/monash_13TeV_CRoff.parquet",
                    help="sample with a different PYTHIA model, used only for evaluation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    df = ds.load_events(args.data)
    train, val, test = ds.split(df)
    shifted = ds.load_events(args.shifted) if os.path.exists(args.shifted) else None
    print(f"train {len(train)} | val {len(val)} | test {len(test)}"
          + (f" | shifted {len(shifted)}" if shifted is not None else ""))
    y_tr, y_va, y_te = ds.target(train), ds.target(val), ds.target(test)

    samples = {"test": test} | ({"shifted": shifted} if shifted is not None else {})
    preds = {"y_test": y_te}
    if shifted is not None:
        preds["y_shifted"] = ds.target(shifted)
    results = []

    # 1. BDT point estimates (thesis variables, then all three observables)
    for name, feats in [("BDT (Nch, <pT>)", ds.FEATURES_THESIS), ("BDT (3 obs.)", ds.FEATURES_ALL)]:
        t0 = time.time()
        bdt = train_bdt(ds.transform(train, feats), y_tr, seed=args.seed)
        for s, d in samples.items():
            p = bdt.predict(ds.transform(d, feats))
            preds[f"{name}|{s}"] = p
            y = preds[f"y_{s}"]
            results.append({"model": name, "sample": s,
                            "rmse_point": float(np.sqrt(np.mean((p - y) ** 2))),
                            "bias": float(np.mean(p - y)), "spread": float(np.std(p - y))})
        print(f"{name}: trained in {time.time() - t0:.0f} s")

    # 2. MLP classifier -> full discrete posterior
    scaler = ds.Scaler.fit(ds.transform(train, ds.FEATURES_ALL))
    splits = {"train": train, "val": val} | samples
    x = {k: scaler(ds.transform(d, ds.FEATURES_ALL)) for k, d in splits.items()}
    t0 = time.time()
    clf = train_classifier(x["train"], y_tr, x["val"], y_va, n_classes=ds.K_MAX, seed=args.seed)
    print(f"MLP classifier: trained in {time.time() - t0:.0f} s")
    for s in samples:
        pmf = classifier_pmf(clf, x[s])
        preds[f"MLP classifier|{s}"] = pmf.astype(np.float32)
        results.append(m.summary(pmf, preds[f"y_{s}"], "MLP classifier") | {"sample": s})

    # Coverage in bins of the observed multiplicity (calibration must hold for every x)
    pit = m.randomized_pit(preds["MLP classifier|test"].astype(np.float64), y_te)
    nch_bins = [1, 5, 10, 20, 30, 50, 1000]
    which = np.digitize(test["nch_mid"].to_numpy(), nch_bins) - 1
    cov_bins = {f"nch {nch_bins[b]}-{nch_bins[b + 1] - 1}":
                m.coverage_at(pit[which == b], 0.68) for b in range(len(nch_bins) - 1)
                if (which == b).sum() > 50}

    with open("results/metrics_baselines.json", "w") as f:
        json.dump({"models": results, "classifier_coverage68_by_nch": cov_bins}, f, indent=2)
    np.savez_compressed("results/predictions_baselines.npz", **preds)
    for r in results:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("68% coverage by Nch bin:", {k: round(v, 3) for k, v in cov_bins.items()})

    make_figures(preds, has_shifted=shifted is not None)


def make_figures(preds, has_shifted):
    import matplotlib.pyplot as plt
    pl.setup()
    y = preds["y_test"]
    clf_mean = m.posterior_mean(preds["MLP classifier|test"].astype(np.float64))
    points = {"BDT (Nch, <pT>)": preds["BDT (Nch, <pT>)|test"],
              "BDT (3 obs.)": preds["BDT (3 obs.)|test"],
              "MLP classifier": clf_mean}

    # Figure 1: two views of the same predictions
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    bins = np.arange(0.5, 31.5, 1.0)
    centers = 0.5 * (bins[1:] + bins[:-1])
    ax = axes[0]
    pl.diagonal(ax, 0, 30, "ideal")
    for name, p in points.items():
        mean, _, _ = m.binned_profile(y, p, bins)
        ax.plot(centers, mean, "o-", color=pl.COLORS[name], label=name)
    ax.set(xlabel="true $N_{\\mathrm{MPI}}$", ylabel="mean prediction",
           title="Binned in true $N_{\\mathrm{MPI}}$", xlim=(0, 30), ylim=(0, 30))
    ax.legend(loc="upper left")
    ax = axes[1]
    pl.diagonal(ax, 0, 30)
    for name, p in points.items():
        mean, _, _ = m.binned_profile(p, y.astype(float), bins)
        ax.plot(centers, mean, "o-", color=pl.COLORS[name])
    ax.set(xlabel="predicted $N_{\\mathrm{MPI}}$", ylabel="mean true $N_{\\mathrm{MPI}}$",
           title="Binned in prediction", xlim=(0, 30), ylim=(0, 30))
    fig.text(0.5, -0.09, "Left: shrinkage toward the prior mean is expected for any estimate of "
             "E[N | obs.]. Right: the same estimates are unbiased when binned in the prediction.",
             ha="center", fontsize=7.5, color=pl.MUTED)
    fig.savefig("figures/baselines_profile.png")
    plt.close(fig)

    # Figure 2: calibration of the classifier posterior
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    color = pl.COLORS["MLP classifier"]
    sample_style = [("test", "-", "Monash (test)")] + (
        [("shifted", "--", "CR off (shifted)")] if has_shifted else [])
    for s, ls, label in sample_style:
        pmf = preds[f"MLP classifier|{s}"].astype(np.float64)
        pit = m.randomized_pit(pmf, preds[f"y_{s}"])
        lv, cov = m.coverage_curve(pit)
        axes[0].plot(lv, cov, ls=ls, color=color, label=label)
        axes[1].hist(pit, bins=20, range=(0, 1), density=True, histtype="step",
                     ls=ls, lw=1.5, color=color, label=label)
    pl.diagonal(axes[0], 0, 1, "ideal")
    axes[0].set(xlabel="nominal credibility", ylabel="empirical coverage",
                title="Coverage of central intervals", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(loc="upper left")
    axes[1].axhline(1.0, color=pl.MUTED, lw=1, ls=":")
    axes[1].set(xlabel="randomised PIT", ylabel="density", title="PIT (flat = calibrated)",
                xlim=(0, 1))
    fig.savefig("figures/baselines_calibration.png")
    plt.close(fig)
    print("Figures saved in figures/")


if __name__ == "__main__":
    main()
