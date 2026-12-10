"""Load the PYTHIA event samples and build train/val/test splits.

Target: the true number of multiparton interactions (nmpi), an integer >= 1.
Features (event-level observables):
    nch_mid    charged multiplicity at mid-rapidity
    meanpt_mid mean pT of those particles
    n_fwd      forward (V0A + V0C) charged multiplicity
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES_ALL = ["nch_mid", "meanpt_mid", "n_fwd"]
FEATURES_THESIS = ["nch_mid", "meanpt_mid"]  # the two variables used in the M.Sc. thesis (TMVA BDT)
TARGET = "nmpi"
K_MAX = 50  # posterior support: nmpi = 0 ... K_MAX - 1 (larger values are clipped)


def load_events(path, min_nch=1):
    """Read a parquet file and keep events with at least `min_nch` mid-rapidity particles
    (so that <pT> is defined). Rows are sorted so the split does not depend on the order
    in which the parallel generation chunks finished."""
    df = pd.read_parquet(path)
    df = df[df["nch_mid"] >= min_nch]
    df = df.sort_values(list(df.columns), kind="mergesort").reset_index(drop=True)
    return df


def split(df, fractions=(0.70, 0.15, 0.15), seed=42):
    """Deterministic random split into train / val / test DataFrames."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_train = int(fractions[0] * len(df))
    n_val = int(fractions[1] * len(df))
    return (df.iloc[idx[:n_train]].reset_index(drop=True),
            df.iloc[idx[n_train:n_train + n_val]].reset_index(drop=True),
            df.iloc[idx[n_train + n_val:]].reset_index(drop=True))


def transform(df, features):
    """Raw observables -> network inputs. Multiplicities are log-transformed."""
    cols = []
    for f in features:
        x = df[f].to_numpy(dtype=np.float64)
        cols.append(np.log1p(x) if f in ("nch_mid", "n_fwd", "n_v0a", "n_v0c") else x)
    return np.stack(cols, axis=1)


@dataclass
class Scaler:
    """Standardisation fitted on the training set only."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x):
        return cls(x.mean(axis=0), x.std(axis=0) + 1e-12)

    def __call__(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)


def target(df):
    return np.clip(df[TARGET].to_numpy(dtype=np.int64), 0, K_MAX - 1)
