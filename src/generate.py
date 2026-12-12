"""Generate pp events with PYTHIA 8 and store per-event observables.

For each event we store the true number of multiparton interactions (nMPI)
and the observables used for inference:
  - nch_mid:   charged-particle multiplicity at mid-rapidity (|eta| < 0.8, pT > 0.15 GeV)
  - meanpt_mid: average pT of those particles (NaN if nch_mid == 0)
  - n_fwd:     forward charged multiplicity in the ALICE V0 acceptance
               (V0A: 2.8 < eta < 5.1, V0C: -3.7 < eta < -1.7)
and the impact parameter of the collision in the MPI model (bmpi, in units of
its average for non-diffractive events), a second hidden variable.

Example (from the repository root):
    python src/generate.py --config configs/monash_13TeV.cmnd \
        --n-events 2000 --out data/test.parquet
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

# Acceptance (adjust to match the thesis if needed)
ETA_MID = 0.8
PT_MIN_MID = 0.15  # GeV
V0A = (2.8, 5.1)
V0C = (-3.7, -1.7)

COLUMNS = ["nmpi", "bmpi", "nch_mid", "meanpt_mid", "n_fwd", "n_v0a", "n_v0c", "seed"]


def run_chunk(args):
    """Run one independent chunk of events with its own random seed."""
    config, n_events, seed = args
    import pythia8mc as p8  # imported here so each worker has its own instance

    pythia = p8.Pythia("", False)  # False: do not print the banner
    pythia.readFile(config)
    pythia.readString("Random:setSeed = on")
    pythia.readString(f"Random:seed = {seed}")
    if not pythia.init():
        raise RuntimeError(f"PYTHIA failed to initialise with {config}")

    rows = np.empty((n_events, len(COLUMNS)), dtype=np.float64)
    n_ok = 0
    while n_ok < n_events:
        if not pythia.next():
            continue
        nch = 0
        sum_pt = 0.0
        n_v0a = 0
        n_v0c = 0
        event = pythia.event
        for i in range(event.size()):
            p = event[i]
            if not (p.isFinal() and p.isCharged()):
                continue
            eta = p.eta()
            if abs(eta) < ETA_MID and p.pT() > PT_MIN_MID:
                nch += 1
                sum_pt += p.pT()
            elif V0A[0] < eta < V0A[1]:
                n_v0a += 1
            elif V0C[0] < eta < V0C[1]:
                n_v0c += 1
        info = pythia.infoPython()
        rows[n_ok] = (
            info.nMPI(),
            info.bMPI(),
            nch,
            sum_pt / nch if nch > 0 else np.nan,
            n_v0a + n_v0c,
            n_v0a,
            n_v0c,
            seed,
        )
        n_ok += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="PYTHIA .cmnd file")
    parser.add_argument("--n-events", type=int, required=True)
    parser.add_argument("--out", required=True, help="output .parquet file")
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=1,
                        help="first seed; chunk k uses seed + k (use different ranges per sample)")
    args = parser.parse_args()

    n_chunks = -(-args.n_events // args.chunk_size)  # ceil division
    sizes = [args.chunk_size] * n_chunks
    sizes[-1] = args.n_events - args.chunk_size * (n_chunks - 1)
    tasks = [(args.config, n, args.seed + k) for k, n in enumerate(sizes)]

    print(f"{args.n_events} events | {n_chunks} chunks | {args.n_jobs} processes | {args.config}")
    t0 = time.time()
    results = []
    done = 0
    with Pool(args.n_jobs) as pool:
        for rows in pool.imap_unordered(run_chunk, tasks):
            results.append(rows)
            done += len(rows)
            rate = done / (time.time() - t0)
            print(f"  {done:>9d}/{args.n_events}  ({rate:.0f} events/s)", flush=True)

    df = pd.DataFrame(np.concatenate(results), columns=COLUMNS)
    for col in ["nmpi", "nch_mid", "n_fwd", "n_v0a", "n_v0c", "seed"]:
        df[col] = df[col].astype(np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Saved {len(df)} events to {args.out} in {time.time() - t0:.0f} s")
    print(df.describe().loc[["mean", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
