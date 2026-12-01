"""Fit each generator on each training split and save the synthetic data.

Usage: python generate.py --datasets adult bank --seeds 0 1 2 3 4 --out results/synthetic
Each synthetic dataset is written to <out>/<dataset>/seed<k>/<model>.csv; existing files
are skipped, so an interrupted run can be resumed.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from data import DATASETS, Encoder, load, split

MODELS = ["copy", "interpolation", "copula", "ctgan", "tvae"]
LABELS = {"copy": "Copy (reference)", "interpolation": "Interpolation (SMOTE-style)",
          "copula": "Gaussian copula", "ctgan": "CTGAN", "tvae": "TVAE"}
EPOCHS = 300


def interpolation(ds, train, n, rng, k=5):
    """SMOTE-style generator for mixed data: interpolate numerics toward a same-class
    neighbor and copy each categorical from one of the two parents."""
    X = Encoder(ds).fit(train).transform(train)
    out = []
    for _, grp in train.groupby(ds.target):
        idx = grp.index.to_numpy()
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(idx))).fit(X[idx])
        m = int(round(n * len(idx) / len(train)))
        a = rng.choice(len(idx), m)
        nbr = nn.kneighbors(X[idx][a], return_distance=False)[:, 1:]
        b = nbr[np.arange(m), rng.integers(0, nbr.shape[1], m)]
        A = train.loc[idx[a]].reset_index(drop=True)
        B = train.loc[idx[b]].reset_index(drop=True)
        lam = rng.random(m)[:, None]
        new = A.copy()
        new[ds.num] = A[ds.num].to_numpy() + lam * (B[ds.num].to_numpy() - A[ds.num].to_numpy())
        for c in ds.cat:
            pick = rng.random(m) < 0.5
            new.loc[pick, c] = B.loc[pick, c]
        out.append(new)
    out = pd.concat(out, ignore_index=True)
    out[ds.int_cols] = out[ds.int_cols].round()
    return out


def sdv_model(name, ds, train, seed):
    import torch
    from sdv.metadata import Metadata
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

    md = Metadata.detect_from_dataframes({"t": train})
    for c in ds.num:
        md.update_column(c, sdtype="numerical")
    for c in ds.cat:
        md.update_column(c, sdtype="categorical")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if name == "copula":
        model = GaussianCopulaSynthesizer(md)
    elif name == "ctgan":
        model = CTGANSynthesizer(md, epochs=EPOCHS, verbose=False)
    else:
        model = TVAESynthesizer(md, epochs=EPOCHS)
    model.fit({"t": train})
    syn = model.sample(len(train))
    return syn["t"] if isinstance(syn, dict) else syn


def generate(name, ds, train, seed):
    rng = np.random.default_rng(seed)
    if name == "copy":
        return train.sample(len(train), replace=True, random_state=seed).reset_index(drop=True)
    if name == "interpolation":
        return interpolation(ds, train, len(train), rng)
    return sdv_model(name, ds, train, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--data-dir", default=None, help="folder with local copies adult.csv / bank.csv")
    ap.add_argument("--out", default="results/synthetic")
    args = ap.parse_args()
    for dname in args.datasets:
        ds = DATASETS[dname]
        df = load(ds, args.data_dir and str(Path(args.data_dir) / f"{dname}.csv"))
        for seed in args.seeds:
            train = split(df, seed)["train"]
            folder = Path(args.out) / dname / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            for name in args.models:
                path = folder / f"{name}.csv"
                if path.exists():
                    continue
                t0 = time.time()
                syn = generate(name, ds, train, seed)[ds.cols]
                syn.to_csv(path, index=False)
                print(f"{dname} seed{seed} {name}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
