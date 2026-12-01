"""Evaluate saved synthetic datasets: utility, aggregate privacy checks, and record-level
membership inference risk for typical vs. outlier records.

Usage:
  python evaluate.py main    --syn results/synthetic --out results/final
  python evaluate.py planted --syn results/synthetic --out results/final

`main` evaluates every saved synthetic dataset under three outlier definitions and three
attacks. `planted` takes TVAE and CTGAN output and replaces a few rows with near-copies of
outlier training records, to test whether the aggregate checks notice.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

from data import DATASETS, Encoder, load, split

OUTLIER_DEFS = {"knn10": ("knn", 0.10), "knn5": ("knn", 0.05), "iforest10": ("iforest", 0.10)}
ATTACKS = ["nn", "knn5", "calibrated"]
PLANT_COUNTS = [0, 12, 25, 50, 100, 250]
FPR = 0.01


# ---------------------------------------------------------------- utility
def tstr(ds, syn, test):
    feats = [c for c in ds.cols if c != ds.target]
    cats = [c for c in ds.cat if c != ds.target]
    Xs, Xt = syn[feats].copy(), test[feats].copy()
    for c in cats:
        levels = sorted(set(Xs[c]) | set(Xt[c]))
        Xs[c] = pd.Categorical(Xs[c], categories=levels)
        Xt[c] = pd.Categorical(Xt[c], categories=levels)
    ys = (syn[ds.target] == ds.positive).astype(int)
    yt = (test[ds.target] == ds.positive).astype(int)
    if ys.nunique() < 2:
        return np.nan, np.nan
    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
    clf.fit(Xs, ys)
    return roc_auc_score(yt, clf.predict_proba(Xt)[:, 1]), f1_score(yt, clf.predict(Xt))


# ---------------------------------------------------------------- outliers
def outlier_masks(enc, parts):
    """Outlier flags for training and holdout records under each definition, scored
    against the reference set (which no generator or attack sees)."""
    R = enc.transform(parts["ref"])
    Tr, Ho = enc.transform(parts["train"]), enc.transform(parts["holdout"])
    knn = NearestNeighbors(n_neighbors=10).fit(R)
    iso = IsolationForest(n_estimators=200, random_state=0).fit(R)
    scores = {"knn": lambda X: knn.kneighbors(X)[0].mean(axis=1),
              "iforest": lambda X: -iso.score_samples(X)}
    masks = {}
    for name, (kind, frac) in OUTLIER_DEFS.items():
        s_tr, s_ho = scores[kind](Tr), scores[kind](Ho)
        cut = np.quantile(np.r_[s_tr, s_ho], 1 - frac)
        masks[name] = (s_tr > cut, s_ho > cut)
    return masks


# ---------------------------------------------------------------- privacy
class Context:
    """Everything about one (dataset, seed) split that does not depend on the synthetic data."""

    def __init__(self, ds, df, seed):
        self.ds, self.seed = ds, seed
        self.parts = split(df, seed)
        self.enc = Encoder(ds).fit(self.parts["train"])
        self.Tr = self.enc.transform(self.parts["train"])
        self.Ho = self.enc.transform(self.parts["holdout"])
        self.masks = outlier_masks(self.enc, self.parts)
        # calibration: how close each record is to an independent population sample of the
        # same size as the synthetic data (Carlini et al. style per-record calibration)
        nn_cal = NearestNeighbors(n_neighbors=1).fit(self.enc.transform(self.parts["calib"]))
        self.cal_tr = nn_cal.kneighbors(self.Tr)[0][:, 0]
        self.cal_ho = nn_cal.kneighbors(self.Ho)[0][:, 0]
        self.nn_tr = NearestNeighbors(n_neighbors=1).fit(self.Tr)
        self.nn_ho = NearestNeighbors(n_neighbors=1).fit(self.Ho)


def attack_scores(ctx, S):
    """Membership scores (higher = more likely a training member) for each attack."""
    nn = NearestNeighbors(n_neighbors=5).fit(S)
    d_tr, _ = nn.kneighbors(ctx.Tr)
    d_ho, _ = nn.kneighbors(ctx.Ho)
    return {
        "nn": (-d_tr[:, 0], -d_ho[:, 0]),
        "knn5": (-d_tr.mean(axis=1), -d_ho.mean(axis=1)),
        "calibrated": (ctx.cal_tr - d_tr[:, 0], ctx.cal_ho - d_ho[:, 0]),
    }


def tpr_at_fpr(s_mem, s_non, fpr=FPR):
    """TPR at a fixed FPR, read off the ROC curve. Interpolating between ROC points
    handles tied scores (e.g. duplicate records at distance 0) like a randomized threshold."""
    y = np.r_[np.ones(len(s_mem)), np.zeros(len(s_non))]
    f, t, _ = roc_curve(y, np.r_[s_mem, s_non])
    return float(np.interp(fpr, f, t))


def privacy(ctx, syn, outlier_defs=OUTLIER_DEFS, attacks=ATTACKS):
    """Aggregate checks (one row of values) plus per-(outlier def, attack) attack results."""
    S = ctx.enc.transform(syn)
    d_tr, i_tr = ctx.nn_tr.kneighbors(S)
    d_ho, i_ho = ctx.nn_ho.kneighbors(S)
    d_tr, d_ho, i_tr, i_ho = d_tr[:, 0], d_ho[:, 0], i_tr[:, 0], i_ho[:, 0]
    closer_train = (d_tr < d_ho) + 0.5 * (d_tr == d_ho)
    agg = {"dcr_share": float(closer_train.mean()), "exact_copy_rate": float(np.mean(d_tr < 1e-9))}
    scores = attack_scores(ctx, S)
    rows = []
    for od in outlier_defs:
        om, on = ctx.masks[od]
        # proposed fix: the DCR share restricted to synthetic records whose nearest real
        # record (training or holdout) is an outlier
        near_out = np.where(d_tr <= d_ho, om[i_tr], on[i_ho])
        agg[f"outlier_dcr_share_{od}"] = float(closer_train[near_out].mean()) if near_out.any() else np.nan
        agg[f"outlier_dcr_n_{od}"] = int(near_out.sum())
        for at in attacks:
            s_mem, s_non = scores[at]
            r = {"outlier_def": od, "attack": at}
            for grp, (m, n) in {"all": (np.ones_like(om), np.ones_like(on)),
                                "typical": (~om, ~on), "outlier": (om, on)}.items():
                y = np.r_[np.ones(m.sum()), np.zeros(n.sum())]
                r[f"auc_{grp}"] = float(roc_auc_score(y, np.r_[s_mem[m], s_non[n]]))
                r[f"tpr_{grp}"] = tpr_at_fpr(s_mem[m], s_non[n])
            rows.append(r)
    return agg, rows


# ---------------------------------------------------------------- runs
def read_syn(ds, path):
    syn = pd.read_csv(path, dtype={c: str for c in ds.cat})
    syn[ds.num] = syn[ds.num].astype(float)
    return syn


def contexts(args):
    for dname in args.datasets:
        ds = DATASETS[dname]
        df = load(ds, args.data_dir and str(Path(args.data_dir) / f"{dname}.csv"))
        for seed_dir in sorted((Path(args.syn) / dname).glob("seed*")):
            seed = int(seed_dir.name[4:])
            if args.seeds and seed not in args.seeds:
                continue
            yield ds, Context(ds, df, seed), seed_dir


def run_main(args):
    agg_rows, attack_rows = [], []
    for ds, ctx, seed_dir in contexts(args):
        auc, f1 = tstr(ds, ctx.parts["train"], ctx.parts["test"])
        agg_rows.append({"dataset": ds.name, "seed": ctx.seed, "model": "real",
                         "tstr_auc": auc, "tstr_f1": f1})
        for path in sorted(seed_dir.glob("*.csv")):
            syn = read_syn(ds, path)
            auc, f1 = tstr(ds, syn, ctx.parts["test"])
            agg, rows = privacy(ctx, syn)
            key = {"dataset": ds.name, "seed": ctx.seed, "model": path.stem}
            agg_rows.append({**key, "tstr_auc": auc, "tstr_f1": f1, **agg})
            attack_rows += [{**key, **r} for r in rows]
            print(key, f"f1={f1:.3f} dcr={agg['dcr_share']:.3f}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(agg_rows).to_csv(out / "main_aggregate.csv", index=False)
    pd.DataFrame(attack_rows).to_csv(out / "main_attacks.csv", index=False)


def plant(ds, enc, syn, train, outlier_idx, k, rng):
    """Replace k random synthetic rows with near-copies of random outlier training records
    (numeric features jittered by 5% of a standard deviation, so none is an exact copy)."""
    syn = syn.copy()
    if k == 0:
        return syn
    src = train.iloc[rng.choice(outlier_idx, k, replace=False)].reset_index(drop=True)
    src[ds.num] = src[ds.num].to_numpy() + rng.normal(0, 0.05, (k, len(ds.num))) * enc.sd.to_numpy()
    syn.iloc[rng.choice(len(syn), k, replace=False)] = src[syn.columns].to_numpy()
    syn[ds.num] = syn[ds.num].astype(float)
    return syn


def run_planted(args):
    agg_rows, attack_rows = [], []
    for ds, ctx, seed_dir in contexts(args):
        outlier_idx = np.flatnonzero(ctx.masks["knn10"][0])
        for base in ["tvae", "ctgan"]:
            base_syn = read_syn(ds, seed_dir / f"{base}.csv")
            rng = np.random.default_rng(1000 + ctx.seed)
            for k in PLANT_COUNTS:
                syn = plant(ds, ctx.enc, base_syn, ctx.parts["train"], outlier_idx, k, rng)
                agg, rows = privacy(ctx, syn, outlier_defs=["knn10"])
                key = {"dataset": ds.name, "seed": ctx.seed, "base": base, "planted": k}
                agg_rows.append({**key, **agg})
                attack_rows += [{**key, **r} for r in rows]
            print(ds.name, ctx.seed, base, "done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(agg_rows).to_csv(out / "planted_aggregate.csv", index=False)
    pd.DataFrame(attack_rows).to_csv(out / "planted_attacks.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "planted"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--syn", default="results/synthetic")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()
    run_main(args) if args.mode == "main" else run_planted(args)


if __name__ == "__main__":
    main()
