"""Extension experiments for the final report. Reuses data.py and evaluate.py.

Three experiments, none of which needs a GPU or deep-model training:

  python extend.py dp       # Does differential privacy close the outlier gap, and does DCR track it?
  python extend.py density  # A stronger, density-based attack (DOMIAS-style) on every generator
  python extend.py onion    # Privacy onion effect: remove the exposed records, are new ones exposed?
  python extend.py threshold  # Outlier exposure with one global attack threshold vs per-group thresholds

Common options: --datasets adult bank --seeds 0 1 2 3 4 --out results/extensions
Results are written as CSV files plus one figure per experiment.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import mutual_info_score
from sklearn.neighbors import KernelDensity, NearestNeighbors

from data import DATASETS, load
from evaluate import Context, privacy, read_syn, tpr_at_fpr, tstr
from generate import interpolation

FPR = 0.01
EPSILONS = [0.1, 0.3, 1.0, 3.0, 10.0, np.inf]


# =============================================================== 1. DP generator
class DPTreeSynthesizer:
    """A PrivBayes-style synthesizer with a tree of degree 1, made differentially private by
    adding Laplace noise to the contingency tables it measures from the training data.

    Public information, by assumption (state it in the report):
      * the schema: column names and categorical levels;
      * the bin edges for numeric columns and the tree structure, both taken from the
        calibration split, a disjoint sample of the same population that plays the role
        of public auxiliary data;
      * the number of training records.

    Privacy: each training record adds 1 to exactly one cell of each of the d measured
    tables, so each table has L1 sensitivity 1 under add/remove-one. Measuring each table
    with Laplace(d / eps) noise gives eps-DP overall by sequential composition. Sampling is
    post-processing. eps = inf skips the noise (same model, no privacy), as a control.
    """

    def __init__(self, ds, public, n_bins=12, seed=0):
        self.ds, self.n_bins = ds, n_bins
        self.rng = np.random.default_rng(seed)
        self.public = public
        self.edges = {}
        for c in ds.num:
            # quantiles of the values, plus quantiles of the distinct values, so that a
            # column that is mostly zero (capital_loss) still gets bins for its tail
            x, q = public[c].to_numpy(), np.linspace(0, 1, n_bins + 1)
            self.edges[c] = np.unique(np.r_[np.quantile(x, q), np.quantile(np.unique(x), q)])
        self.levels = {}

    def _discretize(self, df):
        out = {}
        for c in self.ds.num:
            out[c] = np.searchsorted(self.edges[c][1:-1], df[c].to_numpy(), side="right")
        for c in self.ds.cat:
            lv = self.levels[c]
            idx = {v: i for i, v in enumerate(lv)}
            out[c] = np.array([idx.get(v, 0) for v in df[c]])
        return pd.DataFrame(out)[self.ds.cols]

    def _size(self, c):
        return len(self.edges[c]) - 1 if c in self.edges else len(self.levels[c])

    def _structure(self, P):
        """Chow-Liu tree on the public data, rooted at the prediction target."""
        cols = list(P.columns)
        d = len(cols)
        mi = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                mi[i, j] = mutual_info_score(P[cols[i]], P[cols[j]]) + 1e-6
        tree = minimum_spanning_tree(-mi).toarray()
        adj = {c: [] for c in cols}
        for i, j in zip(*np.nonzero(tree)):
            adj[cols[i]].append(cols[j])
            adj[cols[j]].append(cols[i])
        order, parent, seen = [self.ds.target], {self.ds.target: None}, {self.ds.target}
        k = 0
        while k < len(order):
            for nb in adj[order[k]]:
                if nb not in seen:
                    seen.add(nb)
                    parent[nb] = order[k]
                    order.append(nb)
            k += 1
        for c in cols:  # safety net: attach any column the tree missed to the target
            if c not in seen:
                parent[c] = self.ds.target
                order.append(c)
        return order, parent

    def fit(self, train, full_schema, eps):
        self.levels = {c: sorted(full_schema[c].unique()) for c in self.ds.cat}
        self.order, self.parent = self._structure(self._discretize(self.public))
        D = self._discretize(train)
        scale = len(self.order) / eps if np.isfinite(eps) else 0.0
        self.cond = {}
        for c in self.order:
            p = self.parent[c]
            if p is None:
                t = np.bincount(D[c], minlength=self._size(c)).astype(float)[None, :]
            else:
                t = np.zeros((self._size(p), self._size(c)))
                np.add.at(t, (D[p].to_numpy(), D[c].to_numpy()), 1)
            if scale:
                t = t + self.rng.laplace(0, scale, t.shape)
            t = np.clip(t, 0, None) + 1e-6
            self.cond[c] = t / t.sum(axis=1, keepdims=True)
        # public values inside each numeric bin, used to turn a sampled bin back into a value
        P = self._discretize(self.public)
        self.bin_vals = {c: [self.public[c].to_numpy()[P[c].to_numpy() == b]
                             for b in range(self._size(c))] for c in self.ds.num}
        return self

    def sample(self, n):
        codes = {}
        for c in self.order:
            p = self.parent[c]
            probs = self.cond[c][np.zeros(n, int) if p is None else codes[p]]
            u = self.rng.random((n, 1))
            codes[c] = np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), probs.shape[1] - 1)
        out = {}
        for c in self.ds.cat:
            out[c] = np.array(self.levels[c], dtype=object)[codes[c]]
        for c in self.ds.num:
            vals = np.empty(n)
            for b in range(self._size(c)):
                m = codes[c] == b
                pool = self.bin_vals[c][b]
                if len(pool):
                    vals[m] = self.rng.choice(pool, m.sum())
                else:
                    vals[m] = self.rng.uniform(self.edges[c][b], self.edges[c][b + 1], m.sum())
            out[c] = vals
        syn = pd.DataFrame(out)[self.ds.cols]
        syn[self.ds.int_cols] = syn[self.ds.int_cols].round()
        return syn


# =============================================================== 2. density attack
def density_scores(ctx, S, bw_syn=0.3, bw_pop=0.6):
    """DOMIAS-style attack (van Breugel et al., AISTATS 2023): a record is likely a member
    if the synthetic data is denser around it than the population is. Both densities are
    Gaussian KDEs in the encoded feature space; the population sample is the calibration
    split. A narrow kernel on the synthetic data picks up local overfitting; a wider one on
    the population keeps the denominator smooth. The defaults were chosen on Adult seed 0
    (see sweep_bandwidth); report results on the other seeds, or rerun the sweep."""
    kde_s = KernelDensity(bandwidth=bw_syn).fit(S)
    kde_c = KernelDensity(bandwidth=bw_pop).fit(ctx.enc.transform(ctx.parts["calib"]))

    def score(X):
        return kde_s.score_samples(X) - kde_c.score_samples(X)

    return score(ctx.Tr), score(ctx.Ho)


def group_tprs(s_mem, s_non, om, on):
    return {"tpr_all": tpr_at_fpr(s_mem, s_non),
            "tpr_typical": tpr_at_fpr(s_mem[~om], s_non[~on]),
            "tpr_outlier": tpr_at_fpr(s_mem[om], s_non[on])}


def evaluate_syn(ctx, syn, od="knn10"):
    """Utility, aggregate checks, and nearest-neighbor + density attacks for one dataset."""
    auc, f1 = tstr(ctx.ds, syn, ctx.parts["test"])
    agg, rows = privacy(ctx, syn, outlier_defs=[od], attacks=["nn"])
    om, on = ctx.masks[od]
    res = {"tstr_auc": auc, "tstr_f1": f1, "dcr_share": agg["dcr_share"],
           "outlier_dcr_share": agg[f"outlier_dcr_share_{od}"],
           "exact_copy_rate": agg["exact_copy_rate"],
           "nn_tpr_typical": rows[0]["tpr_typical"], "nn_tpr_outlier": rows[0]["tpr_outlier"]}
    d = group_tprs(*density_scores(ctx, ctx.enc.transform(syn)), om, on)
    res.update({f"density_{k}": v for k, v in d.items()})
    return res


def contexts(args):
    for dname in args.datasets:
        ds = DATASETS[dname]
        df = load(ds, args.data_dir and str(Path(args.data_dir) / f"{dname}.csv"))
        for seed in args.seeds:
            yield ds, df, Context(ds, df, seed)


def run_dp(args):
    rows = []
    for ds, df, ctx in contexts(args):
        for eps in args.eps:
            gen = DPTreeSynthesizer(ds, ctx.parts["calib"], seed=ctx.seed)
            syn = gen.fit(ctx.parts["train"], df, eps).sample(len(ctx.parts["train"]))
            r = {"dataset": ds.name, "seed": ctx.seed, "eps": eps, **evaluate_syn(ctx, syn)}
            rows.append(r)
            print(f"{ds.name} seed{ctx.seed} eps={eps}: F1={r['tstr_f1']:.3f} "
                  f"DCR={r['dcr_share']:.3f} outlierTPR(nn)={r['nn_tpr_outlier']:.3f}", flush=True)
    out = save(args, rows, "dp.csv")
    plot_dp(out, args.out)


def run_density(args):
    """Density attack on the main-experiment generators. Copy and interpolation are rebuilt
    on the fly; CTGAN, TVAE and copula are read from --syn if generate.py has been run."""
    rows = []
    for ds, df, ctx in contexts(args):
        train, rng = ctx.parts["train"], np.random.default_rng(ctx.seed)
        syns = {"copy": train.sample(len(train), replace=True, random_state=ctx.seed),
                "interpolation": interpolation(ds, train, len(train), rng)[ds.cols]}
        for m in ["copula", "ctgan", "tvae"]:
            p = Path(args.syn) / ds.name / f"seed{ctx.seed}" / f"{m}.csv"
            if p.exists():
                syns[m] = read_syn(ds, p)
        for m, syn in syns.items():
            r = {"dataset": ds.name, "seed": ctx.seed, "model": m, **evaluate_syn(ctx, syn)}
            rows.append(r)
            print(f"{ds.name} seed{ctx.seed} {m}: nn outlier={r['nn_tpr_outlier']:.3f}  "
                  f"density outlier={r['density_tpr_outlier']:.3f}", flush=True)
    save(args, rows, "density.csv")


# =============================================================== 3. onion effect
def exposure(train_X, hold_X, syn_X):
    """Nearest-neighbor attack; returns member scores and the 1%-FPR threshold."""
    nn = NearestNeighbors(n_neighbors=1).fit(syn_X)
    s_mem = -nn.kneighbors(train_X)[0][:, 0]
    s_non = -nn.kneighbors(hold_X)[0][:, 0]
    return s_mem, np.quantile(s_non, 1 - FPR)


def run_onion(args):
    """Carlini et al. (NeurIPS 2022) privacy onion effect, for synthetic data.
    Each round: generate from the current training set, find the members the attack exposes
    at 1% FPR, remove them, and regenerate. 'remove=exposed' is the treatment;
    'remove=random' removes the same number of unexposed members as a control. If the
    onion effect holds, previously safe records become exposed only in the treatment."""
    rows = []
    for ds, df, ctx in contexts(args):
        train, Ho = ctx.parts["train"], ctx.Ho
        om_all = ctx.masks["knn10"][0]
        for arm in ["exposed", "random"]:
            rng = np.random.default_rng(ctx.seed)
            keep = np.arange(len(train))
            ever_exposed = np.zeros(len(train), bool)
            for rnd in range(args.rounds):
                cur = train.iloc[keep].reset_index(drop=True)
                syn = interpolation(ds, cur, len(train), rng)[ds.cols]
                s_mem, thr = exposure(ctx.Tr[keep], Ho, ctx.enc.transform(syn))
                exp = s_mem > thr
                never = ~ever_exposed[keep]
                new = exp & never
                # In the 'exposed' arm every earlier-exposed member has been removed, so all
                # exposures are new; in the 'random' arm earlier-exposed members stay and are
                # re-exposed. Compare the arms by the RATE at which never-exposed members become
                # exposed (rate_new), not by the raw count of new exposures.
                rows.append({"dataset": ds.name, "seed": ctx.seed, "arm": arm, "round": rnd,
                             "n_train": len(keep), "tpr": exp.mean(),
                             "tpr_outlier": exp[om_all[keep]].mean(),
                             "n_never_exposed": int(never.sum()),
                             "newly_exposed": int(new.sum()),
                             "reexposed": int((exp & ~never).sum()),
                             "rate_new": float(new.sum() / max(never.sum(), 1)),
                             "newly_exposed_outliers": int((new & om_all[keep]).sum())})
                print(rows[-1], flush=True)
                ever_exposed[keep[exp]] = True
                k = int(exp.sum())
                if arm == "exposed":
                    drop = keep[exp]
                else:
                    drop = rng.choice(keep[~exp], min(k, (~exp).sum()), replace=False)
                keep = np.setdiff1d(keep, drop)
    out = save(args, rows, "onion.csv")
    plot_onion(out, args.out)


# =============================================================== 4. threshold check
def run_threshold(args):
    """Outlier vs typical exposure for the interpolation baseline under two ways of setting
    the 1%-FPR threshold: within each group (as in evaluate.py) or once for all records."""
    rows = []
    for ds, df, ctx in contexts(args):
        train = ctx.parts["train"]
        syn = interpolation(ds, train, len(train), np.random.default_rng(ctx.seed))[ds.cols]
        s_mem, thr = exposure(ctx.Tr, ctx.Ho, ctx.enc.transform(syn))
        nn = NearestNeighbors(n_neighbors=1).fit(ctx.enc.transform(syn))
        s_non = -nn.kneighbors(ctx.Ho)[0][:, 0]
        for od in ["knn10", "knn5", "iforest10"]:
            om, on = ctx.masks[od]
            rows.append({"dataset": ds.name, "seed": ctx.seed, "outlier_def": od,
                         "group_tpr_typical": tpr_at_fpr(s_mem[~om], s_non[~on]),
                         "group_tpr_outlier": tpr_at_fpr(s_mem[om], s_non[on]),
                         "global_tpr_typical": (s_mem[~om] > thr).mean(),
                         "global_tpr_outlier": (s_mem[om] > thr).mean(),
                         "global_fpr_typical": (s_non[~on] > thr).mean(),
                         "global_fpr_outlier": (s_non[on] > thr).mean()})
        print(rows[-3], flush=True)
    save(args, rows, "threshold.csv")


# =============================================================== output
def save(args, rows, name):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / name, index=False)
    return df


def plot_dp(df, out):
    g = df.assign(eps=df.eps.replace(np.inf, 100.0)).groupby(["dataset", "eps"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ds in df.dataset.unique():
        d = g.loc[ds]
        axes[0].plot(d.index, d.tstr_f1, marker="o", label=ds)
        axes[1].plot(d.index, d.dcr_share, marker="o", label=ds)
        axes[2].plot(d.index, d.nn_tpr_outlier, marker="o", label=f"{ds}, NN attack")
        axes[2].plot(d.index, d.density_tpr_outlier, marker="s", ls="--", label=f"{ds}, density")
    for ax, t in zip(axes, ["Utility (TSTR F1)", "DCR share", "Outliers identified at 1% FPR"]):
        ax.set_xscale("log"); ax.set_xlabel("epsilon (100 = no noise)"); ax.set_title(t, fontsize=9)
    axes[2].axhline(FPR, color="gray", lw=0.8, ls=":")
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(out) / "fig_dp.png", dpi=200)


def plot_onion(df, out):
    g = df.groupby(["arm", "round"]).rate_new.mean()
    fig, ax = plt.subplots(figsize=(4, 2.8))
    for arm in ["exposed", "random"]:
        ax.plot(g.loc[arm].index, g.loc[arm].values, marker="o", label=f"remove {arm}")
    ax.set_xlabel("Round"); ax.set_ylabel("Never-exposed members\nexposed this round"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "fig_onion.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dp", "density", "onion", "threshold"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--eps", type=float, nargs="+", default=EPSILONS)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--syn", default="results/synthetic")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="results/extensions")
    args = ap.parse_args()
    {"dp": run_dp, "density": run_density, "onion": run_onion,
     "threshold": run_threshold}[args.mode](args)


if __name__ == "__main__":
    main()
