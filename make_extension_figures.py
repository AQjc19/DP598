"""Tables and figures for the extension experiments (extend.py), in the style of make_figures.py.

Usage: python make_extension_figures.py --res results/extensions
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from make_figures import BLUE, DS_LABELS, GRID, LABELS, MUTED, ORANGE, plt

DENSITY_MODELS = ["copy", "interpolation", "ctgan", "tvae", "copula"]


def table_density(res):
    d = pd.read_csv(res / "density.csv")
    cols = ["nn_tpr_typical", "nn_tpr_outlier", "density_tpr_typical", "density_tpr_outlier"]
    g = d.groupby(["dataset", "model"])[cols].mean()
    g.to_csv(res / "table_density.csv")
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Nearest neighbor} & \multicolumn{2}{c}{Density (DOMIAS-style)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Dataset & Generator & Typical & Outliers & Typical & Outliers \\", r"\midrule"]
    for ds in d.dataset.unique():
        for i, m in enumerate([m for m in DENSITY_MODELS if (ds, m) in g.index]):
            r = g.loc[(ds, m)]
            lines.append(" & ".join([DS_LABELS[ds] if i == 0 else "", LABELS[m]] +
                                    [f"{r[c]:.3f}" for c in cols]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (res / "table_density.tex").write_text("\n".join(lines) + "\n")


def table_dp(res):
    d = pd.read_csv(res / "dp.csv")
    cols = ["tstr_auc", "tstr_f1", "dcr_share", "nn_tpr_outlier", "density_tpr_outlier"]
    g = d.groupby(["dataset", "eps"])[cols].mean()
    g.to_csv(res / "table_dp.csv")
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Utility (TSTR)} & DCR share & \multicolumn{2}{c}{Outliers identified at 1\% FPR} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){6-7}",
             r"Dataset & $\varepsilon$ & AUC & F1 & (0.5 = ideal) & Nearest neighbor & Density \\", r"\midrule"]
    for ds in d.dataset.unique():
        for i, eps in enumerate(g.loc[ds].index):
            r = g.loc[(ds, eps)]
            e = r"$\infty$ (no noise)" if np.isinf(eps) else f"{eps:g}"
            lines.append(" & ".join([DS_LABELS[ds] if i == 0 else "", e] +
                                    [f"{r[c]:.3f}" for c in cols]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (res / "table_dp.tex").write_text("\n".join(lines) + "\n")


def fig_onion(res):
    d = pd.read_csv(res / "onion.csv")
    datasets = list(d.dataset.unique())
    rows = [("rate_new", "Share of never-exposed\nmembers exposed this round"),
            ("tpr", "Share of current members\nexposed at 1% FPR")]
    fig, axes = plt.subplots(len(rows), len(datasets), figsize=(6.8, 4.0), sharex=True)
    arms = {"exposed": ("Remove exposed members", ORANGE),
            "random": ("Remove the same number at random", BLUE)}
    for j, ds in enumerate(datasets):
        for i, (col, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for arm, (label, c) in arms.items():
                g = d[(d.dataset == ds) & (d.arm == arm)].groupby("round")[col]
                m, s = g.mean(), g.std()
                ax.errorbar(m.index, m.values, yerr=s.values, color=c, lw=1.8, marker="o",
                            ms=4, capsize=2, label=label)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_xticks(sorted(d["round"].unique()))
            if i == 0:
                ax.set_title(DS_LABELS[ds], fontsize=9)
                ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(rows) - 1:
                ax.set_xlabel("Round (records removed after each round)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(res / "fig_onion.pdf")
    fig.savefig(res / "fig_onion.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/extensions")
    res = Path(ap.parse_args().res)
    if (res / "density.csv").exists():
        table_density(res)
    table_dp(res)
    fig_onion(res)


if __name__ == "__main__":
    main()
