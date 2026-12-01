"""Summary tables (CSV + LaTeX) and figures for the final report.

Usage: python make_figures.py --res results/final
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODELS = ["copy", "interpolation", "ctgan", "tvae", "copula"]
LABELS = {"real": "Real data (reference)", "copy": "Copy (reference)",
          "interpolation": "Interpolation (SMOTE-style)", "ctgan": "CTGAN", "tvae": "TVAE",
          "copula": "Gaussian copula"}
DS_LABELS = {"adult": "Adult", "bank": "Bank Marketing"}
OD_LABELS = {"knn10": "kNN distance, top 10\\%", "knn5": "kNN distance, top 5\\%",
             "iforest10": "Isolation forest, top 10\\%"}
AT_LABELS = {"nn": "Nearest neighbor", "knn5": "Mean of 5 neighbors", "calibrated": "Calibrated"}
MAIN_OD, MAIN_AT = "knn10", "nn"

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e5e4e0"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED})


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def main_table(res, agg, att):
    a = att[(att.outlier_def == MAIN_OD) & (att.attack == MAIN_AT)]
    merged = agg.merge(a[["dataset", "seed", "model", "tpr_typical", "tpr_outlier"]],
                       on=["dataset", "seed", "model"], how="left")
    cols = ["tstr_auc", "tstr_f1", "dcr_share", "exact_copy_rate", "tpr_typical", "tpr_outlier"]
    g = merged.groupby(["dataset", "model"])[cols]
    summ = g.mean().join(g.std(), rsuffix="_sd")
    summ.to_csv(res / "table_main.csv")
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Utility (TSTR)} & DCR share & \multicolumn{2}{c}{Members identified at 1\% FPR} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){6-7}",
             r"Dataset & Generator & AUC & F1 & (0.5 = ideal) & Typical & Outliers \\", r"\midrule"]
    for ds in agg.dataset.unique():
        for i, m in enumerate(["real"] + MODELS):
            r = summ.loc[(ds, m)]
            cells = [DS_LABELS[ds] if i == 0 else "", LABELS[m],
                     f"{r.tstr_auc:.3f}", f"{r.tstr_f1:.3f}"]
            if m == "real":
                cells += ["--", "--", "--"]
            else:
                cells += [f"{r.dcr_share:.3f}", f"{r.tpr_typical:.3f}", f"{r.tpr_outlier:.3f}"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (res / "table_main.tex").write_text("\n".join(lines) + "\n")
    return summ


def robustness_table(res, att):
    """Outlier vs typical TPR for every outlier definition x attack, for the generators."""
    g = att.groupby(["dataset", "model", "outlier_def", "attack"])[["tpr_typical", "tpr_outlier"]].mean()
    g.to_csv(res / "table_robustness.csv")
    ds_list = list(att.dataset.unique())
    lines = [r"\begin{tabular}{@{}ll" + "cc" * len(ds_list) + "@{}}", r"\toprule",
             "& & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{DS_LABELS[d]}}}" for d in ds_list) + r" \\",
             "".join(rf"\cmidrule(l){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(ds_list))),
             "Outlier definition & Attack & " + " & ".join(["Typical & Outliers"] * len(ds_list)) + r" \\",
             r"\midrule"]
    for od in OD_LABELS:
        for j, at in enumerate(AT_LABELS):
            cells = [OD_LABELS[od] if j == 0 else "", AT_LABELS[at]]
            for d in ds_list:
                r = g.loc[(d, "interpolation", od, at)]
                cells += [f"{r.tpr_typical:.3f}", f"{r.tpr_outlier:.3f}"]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (res / "table_robustness.tex").write_text("\n".join(lines) + "\n")
    # deep generators: largest TPR seen under any outlier definition / attack
    deep = att[att.model.isin(["ctgan", "tvae", "copula"])]
    worst = deep.groupby(["dataset", "model"])[["tpr_all", "tpr_typical", "tpr_outlier"]].max()
    worst.to_csv(res / "table_deep_worst_case_means_over_seeds_max.csv")
    return g


def fig_main(res, summ, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.8, 2.3), sharey=True)
    for ax, ds in zip(axes, datasets):
        s = summ.loc[ds]
        ys = range(len(MODELS))[::-1]
        for y, m in zip(ys, MODELS):
            t, o = s.loc[m, "tpr_typical"], s.loc[m, "tpr_outlier"]
            ax.plot([t, o], [y, y], color="#c3c2b7", lw=2, zorder=1)
            ax.errorbar(t, y, xerr=s.loc[m, "tpr_typical_sd"], fmt="o", color=BLUE, ms=6,
                        mec="white", mew=1.2, capsize=2, zorder=3,
                        label="Typical records" if y == ys[0] else None)
            ax.errorbar(o, y, xerr=s.loc[m, "tpr_outlier_sd"], fmt="o", color=ORANGE, ms=6,
                        mec="white", mew=1.2, capsize=2, zorder=3,
                        label="Outlier records" if y == ys[0] else None)
        ax.axvline(0.01, color=MUTED, lw=0.8, ls=":")
        ax.set_yticks(list(ys), [LABELS[m] for m in MODELS])
        ax.set_xlim(0, 0.75)
        ax.set_title(DS_LABELS[ds], fontsize=9, loc="left")
        ax.set_xlabel("Members identified at 1% FPR")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(res / "fig_main.pdf")
    fig.savefig(res / "fig_main.png", dpi=200)


def fig_planted(res, pagg, patt, agg, datasets):
    a = patt[patt.attack == MAIN_AT]
    df = pagg.merge(a[["dataset", "seed", "base", "planted", "tpr_all", "tpr_outlier"]],
                    on=["dataset", "seed", "base", "planted"])
    g = df.groupby(["dataset", "base", "planted"])
    mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    mean.join(sd, rsuffix="_sd").to_csv(res / "table_planted.csv")
    rows = [("dcr_share", "DCR share\n(aggregate check)", (0.40, 0.65)),
            ("outlier_dcr_share_knn10", "Outlier-only\nDCR share", (0.2, 1.0)),
            ("tpr_outlier", "Outlier members\nidentified (1% FPR)", (0, 0.65))]
    fig, axes = plt.subplots(len(rows), len(datasets), figsize=(6.8, 5.2), sharex=True)
    for j, ds in enumerate(datasets):
        unaltered = agg[(agg.dataset == ds) & agg.model.isin(["ctgan", "tvae", "copula"])]
        for i, (col, lab, ylim) in enumerate(rows):
            ax = axes[i, j]
            if col in unaltered:
                lo, hi = unaltered[col].min(), unaltered[col].max()
                ax.axhspan(lo, hi, color=GRID, lw=0)
                if i == 0:
                    ax.text(250, lo - 0.005, "gray: range for unaltered generators", ha="right",
                            va="top", fontsize=6.5, color=MUTED)
            for base, c in [("tvae", BLUE), ("ctgan", ORANGE)]:
                m, s = mean.loc[(ds, base)], sd.loc[(ds, base)]
                ax.errorbar(m.index, m[col], yerr=s[col], color=c, lw=1.8, marker="o", ms=4,
                            mec="white", capsize=2, label=f"{base.upper()} base")
            if col == "tpr_outlier":
                m = mean.loc[(ds, "tvae")]
                ax.plot(m.index, m["tpr_all"], color=MUTED, lw=1, ls="--", label="All members (TVAE)")
            ax.set_ylim(*ylim)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(DS_LABELS[ds], fontsize=9, loc="left")
            if i == len(rows) - 1:
                ax.set_xlabel("Outlier near-copies planted (of 5,000 rows)")
    axes[-1, -1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(res / "fig_planted.pdf")
    fig.savefig(res / "fig_planted.png", dpi=200)
    return mean, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/final")
    res = Path(ap.parse_args().res)
    agg = pd.read_csv(res / "main_aggregate.csv")
    att = pd.read_csv(res / "main_attacks.csv")
    datasets = list(agg.dataset.unique())
    MODELS[:] = [m for m in MODELS if m in set(agg.model)]
    summ = main_table(res, agg, att)
    robustness_table(res, att)
    fig_main(res, summ, datasets)
    if (res / "planted_aggregate.csv").exists():
        fig_planted(res, pd.read_csv(res / "planted_aggregate.csv"),
                    pd.read_csv(res / "planted_attacks.csv"), agg, datasets)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
