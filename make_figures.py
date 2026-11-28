import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import spearmanr

from cohort_statistics import AIR_VISCOSITY, TRUNCATION_GENERATION, build_trees, tree_resistance

BLUE, BLUE_LIGHT, ORANGE, GREY = "#2a78d6", "#9ec5f4", "#eb6834", "#8d8b84"
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e6e4df"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "axes.edgecolor": INK_SOFT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
WIDTH = 5.9

WEIBEL_DIAMETER = [18.0, 12.2, 8.3, 5.6, 4.5]
WEIBEL_LENGTH = [120.0, 47.6, 19.0, 7.6, 12.7]


def plain_log_axis(ax, ticks):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def panel_label(ax, letter):
    ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def jitter(n, rng, width=0.18):
    return rng.uniform(-width, width, n)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)
    print("  written", name)


def main():
    args = sys.argv[1:]
    excluded, test = [], []
    if "--exclude" in args:
        k = args.index("--exclude")
        rest = args[k + 1:]
        stop = rest.index("--test") if "--test" in rest else len(rest)
        excluded = rest[:stop]
        args = args[:k] + rest[stop:]
    if "--test" in args:
        k = args.index("--test")
        test, args = args[k + 1:k + 3], args[:k] + args[k + 3:]
    root = Path(args[0]).resolve()
    out = root / "figures"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)

    patients = pd.read_csv(root / "patients_summary.csv")
    patients = patients[patients.status == "OK"].set_index("folder")
    branches_all = pd.read_csv(root / "branches_all.csv", dtype={"radius_samples_mm": str})
    bif_all = pd.read_csv(root / "bifurcations_all.csv")
    cohort_ids = [p for p in patients.index if p not in excluded + test]
    branches = branches_all[branches_all.folder.isin(cohort_ids)]
    bif = bif_all[bif_all.folder.isin(cohort_ids)]
    sys.setrecursionlimit(100000)
    trees = build_trees(branches_all[branches_all.folder.isin(cohort_ids + test)])
    total = pd.Series({p: tree_resistance(trees[p]) for p in cohort_ids})
    truncated = pd.Series({p: tree_resistance(trees[p], max_generation=TRUNCATION_GENERATION) for p in cohort_ids})
    max_gen = 10
    gens = np.arange(max_gen + 1)

    def parallel(x):
        x = x[np.isfinite(x) & (x > 0)]
        return 1.0 / np.sum(1.0 / x) if len(x) else np.nan

    per_patient = branches.groupby(["folder", "generation"]).agg(
        radius=("radius_mm", "median"), reliable=("reliable", lambda x: 100 * x.mean()),
        R=("resistance", parallel)).reset_index()
    per_patient = per_patient[per_patient.generation <= max_gen]

    def quartiles(column):
        g = per_patient.groupby("generation")[column]
        return g.median().reindex(gens), g.quantile(.25).reindex(gens), g.quantile(.75).reindex(gens)

    if len(test) == 2:
        names = ["CT-C", "CT-PC"]
        colours = [BLUE, ORANGE]
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"wspace": 0.32})
        for folder, name, colour, marker in zip(test, names, colours, ["o", "s"]):
            tb = branches_all[branches_all.folder == folder]
            med = tb.groupby("generation").radius_mm.median().reindex(np.arange(0, 9))
            a.plot(med.index, med.values, color=colour, lw=1.6, marker=marker, ms=4.5, mec="white", mew=0.8, label=name)
            curve = [tree_resistance(trees[folder], max_generation=g) / 1e4 for g in range(0, 12)]
            b.plot(range(0, 12), curve, color=colour, lw=1.6, marker=marker, ms=4.5, mec="white", mew=0.8, label=name)
            b.annotate(name, (11, curve[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        a.axhline(1.5, color=INK_SOFT, lw=0.7)
        a.text(8.1, 1.58, "reliability threshold", ha="right", va="bottom", fontsize=7.5, color=INK_SOFT)
        a.set_xlabel("Generation"); a.set_ylabel("Median radius (mm)")
        a.set_xticks(range(0, 9)); a.set_ylim(0, 7.2); a.legend(loc="upper right", handlelength=1.6)
        b.axvline(TRUNCATION_GENERATION, color=INK_SOFT, lw=0.7)
        b.text(TRUNCATION_GENERATION - 0.2, b.get_ylim()[1] * 0.97, f"generation {TRUNCATION_GENERATION}",
               ha="right", va="top", fontsize=7.5, color=INK_SOFT)
        b.set_xlabel("Tree truncated at generation"); b.set_ylabel(r"Resistance ($10^4$ Pa s m$^{-3}$)")
        b.set_xticks(range(0, 12)); b.set_xlim(-0.4, 12.6); b.set_ylim(0, None)
        panel_label(a, "a"); panel_label(b, "b")
        save(fig, out, "fig_repeatability")

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.8), gridspec_kw={"wspace": 0.3, "width_ratios": [1.25, 1]})
    for g in gens:
        v = per_patient[per_patient.generation == g].radius.values
        a.scatter(g + jitter(len(v), rng), v, s=5, color=BLUE_LIGHT, alpha=0.75, linewidths=0, zorder=2)
    med, q1, q3 = quartiles("radius")
    a.errorbar(gens, med, yerr=[med - q1, q3 - med], fmt="o", color=BLUE, ms=4.5, mec="white", mew=0.8,
               elinewidth=1.4, capsize=0, zorder=4, label="Cohort: median and IQR")
    a.scatter(range(5), np.array(WEIBEL_DIAMETER) / 2, marker="D", s=22, facecolor="white", edgecolor=ORANGE,
              linewidths=1.3, zorder=5, label="Weibel's model A")
    a.axhline(1.5, color=INK_SOFT, lw=0.7, zorder=1)
    a.text(max_gen + 0.4, 1.56, "reliability threshold (1.5 mm)", ha="right", va="bottom", fontsize=7.5, color=INK_SOFT)
    plain_log_axis(a, [0.5, 1, 2, 5, 10])
    a.set_ylim(0.45, 12); a.set_xticks(gens); a.set_xlabel("Generation"); a.set_ylabel("Radius (mm)")
    a.legend(loc="upper right", handletextpad=0.3)
    med, q1, q3 = quartiles("reliable")
    b.fill_between(gens, q1, q3, color=BLUE, alpha=0.13, linewidth=0)
    b.plot(gens, med, color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=0.8)
    b.set_ylim(0, 104); b.set_xticks(gens); b.set_xlabel("Generation"); b.set_ylabel("Reliable branches (%)")
    panel_label(a, "a"); panel_label(b, "b")
    save(fig, out, "fig_radius_generation")

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"wspace": 0.32})
    med, q1, q3 = quartiles("R")
    a.fill_between(gens, q1, q3, color=BLUE, alpha=0.13, linewidth=0)
    a.plot(gens, med, color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=0.8, label="Cohort: median and IQR")
    weibel_R = [8 * AIR_VISCOSITY * L * 1e-3 / (np.pi * (d / 2 * 1e-3) ** 4) / 2 ** g
                for g, (d, L) in enumerate(zip(WEIBEL_DIAMETER, WEIBEL_LENGTH))]
    a.scatter(range(5), weibel_R, marker="D", s=22, facecolor="white", edgecolor=ORANGE, linewidths=1.3, zorder=5,
              label="Weibel's model A")
    plain_log_axis(a, [500, 1000, 2000, 5000, 10000, 20000, 50000])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
    a.set_ylim(400, 60000); a.set_xticks(gens); a.set_xlabel("Generation")
    a.set_ylabel(r"Resistance of the generation ($10^3$ Pa s m$^{-3}$)")
    a.legend(loc="upper left", handletextpad=0.4)
    cum = np.array([[tree_resistance(trees[p], max_generation=g) / total[p] * 100 for g in gens] for p in cohort_ids])
    b.fill_between(gens, np.percentile(cum, 25, axis=0), np.percentile(cum, 75, axis=0), color=BLUE, alpha=0.13, linewidth=0)
    med_c = np.median(cum, axis=0)
    b.plot(gens, med_c, color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=0.8)
    b.annotate(f"{med_c[TRUNCATION_GENERATION]:.0f}% at generation {TRUNCATION_GENERATION}",
               (TRUNCATION_GENERATION, med_c[TRUNCATION_GENERATION]), xytext=(18, -16), textcoords="offset points",
               fontsize=8, arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.6))
    b.set_ylim(0, 104); b.set_xticks(gens); b.set_xlabel("Tree truncated at generation")
    b.set_ylabel(r"Share of the total resistance (%)")
    panel_label(a, "a"); panel_label(b, "b")
    save(fig, out, "fig_resistance_generation")

    stats_file = root / "statistics" / "table_patients.csv"
    mc = pd.read_csv(stats_file).set_index("folder") if stats_file.exists() else None
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, values, title in [(a, total, "Whole tree"), (b, truncated, f"Tree up to generation {TRUNCATION_GENERATION}")]:
        order = values.sort_values().index
        x = np.arange(1, len(order) + 1)
        if ax is a and mc is not None:
            lo, hi = mc.mc_2_5.reindex(order).values / 1e4, mc.mc_97_5.reindex(order).values / 1e4
            ax.vlines(x, lo, hi, color=BLUE_LIGHT, lw=1.6, zorder=2)
        ax.scatter(x, values.loc[order].values / 1e4, s=9, color=BLUE, linewidths=0, zorder=3)
        if len(test) == 2:
            for folder, name, dy in zip(test, ["CT-C", "CT-PC"], [-1, 1]):
                v = tree_resistance(trees[folder], max_generation=10 ** 6 if ax is a else TRUNCATION_GENERATION) / 1e4
                ax.axhline(v, color=ORANGE, lw=0.9, zorder=1)
                if ax is a:
                    ax.text(1, v * (1.06 if dy > 0 else 0.94), name, fontsize=7.5, color=INK_SOFT,
                            va="bottom" if dy > 0 else "top")
            if ax is b:
                v = tree_resistance(trees[test[0]], max_generation=TRUNCATION_GENERATION) / 1e4
                ax.text(1, v * 1.07, "CT-C and CT-PC", fontsize=7.5, color=INK_SOFT, va="bottom")
        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xlabel("Patients, sorted by resistance"); ax.set_xlim(-1, len(order) + 2)
        ax.set_xticks([1, 20, 40, 60, 80])
    plain_log_axis(a, [0.3, 0.5, 1, 2, 5])
    a.set_ylim(0.3, 7); a.set_ylabel(r"Resistance ($10^4$ Pa s m$^{-3}$)")
    panel_label(a, "a"); panel_label(b, "b")
    save(fig, out, "fig_resistance_patients")

    rel = bif[bif.reliable]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.9))
    ax.axvspan(4.5, 6.5, color="#f1f0ec", zorder=0, linewidth=0)
    ax.text(5.5, 2.36, "selection effect", ha="center", va="top", fontsize=7.5, color=INK_SOFT)
    ax.axhline(1.0, color=ORANGE, lw=1.0, zorder=1)
    ax.text(-0.45, 1.03, "Murray's law", fontsize=7.5, color=INK_SOFT, va="bottom")
    for g in range(0, 7):
        v = rel[rel.parent_generation == g].groupby("folder").murray_ratio.median().values
        ax.scatter(g + jitter(len(v), rng), v, s=6, color=BLUE_LIGHT, alpha=0.8, linewidths=0, zorder=2)
        ax.errorbar([g], [np.median(v)], yerr=[[np.median(v) - np.percentile(v, 25)], [np.percentile(v, 75) - np.median(v)]],
                    fmt="o", color=BLUE, ms=5, mec="white", mew=0.8, elinewidth=1.5, zorder=4)
    ax.set_xticks(range(0, 7)); ax.set_xlim(-0.6, 6.6); ax.set_ylim(0.2, 2.4)
    ax.set_xlabel("Generation of the parent branch"); ax.set_ylabel("Murray ratio (median per patient)")
    save(fig, out, "fig_murray_generation")

    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH * 0.8, 3.6), sharex=True, gridspec_kw={"hspace": 0.22})
    bins = np.arange(0, 3.0001, 0.05)
    for ax, data, colour, label in [(a, rel.murray_ratio, BLUE, f"Reliable bifurcations ({len(rel):,})".replace(",", " ")),
                                    (b, bif[~bif.reliable].murray_ratio, GREY,
                                     f"Non-reliable bifurcations ({(~bif.reliable).sum():,})".replace(",", " "))]:
        ax.hist(data, bins=bins, color=colour, rwidth=0.82, zorder=2)
        ax.axvline(1.0, color=ORANGE, lw=1.0, zorder=3)
        ax.text(0.99, 0.93, label, transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_ylabel("Bifurcations")
    b.set_xlabel("Murray ratio"); b.set_xlim(0, 3)
    save(fig, out, "fig_murray_distribution")

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"wspace": 0.34})
    ref = patients.loc[cohort_ids]
    for ax, x, y, xl, yl in [(a, ref.branches, total, "Number of branches", r"Total resistance ($10^4$ Pa s m$^{-3}$)"),
                             (b, ref.mask_volume_mL, truncated, "Volume of the airway mask (mL)",
                              rf"Resistance up to generation {TRUNCATION_GENERATION} ($10^4$ Pa s m$^{{-3}}$)")]:
        ax.scatter(x.values, y.values / 1e4, s=16, color=BLUE, edgecolor="white", linewidths=0.6, zorder=3)
        rho = spearmanr(x.values, y.values)[0]
        ax.text(0.97, 0.95, rf"Spearman $\rho$ = {rho:.2f}".replace("-", "$-$"), transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_xlim(0, None)
    plain_log_axis(a, [0.5, 1, 2, 5]); a.set_ylim(0.5, 7)
    plain_log_axis(b, [0.3, 0.5, 1, 2, 3]); b.set_ylim(0.3, 3.5)
    panel_label(a, "a"); panel_label(b, "b")
    save(fig, out, "fig_completeness")
    print("Figures in:", out)


if __name__ == "__main__":
    main()
