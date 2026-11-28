import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AIR_VISCOSITY = 1.9e-5
TRUNCATION_GENERATION = 4
N_MONTE_CARLO = 300
SEED = 0


def summarise(values, prefix):
    s = pd.Series(values, dtype=float).dropna()
    return {f"{prefix}_median": s.median(), f"{prefix}_q1": s.quantile(.25), f"{prefix}_q3": s.quantile(.75),
            f"{prefix}_min": s.min(), f"{prefix}_max": s.max()}


def build_trees(branches):
    trees = {}
    for folder, group in branches.groupby("folder"):
        children, info = {}, {}
        for row in group.itertuples():
            children.setdefault(row.parent, []).append(row.child)
            info[row.child] = row
        roots = [row.child for row in group.itertuples() if row.parent not in info]
        trees[folder] = (children, info, roots)
    return trees


def tree_resistance(tree, radii=None, max_generation=10 ** 6):
    children, info, roots = tree

    def branch(n):
        a = (radii[n] if radii is not None else info[n].radius_mm) * 1e-3
        if not a > 0:
            return np.nan
        return 8 * AIR_VISCOSITY * info[n].length_mm * 1e-3 / (np.pi * a ** 4)

    def subtree(n):
        r = branch(n)
        if np.isnan(r):
            return np.nan
        subs = [subtree(k) for k in children.get(n, []) if info[k].generation <= max_generation]
        subs = [v for v in subs if np.isfinite(v) and v > 0]
        return r if not subs else r + 1.0 / sum(1.0 / v for v in subs)

    tops = [subtree(r) for r in roots]
    tops = [v for v in tops if np.isfinite(v) and v > 0]
    return 1.0 / sum(1.0 / v for v in tops) if tops else np.nan


def line(name, values, fmt="{:.3g}"):
    s = pd.Series(values, dtype=float).dropna()
    return (f"  {name}: median {fmt.format(s.median())}, IQR {fmt.format(s.quantile(.25))}-{fmt.format(s.quantile(.75))}, "
            f"min {fmt.format(s.min())}, max {fmt.format(s.max())}")


def main():
    args = sys.argv[1:]
    excluded = []
    if "--exclude" in args:
        k = args.index("--exclude")
        excluded, args = args[k + 1:], args[:k]
    root_dir = Path(args[0]).resolve()
    out = root_dir / "statistics"
    out.mkdir(exist_ok=True)

    patients = pd.read_csv(root_dir / "patients_summary.csv")
    patients = patients[~patients.folder.isin(excluded)]
    n_folders = len(patients)
    patients = patients[patients.status == "OK"].copy().set_index("folder")
    branches = pd.read_csv(root_dir / "branches_all.csv", dtype={"radius_samples_mm": str})
    branches = branches[branches.folder.isin(patients.index)]
    bif = pd.read_csv(root_dir / "bifurcations_all.csv")
    bif = bif[bif.folder.isin(patients.index)]
    sys.setrecursionlimit(100000)
    trees = build_trees(branches)
    text = [f"Patients analysed: {len(patients)} of {n_folders} folders ({n_folders - len(patients)} failed)."
            + (f" Excluded from the cohort: {', '.join(excluded)}." if excluded else ""),
            f"Branches: {len(branches)}. Branches without a radius: {int(branches.radius_mm.isna().sum())}.", ""]

    def parallel(x):
        x = x[np.isfinite(x) & (x > 0)]
        return 1.0 / np.sum(1.0 / x) if len(x) else np.nan

    per_patient = branches.groupby(["folder", "generation"]).agg(
        radius=("radius_mm", "median"), length=("length_mm", "median"), n=("radius_mm", "size"),
        reliable=("reliable", lambda x: 100 * x.mean()), R=("resistance", parallel)).reset_index()
    rows = []
    for g, grp in per_patient.groupby("generation"):
        row = dict(generation=g, patients=len(grp), branches_median=grp.n.median())
        row.update(summarise(grp.radius, "radius_mm"))
        row.update(summarise(grp.length, "length_mm"))
        row.update(summarise(grp.reliable, "reliable_percent"))
        row.update(summarise(grp.R, "generation_resistance"))
        rows.append(row)
    tab_gen = pd.DataFrame(rows)
    tab_gen["radius_ratio_to_previous"] = tab_gen.radius_mm_median / tab_gen.radius_mm_median.shift(1)
    tab_gen.round(4).to_csv(out / "table_generations.csv", index=False)
    text.append("PER GENERATION (median across patients): branches, radius mm, ratio to previous, % reliable, generation resistance")
    for x in tab_gen[tab_gen.generation <= 12].itertuples():
        text.append(f"  gen {x.generation:>2}: branches {x.branches_median:>5.0f}  radius {x.radius_mm_median:5.2f}  "
                    f"ratio {x.radius_ratio_to_previous:4.2f}  reliable {x.reliable_percent_median:5.1f}%  "
                    f"R_gen {x.generation_resistance_median:10.0f}")
    text.append("")

    total = pd.Series({p: tree_resistance(trees[p]) for p in patients.index})
    max_gen = int(branches.generation.max())
    cum = {g: np.array([tree_resistance(trees[p], max_generation=g) for p in patients.index]) / total.values
           for g in range(max_gen + 1)}
    pd.DataFrame([dict(truncated_at_generation=g, **summarise(100 * v, "percent_of_total_resistance"))
                  for g, v in cum.items()]).round(2).to_csv(out / "table_cumulative_resistance.csv", index=False)
    text.append("SHARE OF THE TOTAL RESISTANCE reached when truncating the tree (median across patients):")
    text.append("  " + "  ".join(f"gen{g}: {np.nanmedian(100 * cum[g]):.0f}%" for g in range(min(max_gen, 10) + 1)))
    text.append("")

    rng = np.random.default_rng(SEED)
    rows = []
    for p in patients.index:
        children, info, roots = trees[p]
        keys = list(info)
        boot = {}
        for k in keys:
            s = info[k].radius_samples_mm
            s = np.array([float(v) for v in s.split(";")]) if isinstance(s, str) and s else np.array([])
            boot[k] = (np.median(rng.choice(s, size=(N_MONTE_CARLO, len(s))), axis=1) if len(s)
                       else np.full(N_MONTE_CARLO, np.nan))
        sims = [tree_resistance(trees[p], {k: boot[k][i] for k in keys}) for i in range(N_MONTE_CARLO)]
        q = np.nanpercentile(sims, [2.5, 50, 97.5])
        rows.append(dict(folder=p, branches=len(keys), total_resistance=total[p],
                         truncated_resistance=tree_resistance(trees[p], max_generation=TRUNCATION_GENERATION),
                         mc_2_5=q[0], mc_median=q[1], mc_97_5=q[2],
                         all_radii_q75=tree_resistance(trees[p], {k: info[k].radius_q75_mm for k in keys}),
                         all_radii_q25=tree_resistance(trees[p], {k: info[k].radius_q25_mm for k in keys})))
    tab = pd.DataFrame(rows).set_index("folder")

    rel = bif[bif.reliable]
    tab["reliable_bifurcations"] = rel.groupby("folder").size()
    tab["murray_ratio_median"] = rel.groupby("folder").murray_ratio.median()
    tab["murray_ratio_q1"] = rel.groupby("folder").murray_ratio.quantile(.25)
    tab["murray_ratio_q3"] = rel.groupby("folder").murray_ratio.quantile(.75)
    tab["murray_exponent_median"] = rel.groupby("folder").murray_exponent.median()
    tab.to_csv(out / "table_patients.csv", float_format="%.5g")
    rows = []
    for g, grp in rel.groupby("parent_generation"):
        med = grp.groupby("folder").murray_ratio.median()
        rows.append(dict(parent_generation=g, bifurcations=len(grp), patients=len(med), **summarise(med, "murray_ratio")))
    tab_mur = pd.DataFrame(rows)
    tab_mur.round(3).to_csv(out / "table_murray_generations.csv", index=False)

    text.append("TOTAL RESISTANCE AND UNCERTAINTY (Pa s/m^3)")
    text.append(line("Total resistance", tab.total_resistance))
    text.append(line(f"Resistance truncated at generation {TRUNCATION_GENERATION}", tab.truncated_resistance))
    text.append(line("Monte Carlo, lower 95% bound / total", tab.mc_2_5 / tab.total_resistance))
    text.append(line("Monte Carlo, median / total", tab.mc_median / tab.total_resistance))
    text.append(line("Monte Carlo, upper 95% bound / total", tab.mc_97_5 / tab.total_resistance))
    text.append(line("Limit scenario, all radii at 75th percentile / total", tab.all_radii_q75 / tab.total_resistance))
    text.append(line("Limit scenario, all radii at 25th percentile / total", tab.all_radii_q25 / tab.total_resistance))
    text.append("")
    text.append("MURRAY")
    text.append(f"  Bifurcations: {len(bif)} in total, {len(rel)} reliable; {100 * (bif.n_children > 2).mean():.1f}% with 3 or more children.")
    text.append(line("Median ratio per patient (reliable bifurcations)", tab.murray_ratio_median, "{:.2f}"))
    text.append(line("IQR of the ratio inside a patient", tab.murray_ratio_q3 - tab.murray_ratio_q1, "{:.2f}"))
    text.append(line("Median exponent per patient (reliable bifurcations)", tab.murray_exponent_median, "{:.2f}"))
    for x in tab_mur[tab_mur.parent_generation <= 6].itertuples():
        text.append(f"  parent generation {x.parent_generation}: {x.bifurcations} bifurcations, {x.patients} patients, "
                    f"median ratio {x.murray_ratio_median:.2f} (IQR {x.murray_ratio_q1:.2f}-{x.murray_ratio_q3:.2f})")
    common = bif[~bif.reliable].murray_ratio.round(2).value_counts().head(5)
    text.append("  Most frequent ratios in NON reliable bifurcations (discretisation artefact): "
                + ", ".join(f"{v} ({n} times)" for v, n in common.items()))
    text.append("")
    text.append("COMPLETENESS OF THE RECONSTRUCTION (Spearman correlation)")
    ref = patients.loc[tab.index]
    for name, y in [("Total resistance", tab.total_resistance),
                    (f"Resistance truncated at generation {TRUNCATION_GENERATION}", tab.truncated_resistance)]:
        for label, x in [("number of branches", ref.branches), ("tracheal radius", ref.trachea_radius_mm),
                         ("mask volume", ref.mask_volume_mL)]:
            ok = np.isfinite(y.values) & np.isfinite(x.values.astype(float))
            if ok.sum() > 3:
                rho, pval = spearmanr(y.values[ok], x.values[ok])
                text.append(f"  {name} vs {label}: rho = {rho:.2f} (p = {pval:.1e})")
    (out / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print("\nFiles written in:", out)


if __name__ == "__main__":
    main()
