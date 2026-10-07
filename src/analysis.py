"""One table, two figures for the composition audit.

  results/summary_table.csv   per species: region, GC, windows, ORILINX score summary,
                              ablation R^2 (both models, three feature sets),
                              within-species and human-trained transfer Spearman rho
  results/fig_ablation_r2.png        (a) held-out R^2 by feature set, per species
  results/fig_transfer_vs_within.png (b) human-trained transfer rho vs within-species rho

Every statistic shown is computed within one species over its windows. n = 7 species:
no correlation, p-value or fit line is computed or drawn across species.

Usage: python src/analysis.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import MODEL_OUT, PANEL, PANEL_REGIONS, RESULTS, PipelineError, fail_loudly, require
from composition_model import FEATURE_SETS, load_species

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5df"
SET_COLORS = {"gc": "#2a78d6", "gc_cpg_g4": "#eb6834", "full": "#1baf7a"}   # validated categorical slots 1-3
SET_LABELS = {"gc": "GC only", "gc_cpg_g4": "GC + CpG o/e + G4", "full": "full (344 features)"}
WITHIN_C, TRANSFER_C = "#2a78d6", "#eb6834"
MODEL_LABELS = {"ridge": "Ridge", "lgbm": "LightGBM"}


def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})


@fail_loudly
def main() -> None:
    reg = pd.read_csv(require(PANEL_REGIONS, "panel_regions.tsv"), sep="\t", dtype={"chrom": str})
    abl = pd.read_csv(require(MODEL_OUT / "ablation.csv", "ablation.csv"))
    tr = pd.read_csv(require(MODEL_OUT / "transfer.csv", "transfer.csv"))
    imp = pd.read_csv(require(MODEL_OUT / "permutation_importance.csv", "permutation_importance.csv"))
    species = list(PANEL)
    expected = len(species) * 2 * len(FEATURE_SETS)
    if len(abl) != expected:
        raise PipelineError(f"ablation.csv has {len(abl)} rows, expected {expected}")

    rows = []
    for sp in species:
        r = reg[reg.species == sp].iloc[0]
        d = load_species(sp)
        row = {"species": sp, "region": f"{r.chrom}:{int(r.start)}-{int(r.end)}", "region_gc": r.gc,
               "abs_gc_diff_to_human": r.abs_gc_diff_to_human, "windows": len(d),
               "orilinx_prob_median": d.prob.median(), "orilinx_frac_gt_0.9": (d.prob > 0.9).mean()}
        for m in ("ridge", "lgbm"):
            for fs in FEATURE_SETS:
                a = abl[(abl.species == sp) & (abl.model == m) & (abl.feature_set == fs)].iloc[0]
                row[f"r2_{m}_{fs}"] = a.r2_pooled
            row[f"rho_within_{m}_full"] = abl[(abl.species == sp) & (abl.model == m)
                                              & (abl.feature_set == "full")].spearman_pooled.iloc[0]
            t = tr[(tr.target == sp) & (tr.model == m)]
            row[f"rho_transfer_{m}_full"] = t.transfer_spearman.iloc[0] if len(t) else np.nan
        fam = (imp[(imp.species == sp) & (imp.kind == "family")].groupby("name").r2_drop_mean.mean())
        row["top_family_lgbm_full"] = fam.idxmax()
        row["top_family_r2_drop"] = fam.max()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "summary_table.csv", index=False, float_format="%.4f")

    style()
    # (a) ablation R^2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    x = np.arange(len(species))
    w = 0.26
    for ax, m in zip(axes, ("ridge", "lgbm")):
        for i, fs in enumerate(FEATURE_SETS):
            v = [table.loc[table.species == sp, f"r2_{m}_{fs}"].item() for sp in species]
            ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=SET_COLORS[fs], label=SET_LABELS[fs], linewidth=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, species)
        ax.set_title(MODEL_LABELS[m], loc="left", color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("held-out R² (ORILINX logit)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.suptitle("(a) ORILINX score predictable from composition: held-out R² by feature set "
                 "(blocked splits, ≥100 kb gap; within-species)", x=0.01, ha="left", color=INK, fontsize=10)
    fig.savefig(RESULTS / "fig_ablation_r2.png", dpi=180)
    plt.close(fig)

    # (b) transfer vs within: dumbbell per species, no cross-species fit
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, constrained_layout=True)
    y = np.arange(len(species))[::-1]
    for ax, m in zip(axes, ("ridge", "lgbm")):
        for yi, sp in zip(y, species):
            wv = table.loc[table.species == sp, f"rho_within_{m}_full"].item()
            tv = table.loc[table.species == sp, f"rho_transfer_{m}_full"].item()
            if not np.isnan(tv):
                ax.plot([tv, wv], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
                ax.scatter(tv, yi, s=55, color=TRANSFER_C, edgecolor="white", linewidth=1.5, zorder=3,
                           label="human-trained transfer" if yi == y[1] else None)
            ax.scatter(wv, yi, s=55, color=WITHIN_C, edgecolor="white", linewidth=1.5, zorder=3,
                       label="within-species (blocked CV)" if yi == y[0] else None)
        ax.set_yticks(y, [s if s != "human" else "human (source)" for s in species])
        ax.set_title(MODEL_LABELS[m] + " · full feature set", loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("Spearman ρ, predicted vs ORILINX logit (per species)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("(b) Human-trained composition model applied to each species vs that species' own ceiling",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.savefig(RESULTS / "fig_transfer_vs_within.png", dpi=180)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
