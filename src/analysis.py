"""Descriptive join of tokenizer fertility, ORILINX score distributions and yeast AUC.

n = 6 genomes. Deliberately no correlation coefficient, p-value, regression line or
causal wording: the table and figure only place the numbers side by side.

Outputs: results/analysis_summary.csv, results/analysis.png
Usage:   python src/analysis.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import GENOMES, ORILINX_OUT, RESULTS, PipelineError, fail_loudly, require

THRESHOLD = 0.9
INK, MUTED, MARK, GRID = "#1f1f1e", "#6b6a63", "#2a78d6", "#e6e5df"


def orilinx_scores(gid: str) -> pd.DataFrame:
    run = json.load(open(require(ORILINX_OUT / gid / "run.json", f"ORILINX run for {gid}")))
    df = pd.concat([pd.read_csv(require(ORILINX_OUT / gid / f"{r['chrom']}.csv", f"{gid} CSV {r['chrom']}"),
                                dtype={"chrom": str}) for r in run["regions"]], ignore_index=True)
    if df.empty or df["prob"].isna().any():
        raise PipelineError(f"ORILINX scores for {gid} empty or incomplete")
    return df


@fail_loudly
def main() -> None:
    fert = pd.read_csv(require(RESULTS / "fertility.csv", "fertility.csv")).set_index("genome")
    yv = json.load(open(require(RESULTS / "yeast_validation.json", "yeast_validation.json")))
    missing = set(GENOMES) - set(fert.index)
    if missing:
        raise PipelineError(f"fertility.csv missing genomes: {missing}")

    rows, scores = [], {}
    for gid in GENOMES:
        s = orilinx_scores(gid)
        scores[gid] = s["prob"].to_numpy()
        q = s["prob"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        rows.append({"genome": gid, "species": GENOMES[gid]["species"],
                     "fertility_tokens_per_kb": fert.loc[gid, "fertility_tokens_per_kb"],
                     "mean_token_length_bp": fert.loc[gid, "mean_token_length_bp"],
                     "vocab_coverage": fert.loc[gid, "vocab_coverage"],
                     "orilinx_windows": len(s),
                     "prob_p10": q[0.1], "prob_p25": q[0.25], "prob_median": q[0.5],
                     "prob_p75": q[0.75], "prob_p90": q[0.9], "prob_mean": s["prob"].mean(),
                     "frac_windows_gt_0.9": (s["prob"] > THRESHOLD).mean(),
                     "calls_gt_0.9_per_Mb": (s["prob"] > THRESHOLD).sum() / (len(s) / 1000),
                     "yeast_auc_roc": yv["auc_roc"] if gid == "yeast" else np.nan,
                     "yeast_auc_pr": yv["auc_pr_average_precision"] if gid == "yeast" else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "analysis_summary.csv", index=False, float_format="%.6g")
    plot(out, scores, yv)


def plot(out: pd.DataFrame, scores: dict, yv: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    o = out.sort_values("fertility_tokens_per_kb").reset_index(drop=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.4, 1]})

    # (a) score distributions, genomes ordered by fertility
    pos = np.arange(len(o))
    bp = a1.boxplot([scores[g] for g in o.genome], positions=pos, widths=0.5, whis=(5, 95),
                    showfliers=False, patch_artist=True, medianprops={"color": INK, "lw": 2})
    for b in bp["boxes"]:
        b.set(facecolor=MARK, alpha=0.35, edgecolor=MARK)
    for k in ("whiskers", "caps"):
        for l in bp[k]:
            l.set(color=MARK)
    a1.axhline(THRESHOLD, color=MUTED, lw=1, ls="--")
    a1.text(len(o) - 0.5, THRESHOLD, " >0.9 call threshold", va="bottom", ha="right", color=MUTED, fontsize=8)
    a1.set_xticks(pos, [f"{g}\n{f:.1f} tok/kb" for g, f in zip(o.genome, o.fertility_tokens_per_kb)], fontsize=8)
    a1.set_ylabel("ORILINX probability per 2 kb window")
    a1.set_ylim(0, 1)
    a1.set_title("ORILINX scores on ~5 Mb per genome (box 25–75%, whiskers 5–95%), ordered by tokenizer fertility",
                 loc="left", fontsize=9, color=INK)
    a1.grid(axis="y", color=GRID, lw=0.6)
    a1.set_axisbelow(True)

    # (b) fertility vs share of windows called; labelled points, no fit
    a2.scatter(o.fertility_tokens_per_kb, o["frac_windows_gt_0.9"], s=40, color=MARK, zorder=3,
               edgecolor="white", linewidth=1.5)
    for g, x, y in zip(o.genome, o.fertility_tokens_per_kb, o["frac_windows_gt_0.9"]):
        a2.annotate(g, (x, y), xytext=(5, 4),
                    textcoords="offset points", fontsize=8, color=INK)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a2.set_xlabel("tokenizer fertility (tokens per kb)")
    a2.set_ylabel("share of windows with probability > 0.9")
    a2.set_title("Side by side, n = 6 (descriptive only)", loc="left", fontsize=9, color=INK)
    a2.grid(color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    yt = yv["at_threshold"]
    a2.text(0.02, 0.98,
            f"Yeast vs OriDB Confirmed origins\nAUC-ROC {yv['auc_roc']:.3f} · AUC-PR {yv['auc_pr_average_precision']:.3f}"
            f" (prevalence {yv['prevalence']:.3f})\nat >0.9: precision "
            f"{yt['precision'] if yt['precision'] is None else format(yt['precision'], '.3f')}, recall {yt['recall']:.3f}",
            transform=a2.transAxes, va="top", fontsize=8, color=INK,
            bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=0.4"})
    fig.savefig(RESULTS / "analysis.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
