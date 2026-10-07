"""Core experiment: how much of the ORILINX per-window score is predictable from composition.

Target   ORILINX logit per 2 kb window (stride 2 kb). The logit is used rather than the
         probability because probabilities pile up near 0, so R^2 on them is dominated by
         a few windows; Spearman rho is identical for either (monotone transform).
Features from results/composition/<species>.parquet, three nested ablations:
           gc          GC fraction (1 feature)
           gc_cpg_g4   GC + CpG o/e + G4 motif count (3)
           full        gc, cpg_oe, g4_count, softmask_frac + 340 1-4-mer frequencies (344)
Models   ridge (standardised, alpha = 1.0) and LightGBM (fixed parameters below).
         Hyperparameters are fixed in advance; nothing is tuned, so no inner split can leak.
Exclusion  Windows with an undefined feature (CpG o/e with no C or no G) are dropped from all
         feature sets and counted (n_excluded_undefined); nothing is imputed.
Splits   Never random. Species whose windows span >= 2 chromosomes: leave-one-chromosome-out.
         Species on one chromosome (every panel region): the region is cut into 5 contiguous
         blocks; each block is the test set once, and training windows within 100 kb of the
         test block are dropped. The realised minimum train-test distance is measured for
         every fold and the script refuses to run if any fold is below 100 kb.
Metrics  Spearman rho and R^2 on pooled held-out predictions (also per fold).
         These are within-species statistics over thousands of windows.
Importance  Permutation importance (drop in held-out R^2) for the LightGBM full model,
         computed on the test fold only: per feature and per feature family.

Outputs  results/model/ablation.csv, results/model/folds.csv, results/model/splits.json,
         results/model/oof_predictions.parquet, results/model/permutation_importance.csv
Usage    python src/composition_model.py
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (COMPOSITION_OUT, MODEL_OUT, ORILINX_OUT, PANEL, SEED, PipelineError,
                    fail_loudly, require)
from composition_features import KMER_COLS

GAP_BP = 100_000
N_BLOCKS = 5
N_PERM_REPEATS = 10
TARGET = "logit"
FEATURE_SETS = {
    "gc": ["gc"],
    "gc_cpg_g4": ["gc", "cpg_oe", "g4_count"],
    "full": ["gc", "cpg_oe", "g4_count", "softmask_frac"] + KMER_COLS,
}
FAMILIES = {"gc": ["gc"], "cpg_oe": ["cpg_oe"], "g4": ["g4_count"], "softmask": ["softmask_frac"],
            **{f"k{k}": [c for c in KMER_COLS if c.startswith(f"k{k}_")] for k in (1, 2, 3, 4)}}
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)


def make_model(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "lgbm":
        return lgb.LGBMRegressor(**LGBM_PARAMS)
    raise ValueError(kind)


def load_species(sp: str) -> pd.DataFrame:
    comp = pd.read_parquet(require(COMPOSITION_OUT / f"{sp}.parquet", f"{sp} composition features"))
    run = json.load(open(require(ORILINX_OUT / "panel" / sp / "run.json", f"ORILINX run for {sp}")))
    if run.get("device") != "cuda":
        raise PipelineError(f"ORILINX scores for {sp} were not produced on CUDA (device={run.get('device')})")
    ori = pd.concat([pd.read_csv(require(ORILINX_OUT / "panel" / sp / f"{r['chrom']}.csv", f"{sp} ORILINX CSV"),
                                 dtype={"chrom": str}) for r in run["regions"]], ignore_index=True)
    kept = comp[comp.passes_n_filter]
    df = kept.merge(ori[["chrom", "start", "end", "prob", "logit"]], on=["chrom", "start", "end"],
                    how="outer", indicator=True)
    if (df._merge != "both").any():
        bad = df._merge.value_counts().to_dict()
        raise PipelineError(f"{sp}: composition and ORILINX windows do not match 1:1 ({bad})")
    df = df.drop(columns="_merge")
    if df[TARGET].isna().any():
        raise PipelineError(f"{sp}: {int(df[TARGET].isna().sum())} ORILINX scores missing")
    return model_windows(df)


def model_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the model uses, sorted by position. Windows with an undefined feature (e.g. CpG o/e
    when a window has no C or no G, as in pure G/T satellites) are excluded from every feature
    set, never imputed, and counted in df.attrs['n_excluded_undefined']."""
    undefined = df[FEATURE_SETS["full"]].isna().any(axis=1)
    out = df[~undefined].sort_values(["chrom", "start"]).reset_index(drop=True)
    out.attrs["n_excluded_undefined"] = int(undefined.sum())
    return out


def make_folds(df: pd.DataFrame) -> tuple[list[dict], dict]:
    """Chromosome folds if >= 2 chromosomes, else contiguous blocks with a >= GAP_BP buffer."""
    chroms = df.chrom.unique()
    folds = []
    if len(chroms) >= 2:
        for c in chroms:
            folds.append({"name": f"chrom_{c}", "test": (df.chrom == c).to_numpy(),
                          "train": (df.chrom != c).to_numpy()})
        info = {"split": "leave-one-chromosome-out", "n_chromosomes": int(len(chroms))}
    else:
        lo, hi = df.start.min(), df.end.max()
        edges = np.linspace(lo, hi, N_BLOCKS + 1)
        for b in range(N_BLOCKS):
            ts, te = edges[b], edges[b + 1]
            test = ((df.start >= ts) & (df.start < te)).to_numpy()
            tlo, thi = df.start[test].min(), df.end[test].max()
            train = (~test) & ((df.end <= tlo - GAP_BP) | (df.start >= thi + GAP_BP)).to_numpy()
            folds.append({"name": f"block_{b + 1}", "test": test, "train": train})
        info = {"split": f"{N_BLOCKS} contiguous blocks, >= {GAP_BP:,} bp gap between train and test",
                "single_chromosome": str(chroms[0]),
                "statement": (f"Region lies on one chromosome ({chroms[0]}); it is split into {N_BLOCKS} "
                              f"contiguous blocks and training windows within {GAP_BP:,} bp of the test "
                              f"block are excluded.")}
    # verify the guarantee on the realised folds; refuse otherwise
    min_gaps = []
    for f in folds:
        if f["test"].sum() == 0 or f["train"].sum() == 0:
            raise PipelineError(f"Fold {f['name']} has an empty train or test set")
        tr, te = df[f["train"]], df[f["test"]]
        same = tr.chrom.isin(te.chrom.unique())
        gap = np.inf
        if same.any():
            t = tr[same]
            g1 = (te.start.min() - t.end).where(t.end <= te.start.min())
            g2 = (t.start - te.end.max()).where(t.start >= te.end.max())
            if ((t.end > te.start.min()) & (t.start < te.end.max())).any():
                raise PipelineError(f"Fold {f['name']}: training windows overlap the test span")
            gap = float(np.nanmin(pd.concat([g1, g2]).to_numpy()))
        if len(chroms) < 2 and gap < GAP_BP:
            raise PipelineError(f"Fold {f['name']}: realised train-test gap {gap:.0f} bp < {GAP_BP} bp; refusing")
        f["min_gap_bp"] = gap
        min_gaps.append(gap)
    info["min_realised_gap_bp"] = float(min(min_gaps))
    return folds, info


def perm_importance(model, X: pd.DataFrame, y: np.ndarray, rng: np.random.Generator) -> list[dict]:
    base = r2_score(y, model.predict(X))
    out = []
    units = [("feature", c, [c]) for c in X.columns] + [("family", k, v) for k, v in FAMILIES.items()]
    for kind, name, cols in units:
        drops = []
        for _ in range(N_PERM_REPEATS):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]      # permute the group jointly (rows kept aligned)
            drops.append(base - r2_score(y, model.predict(Xp)))
        out.append({"kind": kind, "name": name, "r2_drop_mean": float(np.mean(drops)),
                    "r2_drop_sd": float(np.std(drops, ddof=1))})
    return out


@fail_loudly
def main() -> None:
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    ablation, fold_rows, oof_all, imp_rows, splits = [], [], [], [], {}
    for sp in PANEL:
        df = load_species(sp)
        folds, info = make_folds(df)
        splits[sp] = {**info, "n_windows": len(df), "n_excluded_undefined": df.attrs["n_excluded_undefined"],
                      "folds": [{"name": f["name"], "n_train": int(f["train"].sum()), "n_test": int(f["test"].sum()),
                                 "min_gap_bp": f["min_gap_bp"]} for f in folds]}
        print(f"[model] {sp}: {len(df)} windows ({df.attrs['n_excluded_undefined']} excluded: undefined feature); {info.get('statement', info['split'])} "
              f"(min realised gap {info['min_realised_gap_bp']:,.0f} bp)", flush=True)
        y = df[TARGET].to_numpy()
        for kind in ("ridge", "lgbm"):
            for fs, cols in FEATURE_SETS.items():
                pred = np.full(len(df), np.nan)
                for f in folds:
                    m = make_model(kind).fit(df.loc[f["train"], cols], y[f["train"]])
                    pred[f["test"]] = m.predict(df.loc[f["test"], cols])
                    yt, pt = y[f["test"]], pred[f["test"]]
                    fold_rows.append({"species": sp, "model": kind, "feature_set": fs, "fold": f["name"],
                                      "n_train": int(f["train"].sum()), "n_test": int(f["test"].sum()),
                                      "spearman": spearmanr(yt, pt).statistic, "r2": r2_score(yt, pt)})
                    if kind == "lgbm" and fs == "full":
                        rng = np.random.default_rng(SEED)
                        for r in perm_importance(m, df.loc[f["test"], cols], yt, rng):
                            imp_rows.append({"species": sp, "fold": f["name"], **r})
                if np.isnan(pred).any():
                    raise PipelineError(f"{sp}: some windows never landed in a test fold")
                ablation.append({"species": sp, "model": kind, "feature_set": fs, "n_features": len(cols),
                                 "n_windows": len(df), "n_excluded_undefined": df.attrs["n_excluded_undefined"],
                                 "split": info["split"],
                                 "min_realised_gap_bp": info["min_realised_gap_bp"],
                                 "spearman_pooled": spearmanr(y, pred).statistic, "r2_pooled": r2_score(y, pred)})
                oof_all.append(pd.DataFrame({"species": sp, "chrom": df.chrom, "start": df.start,
                                             "model": kind, "feature_set": fs, "y": y, "pred": pred}))
                a = ablation[-1]
                print(f"[model]   {kind:5s} {fs:9s} rho {a['spearman_pooled']:.3f}  R2 {a['r2_pooled']:.3f}", flush=True)

    pd.DataFrame(ablation).to_csv(MODEL_OUT / "ablation.csv", index=False, float_format="%.6g")
    pd.DataFrame(fold_rows).to_csv(MODEL_OUT / "folds.csv", index=False, float_format="%.6g")
    pd.concat(oof_all).to_parquet(MODEL_OUT / "oof_predictions.parquet", index=False)
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(MODEL_OUT / "permutation_importance.csv", index=False, float_format="%.6g")
    json.dump({"target": TARGET, "gap_bp": GAP_BP, "n_blocks": N_BLOCKS, "lgbm_params": LGBM_PARAMS,
               "ridge_alpha": 1.0, "species": splits}, open(MODEL_OUT / "splits.json", "w"), indent=2)


if __name__ == "__main__":
    main()
