"""Blocked-split gap enforcement must hold for every species' region, not only human.

For each panel species, takes the windows the model would use (composition rows passing the
N filter, minus windows with an undefined feature: `model_windows`), builds the folds with
`make_folds`, and re-measures every fold's train-test gap independently by brute force over
all (train window, test window) pairs. Also checks that the refusal path triggers.

Uses real composition features only; no ORILINX scores are needed or read.
Usage: python tests/test_splits.py   (exits non-zero and logs to NOTES.md on failure)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import composition_model as cm                                                  # noqa: E402
from common import COMPOSITION_OUT, PANEL, PipelineError, fail_loudly, require  # noqa: E402


def brute_force_gap(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> float:
    tr, te = df[train], df[test]
    gaps = []
    for c in te.chrom.unique():
        a, b = tr[tr.chrom == c], te[te.chrom == c]
        if a.empty:
            continue
        s1, e1 = a.start.to_numpy()[:, None], a.end.to_numpy()[:, None]
        s2, e2 = b.start.to_numpy()[None, :], b.end.to_numpy()[None, :]
        d = np.maximum(s2 - e1, s1 - e2)          # interval distance; <= 0 means overlap
        gaps.append(d.min())
    return float(min(gaps)) if gaps else float("inf")


def test_all_species() -> list[str]:
    report = []
    for sp in PANEL:
        comp = pd.read_parquet(require(COMPOSITION_OUT / f"{sp}.parquet", f"{sp} composition"))
        df = cm.model_windows(comp[comp.passes_n_filter])
        folds, info = cm.make_folds(df)
        assert len(folds) == cm.N_BLOCKS, f"{sp}: {len(folds)} folds"
        covered = np.zeros(len(df), dtype=int)
        for f in folds:
            g = brute_force_gap(df, f["train"], f["test"])
            assert g >= cm.GAP_BP, f"{sp} {f['name']}: brute-force gap {g} < {cm.GAP_BP}"
            assert g == f["min_gap_bp"], f"{sp} {f['name']}: make_folds says {f['min_gap_bp']}, brute force {g}"
            assert not (f["train"] & f["test"]).any(), f"{sp} {f['name']}: window in both train and test"
            covered += f["test"]
        assert (covered == 1).all(), f"{sp}: every window must be tested exactly once"
        report.append(f"{sp}: {len(df)} windows ({df.attrs['n_excluded_undefined']} excluded), "
                      f"{len(folds)} blocks, min brute-force gap {min(f['min_gap_bp'] for f in folds):,.0f} bp")
    # refusal path: an unattainable gap must stop the script, never shrink silently
    old = cm.GAP_BP
    try:
        cm.GAP_BP = 10 ** 9
        comp = pd.read_parquet(COMPOSITION_OUT / "human.parquet")
        try:
            cm.make_folds(cm.model_windows(comp[comp.passes_n_filter]))
            raise AssertionError("make_folds did not refuse an unattainable gap")
        except PipelineError as e:
            report.append(f"refusal: unattainable gap -> PipelineError ({str(e)[:60]}...)")
    finally:
        cm.GAP_BP = old
    return report


@fail_loudly
def main() -> None:
    for line in test_all_species():
        print("[PASS]", line)


if __name__ == "__main__":
    main()
