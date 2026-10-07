"""Cross-species transfer of the composition -> ORILINX-score mapping.

Fit on all human windows (full feature set; ridge and LightGBM, same fixed settings as
src/composition_model.py), predict the ORILINX logit of every window in each other
species, and report Spearman rho per target species (a within-genome statistic over
that species' windows). The ceiling is the within-species blocked-CV rho for the same
model and feature set from results/model/ablation.csv; gap = ceiling - transfer.

Train and test genomes are different species, so no spatial buffer is needed here.
No statistic is computed across the seven species.

Output  results/model/transfer.csv
Usage   python src/cross_species_transfer.py
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from common import MODEL_OUT, PANEL, PipelineError, fail_loudly, require
from composition_model import FEATURE_SETS, TARGET, load_species, make_model

SOURCE = "human"
FEATURE_SET = "full"


@fail_loudly
def main() -> None:
    abl = pd.read_csv(require(MODEL_OUT / "ablation.csv", "ablation.csv (run composition_model.py)"))
    cols = FEATURE_SETS[FEATURE_SET]
    src = load_species(SOURCE)
    rows = []
    for kind in ("ridge", "lgbm"):
        model = make_model(kind).fit(src[cols], src[TARGET])
        for sp in PANEL:
            if sp == SOURCE:
                continue
            tgt = load_species(sp)
            pred = model.predict(tgt[cols])
            ceil = abl[(abl.species == sp) & (abl.model == kind) & (abl.feature_set == FEATURE_SET)]
            if len(ceil) != 1:
                raise PipelineError(f"No unique within-species result for {sp}/{kind}/{FEATURE_SET}")
            within = float(ceil.spearman_pooled.iloc[0])
            transfer = spearmanr(tgt[TARGET], pred).statistic
            rows.append({"source": SOURCE, "target": sp, "model": kind, "feature_set": FEATURE_SET,
                         "n_target_windows": len(tgt), "transfer_spearman": transfer,
                         "transfer_r2": r2_score(tgt[TARGET], pred),
                         "within_species_spearman": within, "gap_spearman": within - transfer})
            print(f"[transfer] {kind:5s} human -> {sp:8s} rho {transfer:.3f} "
                  f"(within {within:.3f}, gap {within - transfer:+.3f})", flush=True)
    pd.DataFrame(rows).to_csv(MODEL_OUT / "transfer.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
