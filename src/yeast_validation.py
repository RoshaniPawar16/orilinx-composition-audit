"""Yeast ground-truth comparison: ORILINX scores vs OriDB origins.

Labels
  OriDB (cerevisiae.oridb.org) collated origins with status Confirmed / Likely /
  Dubious. OriDB coordinates are on the 2003 S. cerevisiae assembly; Ensembl uses
  R64-1-1. Each origin is lifted to R64 by exact, unique matching of its first and
  last 50 bp (taken from OriDB's own 2003 FASTA) near the old position. Origins that
  do not lift cleanly are reported and their old span (+/- 2 kb) is excluded.

Window labels (ORILINX 2 kb windows, stride 1 kb)
  1  window contains the midpoint of a Confirmed origin
  0  window overlaps no OriDB origin of any status (and no unlifted span)
  excluded otherwise (partial Confirmed overlap without the midpoint, Likely, Dubious)

Metrics: AUC-ROC, AUC-PR (average precision), and the confusion matrix at the
>0.9 probability threshold that the ORILINX README recommends for genome-wide calls.
Windows overlap (stride < window) so they are not independent; no CIs or p-values.

Outputs: results/yeast_validation.json, results/yeast_window_labels.csv,
         results/yeast_origins_R64.tsv, results/yeast_liftover_summary.json
Usage:   python src/yeast_validation.py [--liftover-only]
         (--liftover-only stops after the liftover; no ORILINX scores needed)
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import sys
import tarfile
import urllib.request

import numpy as np
import pandas as pd
import pysam
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (DATA_LABELS, ORILINX_OUT, RESULTS, YEAST_CHROMS, PipelineError,
                    fail_loudly, genome_fasta, require, sha256)

ORIDB_TABLE_URL = ("http://cerevisiae.oridb.org/data_output.php?main=sc_ori&table=sc_ori"
                   "&ext_format=BED;FASTA;&format=tab")
ORIDB_FASTA_URL = "http://cerevisiae.oridb.org/cerevisiae_fasta.tgz"
ANCHOR = 50
SEARCH_PAD = 20_000
UNLIFTED_PAD = 2_000
THRESHOLD = 0.9
STATUSES = {"Confirmed", "Likely", "Dubious"}


def _fetch(url: str, dest):
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=300) as r:
            dest.write_bytes(r.read())
    return dest


def load_oridb() -> pd.DataFrame:
    html = _fetch(ORIDB_TABLE_URL, DATA_LABELS / "oridb_sc_ori.html").read_text()
    m = re.search(r"<textarea[^>]*>(.*?)</textarea>", html, re.S)
    if not m:
        raise PipelineError("OriDB response contains no data table")
    df = pd.read_csv(io.StringIO(m.group(1).strip()), sep="\t", dtype={"chr": int})
    if list(df.columns) != ["chr", "start", "end", "name", "othernames", "status"]:
        raise PipelineError(f"Unexpected OriDB columns: {list(df.columns)}")
    if not set(df.status) <= STATUSES or df.empty:
        raise PipelineError(f"Unexpected OriDB statuses: {set(df.status)}")
    return df


def load_old_genome() -> dict[str, str]:
    tgz = _fetch(ORIDB_FASTA_URL, DATA_LABELS / "oridb_cerevisiae_fasta_2003.tgz")
    out = {}
    with tarfile.open(tgz) as tf:
        for k in range(1, 17):
            fh = tf.extractfile(f"cerevisiae_fasta/chr{k}.fa")
            if fh is None:
                raise PipelineError(f"chr{k}.fa missing from {tgz}")
            lines = fh.read().decode().splitlines()
            out[YEAST_CHROMS[k - 1]] = "".join(l.strip() for l in lines if not l.startswith(">")).upper()
    return out


def _unique_find(hay: str, needle: str, lo: int, hi: int) -> int | None:
    lo, hi = max(0, lo), min(len(hay), hi)
    i = hay.find(needle, lo, hi)
    if i < 0 or hay.find(needle, i + 1, hi) >= 0:
        return None
    return i


def liftover(ori: pd.DataFrame, old: dict[str, str], new: dict[str, str]) -> pd.DataFrame:
    rows = []
    for r in ori.itertuples(index=False):
        chrom = YEAST_CHROMS[r.chr - 1]
        s0, e = int(r.start) - 1, int(r.end)  # OriDB 1-based inclusive -> 0-based half-open
        o, n = old[chrom], new[chrom]
        new_s = new_e = None
        if e - s0 >= ANCHOR and e <= len(o):
            li = _unique_find(n, o[s0:s0 + ANCHOR], s0 - SEARCH_PAD, e + SEARCH_PAD)
            ri = _unique_find(n, o[e - ANCHOR:e], s0 - SEARCH_PAD, e + SEARCH_PAD + ANCHOR)
            if li is not None and ri is not None:
                cand_s, cand_e = li, ri + ANCHOR
                if cand_e > cand_s and abs((cand_e - cand_s) - (e - s0)) <= max(50, 0.05 * (e - s0)):
                    new_s, new_e = cand_s, cand_e
        rows.append({"chrom": chrom, "name": r.name if isinstance(r.name, str) else "",
                     "status": r.status, "old_start0": s0, "old_end": e,
                     "lifted": new_s is not None, "start": new_s, "end": new_e})
    return pd.DataFrame(rows)


def label_windows(win: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
    lab = np.full(len(win), "negative", dtype=object)
    for chrom, w in win.groupby("chrom"):
        o = origins[origins.chrom == chrom]
        ws, we = w.start.to_numpy()[:, None], w.end.to_numpy()[:, None]
        conf = o[o.lifted & (o.status == "Confirmed")]
        mids = ((conf.start + conf.end) // 2).to_numpy()[None, :]
        has_mid = ((mids >= ws) & (mids < we)).any(axis=1)
        lifted = o[o.lifted]
        ov_any = ((lifted.start.to_numpy()[None, :] < we) & (lifted.end.to_numpy()[None, :] > ws)).any(axis=1)
        un = o[~o.lifted]
        ov_un = (((un.old_start0 - UNLIFTED_PAD).to_numpy()[None, :] < we)
                 & ((un.old_end + UNLIFTED_PAD).to_numpy()[None, :] > ws)).any(axis=1)
        idx = w.index.to_numpy()
        lab[idx[ov_any | ov_un]] = "excluded"
        lab[idx[has_mid & ~ov_un]] = "positive"
    out = win.copy()
    out["label_class"] = lab
    return out


@fail_loudly
def main() -> None:
    DATA_LABELS.mkdir(parents=True, exist_ok=True)
    ori = load_oridb()
    old = load_old_genome()
    fa = pysam.FastaFile(str(require(genome_fasta("yeast"), "yeast FASTA")))
    new = {c: fa.fetch(c).upper() for c in YEAST_CHROMS}
    fa.close()

    origins = liftover(ori, old, new)
    origins.to_csv(RESULTS / "yeast_origins_R64.tsv", sep="\t", index=False)
    conf = origins[origins.status == "Confirmed"]
    summary = {s: {"total": int((origins.status == s).sum()),
                   "lifted": int(((origins.status == s) & origins.lifted).sum())} for s in sorted(STATUSES)}
    summary["confirmed_lifted_fraction"] = float(conf.lifted.mean())
    json.dump(summary, open(RESULTS / "yeast_liftover_summary.json", "w"), indent=2)
    print(f"[yeast] liftover: {json.dumps(summary)}")
    if conf.lifted.mean() < 0.95:
        raise PipelineError(f"Only {conf.lifted.sum()}/{len(conf)} Confirmed origins lifted to R64; refusing to evaluate")
    if "--liftover-only" in sys.argv[1:]:
        return

    run = json.load(open(require(ORILINX_OUT / "yeast" / "run.json", "ORILINX yeast run")))
    win = pd.concat([pd.read_csv(require(ORILINX_OUT / "yeast" / f"{r['chrom']}.csv", f"ORILINX CSV {r['chrom']}"),
                                 dtype={"chrom": str})
                     for r in run["regions"]], ignore_index=True)
    if win.empty or win["prob"].isna().any():
        raise PipelineError("ORILINX yeast output empty or contains missing scores")
    win = label_windows(win, origins)
    win.to_csv(RESULTS / "yeast_window_labels.csv", index=False)

    ev = win[win.label_class != "excluded"]
    y = (ev.label_class == "positive").astype(int).to_numpy()
    p = ev["prob"].to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        raise PipelineError("Evaluation set has only one class")
    call = p > THRESHOLD
    tp, fp = int((call & (y == 1)).sum()), int((call & (y == 0)).sum())
    fn, tn = int((~call & (y == 1)).sum()), int((~call & (y == 0)).sum())

    # origin-level: Confirmed origins whose midpoint falls in the scored regions
    in_reg = conf[conf.lifted].copy()
    in_reg["mid"] = (in_reg.start + in_reg.end) // 2
    in_reg = in_reg[in_reg.apply(lambda r: any(r.chrom == q["chrom"] and q["start"] <= r.mid < q["end"]
                                               for q in run["regions"]), axis=1)]
    pos_win = win[win.label_class == "positive"]
    detected = sum(((pos_win.chrom == r.chrom) & (pos_win.start <= r.mid) & (pos_win.end > r.mid)
                    & (pos_win.prob > THRESHOLD)).any() for r in in_reg.itertuples())

    out = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "labels_source": {"table_url": ORIDB_TABLE_URL, "fasta_url": ORIDB_FASTA_URL,
                          "table_sha256": sha256(DATA_LABELS / "oridb_sc_ori.html"),
                          "fasta_sha256": sha256(DATA_LABELS / "oridb_cerevisiae_fasta_2003.tgz")},
        "oridb_counts": ori.status.value_counts().to_dict(),
        "liftover": {s: {"total": int((origins.status == s).sum()),
                         "lifted": int(((origins.status == s) & origins.lifted).sum())} for s in sorted(STATUSES)},
        "scored_regions": run["regions"],
        "windows": {"scored": len(win), "positive": int(y.sum()), "negative": int((y == 0).sum()),
                    "excluded": int((win.label_class == "excluded").sum())},
        "prevalence": float(y.mean()),
        "auc_roc": float(roc_auc_score(y, p)),
        "auc_pr_average_precision": float(average_precision_score(y, p)),
        "threshold": THRESHOLD,
        "at_threshold": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / (tp + fn), "specificity": tn / (tn + fp)},
        "origin_level": {"confirmed_origins_in_regions": int(len(in_reg)),
                         "with_a_window_above_threshold": int(detected)},
    }
    json.dump(out, open(RESULTS / "yeast_validation.json", "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("windows", "prevalence", "auc_roc", "auc_pr_average_precision",
                                          "at_threshold", "origin_level")}, indent=2))


if __name__ == "__main__":
    main()
