"""Per-window sequence-composition features for the seven-species panel.

Windows: 2,000 bp, stride 2,000, starting at the region start — the exact window
grid ORILINX produces with `--stride 2000` on the same region, so rows join 1:1
on (chrom, start). No model and no GPU are involved.

Per window
  n_frac            fraction of N (any case)
  passes_n_filter   n_frac <= 0.05 (ORILINX skips the others; models use only these)
  gc                (G+C) / (A+C+G+T)
  cpg_oe            CpG count * L / (C count * G count), L = A+C+G+T (Gardiner-Garden & Frommer)
  softmask_frac     fraction of lower-case bases in the Ensembl `dna_sm` FASTA (repeat-masked)
  g4_plus/minus     non-overlapping matches of G{3,}N{1,7}G{3,}N{1,7}G{3,}N{1,7}G{3,}
                    on the given strand (minus strand = the same pattern with C on the + sequence)
  g4_count          g4_plus + g4_minus
  k1_* .. k4_*      1- to 4-mer frequencies on the + strand (4+16+64+256 = 340), each k
                    normalised over k-mers made only of A/C/G/T
Motifs spanning a window edge are not counted. Undefined values (e.g. cpg_oe with no C or G)
are left as NaN and never imputed; downstream scripts refuse NaN inputs.

Output: results/composition/<species>.parquet
Usage:  python src/composition_features.py [species ...]
"""
from __future__ import annotations

import itertools
import re
import sys

import numpy as np
import pandas as pd
import pysam

from common import (COMPOSITION_OUT, PANEL, WINDOW_BP, WINDOW_MAX_N_FRAC, WINDOW_STRIDE,
                    PipelineError, fail_loudly, panel_fasta, panel_region, require)

BASES = "ACGT"
KMERS = {k: ["".join(p) for p in itertools.product(BASES, repeat=k)] for k in (1, 2, 3, 4)}
KMER_COLS = [f"k{k}_{m}" for k in (1, 2, 3, 4) for m in KMERS[k]]
G4_PLUS = re.compile(r"G{3,}[ACGTN]{1,7}G{3,}[ACGTN]{1,7}G{3,}[ACGTN]{1,7}G{3,}")
G4_MINUS = re.compile(r"C{3,}[ACGTN]{1,7}C{3,}[ACGTN]{1,7}C{3,}[ACGTN]{1,7}C{3,}")
_CODE = np.full(256, -1, dtype=np.int64)
for i, b in enumerate(BASES):
    _CODE[ord(b)] = i


def kmer_freqs(codes: np.ndarray) -> dict[str, float]:
    out = {}
    for k in (1, 2, 3, 4):
        n = len(codes) - k + 1
        idx = np.zeros(n, dtype=np.int64)
        valid = np.ones(n, dtype=bool)
        for j in range(k):
            c = codes[j:j + n]
            valid &= c >= 0
            idx = idx * 4 + np.where(c >= 0, c, 0)
        counts = np.bincount(idx[valid], minlength=4 ** k)
        tot = counts.sum()
        if tot == 0:
            raise PipelineError("Window with no valid k-mers reached feature extraction")
        out.update({f"k{k}_{m}": counts[i] / tot for i, m in enumerate(KMERS[k])})
    return out


def window_features(raw: str) -> dict[str, float]:
    up = raw.upper()
    n_acgt = sum(up.count(b) for b in BASES)
    c, g = up.count("C"), up.count("G")
    cpg = up.count("CG")
    codes = _CODE[np.frombuffer(up.encode(), dtype=np.uint8)]
    g4p, g4m = len(G4_PLUS.findall(up)), len(G4_MINUS.findall(up))
    f = {
        "n_frac": up.count("N") / len(up),
        "gc": (c + g) / n_acgt if n_acgt else np.nan,
        "cpg_oe": cpg * n_acgt / (c * g) if c and g else np.nan,
        "softmask_frac": sum(ch.islower() for ch in raw) / len(raw),
        "g4_plus": g4p, "g4_minus": g4m, "g4_count": g4p + g4m,
    }
    f.update(kmer_freqs(codes) if n_acgt >= 4 else {col: np.nan for col in KMER_COLS})
    return f


def region_features(fasta_path, chrom: str, rs: int, re_: int) -> pd.DataFrame:
    """All WINDOW_BP windows at WINDOW_STRIDE in [rs, re_) with features and the N-filter flag.

    The grid must equal ORILINX's (`SlidingWindows`) for the same region; this is asserted
    by tests/test_window_alignment.py against the installed ORILINX code.
    """
    fa = pysam.FastaFile(str(fasta_path))
    clen = fa.get_reference_length(chrom)
    rs, re_ = max(0, rs), min(clen, re_)
    rows = []
    for start in range(rs, re_ - WINDOW_BP + 1, WINDOW_STRIDE):
        raw = fa.fetch(chrom, start, start + WINDOW_BP)
        if len(raw) != WINDOW_BP:
            raise PipelineError(f"{chrom}:{start} fetched {len(raw)} bp")
        rows.append({"chrom": chrom, "start": start, "end": start + WINDOW_BP, **window_features(raw)})
    fa.close()
    df = pd.DataFrame(rows)
    df["passes_n_filter"] = df.n_frac <= WINDOW_MAX_N_FRAC
    return df


def species_features(sp: str) -> pd.DataFrame:
    chrom, rs, re_ = panel_region(sp)
    df = region_features(require(panel_fasta(sp), f"{sp} panel FASTA"), chrom, rs, re_)
    df.insert(0, "species", sp)
    return df


@fail_loudly
def main() -> None:
    COMPOSITION_OUT.mkdir(parents=True, exist_ok=True)
    targets = sys.argv[1:] or list(PANEL)
    unknown = set(targets) - set(PANEL)
    if unknown:
        raise PipelineError(f"Unknown species: {unknown}")
    for sp in targets:
        df = species_features(sp)
        df.to_parquet(COMPOSITION_OUT / f"{sp}.parquet", index=False)
        kept = df[df.passes_n_filter]
        n_nan = int(kept[["gc", "cpg_oe"] + KMER_COLS].isna().any(axis=1).sum())
        print(f"[composition] {sp}: {len(df)} windows, {len(kept)} pass N filter, "
              f"{n_nan} kept windows with an undefined feature, "
              f"GC {kept.gc.mean():.4f}, softmask {kept.softmask_frac.mean():.3f}, "
              f"G4/window {kept.g4_count.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
