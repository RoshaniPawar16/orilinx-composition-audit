"""DNABERT-2 tokenizer audit across six genomes.

Per genome: 1,000 random 2,000 bp windows (fixed seed; windows with >5% N are
rejected and redrawn), tokenized without special tokens.

Outputs
  results/fertility.csv                 one row per genome (summary metrics)
  results/fertility_per_window.csv      one row per sampled window
  results/token_length_distribution.csv genome x token length counts
  results/tokenizer_audit.png           figure
  results/tokenizer_provenance.json     tokenizer revision + hash check vs ORILINX's copy

Usage: python src/tokenizer_audit.py
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import GENOMES, RESULTS, SEED, PipelineError, fail_loudly, genome_fasta, require

TOKENIZER_REPO = "zhihan1996/DNABERT-2-117M"
TOKENIZER_REV = "7bce263b15377fc15361f52cfab88f8b586abda0"
# The tokenizer ORILINX actually loads at inference time.
ORILINX_TOKENIZER_REPO = "MBoemo/DNABERT-2-117M-Flash"
ORILINX_TOKENIZER_REV = "8be1414aab8283f09008c17651bc60beae65d77b"

N_WINDOWS = 1000
WINDOW = 2000
MAX_N_FRAC = 0.05
EXPECTED_VOCAB = 4096
MAX_DRAWS = 1_000_000

INK, MUTED, MARK = "#1f1f1e", "#6b6a63", "#2a78d6"


def _file_hash(repo: str, rev: str) -> str:
    p = hf_hub_download(repo, "tokenizer.json", revision=rev)
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sample_windows(fasta_path, rng: np.random.Generator):
    """Uniform over all valid 2 kb start positions across the genome's sequences."""
    fa = pysam.FastaFile(str(fasta_path))
    names = list(fa.references)
    n_starts = np.array([fa.get_reference_length(n) - WINDOW + 1 for n in names])
    if (n_starts <= 0).any():
        raise PipelineError(f"Sequence shorter than {WINDOW} bp in {fasta_path}")
    p = n_starts / n_starts.sum()
    out, draws, rejected = [], 0, 0
    while len(out) < N_WINDOWS:
        if draws >= MAX_DRAWS:
            raise PipelineError(f"{fasta_path}: only {len(out)} valid windows after {draws} draws")
        draws += 1
        i = rng.choice(len(names), p=p)
        start = int(rng.integers(0, n_starts[i]))
        seq = fa.fetch(names[i], start, start + WINDOW).upper()
        if len(seq) != WINDOW:
            raise PipelineError(f"Short fetch {names[i]}:{start}")
        if seq.count("N") / WINDOW > MAX_N_FRAC:
            rejected += 1
            continue
        out.append((names[i], start, seq))
    fa.close()
    return out, draws, rejected


@fail_loudly
def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    h_audit = _file_hash(TOKENIZER_REPO, TOKENIZER_REV)
    h_orilinx = _file_hash(ORILINX_TOKENIZER_REPO, ORILINX_TOKENIZER_REV)
    if h_audit != h_orilinx:
        raise PipelineError(f"tokenizer.json differs between {TOKENIZER_REPO} ({h_audit}) and "
                            f"ORILINX's {ORILINX_TOKENIZER_REPO} ({h_orilinx}); audit would not reflect ORILINX input")

    tok = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REV)
    vocab_size = len(tok)
    if vocab_size != EXPECTED_VOCAB:
        raise PipelineError(f"Vocabulary size {vocab_size} != {EXPECTED_VOCAB}")
    special_ids = set(tok.all_special_ids)
    unk_id = tok.unk_token_id

    summary, per_window, length_rows = [], [], []
    for k, gid in enumerate(GENOMES):
        fasta = require(genome_fasta(gid), f"{gid} FASTA")
        rng = np.random.default_rng(SEED + k)
        windows, draws, rejected = sample_windows(fasta, rng)

        used = set()
        len_counts = Counter()
        n_unk_total = 0
        for chrom, start, seq in windows:
            enc = tok(seq, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            if any(i in special_ids and i != unk_id for i in ids):
                raise PipelineError(f"Unexpected special token in {gid} {chrom}:{start}")
            covered = sum(e - s for s, e in enc["offset_mapping"])
            if covered != WINDOW:
                raise PipelineError(f"Offsets cover {covered} bp, not {WINDOW}, in {gid} {chrom}:{start}")
            n_unk = sum(i == unk_id for i in ids)
            n_unk_total += n_unk
            used.update(i for i in ids if i not in special_ids)
            lens = [e - s for s, e in enc["offset_mapping"]]
            len_counts.update(lens)
            per_window.append({"genome": gid, "chrom": chrom, "start": start, "n_tokens": len(ids),
                               "fertility_tokens_per_kb": len(ids) / (WINDOW / 1000),
                               "mean_token_length_bp": WINDOW / len(ids),
                               "gc_frac": (seq.count("G") + seq.count("C")) / WINDOW,
                               "n_frac": seq.count("N") / WINDOW, "n_unk": n_unk})

        pw = pd.DataFrame([r for r in per_window if r["genome"] == gid])
        total_tokens = int(pw["n_tokens"].sum())
        summary.append({
            "genome": gid, "species": GENOMES[gid]["species"],
            "n_windows": len(windows), "draws": draws, "rejected_n_gt_5pct": rejected,
            "total_tokens": total_tokens,
            "fertility_tokens_per_kb": total_tokens / (len(windows) * WINDOW / 1000),
            "fertility_sd_across_windows": pw["fertility_tokens_per_kb"].std(ddof=1),
            "fertility_p05": pw["fertility_tokens_per_kb"].quantile(0.05),
            "fertility_p95": pw["fertility_tokens_per_kb"].quantile(0.95),
            "mean_token_length_bp": len(windows) * WINDOW / total_tokens,
            "vocab_tokens_used": len(used),  # excludes special tokens ([UNK] etc.)
            "vocab_special_tokens": len(special_ids),
            "vocab_coverage": len(used) / vocab_size,
            "unk_tokens": n_unk_total,
            "mean_gc": pw["gc_frac"].mean(),
        })
        for L, c in sorted(len_counts.items()):
            length_rows.append({"genome": gid, "token_length_bp": L, "count": c, "fraction": c / total_tokens})
        print(f"[audit] {gid}: fertility {summary[-1]['fertility_tokens_per_kb']:.2f} tok/kb, "
              f"coverage {summary[-1]['vocab_coverage']:.3f}")

    s = pd.DataFrame(summary)
    s.to_csv(RESULTS / "fertility.csv", index=False, float_format="%.6g")
    pd.DataFrame(per_window).to_csv(RESULTS / "fertility_per_window.csv", index=False, float_format="%.6g")
    ld = pd.DataFrame(length_rows)
    ld.to_csv(RESULTS / "token_length_distribution.csv", index=False, float_format="%.6g")
    json.dump({"tokenizer_repo": TOKENIZER_REPO, "revision": TOKENIZER_REV,
               "tokenizer_json_sha256": h_audit,
               "orilinx_tokenizer_repo": ORILINX_TOKENIZER_REPO, "orilinx_revision": ORILINX_TOKENIZER_REV,
               "orilinx_tokenizer_json_sha256": h_orilinx, "identical": h_audit == h_orilinx,
               "vocab_size": vocab_size, "special_token_ids": sorted(special_ids), "seed": SEED, "n_windows": N_WINDOWS, "window_bp": WINDOW,
               "max_n_frac": MAX_N_FRAC},
              open(RESULTS / "tokenizer_provenance.json", "w"), indent=2)
    plot(s, pd.DataFrame(per_window), ld)


def plot(s: pd.DataFrame, pw: pd.DataFrame, ld: pd.DataFrame) -> None:
    order = list(GENOMES)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(11, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 1, 1, 1])

    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(order))[::-1]
    for yi, gid in zip(y, order):
        v = pw.loc[pw.genome == gid, "fertility_tokens_per_kb"].to_numpy()
        jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(v))
        ax.scatter(v, yi + jitter, s=3, color=MARK, alpha=0.18, linewidths=0)
        m = s.loc[s.genome == gid, "fertility_tokens_per_kb"].item()
        ax.plot([m, m], [yi - 0.38, yi + 0.38], color=INK, lw=2)
        ax.text(m, yi + 0.42, f"{m:.1f}", ha="center", va="bottom", color=INK, fontsize=8)
    ax.set_yticks(y, [f"{g}\n{GENOMES[g]['species']}" for g in order], fontsize=8)
    ax.set_xlabel("tokens per kb (per 2 kb window; bar = pooled)")
    ax.set_title("Fertility", loc="left", color=INK, fontweight="bold")
    ax.grid(axis="x", color="#e6e5df", lw=0.6)
    ax.set_axisbelow(True)

    # x-range covers lengths holding >=0.1% of tokens in any genome; rarer, longer tokens stay in the CSV
    xmax = ld.loc[ld.fraction >= 1e-3, "token_length_bp"].max()
    ymax = ld.fraction.max() * 1.1
    for i, gid in enumerate(order):
        a = fig.add_subplot(gs[i // 3, 1 + i % 3])
        d = ld[ld.genome == gid]
        a.bar(d.token_length_bp, d.fraction, width=0.8, color=MARK, linewidth=0)
        row = s[s.genome == gid].iloc[0]
        a.set_title(f"{gid}\nmean {row.mean_token_length_bp:.2f} bp · vocab {row.vocab_coverage:.1%}",
                    loc="left", fontsize=8, color=INK)
        a.set_xlim(0, xmax + 1)
        a.set_ylim(0, ymax)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        if i % 3 == 0:
            a.set_ylabel("share of tokens")
        if i // 3 == 1:
            a.set_xlabel("token length (bp)")
    fig.suptitle("DNABERT-2 tokenizer on 1,000 × 2 kb windows per genome", x=0.01, ha="left",
                 color=INK, fontweight="bold")
    fig.savefig(RESULTS / "tokenizer_audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
