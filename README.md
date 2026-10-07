# orilinx-composition-audit

> **Work in progress.** The composition-prediction result is not in yet: it needs ORILINX
> scores from a CUDA host (see Status). Nothing below reports a model result.

## Question

ORILINX is a DNABERT-2 model fine-tuned to predict DNA replication origins. How much of
its per-window score can be predicted from sequence composition alone, and how much does
each feature family add: GC, then CpG and G-quadruplex motifs, then the full 1–4-mer
spectrum with repeat content? Is a composition model fitted on human as accurate in other
species as a model fitted within each species?

This is a prediction-accuracy question. The repo reports how well composition features
predict ORILINX's output on held-out windows, and nothing about what ORILINX computes
internally.

## Status

| Step | Script | State |
|---|---|---|
| Fetch panel + region selection | `src/fetch_genomes.py` | done |
| Composition features | `src/composition_features.py` | done (7 × 2,500 windows) |
| Verification tests | `tests/*.py` | pass (see Verification) |
| ORILINX CUDA pilot (1 Mb, human) | `src/run_orilinx.py pilot` | needs a CUDA host |
| ORILINX 7 × 5 Mb | `src/run_orilinx.py full --confirm-scale` | gated on the pilot |
| Composition model + ablations | `src/composition_model.py` | waits for ORILINX |
| Cross-species transfer | `src/cross_species_transfer.py` | waits for the model |
| Table + two figures | `src/analysis.py` | waits for the above |
| Appendix: yeast vs OriDB | `src/yeast_validation.py` | liftover done; scoring waits for ORILINX |

Failures, workarounds and recorded decisions are in [`NOTES.md`](NOTES.md).

## Data

The panel is seven species from **Ensembl release 116**, using **soft-masked** (`dna_sm`)
FASTA so that repeat content can be measured:
* mammals: human (GRCh38.p14), macaque (Mmul_10), mouse (GRCm39), rat (GRCr8),
  cow (ARS-UCD2.0) and dog (ROS_Cfam_1.0);
* chicken (GRCg7b) as the outgroup.

Every downloaded file is verified against Ensembl's `CHECKSUMS`. Assembly accessions,
sha256 hashes, and each chosen region and its GC are in [`data/MANIFEST.tsv`](data/MANIFEST.tsv).
Genome files are git-ignored.

**Region selection** (`src/fetch_genomes.py`). There is one 5 Mb autosomal region per species:
* **Human:** the lowest-N 5 Mb window on chr21 (ties go to the window nearest the
  chromosome midpoint). Its GC is the target for all other species.
* **Other species:** all autosomes are scanned on a 100 kb grid. Among 5 Mb windows
  with ≤1% N and **≤80% soft-masked**, the one with GC closest to the human region's is
  chosen.
* Every candidate window is kept in `results/panel_region_candidates.tsv.gz`.

Source: `results/panel_regions.tsv` (produced by `src/fetch_genomes.py`). GC and
soft-masked fractions are for the whole 5 Mb region; "candidates" counts the eligible
windows scanned.

| Species | Assembly | Region | GC | Soft-masked | \|ΔGC\| to human (pp) | Candidates |
|---|---|---|---|---|---|---|
| human | GRCh38.p14 | 21:20,900,000–25,900,000 | 0.3552 | 0.521 | 0.00 | 418 |
| macaque | Mmul_10 | 6:97,300,000–102,300,000 | 0.3552 | 0.525 | 0.00 | 23,533 |
| mouse | GRCm39 | 14:88,900,000–93,900,000 | 0.3614 | 0.524 | 0.62 | 22,391 |
| rat | GRCr8 | 2:64,800,000–69,800,000 | 0.3619 | 0.594 | 0.67 | 24,371 |
| cow | ARS-UCD2.0 | 1:30,000,000–35,000,000 | 0.3639 | 0.560 | 0.87 | 23,460 |
| dog | ROS_Cfam_1.0 | 34:29,000,000–34,000,000 | 0.3552 | 0.416 | 0.00 | 19,879 |
| chicken | bGalGal1.mat.broiler.GRCg7b | 2:69,500,000–74,500,000 | 0.3599 | 0.208 | 0.47 | 7,921 |

**Recorded decisions** (details in `NOTES.md`):
1. **≤80% soft-mask cap.** The GC-only rule first selected rat chr8:700,000–5,700,000,
   which is 99.8% soft-masked: satellite DNA at the chromosome end, against 52.1% for the
   human region. Adding the cap moved rat to **chr2:64,800,000–69,800,000** (59.4% masked;
   |ΔGC| to human 0.67 pp, previously 0.63 pp). No other species changed. Strict repeat
   matching was not possible, because no 5 Mb chicken window is more than 35.7% masked
   (`results/panel_region_candidates.tsv.gz`).
2. **One excluded chicken window.** One chicken window contains no C, so its CpG
   observed/expected is undefined. It is excluded from every feature set and counted,
   never imputed (`results/composition/chicken.parquet`; recorded as `n_excluded_undefined`
   by `src/composition_model.py`).

## Methods

**Windows and ORILINX alignment.**
* Windows are 2,000 bp at a **2,000 bp stride** (non-overlapping).
* ORILINX runs with `--stride 2000 --max_N_frac 0.05`, so each composition row joins 1:1
  to one ORILINX score on (chrom, start, end). Windows with >5% N are dropped by both.
  `tests/test_window_alignment.py` asserts that the two coordinate sets are identical.
* The earlier CPU pilot (2026-10-06) used a **1 kb stride** and is **timing-only**: none
  of its scores enter any analysis (see the CPU-pilot appendix).

**Features** (`src/composition_features.py`):
* GC fraction;
* CpG observed/expected;
* 1- to 4-mer frequencies on the + strand (340 features);
* soft-masked (repeat) fraction;
* G-quadruplex motif count, using `G{3,}N{1,7}G{3,}N{1,7}G{3,}N{1,7}G{3,}` on both strands.

Motifs spanning a window edge are not counted. Undefined values are never imputed.

**Model** (`src/composition_model.py`):
* Target: the ORILINX logit per window. Spearman ρ is the same whether the logit or the
  probability is used.
* Models: ridge regression (standardised, α = 1.0) and LightGBM, with fixed parameters
  and no tuning.
* Three nested feature sets: GC alone → GC + CpG o/e + G4 → full (344 features: GC, CpG o/e,
  G4, soft-masked fraction and 340 k-mers).
* Metrics: Spearman ρ and R² on pooled held-out predictions, plus per fold.
* Permutation importance (drop in held-out R², per feature and per feature family) for the
  LightGBM full model, computed on test folds only.

**Splits.** Splits are never random. Each region lies on one chromosome, so it is cut into
five contiguous ~1 Mb blocks. Each block is the test set once, and training windows within
100 kb of the test block are dropped. The realised train–test gap is measured in every
fold, and the script refuses to run if any fold is under 100 kb.

**Cross-species transfer** (`src/cross_species_transfer.py`): fit on all human windows,
predict ORILINX scores in each other species, and report Spearman ρ per species against
that species' within-species blocked-CV ρ (the ceiling). The gap is ceiling minus transfer.

**Within-species vs across-species statistics.** Every ρ and R² in this repo is a
*within-genome* statistic, computed over one species' ~2,500 windows. Across species there
are only n = 7 points. No correlation coefficient, p-value or fit line is computed or drawn
across species; per-species values are shown side by side only (`src/analysis.py`).

## Verification

Run with `.venv/bin/python tests/<name>.py`. Each test exits non-zero and logs to
`NOTES.md` on failure. None needs CUDA.

| Test | What it asserts |
|---|---|
| `test_window_alignment.py` | ORILINX's installed window code (its region parser and `SlidingWindows`, fed the exact arguments `run_orilinx.py` sends) and `composition_features.region_features` give identical coordinate sets, before and after the N filter. Covered on a synthetic 100 kb FASTA: aligned region, offset non-multiple region, two chromosomes, the 5.00%/5.05% N boundary and lower-case `n`. |
| `test_splits.py` | For every species, every fold's train–test gap, re-measured by brute force over all window pairs, is ≥100 kb; every window is tested exactly once; an unattainable gap makes the script refuse. |
| `test_no_local_paths.py` | No file under `results/` (raw, gunzipped or parquet strings) contains `/Users/`, `/home/<user>/`, scratch paths or the local username. |

## Results: composition prediction

Pending ORILINX scores. When present: `results/model/ablation.csv`,
`results/model/transfer.csv`, `results/summary_table.csv`, `results/fig_ablation_r2.png`
and `results/fig_transfer_vs_within.png`. Every number placed here will name its file and
the script that produced it.

## Prior negative result: the tokenizer audit

This repo began as `orilinx-tokenizer-audit` (public snapshot: commit `8fadd02`). The
hypothesis was that DNABERT-2's BPE tokenizer tiles different genomes differently. It was a
**low-prior hypothesis**: the 4,096-token vocabulary over a four-letter alphabet equals the
size of complete 6-mer space (4⁶ = 4,096), so near-identical tiling across genomes was the
expected outcome.

That is what was observed. Source: `results/fertility.csv` (`src/tokenizer_audit.py`;
1,000 random 2 kb windows per genome; unmasked Ensembl 116 / Ensembl Plants 63 FASTA;
tokenizer `zhihan1996/DNABERT-2-117M` @ `7bce263`, byte-identical to the tokenizer ORILINX
loads, see `results/tokenizer_provenance.json`).

| Genome | Fertility (tokens/kb) | SD across windows | Mean token length (bp) | Vocab used (of 4,096) | Coverage | Windows rejected (>5% N) |
|---|---|---|---|---|---|---|
| human | 193.78 | 5.27 | 5.161 | 4088 | 99.8% | 165 |
| mouse | 195.76 | 4.47 | 5.108 | 4058 | 99.1% | 53 |
| chicken | 201.62 | 5.59 | 4.960 | 4021 | 98.2% | 4 |
| yeast | 201.28 | 3.24 | 4.968 | 4016 | 98.0% | 0 |
| fly | 202.53 | 4.36 | 4.937 | 4039 | 98.6% | 1 |
| arabidopsis | 198.42 | 4.05 | 5.040 | 4018 | 98.1% | 0 |

With fertility spanning only 193.78–202.53 tokens/kb, the planned fertility-vs-ORILINX
comparison was not run.

## Limitations

TODO — author to write

## Caveats

* ORILINX was fine-tuned on **human** origins. The human region (chr21) may overlap its
  training data. That would affect human's within-species numbers, and human is also the
  source species for transfer.
* The target is ORILINX's score, not experimental origin data. The only ground-truth
  comparison is the yeast appendix.
* The panel regions were GC-matched by design, so all seven sample a narrow GC band
  (35.5–36.4%; `results/panel_regions.tsv`).

## Provenance and dependencies

* **Pinning:** every package is pinned exactly in `requirements.txt` (Python 3.11).
  `torch==2.6.0` is ORILINX's own pin.
* **ORILINX** is Apache-2.0. It is a pinned dependency
  (`git+https://github.com/Pfuderer/ORILINX.git@a08ccbe`) and never vendored.
  `src/run_orilinx.py` checks the weights against fixed sha256 hashes before scoring,
  requires CUDA (`--allow-cpu` is for debugging only and is recorded in outputs), and keeps
  the pilot → `--confirm-scale` gate.
* **Non-CUDA workarounds:** `--num_workers 0` on macOS and `--batch_size 4` on CPU are
  kept; see `NOTES.md`.
* **Logs:** written logs are stripped of machine-specific paths (`common.scrub_paths`).

## Reproduce in three commands

```bash
# 1. environment + pinned ORILINX weights (Python 3.11; use a CUDA host)
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/orilinx fetch_models

# 2. data, composition features, checks, ORILINX 1 Mb CUDA pilot (stops after printing the timing)
.venv/bin/python src/fetch_genomes.py && .venv/bin/python src/composition_features.py && for t in tests/test_*.py; do .venv/bin/python "$t" || exit 1; done && .venv/bin/python src/run_orilinx.py pilot

# 3. after reviewing the pilot timing: score all seven regions, model, transfer, table + figures
.venv/bin/python src/run_orilinx.py full --confirm-scale && .venv/bin/python src/composition_model.py && .venv/bin/python src/cross_species_transfer.py && .venv/bin/python src/analysis.py
```

## Appendix A: yeast vs OriDB (secondary)

This is the original ground-truth check, kept but demoted.
* **Labels:** OriDB v2.1.0 *S. cerevisiae* origins (Confirmed / Likely / Dubious). They
  are on the 2003 assembly, while Ensembl uses R64-1-1.
* **Liftover** (`src/yeast_validation.py`): each origin's first and last 50 bp are taken
  from OriDB's own 2003 FASTA and matched exactly and uniquely near the old position in
  R64. **401/410 Confirmed origins (97.8%) lift.** Source:
  `results/yeast_liftover_summary.json`. The script refuses to evaluate below 95%.
* **Scoring:** after `src/run_orilinx.py appendix-yeast --confirm-scale`, ORILINX windows on
  chrI–VIII are scored against Confirmed origins (AUC-ROC, AUC-PR and the >0.9 operating
  point). Likely, Dubious and unlifted spans are excluded rather than counted as negatives.
* **Domain:** ORILINX was fine-tuned on human origins, so yeast is held out and far from
  the training domain.

## Appendix B: CPU pilot (timing only)

The 2026-10-06 CPU pilot scored 999 windows of human chr21:22,900,000–23,900,000 at a
**1 kb stride** in 8,441.9 s on an 8 GB Mac (`results/orilinx/pilot_timing.json`). That is
the reason ORILINX now runs on CUDA. Its scores are not used anywhere.
