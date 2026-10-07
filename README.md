# orilinx-tokenizer-audit

Audit of the DNABERT-2 BPE tokenizer across six genomes, alongside ORILINX
replication-origin scores on matched regions and one ground-truth comparison in
budding yeast. **Descriptive only**: n = 6 genomes, so there are no correlation
statistics, no p-values and no causal claims.

## Status

| Step | Script | State |
|---|---|---|
| 1. Fetch genomes | `src/fetch_genomes.py` | done |
| 2. Tokenizer audit | `src/tokenizer_audit.py` | done |
| 3a. ORILINX pilot (1 Mb, human chr21) | `src/run_orilinx.py pilot` | done; **stopped here for review** |
| 3b. ORILINX matched ~5 Mb × 6 | `src/run_orilinx.py full --confirm-scale` | not run |
| 4. Yeast validation | `src/yeast_validation.py` | written; waits for 3b |
| 5. Analysis figure | `src/analysis.py` | written; waits for 3b + 4 |

Failures and workarounds are logged in [`NOTES.md`](NOTES.md).

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/orilinx fetch_models        # ~900 MB of weights into the installed package tree
```

Then run in order from the repo root:

```bash
.venv/bin/python src/fetch_genomes.py
.venv/bin/python src/tokenizer_audit.py
.venv/bin/python src/run_orilinx.py pilot
.venv/bin/python src/run_orilinx.py full --confirm-scale
.venv/bin/python src/yeast_validation.py
.venv/bin/python src/analysis.py
```

Every script stops with a non-zero exit on missing inputs or failed steps and
appends the traceback to `NOTES.md`. Nothing is imputed, mocked or synthesised.

## Data

* Genomes: Ensembl release 116 (Ensembl Plants 63 for *A. thaliana*), unmasked
  `dna` FASTA. Each file is verified against Ensembl's `CHECKSUMS` and its sha256
  is recorded. Assembly names, GCA accessions, sequence lengths and N counts are in
  [`data/MANIFEST.tsv`](data/MANIFEST.tsv). Genome files live in `data/raw/` and are git-ignored.
* Yeast labels: OriDB v2.1.0 collated *S. cerevisiae* origins
  (Confirmed / Likely / Dubious), cached to `data/labels/` (git-ignored).

| Genome | Sequences |
|---|---|
| human (GRCh38) | chr21 |
| mouse (GRCm39) | chr19 |
| chicken (GRCg7b) | chr28 |
| yeast (R64-1-1) | chrI–XVI (no mitochondrion) |
| fly (BDGP6.54) | chr4, chr2L |
| arabidopsis (TAIR10) | chr4 |

## Dependencies and licence

* All packages are pinned exactly in `requirements.txt`.
* **ORILINX** is Apache-2.0 (checked before use). It is installed as a package
  from `git+https://github.com/Pfuderer/ORILINX.git` at commit `a08ccbe`. No ORILINX
  code is vendored in this repo. Weight sha256s are written by `run_orilinx.py`.
* Tokenizer: `zhihan1996/DNABERT-2-117M` at revision `7bce263`. At runtime,
  `tokenizer_audit.py` asserts that its `tokenizer.json` is byte-identical to the
  one ORILINX loads (`MBoemo/DNABERT-2-117M-Flash` @ `8be1414`). The result is
  recorded in `results/tokenizer_provenance.json`.

## Methods (what each script does)

**Tokenizer audit.** Per genome, 1,000 windows of 2,000 bp. Each window start is
drawn uniformly over all valid start positions across that genome's sequences,
with seed `20261006 + genome index`. A window with >5% N is rejected and redrawn.
Windows are tokenized without special tokens, and the per-token offsets must sum
to 2,000 bp or the script stops. Reported per genome:
* fertility: tokens per kb, pooled;
* mean token length: bp per token;
* vocabulary coverage: distinct non-special token IDs used ÷ 4,096. Five of the
  4,096 IDs are special tokens, so the maximum is 4,091/4,096;
* the full token-length distribution.

**ORILINX regions.** The pilot uses the 1 Mb window of human chr21 with the
lowest N fraction, scanned on a 100 kb grid. The full run uses matched ~5 Mb
regions:
* For every genome except yeast: the lowest-N contiguous 5 Mb window on the
  genome's longest sequence. Ties go to the window nearest the chromosome midpoint.
* For yeast, where no chromosome is ≥5 Mb: whole chromosomes in assembly order
  until the total is ≥5 Mb (chrI–VIII, 5.39 Mb).

ORILINX runs with its default 2 kb window, 1 kb stride and `prob` scores. Two
non-default settings are needed on this CPU-only macOS machine: `--num_workers 0`
and `--batch_size 4`. They change memory and parallelism only; see `NOTES.md`.

**Yeast validation.** This is the only ground-truth comparison in the repo.
* OriDB coordinates are on the 2003 assembly, so each origin is lifted to R64 by
  exact, unique matching of its first and last 50 bp, taken from OriDB's 2003
  FASTA. The script stops if <95% of Confirmed origins lift.
* Window labels: **positive** if the 2 kb window contains the midpoint of a
  Confirmed origin. **Negative** if it overlaps no OriDB origin of any status.
  Everything else is **excluded**: partial Confirmed overlaps, Likely, Dubious, and
  spans of origins that did not lift.
* Metrics: AUC-ROC, AUC-PR (average precision), and the confusion matrix at the
  ORILINX README's recommended genome-wide threshold, probability > 0.9.
  Windows overlap (1 kb stride, 2 kb window), so they are not independent, and no
  confidence intervals or p-values are reported.

## Caveats to read before interpreting anything

* ORILINX was fine-tuned on **human** origins. Its preprint reports generalisation
  to mouse, sheep and chicken. Yeast is therefore a held-out species, but it is also
  far outside the training domain: budding-yeast origins are defined by a specific
  ACS motif, unlike metazoan origins. The >0.9 threshold was recommended for
  vertebrate genome-wide calling, not for yeast.
* The human chr21 pilot region may overlap ORILINX's training data. It is used for
  timing only, never for evaluation.
* The yeast AUC is a property of ORILINX on yeast. With six genomes, one of which
  has labels, nothing here can say whether tokenizer statistics relate to
  ORILINX accuracy.

## Results

_Filled in below from files in `results/`; each table names the file and script it came from._

### Tokenizer audit

Source: [`results/fertility.csv`](results/fertility.csv), produced by `src/tokenizer_audit.py`
(1,000 × 2 kb windows per genome). Figure: [`results/tokenizer_audit.png`](results/tokenizer_audit.png).
Full token-length counts: `results/token_length_distribution.csv`.

| Genome | Fertility (tokens/kb) | SD across windows | Mean token length (bp) | Vocab used (of 4,096) | Coverage | Windows rejected (>5% N) |
|---|---|---|---|---|---|---|
| human | 193.78 | 5.27 | 5.161 | 4088 | 99.8% | 165 |
| mouse | 195.76 | 4.47 | 5.108 | 4058 | 99.1% | 53 |
| chicken | 201.62 | 5.59 | 4.960 | 4021 | 98.2% | 4 |
| yeast | 201.28 | 3.24 | 4.968 | 4016 | 98.0% | 0 |
| fly | 202.53 | 4.36 | 4.937 | 4039 | 98.6% | 1 |
| arabidopsis | 198.42 | 4.05 | 5.040 | 4018 | 98.1% | 0 |

Descriptively, pooled fertility spans 193.78–202.53 tokens/kb across the six genomes.
The per-window SDs are 3–6 tokens/kb.

### ORILINX pilot

Source: [`results/orilinx/pilot_timing.json`](results/orilinx/pilot_timing.json), produced by
`src/run_orilinx.py pilot`. Scores: `results/orilinx/pilot_human_chr21_1Mb/21.csv`.

| | |
|---|---|
| Region | human chr21:22,900,000–23,900,000 (lowest-N 1 Mb window; N fraction 0) |
| Windows scored | 999 |
| Wall-clock | 8,441.9 s |
| Seconds per window | 8.45 |
| Hardware | CPU only (no CUDA), macOS arm64, 8 cores; torch used 4 threads; `--batch_size 4 --num_workers 0` |
| Planned full run | 30.39 Mb total: 5 Mb each, except yeast at 5,392,573 bp (`planned_full_bp`) |
| Projected full-run wall-clock at pilot speed | 71.3 h |

The full run has **not** been started; it needs an explicit decision (see `NOTES.md`).
