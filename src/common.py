"""Shared paths, genome definitions and the fail-loudly helper.

Every script imports from here so that genome identities, releases and
seeds are defined exactly once.
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_LABELS = ROOT / "data" / "labels"
MANIFEST = ROOT / "data" / "MANIFEST.tsv"
RESULTS = ROOT / "results"
ORILINX_OUT = RESULTS / "orilinx"
NOTES = ROOT / "NOTES.md"

SEED = 20261006

ENSEMBL_RELEASE = 116
ENSEMBL_PLANTS_RELEASE = 63
_ENS = f"https://ftp.ensembl.org/pub/release-{ENSEMBL_RELEASE}/fasta"
_ENS_PLANTS = f"https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-{ENSEMBL_PLANTS_RELEASE}/fasta"

YEAST_CHROMS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII",
                "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]

# genome_id -> definition. Order here is the order used in every table/figure.
GENOMES: dict[str, dict] = {
    "human": {
        "species": "Homo sapiens", "ensembl_name": "homo_sapiens",
        "base": f"{_ENS}/homo_sapiens/dna",
        "files": ["Homo_sapiens.GRCh38.dna.chromosome.21.fa.gz"],
    },
    "mouse": {
        "species": "Mus musculus", "ensembl_name": "mus_musculus",
        "base": f"{_ENS}/mus_musculus/dna",
        "files": ["Mus_musculus.GRCm39.dna.chromosome.19.fa.gz"],
    },
    "chicken": {
        "species": "Gallus gallus", "ensembl_name": "gallus_gallus",
        "base": f"{_ENS}/gallus_gallus/dna",
        "files": ["Gallus_gallus.bGalGal1.mat.broiler.GRCg7b.dna.primary_assembly.28.fa.gz"],
    },
    "yeast": {
        "species": "Saccharomyces cerevisiae", "ensembl_name": "saccharomyces_cerevisiae",
        "base": f"{_ENS}/saccharomyces_cerevisiae/dna",
        "files": [f"Saccharomyces_cerevisiae.R64-1-1.dna.chromosome.{c}.fa.gz" for c in YEAST_CHROMS],
    },
    "fly": {
        "species": "Drosophila melanogaster", "ensembl_name": "drosophila_melanogaster",
        "base": f"{_ENS}/drosophila_melanogaster/dna",
        "files": ["Drosophila_melanogaster.BDGP6.54.dna.primary_assembly.4.fa.gz",
                  "Drosophila_melanogaster.BDGP6.54.dna.primary_assembly.2L.fa.gz"],
    },
    "arabidopsis": {
        "species": "Arabidopsis thaliana", "ensembl_name": "arabidopsis_thaliana",
        "base": f"{_ENS_PLANTS}/arabidopsis_thaliana/dna",
        "files": ["Arabidopsis_thaliana.TAIR10.dna.chromosome.4.fa.gz"],
    },
}


def genome_fasta(genome_id: str) -> Path:
    """Path of the merged, bgzip-free, faidx-indexed FASTA for a genome."""
    return DATA_RAW / genome_id / f"{genome_id}.fa"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PipelineError(RuntimeError):
    """Raised for any missing input or failed step. Never caught silently."""


def record_failure(script: str, msg: str) -> None:
    ts = _dt.datetime.now().isoformat(timespec="seconds")
    if not NOTES.exists():
        NOTES.write_text("# NOTES\n\nFailures are appended automatically by `src/common.py`.\n")
    with open(NOTES, "a") as fh:
        fh.write(f"\n## {ts} — `{script}` FAILED\n\n```\n{msg.rstrip()}\n```\n")


def fail_loudly(fn):
    """Decorator for script entry points: any exception is written to NOTES.md, then re-raised."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SystemExit as e:
            if e.code not in (0, None):
                record_failure(Path(sys.argv[0]).name, f"SystemExit({e.code})")
            raise
        except BaseException:
            record_failure(Path(sys.argv[0]).name, traceback.format_exc())
            raise
    return wrapper


def require(path: Path, what: str) -> Path:
    if not path.exists():
        raise PipelineError(f"Missing {what}: {path}. Run the upstream script first.")
    return path
