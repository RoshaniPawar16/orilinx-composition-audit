"""Download the six genomes from Ensembl / Ensembl Plants FTP into data/raw/.

For every file: verify against Ensembl's own CHECKSUMS (BSD `sum`), record
sha256, then merge each genome's chromosomes into one FASTA and index it.
Writes data/MANIFEST.tsv (one row per sequence).

Usage: python src/fetch_genomes.py
"""
from __future__ import annotations

import gzip
import json
import shutil
import urllib.request

import pysam

from common import (DATA_RAW, ENSEMBL_PLANTS_RELEASE, ENSEMBL_RELEASE, GENOMES,
                    MANIFEST, PipelineError, fail_loudly, genome_fasta, sha256)


def _get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _download(url: str, dest) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    tmp.rename(dest)


def bsd_sum(path) -> tuple[int, int]:
    """BSD checksum as printed by `sum` (the algorithm Ensembl uses in CHECKSUMS)."""
    s, n = 0, 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            n += len(chunk)
            for b in chunk:
                s = ((s >> 1) | ((s & 1) << 15)) + b
                s &= 0xFFFF
    return s, (n + 1023) // 1024


def ensembl_checksums(base: str) -> dict[str, tuple[int, int]]:
    out = {}
    for line in _get(f"{base}/CHECKSUMS").decode().splitlines():
        parts = line.split()
        if len(parts) == 3:
            out[parts[2]] = (int(parts[0]), int(parts[1]))
    if not out:
        raise PipelineError(f"Empty or unparsable CHECKSUMS at {base}")
    return out


def assembly_info(ensembl_name: str) -> dict:
    url = f"https://rest.ensembl.org/info/assembly/{ensembl_name}?content-type=application/json"
    d = json.loads(_get(url))
    if "assembly_accession" not in d:
        raise PipelineError(f"No assembly_accession from Ensembl REST for {ensembl_name}: {d}")
    return d


@fail_loudly
def main() -> None:
    rows = []
    for gid, g in GENOMES.items():
        gdir = DATA_RAW / gid
        gdir.mkdir(parents=True, exist_ok=True)
        sums = ensembl_checksums(g["base"])
        asm = assembly_info(g["ensembl_name"])
        release = ENSEMBL_PLANTS_RELEASE if "ensemblgenomes" in g["base"] else ENSEMBL_RELEASE

        merged = genome_fasta(gid)
        merged_tmp = merged.with_suffix(".fa.part")
        with open(merged_tmp, "wb") as out:
            for fname in g["files"]:
                gz = gdir / fname
                url = f"{g['base']}/{fname}"
                if not gz.exists():
                    print(f"[fetch] {gid}: downloading {fname}")
                    _download(url, gz)
                if fname not in sums:
                    raise PipelineError(f"{fname} not listed in Ensembl CHECKSUMS at {g['base']}")
                got = bsd_sum(gz)
                if got != sums[fname]:
                    raise PipelineError(f"Checksum mismatch for {fname}: got {got}, Ensembl says {sums[fname]}")
                with gzip.open(gz, "rb") as fh:
                    shutil.copyfileobj(fh, out)
                rows.append({"genome": gid, "species": g["species"],
                             "assembly_name": asm["assembly_name"],
                             "assembly_accession": asm["assembly_accession"],
                             "source": "Ensembl Plants" if "ensemblgenomes" in g["base"] else "Ensembl",
                             "release": release, "file": fname, "url": url,
                             "ensembl_bsd_sum": f"{got[0]} {got[1]}", "sha256_gz": sha256(gz)})
        merged_tmp.rename(merged)
        pysam.faidx(str(merged))

        # attach per-sequence name/length/N-count to the file rows
        fa = pysam.FastaFile(str(merged))
        file_rows = [r for r in rows if r["genome"] == gid]
        if len(fa.references) != len(file_rows):
            raise PipelineError(f"{gid}: expected {len(file_rows)} sequences, found {fa.references}")
        for r, name in zip(file_rows, fa.references):
            seq = fa.fetch(name).upper()
            r.update(seq_name=name, length=len(seq), n_count=seq.count("N"))
        fa.close()
        print(f"[fetch] {gid}: {len(file_rows)} sequence(s), {sum(r['length'] for r in file_rows):,} bp")

    cols = ["genome", "species", "assembly_name", "assembly_accession", "source", "release",
            "seq_name", "length", "n_count", "file", "url", "ensembl_bsd_sum", "sha256_gz"]
    with open(MANIFEST, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"[fetch] wrote {MANIFEST}")


if __name__ == "__main__":
    main()
