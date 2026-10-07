"""Download genomes from Ensembl / Ensembl Plants FTP into data/raw/.

Two sets:
  panel   the seven-species composition panel (Ensembl 116, soft-masked `dna_sm`).
          Every autosome is downloaded and scanned; one 5 Mb region per species is
          chosen: human = lowest-N 5 Mb window on chr21 (ties -> nearest the
          midpoint); every other species = among 5 Mb windows (100 kb grid, all
          autosomes) with <= 1% N and <= 80% soft-masked, the one whose GC is closest
          to the human region's GC.
          All candidates -> results/panel_region_candidates.tsv.gz,
          chosen regions -> results/panel_regions.tsv (and GC in the manifest).
  legacy  the six genomes of the original tokenizer audit (unmasked `dna`);
          yeast is used by the appendix validation.

For every file: verify against Ensembl's own CHECKSUMS (BSD `sum`) and record sha256.
Writes data/MANIFEST.tsv (one row per downloaded sequence file).

Usage: python src/fetch_genomes.py
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pysam

from common import (DATA_RAW, ENSEMBL_PLANTS_RELEASE, ENSEMBL_RELEASE, GENOMES,
                    MANIFEST, PANEL, PANEL_HUMAN_CHROM, PANEL_MAX_N_FRAC, PANEL_MAX_SOFTMASK, PANEL_RAW,
                    PANEL_REGION_BP, PANEL_REGIONS, PANEL_SCAN_STEP, RESULTS,
                    PipelineError, fail_loudly, genome_fasta, panel_fasta, sha256)


def _get(url: str, timeout: int = 120, tries: int = 3) -> bytes:
    """GET with a bounded retry for transient server errors (HTTP 5xx / network); then raise."""
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            transient = not isinstance(e, urllib.error.HTTPError) or e.code >= 500
            if not transient or attempt == tries:
                raise
            print(f"[fetch] {e} on {url}; retry {attempt}/{tries - 1}", flush=True)
            time.sleep(10 * attempt)


def _download(url: str, dest) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    tmp.rename(dest)


def bsd_sum(path) -> tuple[int, int]:
    """BSD checksum as printed by `sum` (the algorithm Ensembl uses in CHECKSUMS).

    Delegates to the system `sum` (BSD algorithm by default on macOS and GNU coreutils);
    checked against a pure-Python implementation of the same algorithm on a legacy file.
    """
    out = subprocess.run(["sum", str(path)], capture_output=True, text=True, check=True).stdout.split()
    return int(out[0]), int(out[1])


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


def fetch_legacy() -> list[dict]:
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
                rows.append({"set": "legacy", "genome": gid, "species": g["species"],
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

    return rows


def read_gz_sequence(gz) -> tuple[str, bytes]:
    """Single-record gzipped FASTA -> (name, sequence bytes, case preserved)."""
    name, chunks = None, []
    with gzip.open(gz, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if name is not None:
                    raise PipelineError(f"{gz} holds more than one record")
                name = line[1:].split()[0].decode()
            else:
                chunks.append(line.rstrip(b"\n\r"))
    if name is None:
        raise PipelineError(f"No FASTA header in {gz}")
    return name, b"".join(chunks)


def bin_counts(seq: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GC, AT, N and soft-masked (lower-case) counts per PANEL_SCAN_STEP bin (full bins only)."""
    raw = np.frombuffer(seq, dtype=np.uint8)
    nb = len(raw) // PANEL_SCAN_STEP
    raw = raw[: nb * PANEL_SCAN_STEP].reshape(nb, PANEL_SCAN_STEP)
    low = ((raw >= ord("a")) & (raw <= ord("z"))).sum(1)
    a = np.where((raw >= ord("a")) & (raw <= ord("z")), raw - 32, raw)
    gc = ((a == ord("G")) | (a == ord("C"))).sum(1)
    at = ((a == ord("A")) | (a == ord("T"))).sum(1)
    return gc, at, PANEL_SCAN_STEP - gc - at, low


def scan_windows(species: str, chrom: str, seq: bytes) -> pd.DataFrame:
    gc, at, n, low = bin_counts(seq)
    k = PANEL_REGION_BP // PANEL_SCAN_STEP
    if len(gc) < k:
        return pd.DataFrame()
    c = lambda x: np.convolve(x, np.ones(k, dtype=np.int64), mode="valid")
    g, t, nn, lo = c(gc), c(at), c(n), c(low)
    starts = np.arange(len(g)) * PANEL_SCAN_STEP
    with np.errstate(invalid="ignore", divide="ignore"):
        gcf = g / (g + t)
    return pd.DataFrame({"species": species, "chrom": chrom, "start": starts,
                         "end": starts + PANEL_REGION_BP, "gc": gcf, "n_frac": nn / PANEL_REGION_BP,
                         "softmask_frac": lo / PANEL_REGION_BP,
                         "chrom_len": len(seq)})


def panel_filenames(base: str, chroms: list[str]) -> dict[str, str]:
    listing = _get(f"{base}/").decode()
    out = {}
    for c in chroms:
        m = re.findall(rf'href="([^"]+\.dna_sm\.(?:chromosome|primary_assembly)\.{re.escape(c)}\.fa\.gz)"', listing)
        if len(m) != 1:
            raise PipelineError(f"Expected one dna_sm file for chromosome {c} at {base}, found {m}")
        out[c] = m[0]
    return out


def fetch_panel() -> list[dict]:
    rows, cands = [], []
    for sp, g in PANEL.items():
        sdir = PANEL_RAW / sp
        sdir.mkdir(parents=True, exist_ok=True)
        sums = ensembl_checksums(g["base"])
        asm = assembly_info(g["ensembl_name"])
        files = panel_filenames(g["base"], g["autosomes"])
        for chrom, fname in files.items():
            gz, url = sdir / fname, f"{g['base']}/{fname}"
            if not gz.exists():
                print(f"[fetch] {sp}: downloading {fname}", flush=True)
                _download(url, gz)
            got = bsd_sum(gz)
            if fname not in sums or got != sums[fname]:
                raise PipelineError(f"Checksum mismatch/missing for {fname}: got {got}, Ensembl {sums.get(fname)}")
            name, seq = read_gz_sequence(gz)
            if name != chrom:
                raise PipelineError(f"{fname}: header {name!r} != expected chromosome {chrom!r}")
            cands.append(scan_windows(sp, chrom, seq))
            rows.append({"set": "panel", "genome": sp, "species": g["species"],
                         "assembly_name": asm["assembly_name"], "assembly_accession": asm["assembly_accession"],
                         "source": "Ensembl", "release": ENSEMBL_RELEASE, "file": fname, "url": url,
                         "ensembl_bsd_sum": f"{got[0]} {got[1]}", "sha256_gz": sha256(gz),
                         "seq_name": chrom, "length": len(seq), "n_count": seq.upper().count(b"N")})
        print(f"[fetch] {sp}: {len(files)} autosome(s) verified and scanned", flush=True)

    cand = pd.concat(cands, ignore_index=True)
    cand.to_csv(RESULTS / "panel_region_candidates.tsv.gz", sep="\t", index=False, float_format="%.6f")

    # human: lowest-N window on chr21, ties -> nearest the chromosome midpoint
    h = cand[(cand.species == "human") & (cand.chrom == PANEL_HUMAN_CHROM)].copy()
    h["mid_dist"] = (h.start + PANEL_REGION_BP / 2 - h.chrom_len / 2).abs()
    hb = h.sort_values(["n_frac", "mid_dist"]).iloc[0]
    target = float(hb.gc)
    if hb.softmask_frac > PANEL_MAX_SOFTMASK:
        raise PipelineError(f"Human region is {hb.softmask_frac:.1%} soft-masked (> {PANEL_MAX_SOFTMASK:.0%})")
    chosen = [{"species": "human", "chrom": hb.chrom, "start": int(hb.start), "end": int(hb.end),
               "gc": float(hb.gc), "n_frac": float(hb.n_frac), "softmask_frac": float(hb.softmask_frac),
               "abs_gc_diff_to_human": 0.0,
               "n_candidates": len(h), "rule": "lowest-N 5 Mb window on chr21"}]
    for sp in PANEL:
        if sp == "human":
            continue
        c = cand[(cand.species == sp) & (cand.n_frac <= PANEL_MAX_N_FRAC)
                 & (cand.softmask_frac <= PANEL_MAX_SOFTMASK)].copy()
        if c.empty:
            raise PipelineError(f"{sp}: no 5 Mb autosomal window with <= {PANEL_MAX_N_FRAC:.0%} N "
                                f"and <= {PANEL_MAX_SOFTMASK:.0%} soft-masked")
        c["d"] = (c.gc - target).abs()
        b = c.sort_values(["d", "n_frac", "chrom", "start"]).iloc[0]
        chosen.append({"species": sp, "chrom": b.chrom, "start": int(b.start), "end": int(b.end),
                       "gc": float(b.gc), "n_frac": float(b.n_frac), "softmask_frac": float(b.softmask_frac),
                       "abs_gc_diff_to_human": float(b.d),
                       "n_candidates": len(c),
                       "rule": f"closest GC to human among autosomal 5 Mb windows with <= {PANEL_MAX_N_FRAC:.0%} N "
                               f"and <= {PANEL_MAX_SOFTMASK:.0%} soft-masked"})
    reg = pd.DataFrame(chosen)
    reg["human_target_gc"] = target
    reg.to_csv(PANEL_REGIONS, sep="\t", index=False, float_format="%.6f")

    # extract each chosen chromosome (soft-masking kept, native coordinates) and index it
    for r in reg.itertuples():
        fname = [x for x in rows if x["genome"] == r.species and x["seq_name"] == r.chrom][0]["file"]
        out = panel_fasta(r.species)
        with gzip.open(PANEL_RAW / r.species / fname, "rb") as fh, open(out, "wb") as o:
            shutil.copyfileobj(fh, o)
        pysam.faidx(str(out))
        for x in rows:
            if x["genome"] == r.species and x["seq_name"] == r.chrom:
                x.update(region_start=r.start, region_end=r.end, region_gc=f"{r.gc:.6f}",
                         region_n_frac=f"{r.n_frac:.6f}", human_target_gc=f"{target:.6f}")
        print(f"[fetch] {r.species}: {r.chrom}:{r.start}-{r.end} GC {r.gc:.4f} (human {target:.4f})")
    return rows


@fail_loudly
def main() -> None:
    rows = fetch_panel() + fetch_legacy()
    cols = ["set", "genome", "species", "assembly_name", "assembly_accession", "source", "release",
            "seq_name", "length", "n_count", "region_start", "region_end", "region_gc", "region_n_frac",
            "human_target_gc", "file", "url", "ensembl_bsd_sum", "sha256_gz"]
    with open(MANIFEST, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"[fetch] wrote {MANIFEST.relative_to(MANIFEST.parent.parent)}")


if __name__ == "__main__":
    main()
