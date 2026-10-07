"""Run ORILINX (installed as a package from requirements.txt; never vendored).

  python src/run_orilinx.py pilot
      1 Mb of human chr21, prints wall-clock, writes results/orilinx/pilot_timing.json
      and STOPS. Nothing is scaled automatically.

  python src/run_orilinx.py full --confirm-scale
      Matched ~5 Mb per genome (regions chosen by `select_regions`, written to
      results/orilinx/regions.tsv). Refuses to run unless the pilot exists and
      --confirm-scale is given.

Model weights must have been fetched once with `orilinx fetch_models`; they are
located inside the installed package tree and their sha256 is recorded.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pysam

from common import (GENOMES, ORILINX_OUT, PipelineError, fail_loudly, genome_fasta,
                    require, sha256)

PILOT_BP = 1_000_000
FULL_BP = 5_000_000
SCAN_STEP = 100_000
STRIDE = 1000           # ORILINX default
NUM_WORKERS = 0         # ORILINX >0 workers crash on macOS (spawn cannot pickle its local collate fn); see NOTES.md
BATCH_SIZE = 4          # ORILINX default (32) needs >15 GB on CPU (dense attention over 2,000 padded tokens); see NOTES.md
ORILINX_BIN = Path(sys.executable).parent / "orilinx"


def model_paths() -> tuple[Path, Path]:
    import orilinx
    models = Path(orilinx.__file__).resolve().parent.parent / "models"
    ckpt, dnabert = models / "model_epoch_6.pt", models / "DNABERT-2-117M-Flash"
    require(ckpt, "ORILINX checkpoint (run `orilinx fetch_models`)")
    require(dnabert / "pytorch_model.bin", "DNABERT-2 weights (run `orilinx fetch_models`)")
    return ckpt, dnabert


def best_window(fa: pysam.FastaFile, chrom: str, size: int) -> tuple[int, int, float]:
    """Lowest-N `size` bp window on `chrom` (starts on a 100 kb grid); ties -> nearest the midpoint."""
    clen = fa.get_reference_length(chrom)
    if clen < size:
        raise PipelineError(f"{chrom} ({clen} bp) shorter than {size}")
    seq = fa.fetch(chrom).upper()
    starts = list(range(0, clen - size + 1, SCAN_STEP))
    if starts[-1] != clen - size:
        starts.append(clen - size)
    mid = clen / 2
    scored = [(seq.count("N", s, s + size) / size, abs(s + size / 2 - mid), s) for s in starts]
    nfrac, _, s = min(scored)
    return s, s + size, nfrac


def select_regions(gid: str, size: int) -> list[tuple[str, int, int]]:
    """Matched-size regions. One contiguous window on the longest sequence if it is >= size;
    otherwise (yeast) whole sequences in assembly order until the cumulative length >= size."""
    fa = pysam.FastaFile(str(require(genome_fasta(gid), f"{gid} FASTA")))
    lens = dict(zip(fa.references, fa.lengths))
    longest = max(lens, key=lens.get)
    if lens[longest] >= size:
        s, e, _ = best_window(fa, longest, size)
        out = [(longest, s, e)]
    else:
        out, total = [], 0
        for name in fa.references:
            out.append((name, 0, lens[name]))
            total += lens[name]
            if total >= size:
                break
        if total < size:
            raise PipelineError(f"{gid}: total length {total} < {size}")
    fa.close()
    return out


def run_orilinx(fasta: Path, regions, outdir: Path) -> dict:
    ckpt, dnabert = model_paths()
    env = dict(os.environ, ORILINX_MODEL=str(ckpt), ORILINX_DNABERT_PATH=str(dnabert))
    outdir.mkdir(parents=True, exist_ok=True)
    seq_names = ",".join(f"{c}:{s}-{e}" for c, s, e in regions)
    cmd = [str(ORILINX_BIN), "--fasta_path", str(fasta), "--output_dir", str(outdir),
           "--sequence_names", seq_names, "--output_csv", "--stride", str(STRIDE),
           "--num_workers", str(NUM_WORKERS), "--batch_size", str(BATCH_SIZE), "--no-progress", "--verbose"]
    print("[orilinx] $", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (outdir / "orilinx.log").write_text(f"$ {' '.join(cmd)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}")
    if proc.returncode != 0:
        raise PipelineError(f"orilinx exited {proc.returncode}; see {outdir/'orilinx.log'}\n{proc.stderr[-3000:]}")
    n_rows = 0
    for c, _, _ in regions:
        csv = outdir / f"{c}.csv"
        require(csv, f"ORILINX CSV for {c}")
        n_rows += sum(1 for _ in open(csv)) - 1
    if n_rows == 0:
        raise PipelineError(f"ORILINX produced no windows in {outdir}")
    return {"command": cmd, "wall_clock_s": wall, "n_windows_scored": n_rows,
            "regions": [{"chrom": c, "start": s, "end": e} for c, s, e in regions]}


def provenance() -> dict:
    ckpt, dnabert = model_paths()
    import torch
    return {"orilinx": md.version("orilinx"), "torch": torch.__version__,
            "transformers": md.version("transformers"),
            "cuda": torch.cuda.is_available(), "torch_threads": torch.get_num_threads(),
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "checkpoint_sha256": sha256(ckpt), "dnabert_weights_sha256": sha256(dnabert / "pytorch_model.bin"),
            "stride": STRIDE, "num_workers": NUM_WORKERS, "batch_size": BATCH_SIZE}


@fail_loudly
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("pilot")
    f = sub.add_parser("full")
    f.add_argument("--confirm-scale", action="store_true",
                   help="Required: acknowledges the pilot timing has been reviewed.")
    args = ap.parse_args()
    ORILINX_OUT.mkdir(parents=True, exist_ok=True)

    if args.mode == "pilot":
        fa = pysam.FastaFile(str(require(genome_fasta("human"), "human FASTA")))
        s, e, nfrac = best_window(fa, "21", PILOT_BP)
        fa.close()
        outdir = ORILINX_OUT / "pilot_human_chr21_1Mb"
        if outdir.exists():
            shutil.rmtree(outdir)
        res = run_orilinx(genome_fasta("human"), [("21", s, e)], outdir)
        res.update(provenance(), region_n_frac=nfrac)
        res["s_per_window"] = res["wall_clock_s"] / res["n_windows_scored"]
        planned = {g: sum(e - s for _, s, e in select_regions(g, FULL_BP)) for g in GENOMES}
        res["planned_full_bp"] = planned
        res["projected_full_wall_clock_h"] = sum(planned.values()) / STRIDE * res["s_per_window"] / 3600
        json.dump(res, open(ORILINX_OUT / "pilot_timing.json", "w"), indent=2)
        print(f"\n[pilot] human 21:{s}-{e} ({PILOT_BP/1e6:.0f} Mb, N frac {nfrac:.4f})")
        print(f"[pilot] wall-clock: {res['wall_clock_s']:.1f} s for {res['n_windows_scored']} windows "
              f"({res['s_per_window']:.3f} s/window, device: {'cuda' if res['cuda'] else 'cpu'})")
        print(f"[pilot] projected full run ({sum(planned.values())/1e6:.2f} Mb): "
              f"{res['projected_full_wall_clock_h']:.1f} h")
        print("[pilot] STOPPING. Review timing, then run: python src/run_orilinx.py full --confirm-scale")
        return

    require(ORILINX_OUT / "pilot_timing.json", "pilot timing (run the pilot first)")
    if not args.confirm_scale:
        raise PipelineError("Refusing to scale without --confirm-scale (review pilot_timing.json first).")
    regions_rows = []
    for gid in GENOMES:
        regions = select_regions(gid, FULL_BP)
        outdir = ORILINX_OUT / gid
        if outdir.exists():
            shutil.rmtree(outdir)
        print(f"[full] {gid}: {len(regions)} region(s), {sum(e - s for _, s, e in regions):,} bp", flush=True)
        res = run_orilinx(genome_fasta(gid), regions, outdir)
        json.dump(res, open(outdir / "run.json", "w"), indent=2)
        regions_rows += [(gid, c, s, e) for c, s, e in regions]
        print(f"[full] {gid}: {res['wall_clock_s']/60:.1f} min, {res['n_windows_scored']} windows", flush=True)
    with open(ORILINX_OUT / "regions.tsv", "w") as fh:
        fh.write("genome\tchrom\tstart\tend\n")
        for r in regions_rows:
            fh.write("\t".join(map(str, r)) + "\n")
    json.dump(provenance(), open(ORILINX_OUT / "provenance.json", "w"), indent=2)


if __name__ == "__main__":
    main()
