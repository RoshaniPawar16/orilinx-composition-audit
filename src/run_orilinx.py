"""Run ORILINX (installed as a pinned package from requirements.txt; never vendored).

  python src/run_orilinx.py pilot
      1 Mb at the centre of the human panel region on CUDA. Prints wall-clock, writes
      results/orilinx/pilot_cuda_timing.json and STOPS. Nothing is scaled automatically.

  python src/run_orilinx.py full --confirm-scale
      Scores all seven panel regions -> results/orilinx/panel/<species>/.
      Refuses to run unless the CUDA pilot exists and --confirm-scale is given.

  python src/run_orilinx.py appendix-yeast --confirm-scale
      Secondary appendix only: yeast chrI-VIII (legacy set) for src/yeast_validation.py.

Device: CUDA is required. ORILINX picks CUDA itself when torch sees a GPU; this script
checks that first and stops if none is visible. `--allow-cpu` exists only for debugging
on a machine without a GPU and is recorded in every output it touches.

Windows: 2,000 bp at stride 2,000 (non-overlapping), identical to the window grid of
src/composition_features.py so scores join 1:1 on (chrom, start).

Model weights come from `orilinx fetch_models`; their sha256 must equal the hashes
recorded for the original CPU pilot, so every host scores with the same weights.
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

from common import (ORILINX_OUT, PANEL, WINDOW_MAX_N_FRAC, WINDOW_STRIDE, PipelineError, fail_loudly,
                    genome_fasta, panel_fasta, panel_region, require, scrub_paths, sha256)

PILOT_BP = 1_000_000
FULL_BP_EXPECTED = 5_000_000
EXPECTED_SHA256 = {
    "model_epoch_6.pt": "5e68b61ff418af8388bdd4173b47e877c6568b2d33b3a14d6086dfe090e67665",
    "pytorch_model.bin": "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba",
}
YEAST_APPENDIX_BP = 5_000_000
ORILINX_BIN = Path(sys.executable).parent / "orilinx"
PILOT_JSON = ORILINX_OUT / "pilot_cuda_timing.json"


def runtime_settings(cuda: bool) -> dict:
    # macOS: ORILINX's local collate fn cannot be pickled under `spawn`, so workers must be 0.
    # CPU: batch 32 needs >15 GB (dense attention over 2,000 padded tokens). See NOTES.md.
    return {"batch_size": 32 if cuda else 4,
            "num_workers": 0 if sys.platform == "darwin" else 4}


def check_device(allow_cpu: bool) -> dict:
    import torch
    if torch.cuda.is_available():
        return {"device": "cuda", "gpu": torch.cuda.get_device_name(0),
                "cuda_runtime": torch.version.cuda, "n_gpus": torch.cuda.device_count()}
    if not allow_cpu:
        raise PipelineError("No CUDA device visible to torch. Run on a GPU host "
                            "(or pass --allow-cpu for debugging only; outputs are then marked device=cpu).")
    return {"device": "cpu", "gpu": None, "cuda_runtime": None, "n_gpus": 0}


def model_paths() -> tuple[Path, Path]:
    import orilinx
    models = Path(orilinx.__file__).resolve().parent.parent / "models"
    ckpt, dnabert = models / "model_epoch_6.pt", models / "DNABERT-2-117M-Flash"
    require(ckpt, "ORILINX checkpoint (run `orilinx fetch_models`)")
    require(dnabert / "pytorch_model.bin", "DNABERT-2 weights (run `orilinx fetch_models`)")
    for p in (ckpt, dnabert / "pytorch_model.bin"):
        if sha256(p) != EXPECTED_SHA256[p.name]:
            raise PipelineError(f"{p.name} sha256 differs from the pinned weights; refusing to score")
    return ckpt, dnabert


def sequence_names(regions) -> str:
    """The `--sequence_names` value ORILINX receives for a list of (chrom, start, end)."""
    return ",".join(f"{c}:{s}-{e}" for c, s, e in regions)


def orilinx_command(fasta: Path, regions, outdir: Path, rt: dict) -> list[str]:
    """Exact ORILINX CLI invocation; window grid parameters are passed explicitly, never defaulted."""
    return [str(ORILINX_BIN), "--fasta_path", str(fasta), "--output_dir", str(outdir),
            "--sequence_names", sequence_names(regions), "--output_csv",
            "--stride", str(WINDOW_STRIDE), "--max_N_frac", str(WINDOW_MAX_N_FRAC),
            "--batch_size", str(rt["batch_size"]), "--num_workers", str(rt["num_workers"]),
            "--no-progress", "--verbose"]


def run_orilinx(fasta: Path, regions, outdir: Path, dev: dict) -> dict:
    ckpt, dnabert = model_paths()
    rt = runtime_settings(dev["device"] == "cuda")
    env = dict(os.environ, ORILINX_MODEL=str(ckpt), ORILINX_DNABERT_PATH=str(dnabert))
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = orilinx_command(fasta, regions, outdir, rt)
    print("[orilinx] $", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (outdir / "orilinx.log").write_text(scrub_paths(f"$ {' '.join(cmd)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}"))
    if proc.returncode != 0:
        raise PipelineError(f"orilinx exited {proc.returncode}; see {outdir/'orilinx.log'}\n{proc.stderr[-3000:]}")
    if dev["device"] == "cuda" and "Device: cuda" not in proc.stdout:
        raise PipelineError("ORILINX did not report running on CUDA; see orilinx.log")
    n_rows = 0
    for c, _, _ in regions:
        n_rows += sum(1 for _ in open(require(outdir / f"{c}.csv", f"ORILINX CSV for {c}"))) - 1
    if n_rows == 0:
        raise PipelineError(f"ORILINX produced no windows in {outdir}")
    return {"command": [scrub_paths(x) for x in cmd],
            "wall_clock_s": wall, "n_windows_scored": n_rows, **dev, **rt,
            "regions": [{"chrom": c, "start": s, "end": e} for c, s, e in regions]}


def provenance() -> dict:
    import torch
    return {"orilinx": md.version("orilinx"), "torch": torch.__version__,
            "transformers": md.version("transformers"), "platform": platform.platform(),
            "python": platform.python_version(), "weights_sha256": EXPECTED_SHA256,
            "stride": WINDOW_STRIDE}


def fresh(outdir: Path) -> Path:
    if outdir.exists():
        shutil.rmtree(outdir)
    return outdir


@fail_loudly
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "full", "appendix-yeast"])
    ap.add_argument("--confirm-scale", action="store_true",
                    help="Required for full/appendix-yeast: acknowledges the pilot timing was reviewed.")
    ap.add_argument("--allow-cpu", action="store_true", help="Debug only: permit running without CUDA.")
    args = ap.parse_args()
    ORILINX_OUT.mkdir(parents=True, exist_ok=True)
    dev = check_device(args.allow_cpu)

    if args.mode == "pilot":
        chrom, rs, re_ = panel_region("human")
        mid = (rs + re_) // 2
        s = mid - PILOT_BP // 2
        s -= (s - rs) % WINDOW_STRIDE                 # stay on the panel window grid
        region = [(chrom, s, s + PILOT_BP)]
        res = run_orilinx(panel_fasta("human"), region, fresh(ORILINX_OUT / "pilot_cuda"), dev)
        res.update(provenance())
        res["s_per_window"] = res["wall_clock_s"] / res["n_windows_scored"]
        n_full = sum((e - s) // WINDOW_STRIDE for s, e in
                     [panel_region(sp)[1:] for sp in PANEL])
        res["planned_full_windows"] = n_full
        res["projected_full_wall_clock_h"] = n_full * res["s_per_window"] / 3600
        json.dump(res, open(PILOT_JSON, "w"), indent=2)
        print(f"\n[pilot] human {chrom}:{region[0][1]}-{region[0][2]} on {dev['device']} ({dev['gpu']})")
        print(f"[pilot] wall-clock: {res['wall_clock_s']:.1f} s for {res['n_windows_scored']} windows "
              f"({res['s_per_window']:.4f} s/window)")
        print(f"[pilot] projected full run ({n_full} windows, 7 species): {res['projected_full_wall_clock_h']:.2f} h")
        print("[pilot] STOPPING. Review timing, then run: python src/run_orilinx.py full --confirm-scale")
        return

    pilot = json.load(open(require(PILOT_JSON, "CUDA pilot timing (run the pilot first)")))
    if not args.confirm_scale:
        raise PipelineError("Refusing to scale without --confirm-scale (review pilot_cuda_timing.json first).")
    if pilot["device"] != dev["device"]:
        raise PipelineError(f"Pilot ran on {pilot['device']} but this run would use {dev['device']}; re-run the pilot here.")

    if args.mode == "full":
        for sp in PANEL:
            chrom, s, e = panel_region(sp)
            if e - s != FULL_BP_EXPECTED:
                raise PipelineError(f"{sp} region is {e - s} bp, expected {FULL_BP_EXPECTED}")
            outdir = fresh(ORILINX_OUT / "panel" / sp)
            print(f"[full] {sp}: {chrom}:{s}-{e}", flush=True)
            res = run_orilinx(panel_fasta(sp), [(chrom, s, e)], outdir, dev)
            res.update(provenance())
            json.dump(res, open(outdir / "run.json", "w"), indent=2)
            print(f"[full] {sp}: {res['wall_clock_s'] / 60:.1f} min, {res['n_windows_scored']} windows", flush=True)
        return

    # appendix-yeast: whole chromosomes in assembly order until >= 5 Mb (chrI-VIII)
    fa = pysam.FastaFile(str(require(genome_fasta("yeast"), "yeast FASTA (legacy set)")))
    regions, total = [], 0
    for name, length in zip(fa.references, fa.lengths):
        regions.append((name, 0, length))
        total += length
        if total >= YEAST_APPENDIX_BP:
            break
    fa.close()
    outdir = fresh(ORILINX_OUT / "yeast")
    res = run_orilinx(genome_fasta("yeast"), regions, outdir, dev)
    res.update(provenance())
    json.dump(res, open(outdir / "run.json", "w"), indent=2)
    print(f"[appendix-yeast] {res['wall_clock_s'] / 60:.1f} min, {res['n_windows_scored']} windows")


if __name__ == "__main__":
    main()
