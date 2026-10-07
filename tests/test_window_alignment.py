"""Composition windows and ORILINX windows must be the identical coordinate set.

A silent off-by-one between src/composition_features.py and ORILINX would misalign every
feature row with its score and invalidate every downstream number, and nothing downstream
would reveal it. This test runs ORILINX's *installed* window code (its region parser and
`SlidingWindows` dataset; no model, no GPU) with the exact arguments `src/run_orilinx.py`
would send, and compares the result with `region_features()` on a synthetic 100 kb FASTA.

The synthetic FASTA is a test fixture only; nothing it produces is written to results/.
Usage: python tests/test_window_alignment.py   (exits non-zero and logs to NOTES.md on failure)
"""
from __future__ import annotations

import inspect
import sys
import tempfile
from pathlib import Path

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import WINDOW_BP, WINDOW_MAX_N_FRAC, fail_loudly                     # noqa: E402
from composition_features import region_features                               # noqa: E402
from run_orilinx import orilinx_command, runtime_settings                       # noqa: E402

import orilinx.cli as ori_cli                                                   # noqa: E402
from orilinx.data import SlidingWindows, resolve_chroms_from_fasta              # noqa: E402

CASES = {
    "full_100kb": [("chrS", 0, 100_000)],
    "offset_non_multiple": [("chrS", 1_001, 99_001)],
    "two_chromosomes": [("chrS", 0, 100_000), ("chrT", 0, 30_500)],
}


def build_fasta(path: Path) -> None:
    rng = np.random.default_rng(7)
    s = np.array(list("ACGT"))[rng.integers(0, 4, 100_000)].astype("<U1")
    s[10_000:30_000] = np.char.lower(s[10_000:30_000])        # soft-masked stretch
    s[40_000:41_500] = "N"                                      # N block -> several windows dropped
    s[60_000:60_100] = "N"                                      # exactly 5.00% N in [60000, 62000) -> kept
    s[62_000:62_101] = "N"                                      # 5.05% N in [62000, 64000) -> dropped
    s[80_000:80_300] = "n"                                      # lower-case N, 15% -> dropped
    t = np.array(list("ACGT"))[rng.integers(0, 4, 30_500)]
    with open(path, "w") as fh:
        for name, seq in (("chrS", "".join(s)), ("chrT", "".join(t))):
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
    pysam.faidx(str(path))


def arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def orilinx_windows(fasta: Path, cmd: list[str], max_n: float) -> set[tuple[str, int, int]]:
    """Replicates the per-chromosome loop of orilinx.cli._run_predict, using ORILINX's own classes."""
    chroms, ranges = resolve_chroms_from_fasta(str(fasta), arg(cmd, "--sequence_names"))
    stride = int(arg(cmd, "--stride"))
    out = set()
    for chrom in chroms:
        for w in SlidingWindows(str(fasta), [chrom], WINDOW_BP, stride, max_n, ranges=ranges):
            out.add((w["chrom"], int(w["start"]), int(w["end"])))
    return out


def composition_windows(fasta: Path, regions, filtered: bool) -> set[tuple[str, int, int]]:
    out = set()
    for c, s, e in regions:
        df = region_features(fasta, c, s, e)
        if filtered:
            df = df[df.passes_n_filter]
        out |= set(zip(df.chrom, df.start.astype(int), df.end.astype(int)))
    return out


def check_orilinx_window_length() -> None:
    src = inspect.getsource(ori_cli._run_predict)
    needle = "SlidingWindows(args.fasta_path, [chrom], 2000,"
    assert needle in src, "ORILINX CLI no longer hard-codes a 2000 bp window; re-check WINDOW_BP"
    assert WINDOW_BP == 2000, f"WINDOW_BP={WINDOW_BP} but ORILINX uses 2000"


def test_alignment() -> list[str]:
    check_orilinx_window_length()
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "synthetic.fa"
        build_fasta(fasta)
        for name, regions in CASES.items():
            cmd = orilinx_command(fasta, regions, Path(tmp) / "out", runtime_settings(True))
            max_n = float(arg(cmd, "--max_N_frac"))
            assert max_n == WINDOW_MAX_N_FRAC
            ori_all = orilinx_windows(fasta, cmd, 1.0)
            comp_all = composition_windows(fasta, regions, filtered=False)
            ori = orilinx_windows(fasta, cmd, max_n)
            comp = composition_windows(fasta, regions, filtered=True)
            assert ori_all == comp_all, (f"{name}: unfiltered grids differ: only ORILINX "
                                         f"{sorted(ori_all - comp_all)[:5]}, only composition {sorted(comp_all - ori_all)[:5]}")
            assert ori == comp, (f"{name}: N-filtered windows differ: only ORILINX "
                                 f"{sorted(ori - comp)[:5]}, only composition {sorted(comp - ori)[:5]}")
            assert len(ori) < len(ori_all), f"{name}: fixture did not exercise the N filter"
            report.append(f"{name}: {len(ori_all)} windows on the grid, {len(ori)} after the N filter — identical")
        # explicit boundary checks on the full case
        cmd = orilinx_command(fasta, CASES["full_100kb"], Path(tmp) / "out", runtime_settings(True))
        ori = orilinx_windows(fasta, cmd, float(arg(cmd, "--max_N_frac")))
        assert ("chrS", 60_000, 62_000) in ori, "exactly-5% N window should be kept"
        assert ("chrS", 62_000, 64_000) not in ori, "5.05% N window should be dropped"
        assert ("chrS", 80_000, 82_000) not in ori, "lower-case N must count as N"
        assert ("chrS", 98_000, 100_000) in ori, "last full window should be present"
        report.append("boundaries: 5.00% N kept, 5.05% N dropped, lower-case n counted, last window present")
    return report


@fail_loudly
def main() -> None:
    for line in test_alignment():
        print("[PASS]", line)


if __name__ == "__main__":
    main()
