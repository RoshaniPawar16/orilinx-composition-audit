# NOTES

Failures are appended automatically by `src/common.py`.

## 2026-10-06T13:59:18 — `run_orilinx.py` FAILED

```
Traceback (most recent call last):
  File "src/common.py", line 99, in wrapper
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "src/run_orilinx.py", line 143, in main
    res = run_orilinx(genome_fasta("human"), [("21", s, e)], outdir)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "src/run_orilinx.py", line 101, in run_orilinx
    raise PipelineError(f"orilinx exited {proc.returncode}; see {outdir/'orilinx.log'}\n{proc.stderr[-3000:]}")
common.PipelineError: orilinx exited 1; see results/orilinx/pilot_human_chr21_1Mb/orilinx.log
cratch-workspaces/64c7ef28-7754-4921-ae33-45c9b052d598/6a4f727f-f2fb-4025-9d32-5c0bc34f78be/scratch-2026-10-06-6fe075/orilinx-tokenizer-audit/.venv/bin/orilinx", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File ".venv/lib/python3.11/site-packages/orilinx/cli.py", line 392, in main
    _run_predict(argv)
  File ".venv/lib/python3.11/site-packages/orilinx/cli.py", line 591, in _run_predict
    for batch in dl:
  File ".venv/lib/python3.11/site-packages/torch/utils/data/dataloader.py", line 491, in __iter__
    return self._get_iterator()
           ^^^^^^^^^^^^^^^^^^^^
  File ".venv/lib/python3.11/site-packages/torch/utils/data/dataloader.py", line 422, in _get_iterator
    return _MultiProcessingDataLoaderIter(self)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File ".venv/lib/python3.11/site-packages/torch/utils/data/dataloader.py", line 1146, in __init__
    w.start()
  File "/opt/anaconda3/lib/python3.11/multiprocessing/process.py", line 121, in start
    self._popen = self._Popen(self)
                  ^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/multiprocessing/context.py", line 224, in _Popen
    return _default_context.get_context().Process._Popen(process_obj)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/multiprocessing/context.py", line 288, in _Popen
    return Popen(process_obj)
           ^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/multiprocessing/popen_spawn_posix.py", line 32, in __init__
    super().__init__(process_obj)
  File "/opt/anaconda3/lib/python3.11/multiprocessing/popen_fork.py", line 19, in __init__
    self._launch(process_obj)
  File "/opt/anaconda3/lib/python3.11/multiprocessing/popen_spawn_posix.py", line 47, in _launch
    reduction.dump(process_obj, fp)
  File "/opt/anaconda3/lib/python3.11/multiprocessing/reduction.py", line 60, in dump
    ForkingPickler(file, protocol).dump(obj)
AttributeError: Can't pickle local object '_create_collate_fn.<locals>._collate'
```

**Resolution (2026-10-06):** ORILINX's `DataLoader` defines its collate function inside
`_create_collate_fn`, which cannot be pickled under macOS's `spawn` multiprocessing start
method, so any `--num_workers > 0` crashes on macOS. `src/run_orilinx.py` now passes
`--num_workers 0` (ORILINX's documented workaround). This changes data-loading parallelism
only, not model inputs or outputs. On Linux (fork) the default would work.

## 2026-10-06T14:21:57 — `run_orilinx.py` FAILED

```
Traceback (most recent call last):
  File "src/common.py", line 99, in wrapper
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "src/run_orilinx.py", line 143, in main
    res = run_orilinx(genome_fasta("human"), [("21", s, e)], outdir)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "src/run_orilinx.py", line 101, in run_orilinx
    raise PipelineError(f"orilinx exited {proc.returncode}; see {outdir/'orilinx.log'}\n{proc.stderr[-3000:]}")
common.PipelineError: orilinx exited -15; see results/orilinx/pilot_human_chr21_1Mb/orilinx.log
~/.cache/huggingface/modules/transformers_modules/DNABERT_hyphen_2_hyphen_117M_hyphen_Flash/bert_layers.py:126: UserWarning: Unable to import Triton; defaulting MosaicBERT attention implementation to pytorch (this will reduce throughput when using this model).
  warnings.warn(
```

**Resolution (2026-10-06):** the run above was stopped manually after ~21 min. With ORILINX's
default `--batch_size 32` on CPU, the process reached a 15 GB memory footprint on this 8 GB
machine (21 GB swap in use, kernel_task ~80% CPU), so it was thrashing and its timing would
measure swap, not ORILINX. Cause: ORILINX pads every window to 2,000 tokens and, without
Triton (unavailable on macOS), DNABERT-2 falls back to dense PyTorch attention. `src/run_orilinx.py`
now passes `--batch_size 4`. In eval mode each window is scored independently, so batch size
affects memory and speed only, not scores. No partial output from the stopped run is used.

## 2026-10-06 — Pilot complete; scaling paused for review

`src/run_orilinx.py pilot` finished: 999 windows in 8,441.9 s (8.45 s/window) on CPU,
which projects to ~71 h for the matched 30.39 Mb run (`results/orilinx/pilot_timing.json`).
Per the project scope, nothing has been scaled. Steps 4–5 (`yeast_validation.py`,
`analysis.py`) are written but cannot run until `run_orilinx.py full --confirm-scale` has
produced `results/orilinx/<genome>/`.

The yeast label liftover was dry-run in isolation (no results written):
401/410 Confirmed, 208/216 Likely and 194/203 Dubious OriDB origins lift uniquely to R64-1-1.

## 2026-10-07T11:40:28 — `fetch_genomes.py` FAILED

```
Traceback (most recent call last):
  File "~/Downloads/orilinx-audit/orilinx-composition-audit/src/common.py", line 148, in wrapper
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "~/Downloads/orilinx-audit/orilinx-composition-audit/src/fetch_genomes.py", line 250, in main
    rows = fetch_panel() + fetch_legacy()
           ^^^^^^^^^^^^^
  File "~/Downloads/orilinx-audit/orilinx-composition-audit/src/fetch_genomes.py", line 185, in fetch_panel
    asm = assembly_info(g["ensembl_name"])
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/Downloads/orilinx-audit/orilinx-composition-audit/src/fetch_genomes.py", line 73, in assembly_info
    d = json.loads(_get(url))
                   ^^^^^^^^^
  File "~/Downloads/orilinx-audit/orilinx-composition-audit/src/fetch_genomes.py", line 39, in _get
    with urllib.request.urlopen(url, timeout=timeout) as r:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 216, in urlopen
    return opener.open(url, data, timeout)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 525, in open
    response = meth(req, response)
               ^^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 634, in http_response
    response = self.parent.error(
               ^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 563, in error
    return self._call_chain(*args)
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 496, in _call_chain
    result = func(*args)
             ^^^^^^^^^^^
  File "/opt/anaconda3/lib/python3.11/urllib/request.py", line 643, in http_error_default
    raise HTTPError(req.full_url, code, msg, hdrs, fp)
urllib.error.HTTPError: HTTP Error 500: Internal Server Error
```

**Resolution (2026-10-07):** the failure above was an HTTP 500 from `rest.ensembl.org` on the
macaque assembly lookup, the same request that had succeeded earlier that day. `_get` in
`src/fetch_genomes.py` now retries transient errors (HTTP 5xx / network) up to 3 times with
backoff, then raises as before. Downloaded files are always re-verified against Ensembl CHECKSUMS.

## 2026-10-07 — Repoint to orilinx-composition-audit: decisions

* **Rat region (user decision).** The GC-only rule selected rat chr8:700,000–5,700,000, which is
  99.8% soft-masked (satellite DNA at the chromosome end; the human region is 52.1%). Region
  selection now also requires <= 80% soft-masked (`PANEL_MAX_SOFTMASK`). Only rat changed:
  -> chr2:64,800,000–69,800,000 (59.4% masked; |ΔGC| to human 0.67 pp, was 0.63 pp). Strict
  repeat matching was not possible: no chicken 5 Mb window exceeds 35.7% masked.
* **Undefined features (user decision).** Windows with no C or no G (pure G/T or G/A
  satellites) have undefined CpG o/e. They are excluded from every feature set in modelling,
  never imputed, and counted per species (`n_excluded_undefined` in `results/model/`).
  After the rat change: 1 chicken window.
* **Stride.** ORILINX is now run at `--stride 2000` (was 1000) so its windows coincide with the
  non-overlapping composition windows.
* **No CUDA here.** This Mac has no NVIDIA GPU. `src/run_orilinx.py` refuses to run without CUDA
  (except with `--allow-cpu` for debugging). The CUDA pilot is pending a GPU host.

## 2026-10-07T13:09:44 — `test_no_local_paths.py` FAILED

```
Traceback (most recent call last):
  File "./src/common.py", line 158, in wrapper
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "./tests/test_no_local_paths.py", line 57, in main
    for line in test_no_local_paths():
                ^^^^^^^^^^^^^^^^^^^^^
  File "./tests/test_no_local_paths.py", line 51, in test_no_local_paths
    assert not hits, "local paths/usernames found:\n" + "\n".join(hits)
AssertionError: local paths/usernames found:
results/fetch_log.txt [raw]: …, 18,585,056 bp
[fetch] wrote ~/Downloads/orilinx-audi…
results/fetch_log.txt [raw]: …5,056 bp
[fetch] wrote ~/Downloads/orilinx-audit/orili…
```

**Resolution (2026-10-07):** `results/fetch_log.txt` (git-ignored, never pushed) was written before
`fetch_genomes.py` printed repo-relative paths. It was rewritten with `common.scrub_paths`, which
is now applied to every log the pipeline writes (NOTES.md tracebacks, `orilinx.log`, run JSON).
