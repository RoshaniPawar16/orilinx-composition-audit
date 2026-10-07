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
