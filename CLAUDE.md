# orilinx-composition-audit

## Git — absolute
- NEVER run `git push`, `git commit`, `gh repo` commands, or anything that
  writes to the remote. No exceptions, no "safe" cases.
- When changes are ready, PRINT the exact commands for me to run and stop.
- `git add`/`git status`/`git diff`/`git log` are fine; they are local reads
  and staging.

## Research integrity — absolute
- Never synthesise, impute, mock or placeholder a result. Fail loudly, log the
  traceback to NOTES.md, stop.
- No causal language. Report prediction accuracy only.
- Splits are by chromosome or gapped contiguous block. If a split cannot
  guarantee the gap, refuse to run.
- No correlation statistics, p-values or fit lines across species (n = 7).
  Within-genome statistics across thousands of windows are fine; the README
  must state the distinction.
- Every number in the README traceable to the script that produced it.
- I write the limitations section, not you. Leave it as a TODO.
