# Code conventions

Applies to the package (`memorylane_imrs/`), the scripts (`2_feature_extraction/`) and the notebooks (`3_analysis/`).

1. **File header.** Every module and script starts with a docstring: what it does, its inputs and outputs, and
   which scripts or notebooks use it. No development history.
2. **Docstrings.** Public functions: a one-line summary, then `Parameters` and `Returns` (NumPy style).
   Internal helpers (`_name`): one line.
3. **Section headers.** `# --- Section name ---`.
4. **Comments.** A short comment above each larger block or vital step says what the block does and, where it is
   not obvious, why (e.g. "z-score per run: removes run-level differences in signal mean and variance").
   No comments that repeat a single obvious line.
5. **Notebooks.** First cell (markdown): Results section, inputs, outputs, approximate run time. Numbered sections
   in the order of the Results text; every printed statistic is labelled so it can be found in the manuscript.
6. **Scripts.** Header with a usage example; settings as command-line arguments, not edited variables.
7. **No dead code.** Only code used for the manuscript; no alternative pipelines, unused options or old versions.
8. **Paths.** Never hard-coded: data locations come from `config.yaml` / `config.local.yaml` (`memorylane_imrs.paths`).
