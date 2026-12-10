# RNA reference programs

`ttt.py` and `simpletes.py` are unchanged published denoisers. Pinned source URLs, commits, and SHA-256 hashes are in `sources.json`.

From the repository root on the B300 machine:

```sh
sh run-commands/rna/eval-tabula-b300.sh
```

Uses `/home/mhm/unsloth_optical/bin/python`, 8 allowed logical CPUs per job, two disjoint CPU sets, and no GPUs. Both jobs start before either is waited on. The shell returns nonzero if either job fails. The selected CPUs must be available to this job; affinity does not reserve them against unrelated processes.

Optional overrides:

```sh
EVAL_PYTHON=/path/to/biology-env/bin/python CPUS_PER_JOB=8 TIMEOUT_S=7200 \
  sh run-commands/rna/eval-tabula-b300.sh
```

The existing preparation command reuses `.runtime/denoising-report-data` or downloads/prepares the full datasets before launching workers. This requires the biology environment described in `requirements/denoising/README.md`.

Each launch prints a unique `.runtime/tabula-baselines-...` output directory. Each method gets `metrics.json` (score, raw MSE, raw Poisson, provenance, runtime), `evaluation.log`, `stdout.log`, `stderr.log`, and the executed `program.py`.

Both use the full Tabula split with seed 0 and the existing OpenProblems metric implementation. Candidate calls remain `magic_denoise(X, verbose=True)`; defaults such as random state and TTT mode are preserved. Only CPU resources are configured by the launcher. These are evaluations of published denoisers, not new model training runs.
