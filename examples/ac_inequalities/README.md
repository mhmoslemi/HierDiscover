# AC starter programs

Fresh AC1 and AC2 archives still start from constant nonnegative step functions,
with scores 2 and 2/3 respectively. No published construction is loaded. The
model sees a runnable starter program alongside the measured starting score;
the starter is not executed when the initial archive is created.

The outer loop is unchanged: select archive parents, ask the model for programs,
evaluate those programs, update the archive and train, then repeat. These files
provide the initial example for the model to modify. Evaluated children carry
their own program, construction, and feedback into later iterations.

The AC1 prompt shows TTT-Discover's linear programming example on a fresh
seed. The accompanying guidance changes with the parent's raw score, from
exploring asymmetric shapes to refining many nearly tied convolution peaks.
AC1 accepts up to 300,000 heights. The scorer rejects longer lists before
verification. The sampler excludes oversized parents when loading older
checkpoints and preserves historical best-score records.

The archive stores the standalone FFT starters from `seeds.fft_seed_program`.
The benchmark below runs those starters. AC2 shows its FFT starter in the
initial prompt and keeps a 600,000-point prompt limit and a 2,000,000-point
archive limit. Candidate programs receive the current parent as
`height_sequence_1`, without file or network access.

- AC1 uses float64 FFT minimax gradients, coarse-grid convolution LP refinement
  (limited to 512 cells), perturbations, and uniform repetition for refinement.
- AC2 uses float64 FFT gradients, Dinkelbach subproblems with L-BFGS-B, randomly
  generated support patterns, block moves, and uniform repetition. Exterior zero
  padding can be removed without changing its score.
- Both check time inside optimizer callbacks and preserve the best unsmoothed
  score, including the supplied parent. The numerical starter never needs a GPU.

## Scoring

The sandbox's `evaluate_sequence` and the independent scorer in
`problems/ac_inequalities.py` use a single-worker float64 FFT. Padding to at
least `2*n - 1` points and squaring the complex spectrum gives the full linear
self-convolution. AC1 takes its peak. AC2 sums the squared values and adjacent
products to integrate the piecewise-linear curve, including both zero endpoints.
Neither scorer needs a GPU or a multithreaded BLAS reduction.

The prompts retain the direct formulas as references. FFT roundoff can change
the last few digits. The checks below compare both scorers with those formulas
and exercise the full 300,000-point AC1 and 600,000-point AC2 sandbox paths.

Initial prompts identify the code as an unrun starter. Later prompts show the
actual parent program and its evaluated score. AC1 feedback uses fifteen decimal
places and AC2 uses twelve. Selected seeds
are refreshed with the current program, while saved-parent replay retains the
checkpoint's program.

Run the numerical, deadline, prompt, checkpoint handoff, worker bundle, and
sandbox checks locally:

```sh
python analysis/validate_ac_seeds.py
```

Benchmark the actual sandbox and final evaluator from a simple seed, using the
default 1,000-second AC1 or 1,400-second AC2 search budget:

```sh
python analysis/validate_ac_seeds.py --benchmark ac1 --output /tmp/ac1-seed.json
python analysis/validate_ac_seeds.py --benchmark ac2 --output /tmp/ac2-seed.json
```

Use `--budget 60` for a shorter development run. The JSON report includes the
starting and final scores, size, validity, elapsed time including verification,
program hash, and captured optimizer output. The returned heights are saved in
a neighboring `.npy` file. These benchmarks do not run LLM training or establish
that the search reaches a literature record.

Mathematical approach references:

- [AC1 minimax and mass-transfer refinement](https://github.com/BalAlperen/c1a-upper-bound/tree/3be301efa761995bafaf48f16ece17a89e31b926/reproduce)
- [AC2 Dinkelbach refinement](https://github.com/justinkang221/second-autocorrelation-inequality/blob/04eba482710e013f14e669be53d6fea89342cc99/src/dinkelbach_optimizer.py)

These starters are new CPU implementations of the mathematical objectives; the
reference result vectors and the references' discovery campaigns are not part
of initialization.
