# AC starter programs

Fresh AC1 and AC2 archives still start from constant nonnegative step functions,
with scores 2 and 2/3 respectively. No published construction is loaded. The
model sees a runnable starter program alongside the measured starting score;
the starter is not executed when the initial archive is created.

The outer loop is unchanged: select archive parents, ask the model for programs,
evaluate those programs, update the archive and train, then repeat. These files
provide the initial example for the model to modify. Evaluated children carry
their own program, construction, and feedback into later iterations.

`fft_ac1.py` and `fft_ac2.py` are standalone programs included in the prompt by
`seeds.fft_seed_program`. The host fills in the configured time budget and the
shared 600,000-point limit. Candidate programs receive the current parent as
`height_sequence_1`, without file or network access.

- AC1 uses float64 FFT minimax gradients, coarse-grid convolution LP refinement
  (limited to 512 cells), perturbations, and uniform repetition for refinement.
- AC2 uses float64 FFT gradients, Dinkelbach subproblems with L-BFGS-B, randomly
  generated support patterns, block moves, and uniform repetition. Exterior zero
  padding can be removed without changing its score.
- Both check time inside optimizer callbacks and preserve the best unsmoothed
  score, including the supplied parent. The numerical starter never needs a GPU.
- Final evaluation and reward conversion remain in `problems/ac_inequalities.py`.
  The internal FFT objective is floating-point numerical scoring, not an exact
  integer certificate.

Initial prompts identify the code as an unrun starter. Later prompts show the
actual parent program and its evaluated score. AC feedback uses twelve decimal
places; other problems retain their existing display precision. Selected seeds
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
