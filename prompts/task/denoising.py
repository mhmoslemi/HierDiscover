"""Upstream TTT-Discover task for single-cell RNA-seq denoising."""


TARGET = 0.1655214774462557
TTT_POISSON = 0.03274075467378151


TASK_PROMPT = '''You are an expert in computational biology and single-cell RNA-seq analysis.
Your task is to develop a denoising algorithm for scRNA-seq count data. You are experienced in
compuational biology libraries and tools and are familiar with problems in denoising in the single-cell field.

## Problem

Single-cell RNA-seq data is noisy due to technical dropout and low capture efficiency.
Given noisy count data, predict the true expression levels.

Your prediction is evaluated against held-out molecules using two metrics:
1. **MSE** - Mean Squared Error in log-normalized space
2. **Poisson Loss** - Poisson negative log-likelihood

You need to implement a novel denoising algorithm that outperforms the current state-of-the-art without overfitting.

{dataset_description}## Data Format

- Input `X`: numpy array of shape (n_cells, n_genes) - **raw count data**
- Output: numpy array of same shape - your denoised counts

## Evaluation

Your output is evaluated using these exact functions:

```python
{evaluate_mse}
```

```python
{evaluate_poisson}
```

## Scoring

**Poisson is a HARD CONSTRAINT.** Your solution is REJECTED if `poisson_norm < 0.97`.
- `poisson_norm = ({baseline_poisson} - poisson) / ({baseline_poisson} - {perfect_poisson})`
{magic_baseline_note}

**Reward = MSE score only** (after passing Poisson constraint).

{previous_sota}## Budget & Resources

- **Time budget**: 400s for your code to run. You should time your code and make sure it runs within the time budget.
- **CPUs**: 2 available

## Function Signature to return

```python
def magic_denoise(X, **kwargs):
    # kwargs may include: budget_s, random_state, knn, t, n_pca, solver, decay, knn_max, n_jobs
    # You can add your own parameters too
    # Your implementation
    return denoised_X  # same shape as X
```

## Rules

- Implement `magic_denoise(X, ...)` that returns denoised data
- Use numpy, scipy, sklearn, graphtools, scprep, scanpy
- Make all helper functions top level, no closures or lambdas
- No filesystem or network IO

## Key Insights from Benchmarks

- NORMALIZATION ORDER MATTERS: Denoise raw/log counts first, then normalize. "Reversed normalization order" achieves Poisson ~0.98 vs ~0.55 for standard order.
- Square root transform is variance-stabilizing for Poisson distributions
- Poisson loss is highly affected by low non-zero values - push values < 1 toward zero
- The original MAGIC with reversed normalization achieves best results

{code_section}
Write your improved `magic_denoise` function.'''


PREVIOUS_SOTA = """Previous SOTA (TTT-Discover on Pancreas):
- MSE: {mse}
- Poisson: {poisson}
Improve on this MSE while satisfying the Poisson constraint.

"""


PARENT_METRICS = "\nCurrent metrics (lower is better): {metrics}"


PARENT_MSE = "MSE: {score:.6f}"


PARENT_POISSON = "Poisson: {score:.6f}"


IMPROVE_PROGRAM = """
Here is the current implementation:
```python
{clean_code}
```

You are iteratively improving the denoising algorithm.{value_ctx}

Reason about how you could improve this approach.
"""


WRITE_PROGRAM = """
{value_ctx}

Write code to implement a denoising algorithm.
"""
