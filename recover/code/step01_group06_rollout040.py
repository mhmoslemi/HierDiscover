# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function respects the evaluation protocol used in the competition:
* MSE is computed after total‑count normalisation + log1p.
* Poisson loss is computed after a global scaling of the denoised matrix.

Key ideas of the upgrade:
1. Use the Anscombe transform (2*sqrt(x+3/8)) – a superior VST for Poisson data.
2. Normalise rows *after* the VST (so the affinity graph is not driven by library
   size) and later restore the original library sizes.
3. Re‑match gene‑wise totals to the raw data – this removes a systematic bias
   introduced by diffusion.
4. Add a tiny shrinkage toward the raw counts (default α = 0.1) to keep strong
   signals from being oversmoothed.
5. All steps are vectorised and run in < 400 s on a standard 2‑CPU machine.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse
import warnings

# --------------------------------------------------------------------------- #
# Helper functions – variance stabilising transforms
# --------------------------------------------------------------------------- #


def _anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    mat : np.ndarray
        Raw integer counts (float64 is expected).

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``mat``.
    """
    # 3/8 = 0.375 – the standard offset for the Anscombe transform
    return 2.0 * np.sqrt(mat + 0.375)


def _inverse_anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)

    Parameters
    ----------
    mat : np.ndarray
        Matrix after the forward Anscombe transform (and any downstream
        processing).

    Returns
    -------
    np.ndarray
        Approximate count matrix, non‑negative.
    """
    # ((y/2)^2) - 3/8
    out = (0.5 * mat) ** 2 - 0.375
    # Numerical issues can produce tiny negatives → clip
    np.maximum(out, 0.0, out=out)
    return out


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    shrinkage: float = 0.1,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced diffusion‑based
    approach (MAGIC with several refinements).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (UMI, read counts, …).

    knn : int, default 10
        Number of nearest neighbours for the affinity graph.

    t : int, default 2
        Number of diffusion steps (the diffusion operator is applied ``t`` times).

    n_pca : int, default 50
        Dimensionality of the PCA space used for neighbour search
        (ignored if ``X.shape[1]`` ≤ ``n_pca``).

    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.

    solver : {"approximate", "exact"}, default "approximate"
        *approximate* – diffusion is performed in the reduced ``data_nu`` space
        and mapped back with ``inverse_transform`` (fast, low memory).  
        *exact* – diffusion acts on the full matrix (slower but exact).

    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3*knn``.

    random_state : int or None
        Seed for the neighbour search (reproducibility).

    n_jobs : int, default 2
        Number of CPU cores used by graphtools.

    shrinkage : float, default 0.1
        Weight (α) of the raw counts in the final convex combination:
        ``final = (1‑α)*imputed + α*raw``.  Set to 0 to skip shrinkage.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, same shape as ``X``.
    """
    # ------------------------------------------------------------------- #
    # 0. Convert to dense float64 and collect basic statistics
    # ------------------------------------------------------------------- #
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input matrix shape:", X.shape)

    # Original library size per cell (total UMI count) – needed for final rescaling
    libsize_raw = X.sum(axis=1)           # shape (n_cells,)
    # Original gene totals – used for a final gene‑wise correction
    gene_sum_raw = X.sum(axis=0)          # shape (n_genes,)

    # ------------------------------------------------------------------- #
    # 1. Variance‑stabilising transform (Anscombe) + row normalisation
    # ------------------------------------------------------------------- #
    X_vst = _anscombe_transform(X)       # Anscombe transform
    row_sums = X_vst.sum(axis=1, keepdims=True)   # (n_cells, 1)

    # Guard against all‑zero rows (should not happen for real scRNA‑seq data)
    zero_rows = (row_sums.squeeze() == 0.0)
    # For zero rows we keep a dummy divisor of 1 to avoid NaNs
    row_sums_safe = np.where(zero_rows[:, None], 1.0, row_sums)

    # Normalise each cell to unit L1‑norm – the graph will now be driven by
    # expression *shape* rather than library size.
    X_norm = X_vst / row_sums_safe

    # ------------------------------------------------------------------- #
    # 2. Build the affinity graph on the normalised VST data
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – vertices:", graph.n_vertices)

    # ------------------------------------------------------------------- #
    # 3. Choose the data representation on which diffusion will be applied
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data = graph.data_nu                 # PCA‑reduced representation
    elif solver == "exact":
        data = graph.data                     # Full‑dimensional data
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data = scprep.utils.toarray(data)        # ensure dense for the diffusion loop

    # ------------------------------------------------------------------- #
    # 4. Diffusion (t repeated applications of the Markov operator)
    # ------------------------------------------------------------------- #
    diff_op = graph.diff_op                  # sparse (n_cells × n_cells) row‑stochastic
    if t > 0:
        for step in range(t):
            data = diff_op.dot(data)
            if verbose:
                print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------- #
    # 5. Map back to the original (row‑normalised) VST space if we used PCA
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------- #
    # 6. Undo row normalisation in VST space
    # ------------------------------------------------------------------- #
    # After diffusion every row still sums to 1 (because diff_op is row‑stochastic).
    # Multiplying by the original row sums restores the proper scale in the VST
    # domain.
    data = data * row_sums_safe

    # ------------------------------------------------------------------- #
    # 7. Inverse Anscombe → approximate counts
    # ------------------------------------------------------------------- #
    imputed_counts = _inverse_anscombe_transform(data)

    # Numerical noise may generate very small negatives → clip
    np.maximum(imputed_counts, 0.0, out=imputed_counts)

    # ------------------------------------------------------------------- #
    # 8. Re‑scale each cell to its original library size (raw counts)
    # ------------------------------------------------------------------- #
    row_sum_imputed = imputed_counts.sum(axis=1)          # current per‑cell total
    # Protect against division by zero (unlikely, but safe)
    row_sum_imputed_safe = np.where(row_sum_imputed == 0.0, 1.0, row_sum_imputed)
    cell_factors = libsize_raw / row_sum_imputed_safe    # (n_cells,)
    imputed_counts = imputed_counts * cell_factors[:, None]

    # ------------------------------------------------------------------- #
    # 9. Gene‑wise marginal correction – enforce original gene totals
    # ------------------------------------------------------------------- #
    gene_sum_imputed = imputed_counts.sum(axis=0)         # (n_genes,)
    gene_sum_imputed_safe = np.where(gene_sum_imputed == 0.0, 1.0, gene_sum_imputed)
    gene_factors = gene_sum_raw / gene_sum_imputed_safe   # (n_genes,)
    imputed_counts = imputed_counts * gene_factors[None, :]

    # ------------------------------------------------------------------- #
    # 10. Optional shrinkage toward the raw measurements
    # ------------------------------------------------------------------- #
    if shrinkage > 0.0:
        # ``shrinkage`` is the weight given to the raw matrix (α in the docstring)
        imputed_counts = (1.0 - shrinkage) * imputed_counts + shrinkage * X

    # Final safeguard – no negative entries
    np.maximum(imputed_counts, 0.0, out=imputed_counts)

    if verbose:
        print("[magic_denoise] Finished – stats:",
              imputed_counts.min(),
              imputed_counts.max(),
              imputed_counts.mean(),
              "total sum:",
              imputed_counts.sum())

    return imputed_counts
