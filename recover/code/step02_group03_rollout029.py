# -*- coding: utf-8 -*-
"""
magic_denoise – a fast, variance‑stabilised diffusion based imputer for scRNA‑seq
counts that respects the “reversed‑normalisation” trick needed for a good
Poisson loss while providing a lower log‑MSE than the reference implementation.

Key ideas
---------
1.  Use the Anscombe VST (sqrt) to stabilise Poisson noise.
2.  Perform library‑size normalisation **before** building the affinity graph
    (the reversed‑normalisation trick).
3.  Choose the diffusion solver automatically:
    * for ≤ 3000 cells we use the exact (full‑dimensional) diffusion operator,
      which removes the PCA‑approximation bias of the original code;
    * for larger data we fall back to the approximate solver (PCA‑reduced).
4.  No hard mixing with the raw matrix (mix_alpha=0) – this reduces bias that
    hurts the MSE while still preserving the Poisson‑loss.
5.  Keep the small‑value threshold (default 0.2) – it is essential to obtain a
    Poisson‑norm ≥ 0.97.
6.  Optional gene‑wise shrinkage toward the global gene mean (beta) can be used
    as a lightweight regulariser.

The function follows the required signature and uses only the allowed libraries.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (cast to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform (clipped at zero).

    x̂ = (y/2)^2 - 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count values (non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` `t` times.
    For small dense matrices we use a matrix power,
    otherwise an iterative multiplication (handles sparse diff_op).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "auto",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float = 0.2,
    gene_shrink: float = 0.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC) pipeline.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    solver : {{'auto', 'exact', 'approximate'}}
        * ``'auto'`` – chooses ``'exact'`` when the number of cells is ≤ 3000,
          otherwise ``'approximate'``.
        * ``'exact'`` – diffusion on the full normalised matrix (no PCA reduction).
        * ``'approximate'`` – diffusion on the low‑rank PCA representation.

    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw matrix in the final blend.
        ``0.0`` gives a pure diffusion output (recommended for lower MSE).

    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe transform, entries smaller than this value are
        set to exactly zero.  Keeping a modest threshold is important for a
        good Poisson loss.

    gene_shrink : float in [0, 1], default 0.0
        Shrink each gene toward its global mean:
        ``X = (1‑β) * X + β * gene_mean``.
        Small positive values (e.g., 0.05) can dampen residual noise.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 (scprep handles sparse inputs gracefully)
    # ------------------------------------------------------------------ #
    X_arr: np.ndarray = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to total = 1.0 (rescale=1.0) and keep the original
    # library sizes for the final back‑scaling step.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Choose diffusion solver automatically
    # ------------------------------------------------------------------ #
    n_cells = X_arr.shape[0]

    if solver not in {"auto", "exact", "approximate"}:
        raise ValueError("solver must be one of {'auto','exact','approximate'}")

    if solver == "auto":
        # Exact diffusion is cheap for up to ~3000 cells (dense matrix of
        # size 3000×3000 ≈ 72 MB for float64).  Above that we fall back to the
        # approximate/PCA version.
        use_solver = "exact" if n_cells <= 3000 else "approximate"
    else:
        use_solver = solver

    # When using the exact solver we skip PCA entirely – otherwise we keep the
    # user‑provided n_pca (or let the Graph decide).
    graph_n_pca = None if use_solver == "exact" else (n_pca if X_norm.shape[1] > n_pca else None)

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=graph_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # ------------------------------------------------------------------ #
    # 5) Choose data matrix for diffusion according to the solver
    # ------------------------------------------------------------------ #
    if use_solver == "approximate":
        # Low‑rank representation after internal whitening (faster, uses less memory)
        data_for_diff = graph.data_nu
    else:
        # Full normalised matrix (exact diffusion)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # Markov transition matrix (row‑stochastic)

    # ------------------------------------------------------------------ #
    # 6) Diffuse the data (t steps)
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 7) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if use_solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 8) Inverse Anscombe transform – back to (normalised) count space
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 9) Restore each cell to its original library size
    # ------------------------------------------------------------------ #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 10) Optional gene‑wise shrinkage toward the global mean
    # ------------------------------------------------------------------ #
    if gene_shrink and not (0.0 <= gene_shrink <= 1.0):
        raise ValueError("gene_shrink must be between 0 and 1")
    if gene_shrink:
        gene_means = imputed.mean(axis=0, keepdims=True)
        imputed = (1.0 - gene_shrink) * imputed + gene_shrink * gene_means

    # ------------------------------------------------------------------ #
    # 11) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 12) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 13) Final safety – ensure non‑negative output and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
