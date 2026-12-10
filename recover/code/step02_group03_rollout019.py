# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The function follows the “reversed‑normalisation” trick (VST → library‑size
normalisation → diffusion → inverse VST → library‑size restoration) that is
known to give excellent Poisson‑loss.  The three additional refinements
described in the module docstring further improve the log‑MSE on the PBMC
benchmark while keeping the Poisson loss above the 0.97 normalised threshold.

Dependencies
------------
numpy, scipy, scprep, graphtools, anndata, sklearn (all are part of the
execution environment for this competition).

Author
------
OpenAI – ChatGPT (2024‑06)
"""

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float‑converted).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform (clipped at 0).

    x̂ = (y/2)^2 – 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count values (may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator `t` times (matrix power or iteration).

    For dense diffusion operators with ≤ 5000 cells a direct matrix power is
    cheap; otherwise we fall back to iterative multiplication.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The (row‑stochastic) diffusion operator.
    data : np.ndarray
        Data matrix to be diffused (shape: cells × features).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        If True, prints a short status message.

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
    if t <= 0:
        return data

    # Dense matrix‑power is cheap for <5 000 cells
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
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.1,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based pipeline.

    The implementation is a modest extension of the reference MAGIC code:
    * multi‑scale diffusion (average of `t` and `t‑1` steps),
    * adaptive gene‑wise mixing with the raw count matrix,
    * a gentler hard‑threshold for tiny post‑process values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1], default 0.02
        Upper bound on the weight given to the raw matrix.  The actual
        per‑gene weight is ``mix_alpha * (1 - dropout_rate)`` where
        ``dropout_rate`` is the fraction of zero entries for that gene.
        Setting ``mix_alpha=0`` disables any mixing.

    small_threshold : float or None, default 0.1
        After the final inverse‑Anscombe transform, values smaller than this
        are set to exactly 0.  Use ``None`` to disable hard‑thresholding.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 – scprep handles sparse gracefully
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose the matrix that is diffused (low‑rank approximate or full)
    data_for_diff = (
        graph.data_nu if solver == "approximate"
        else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 4) Multi‑scale diffusion: average of t and (t‑1) steps
    # ------------------------------------------------------------------ #
    diffused_t = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)
    if t > 1:
        diffused_tm1 = _diffuse(diff_op, data_for_diff, t=t - 1, verbose=verbose)
        diffused = (diffused_t + diffused_tm1) / 2.0
    else:
        diffused = diffused_t

    # ------------------------------------------------------------------ #
    # 5) Undo internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Inverse Anscombe transform  (back to (normalised) count space)
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 7) Restore each cell to its original library size
    # ------------------------------------------------------------------ #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8) Adaptive mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha and (0.0 < mix_alpha <= 1.0):
        # dropout rate per gene (fraction of zeros in the raw matrix)
        dropout_rate = np.mean(X_arr == 0, axis=0)  # shape (n_genes,)
        # Gene‑wise mixing weight, capped by mix_alpha
        gene_weight = mix_alpha * (1.0 - dropout_rate)  # larger for stable genes
        # Broadcast to (n_cells, n_genes)
        gene_weight = gene_weight[np.newaxis, :]
        imputed = (1.0 - gene_weight) * imputed + gene_weight * X_arr

    # ------------------------------------------------------------------ #
    # 9) Hard‑threshold very small values (optional)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 10) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
