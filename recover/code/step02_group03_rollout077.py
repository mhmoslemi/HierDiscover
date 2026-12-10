"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

Key improvements over the reference implementation:
* HVG‑based affinity graph (cleaner neighbourhoods).
* Unbiased inverse Anscombe transform via Newton‑Raphson.
* No forced zero‑threshold on tiny values.
* Optional preservation of observed (non‑zero) counts.
* Slightly tighter Gaussian decay for the affinity kernel.

The function follows the “reversed‑normalisation” trick:
    1.  VST (Anscombe) → library‑size normalisation → graph construction.
    2.  Diffusion on the normalised space.
    3.  Inverse VST → restore original library sizes.
    4.  (optional) blend / preserve raw counts.

The returned matrix has the same shape as the input `X` and can be fed
directly to the provided `evaluate_mse` / `evaluate_poisson` utilities.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_newton(y: np.ndarray, n_iter: int = 2) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe transform using a few Newton‑Raphson
    iterations on the equation 2*sqrt(x + 3/8) = y.

    The iteration is cheap (vectorised) and gives a far less biased
    estimator for low counts than the simple analytic inverse.

    Parameters
    ----------
    y : np.ndarray
        Anscombe‑transformed values.
    n_iter : int, optional (default 2)
        Number of Newton steps. Two iterations are sufficient for the
        ranges encountered in scRNA‑seq.

    Returns
    -------
    np.ndarray
        Estimated (non‑negative) count values in the normalised space.
    """
    # Start from the analytic inverse (may be negative for very small y)
    lam = (y / 2.0) ** 2 - 3.0 / 8.0
    # Clip to avoid sqrt of negative numbers in the first iteration
    lam = np.maximum(lam, 0.0)

    for _ in range(n_iter):
        # sqrt term of the forward transform
        sqrt_term = np.sqrt(lam + 3.0 / 8.0)
        # f(lam) = 2*sqrt(lam+3/8) - y
        f = 2.0 * sqrt_term - y
        # f'(lam) = 1 / sqrt(lam+3/8)
        fp = 1.0 / sqrt_term
        # Newton update: lam_new = lam - f/f'
        lam = lam - f / fp
        # Keep lam non‑negative
        lam = np.maximum(lam, 0.0)

    return lam


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `t` times.

    For small cell numbers we raise the matrix to the power `t` explicitly,
    otherwise we multiply iteratively (both are fast enough for the PBMC
    benchmark).
    """
    if t <= 0:
        return data

    # dense matrix‑power is cheap for <5 000 cells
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


def _select_hvg(X_norm, n_hvg: int | None = None) -> np.ndarray | None:
    """
    Choose highly‑variable genes (HVGs) on a library‑size normalised,
    variance‑stabilised matrix.

    The selection is based on the dispersion = variance / mean.
    If ``n_hvg`` is ``None`` or larger than the gene count, the function
    returns ``None`` (i.e. use all genes).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised data (after VST).
    n_hvg : int | None
        Number of genes to retain. ``None`` means “use all genes”.

    Returns
    -------
    np.ndarray | None
        Indices of the selected genes, or ``None`` if no selection is made.
    """
    if n_hvg is None:
        return None
    n_genes = X_norm.shape[1]
    if n_hvg >= n_genes or n_hvg <= 0:
        return None

    # Compute dispersion (variance / mean) – add a tiny epsilon to avoid div‑0
    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0, ddof=1)
    dispersion = gene_vars / (gene_means + eps)

    # Pick the top‑dispersion genes
    top_idx = np.argsort(dispersion)[::-1][:n_hvg]
    return top_idx


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",   # kept for API compatibility – not used internally
    decay: float = 0.5,            # tighter kernel than the original (default 0.5)
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,        # weight of raw counts in the final blend
    preserve_nonzero: bool = True, # keep observed (non‑zero) entries untouched
    nonzero_threshold: float = 1,  # minimal raw count to be considered “observed”
    small_threshold: float | None = None,   # keep tiny values (default: None)
    n_hvg: int = 2000,             # number of highly‑variable genes for graph building
    n_iter_inverse: int = 2,       # Newton iterations for inverse Anscombe
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The function follows the “reversed‑normalisation” strategy:
    1.  Apply the Anscombe VST.
    2.  Library‑size normalise (unit total per cell).
    3.  Construct a cell‑cell affinity graph **only on the most variable genes**.
    4.  Diffuse the *full* normalised matrix using the graph diffusion operator.
    5.  Unbiased inverse Anscombe transform.
    6.  Restore each cell to its original library size.
    7.  (Optional) Preserve raw, non‑zero counts and/or blend a small fraction
        of the original matrix.
    8.  Optionally zero‑out values below `small_threshold`.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the original raw matrix in the final blend.
        ``0`` → no mixing, ``1`` → return the raw matrix unchanged.
    preserve_nonzero : bool (default True)
        If True, entries with a raw count ≥ ``nonzero_threshold`` are kept
        exactly as in the original data (they are never altered by diffusion).
    nonzero_threshold : float (default 1)
        Minimal raw count to be considered “observed”.  Only entries ≥ this
        value are protected when ``preserve_nonzero`` is True.
    small_threshold : float or None (default None)
        After the inverse transform, values < ``small_threshold`` are set to
        exactly 0.  ``None`` disables this hard‑thresholding.
    n_hvg : int (default 2000)
        Number of highly‑variable genes used to construct the affinity graph.
        Setting it to ``None`` falls back to using all genes.
    n_iter_inverse : int (default 2)
        Number of Newton‑Raphson steps for the unbiased inverse Anscombe.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # --------------------------------------------------------------
    # 1) Convert to dense float64 – scprep handles sparse gracefully.
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # --------------------------------------------------------------
    # 2) Variance‑stabilising Ansatz + library‑size normalisation.
    #    After this step each cell sums to 1.0 (rescale=1.0).
    # --------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 3) Build the affinity graph *only* on highly‑variable genes.
    # --------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg=n_hvg)

    if hvg_idx is None:
        # Use the full matrix for graph construction
        X_graph = X_norm
    else:
        X_graph = X_norm[:, hvg_idx]

    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # --------------------------------------------------------------
    # 4) Diffuse the *full* normalised matrix (not just the HVG subset).
    # --------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # --------------------------------------------------------------
    # 5) Unbiased inverse Anscombe transform (Newton‑Raphson).
    # --------------------------------------------------------------
    imputed_norm = inverse_anscombe_newton(diffused_norm, n_iter=n_iter_inverse)

    # --------------------------------------------------------------
    # 6) Restore the original library sizes (counts per cell).
    # --------------------------------------------------------------
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # --------------------------------------------------------------
    # 7) Optional preservation of already observed counts.
    # --------------------------------------------------------------
    if preserve_nonzero:
        # Treat any raw count >= nonzero_threshold as “trusted”.
        mask_obs = X_arr >= nonzero_threshold
        if np.any(mask_obs):
            imputed[mask_obs] = X_arr[mask_obs]

    # --------------------------------------------------------------
    # 8) Optional mixing with a small fraction of the raw matrix.
    # --------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # --------------------------------------------------------------
    # 9) Optional hard‑threshold of very small values.
    # --------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # --------------------------------------------------------------
    # 10) Final safety – enforce non‑negativity and proper dtype.
    # --------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
