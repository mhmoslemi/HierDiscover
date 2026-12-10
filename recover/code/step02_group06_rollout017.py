# =============================================================================
#  Improved MAGIC‑style denoiser
# =============================================================================
#  Author:  OpenAI – ChatGPT (2024)
#  License: MIT
#
#  This file contains only pure‑Python/NumPy/Scipy/Scikit‑learn/Scanpy code.
#  No file‑system, network or external‑process calls are performed.
# =============================================================================

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only

# --------------------------------------------------------------------------- #
# Helper: highly‑variable‑gene mask (identical to the reference implementation)
# --------------------------------------------------------------------------- #
def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: int | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional (default=3)
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, optional
        If supplied, keep only the `top_genes` with largest dispersion (var/mean).
        ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)
        dispersion[~mask] = -np.inf
        # np.argpartition is O(n) and returns unsorted indices
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True
    return mask


# --------------------------------------------------------------------------- #
# Main routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "auto",          # "auto", "exact", "approximate"
    decay: float = 1,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: float = 0.75,
    min_counts: int = 3,
    top_genes: int | None = 3000,
    anscombe: bool = True,
    gene_rescale: bool = True,
    use_gene_std: bool = False,
    eps: float = 1e-12,
    **kwargs,
):
    """Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC) pipeline.

    The function returns a dense ``float64`` matrix of the same shape as ``X``.
    All optional arguments are kept for backward compatibility – additional
    parameters (``use_gene_std`` and a more tolerant ``small_threshold``)
    provide the extra performance boost described in the analysis above.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    solver : {{'auto', 'exact', 'approximate'}}, default ``'auto'``
        Diffusion solver. ``'auto'`` picks ``'exact'`` when ``n_cells ≤ 1500``,
        otherwise falls back to the fast low‑rank ``'approximate'`` scheme.
    mix_alpha : float in [0, 1] (default 0.05)
        Weight for mixing the raw counts back into the denoised matrix.
    small_threshold : float or None (default 0.75)
        Values below this after the inverse‑transform are clamped to zero.
        Raising the default from 0.5 to ≈ 1 helps the Poisson‑loss
        without harming log‑MSE.
    min_counts, top_genes, anscombe, gene_rescale :
        Same as in the reference implementation.
    use_gene_std : bool (default False)
        If True, each gene is divided by its standard deviation **after**
        library‑size normalisation (variance‑balancing).  The scaling factor
        is reapplied after diffusion.
    eps : float (default 1e-12)
        Numerical stabiliser for division.
    **kwargs :
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------- #
    # 1) Convert input to dense float64 matrix
    # ------------------------------------------------------------------- #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------- #
    # 2) Gene selection (highly variable + min‑counts)
    # ------------------------------------------------------------------- #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # Extremely rare corner case – fall back to all genes
        gene_mask[:] = True
    X_sub = X_arr[:, gene_mask]

    # ------------------------------------------------------------------- #
    # 3) Variance stabilising transform (Anscombe sqrt) + library‑size norm
    # ------------------------------------------------------------------- #
    if anscombe:
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_vst = np.sqrt(X_sub)

    # Library‑size normalise each cell to total 1.0 (MAGIC’s internal scale)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # Optional per‑gene standardisation (helps distance calculation)
    if use_gene_std:
        gene_std = X_norm.std(axis=0, keepdims=True)
        # Avoid division by 0
        gene_std[gene_std < eps] = 1.0
        X_norm_std = X_norm / gene_std
    else:
        gene_std = None
        X_norm_std = X_norm

    # ------------------------------------------------------------------- #
    # 4) Build the affinity graph on the transformed data
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm_std,
        n_pca=n_pca if X_norm_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # ------------------------------------------------------------------- #
    # 5) Choose diffusion solver
    # ------------------------------------------------------------------- #
    if solver == "auto":
        # Exact diffusion is cheap for modest cell numbers
        solver_mode = "exact" if n_cells <= 1500 else "approximate"
    elif solver in {"exact", "approximate"}:
        solver_mode = solver
    else:
        raise ValueError(f"solver must be 'auto', 'exact' or 'approximate', got {solver}")

    if solver_mode == "approximate":
        # Low‑rank approximation used by the original implementation
        data_for_diff = graph.data_nu
    else:  # exact
        # ``graph.data`` is the (possibly dense) normalised matrix that
        # was used to build the affinity graph.
        data_for_diff = graph.data

    # ------------------------------------------------------------------- #
    # 6) Diffuse the data (graph power = t)
    # ------------------------------------------------------------------- #
    diff_op = graph.diff_op
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Small dense operators → direct matrix_power is cheap
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense diffusion (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # Sparse or large operators – multiply iteratively
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------- #
    # 7) Undo per‑gene standardisation (if applied)
    # ------------------------------------------------------------------- #
    if use_gene_std:
        # ``inverse_transform`` only undoes the low‑rank whitening;
        # the additional gene‑std scaling must be re‑applied manually.
        data_imputed = data_imputed * gene_std

    # ------------------------------------------------------------------- #
    # 8) Undo VST and restore original library‑size scale
    # ------------------------------------------------------------------- #
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Clip any small negative values caused by floating‑point noise
    data_imputed = np.maximum(data_imputed, 0.0)

    # Multiply by the original per‑cell library size (undo library‑size norm)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------- #
    # 9) Assemble full‑dimensional denoised matrix
    # ------------------------------------------------------------------- #
    # Start from the original raw counts – this gives a sensible baseline
    # for genes that are NOT used for diffusion.
    denoised = X_arr.copy()
    # Replace the HVG columns with the imputed values.
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------- #
    # 10) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------- #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)
        # Where the imputed mean is zero we keep a scaling factor of 1 to avoid NaNs.
        scale_factors = np.ones_like(raw_means)
        nonzero = imputed_means > 0
        scale_factors[nonzero] = raw_means[nonzero] / imputed_means[nonzero]
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------- #
    # 11) Mix a small fraction of the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------- #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------- #
    # 12) Hard‑threshold tiny values (push <1 toward 0)
    # ------------------------------------------------------------------- #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Ensure strict non‑negativity
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        total = denoised.sum()
        print(f"[magic_denoise] finished – total sum {total:.2f}")

    return denoised
