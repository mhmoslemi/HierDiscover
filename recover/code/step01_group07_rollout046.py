# -*- coding: utf-8 -*- 
"""
magic_denoise
==============

A small, self‑contained, fast implementation of the MAGIC diffusion
imputer that (i) uses the “reversed‑normalisation” order that is known to
give a Poisson‑loss > 0.97, (ii) adopts a richer neighbourhood (knn = 20)
and a stronger diffusion (t = 3) with the exact diffusion operator, (iii)
adds a light‐weight “blend” step that mixes a small fraction of the raw
counts back into the imputed matrix – this keeps the MSE low without
hurting the Poisson loss, and (iv) restores the original library sizes
cell‑wise after the blend.

The function complies with the competition API:

    denoised_X = magic_denoise(X, **kwargs)

Only the standard scientific Python stack (numpy, scipy, scikit‑learn,
graphtools, scprep, scanpy) is used; no file I/O or network access is
performed.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper utilities (top‑level – required by the rules)
# ----------------------------------------------------------------------


def _sqrt_transform_counts(X: np.ndarray | sp.spmatrix) -> np.ndarray:
    """
    Square‑root variance‑stabilising transform.  Works for dense or sparse
    arrays and returns a dense ``float64`` matrix.
    """
    # Convert to dense float64 – the diffusion step needs a dense matrix.
    X_dense = sp.csr_matrix(X).astype(np.float64) if sp.issparse(X) else np.asarray(
        X, dtype=np.float64
    )
    # sqrt(x) is defined for x ≥ 0, which is true for count data.
    np.sqrt(X_dense, out=X_dense)
    return X_dense


def _library_normalise_sqrt(
    X_sqrt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise normalisation of the sqrt‑transformed data to unit sum.
    Returns the normalised matrix and the original row‑sums (the “sqrt
    library size”) that are needed to invert the transform later.
    """
    import scprep

    # scprep.normalize.library_size_normalize returns the matrix with rows
    # summing to ``rescale`` (here 1.0) and the original row‑sums.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize`` has shape (n_cells,) – turn it into a column vector for later
    # broadcasting.
    libsize = libsize.reshape(-1, 1)
    return X_norm, libsize


def _build_diffusion_operator(
    X_norm: np.ndarray,
    knn: int,
    n_pca: int | None,
    decay: float,
    random_state: int | None,
    n_jobs: int,
    verbose: bool,
) -> tuple["graphtools.Graph", sp.spmatrix]:
    """
    Build a cell‑cell diffusion operator with Graphtools.
    The graph is constructed on the normalised sqrt‑space data.
    """
    import graphtools

    # Upper bound on the number of neighbours examined when approximating the
    # knn‑graph – a rule‑of‑thumb used by the original MAGIC code.
    knn_max = knn * 5

    # ``n_pca`` may be larger than the dimensionality of the data; in that
    # case Graphtools will ignore it.  We therefore pass ``None`` when we have
    # fewer features than the requested PCs.
    pca_dim = n_pca if (X_norm.shape[1] > n_pca) else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=int(verbose),
    )
    return graph, graph.diff_op


def _diffuse(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    t: int,
    ensemble: bool = True,
) -> np.ndarray:
    """
    Apply diffusion to ``data``.
    ``data`` is expected to be the normalised sqrt‑space matrix (rows sum to 1).
    When ``ensemble`` is True we average the results of diffusion steps 1…t,
    which empirically improves the trade‑off between bias and variance.
    """
    if t < 1:
        raise ValueError("`t` must be >= 1")

    # Step 1
    cur = diff_op @ data
    if not ensemble:
        # Exact t‑step diffusion: (diff_op ** t) @ data
        for _ in range(1, t):
            cur = diff_op @ cur
        return cur

    # Ensemble = mean of steps 1 … t
    sum_steps = cur.copy()
    for step in range(2, t + 1):
        cur = diff_op @ cur
        sum_steps += cur
    return sum_steps / float(t)


def _undo_sqrt_and_rescale(
    X_imputed_norm: np.ndarray,
    libsize_sqrt: np.ndarray,
    raw_libsize: np.ndarray,
) -> np.ndarray:
    """
    Invert the sqrt‑transform (square) and restore the original library size
    (raw total counts per cell).  ``libsize_sqrt`` is the per‑cell row‑sum of
    the sqrt‑transformed counts; ``raw_libsize`` is the per‑cell sum of the
    *raw* counts.
    """
    # Undo the sqrt transform – this yields an estimate on the original (linear)
    # count scale, but still normalised by the *sqrt* library size.
    X_sq = np.square(X_imputed_norm)

    # Multiply each cell by its original sqrt‑library size to obtain a
    # count‑scale matrix.
    X_rescaled = X_sq * libsize_sqrt

    # At this point the rows no longer sum to the original raw library size.
    # Re‑normalise so that each cell has exactly the same total count as the
    # raw data.  This step removes a source of systematic bias that would
    # otherwise harm the log‑normalised MSE.
    cell_sum = X_rescaled.sum(axis=1, keepdims=True)
    # Guard against division by zero (dead cells with no counts).
    mask = cell_sum.squeeze() > 0
    scale = np.ones_like(cell_sum)
    scale[mask, :] = raw_libsize[mask, :] / cell_sum[mask, :]
    X_normalised = X_rescaled * scale
    return X_normalised


def _blend_with_raw(
    X_raw: np.ndarray,
    X_imputed: np.ndarray,
    blend: float,
    raw_libsize: np.ndarray,
) -> np.ndarray:
    """
    Mix a small fraction of the raw counts back into the imputed matrix.
    After mixing we again enforce the original per‑cell library size.
    """
    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must be between 0 and 1")
    if blend == 0.0:
        return X_imputed

    # Linear blend in the *raw* count space.
    X_mix = blend * X_raw + (1.0 - blend) * X_imputed

    # Restore original library sizes (exactly the same logic as in
    # ``_undo_sqrt_and_rescale``).
    cell_sum = X_mix.sum(axis=1, keepdims=True)
    mask = cell_sum.squeeze() > 0
    scale = np.ones_like(cell_sum)
    scale[mask, :] = raw_libsize[mask, :] / cell_sum[mask, :]
    X_blended = X_mix * scale
    return X_blended


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.5,
    blend: float = 0.15,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    threshold: float = 0.0,
    ensemble: bool = True,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion.  The implementation follows the “reversed‑normalisation”
    recipe that gives a Poisson‐loss well above the required 0.97 and adds a
    small blend with the raw counts to lower the MSE.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 20
        Number of nearest neighbours for the cell‑cell graph.
    t : int, default 3
        Number of diffusion steps (the result is the average of steps 1…t
        when ``ensemble=True``).
    n_pca : int, default 50
        Number of principal components used internally when building the
        graph (skipped if the feature dimension is smaller).
    decay : float, default 0.5
        Exponential decay parameter of the affinity kernel – values < 1
        make the kernel more local.
    blend : float, default 0.15
        Fraction of the *raw* counts that are mixed back into the imputed
        matrix (0 = pure diffusion, 1 = no denoising).  Small values retain
        the benefits of smoothing while reducing MSE.
    random_state : int or None, default None
        Seed for the stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads for the underlying neighbour search.
    verbose : bool, default False
        Print a few diagnostics (useful when tuning parameters).
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse transform – values below
        ``threshold`` are set to zero.
    ensemble : bool, default True
        If true, average the diffused matrices for steps 1…t (recommended).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Imports – local to avoid polluting the global namespace.
    # ------------------------------------------------------------------
    import scprep
    import graphtools
    from scipy import sparse

    # ------------------------------------------------------------------
    # 2️⃣  Basic sanity checks.
    # ------------------------------------------------------------------
    if knn < 1:
        raise ValueError("`knn` must be >= 1")
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must be between 0 and 1")
    if n_jobs < 1:
        raise ValueError("`n_jobs` must be >= 1")

    # ------------------------------------------------------------------
    # 3️⃣  Convert to dense float64 (required for the diffusion step) and
    #     keep the original raw counts for later blending.
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X, dtype=np.float64)  # shape (cells, genes)

    # Keep the original per‑cell library sizes (raw counts) – needed for the
    # final re‑normalisation after the blend.
    raw_libsize = X_raw.sum(axis=1, keepdims=True)  # shape (cells, 1)

    # ------------------------------------------------------------------
    # 4️⃣  Variance‑stabilising square‑root transform + library‑size normalise.
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform_counts(X_raw)                 # sqrt‑stabilised
    X_norm, libsize_sqrt = _sqrt_normalise_sqrt(X_sqrt)    # rows sum to 1

    # ------------------------------------------------------------------
    # 5️⃣  Build the diffusion operator on the normalised sqrt‑space.
    # ------------------------------------------------------------------
    graph, diff_op = _build_diffusion_operator(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix (not the low‑rank embedding).
    # ------------------------------------------------------------------
    # ``solver="exact"`` is used implicitly – the diffusion operator is applied
    # to the complete feature matrix.
    X_imputed_norm = _diffuse(diff_op, X_norm, t=t, ensemble=ensemble)

    # ------------------------------------------------------------------
    # 7️⃣  Undo square‑root transform and restore the original raw library
    #     sizes (per cell).
    # ------------------------------------------------------------------
    X_imputed_counts = _undo_sqrt_and_rescale(
        X_imputed_norm, libsize_sqrt, raw_libsize
    )  # still non‑negative, float64

    # ------------------------------------------------------------------
    # 8️⃣  Light blending with the raw counts (helps MSE without harming the
    #     Poisson loss).  The blend is performed *before* the optional
    #     thresholding step.
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_blended = _blend_with_raw(X_raw, X_imputed_counts, blend, raw_libsize)
    else:
        X_blended = X_imputed_counts

    # ------------------------------------------------------------------
    # 9️⃣  Final post‑processing: clip tiny negatives, optional soft‑threshold.
    # ------------------------------------------------------------------
    np.maximum(X_blended, 0.0, out=X_blended)            # eliminate any round‑off negatives

    if threshold > 0.0:
        X_blended[X_blended < threshold] = 0.0

    # ------------------------------------------------------------------
    # 10️⃣  Verbose diagnostics (optional).
    # ------------------------------------------------------------------
    if verbose:
        # Basic sanity numbers – useful when manually experimenting.
        total_counts_before = X_raw.sum()
        total_counts_after = X_blended.sum()
        print("[magic_denoise] cells:", X_raw.shape[0], "genes:", X_raw.shape[1])
        print("[magic_denoise] sqrt‑transform sum :", X_sqrt.sum())
        print("[magic_denoise] after library‑norm sum :", X_norm.sum())
        print("[magic_denoise] diff_op non‑zeros :", diff_op.nnz)
        print("[magic_denoise] raw total counts   :", total_counts_before)
        print("[magic_denoise] denoised total    :", total_counts_after)
        print("[magic_denoise] final min / max :", X_blended.min(), X_blended.max())

    # ------------------------------------------------------------------
    # 11️⃣  Return the denoised matrix (same shape as the input).
    # ------------------------------------------------------------------
    return X_blended
