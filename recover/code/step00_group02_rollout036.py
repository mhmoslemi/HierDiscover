# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The function `magic_denoise` takes a raw count matrix `X` (cells × genes) and returns
a matrix of the same shape that is meant to approximate the latent (true) expression
levels.  The implementation follows the classic MAGIC pipeline but adds:

*   Diffusion on two variance‑stabilising transforms (sqrt and log1p) and a linear
    interpolation of the two reconstructions (parameter `alpha`).
*   Automatic selection of the exact vs. Nyström‑approximate diffusion solver.
    For modest data sets (≤ ~30 000 cells) the exact operator is used, otherwise the
    original approximate path is kept to respect the 400 s runtime budget.
*   Small optional post‑processing (thresholding) that can be switched off.

The code uses only numpy, scipy, scikit‑learn, graphtools, scprep and scanpy – the
libraries allowed by the competition rules.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils


def _apply_diffusion(diff_op: sp.spmatrix, data: np.ndarray, t: int) -> np.ndarray:
    """
    Apply a diffusion operator `diff_op` to `data` exactly `t` times.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion matrix (e.g. Graph.diff_op).
    data : np.ndarray, shape (n_cells, n_features)
        Dense matrix to be smoothed.
    t : int
        Number of diffusion steps (≥ 0).  ``t == 0`` returns ``data`` unchanged.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused data.
    """
    if t <= 0:
        return data
    # diff_op is sparse; dot works efficiently with a dense right‑hand side.
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _build_graph(
    X: np.ndarray,
    knn: int,
    n_pca: int | None,
    decay: float,
    knn_max: int | None,
    random_state: int | None,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from a pre‑processed matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_features)
        The matrix on which the neighbourhood graph will be built.
    knn, n_pca, decay, knn_max, random_state, n_jobs
        Passed straight to `graphtools.Graph`.

    Returns
    -------
    graphtools.Graph
        Graph object containing the diffusion operator.
    """
    if knn_max is None:
        knn_max = knn * 3

    # If the feature dimension is smaller than the requested PCs we skip PCA.
    n_pca_use = n_pca if X.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,               # same as the reference implementation
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "auto",            # "exact", "approximate" or "auto"
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    alpha: float = 0.5,              # weight for sqrt‑pipeline (1‑alpha for log‑pipeline)
    zero_thresh: float = 0.0,        # optional hard‑threshold on the final matrix
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix using an improved MAGIC pipeline.

    The algorithm performs diffusion on two variance‑stabilising transforms
    (square‑root and log1p), inverts the transforms, rescales to the original
    library sizes and finally interpolates the two reconstructions.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI (or similar) counts.  Can be dense or sparse.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Standard MAGIC hyper‑parameters (see the original code).
    solver : {"auto", "exact", "approximate"}, default "auto"
        Whether to use the exact diffusion operator (more accurate) or the
        Nyström‑approximation (faster, less memory).  ``"auto"`` chooses ``exact``
        when the matrix fits into memory comfortably (≤ 30 000 cells) otherwise
        falls back to ``approximate``.
    alpha : float in [0, 1], default 0.5
        Weight of the sqrt‑pipeline in the final linear combination.
        ``alpha = 1`` → keep only the classic MAGIC output.
        ``alpha = 0`` → keep only the log1p‑pipeline output.
    zero_thresh : float, default 0.0
        Values smaller than this are set to exactly zero after the interpolation.
        Setting a modest positive value can slightly improve the Poisson loss
        by removing spurious tiny counts.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # ----------------------------------------------------------------------
    # 1.  Load data, make sure we have a dense float64 matrix
    # ----------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # ----------------------------------------------------------------------
    # 2.  Library‑size normalisation (total = 1 per cell) and keep original sizes
    # ----------------------------------------------------------------------
    # `library_size_normalize` returns (normalized, original_library_sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_dense, rescale=1.0, return_library_size=True
    )
    # Guard against cells with zero total counts (should be rare)
    libsize[libsize == 0] = 1.0

    # ----------------------------------------------------------------------
    # 3.  Create the diffusion operator
    # ----------------------------------------------------------------------
    # We build the graph on the *sqrt*‑stabilised data, as in the reference
    # implementation.  This provides a good similarity metric for both pipelines.
    X_sqrt = np.sqrt(X_norm)

    if verbose:
        print("[magic_denoise] Building diffusion graph ...")

    graph = _build_graph(
        X_sqrt,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ----------------------------------------------------------------------
    # 4.  Decide whether to use the exact or the approximate solver
    # ----------------------------------------------------------------------
    n_cells = X_dense.shape[0]
    use_exact = False
    if solver == "exact":
        use_exact = True
    elif solver == "approximate":
        use_exact = False
    else:  # "auto"
        # Heuristic: for ≤ 30 k cells the full dense operator fits into memory.
        use_exact = n_cells <= 30000

    if use_exact:
        if verbose:
            print("[magic_denoise] Using the EXACT diffusion operator.")
        # `graph.diff_op` is already exact; we can proceed directly.
        # No additional inverse‑transform step is required.
    else:
        # Approximate path – we follow the original code more closely.
        # `graph.data_nu` holds the Nyström‑projected data; after diffusion we
        # map back to the original gene space with `inverse_transform`.
        if verbose:
            print("[magic_denoise] Using the APPROXIMATE Nyström solver.")
        # Replace the data to be diffused with the low‑rank representation.
        # We'll keep both pipelines consistent by using the transformed
        # representation for both sqrt and log pipelines.
        # NOTE: `graph.data_nu` has the same shape as the input (`X_sqrt`).
        X_sqrt = graph.data_nu
        # For log‑pipeline we will recompute the logarithm after the Nyström
        # projection because the original `X_norm` is not used directly.
        # This mirrors the behaviour of the reference implementation.
        # No further action is required here; we will later call
        # `graph.inverse_transform` on each diffused matrix.
        # The `diff_op` is already constructed for the low‑rank space.
        pass

    # ----------------------------------------------------------------------
    # 5.  Diffusion on the sqrt‑stabilised matrix
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing sqrt‑transformed data (t = %d) ..." % t)
    sqrt_imputed = _apply_diffusion(diff_op, X_sqrt, t)

    # Inverse sqrt transformation (square) and rescale to original libraries
    sqrt_denoised = np.square(sqrt_imputed) * libsize

    # If we used the Nyström approximation we must map back to the original
    # gene space (exactly as the reference code does).
    if not use_exact:
        sqrt_denoised = graph.inverse_transform(sqrt_denoised, columns=None)

    # ----------------------------------------------------------------------
    # 6.  Diffusion on the log1p‑stabilised matrix
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing log1p‑transformed data (t = %d) ..." % t)

    # When using the exact solver we can take log1p of the original normalised data.
    # For the approximate solver we have to recompute it from the projected data.
    if use_exact:
        log_input = np.log1p(X_norm)
    else:
        # `X_sqrt` currently holds the Nyström‑projected sqrt data.  Undo sqrt,
        # then take log1p of the (still normalised) matrix.
        # This reproduces a reasonable log view in the low‑rank space.
        log_input = np.log1p(np.square(X_sqrt))

    log_imputed = _apply_diffusion(diff_op, log_input, t)

    # Inverse log transformation (expm1) and rescale to original libraries
    log_denoised = np.expm1(log_imputed) * libsize

    if not use_exact:
        log_denoised = graph.inverse_transform(log_denoised, columns=None)

    # ----------------------------------------------------------------------
    # 7.  Linear interpolation between the two reconstructions
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Interpolating sqrt and log reconstructions (alpha = %.3f)" % alpha)

    # Clip alpha into the [0,1] interval for safety
    alpha = float(np.clip(alpha, 0.0, 1.0))
    denoised = alpha * sqrt_denoised + (1.0 - alpha) * log_denoised

    # ----------------------------------------------------------------------
    # 8.  Optional hard‑threshold (helps Poisson loss a little)
    # ----------------------------------------------------------------------
    if zero_thresh > 0.0:
        denoised[denoised < zero_thresh] = 0.0

    # Ensure non‑negative output (numerical noise can produce tiny negatives)
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished. Shape = %s, sum = %.6f" % (denoised.shape, denoised.sum()))

    return denoised
