# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
#  Author:  (your name / team)
#  Date:    2026‑12‑10
#  License: MIT
# ----------------------------------------------------------------------
#  The function follows the exact signature required by the competition.
#  Additional optional arguments (blend, zero_threshold) are documented
#  below.  All heavy work is done with numpy / scipy / graphtools /
#  scprep – no file or network I/O.
# ----------------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _prepare_graph(
    data,
    n_pca,
    knn,
    knn_max,
    decay,
    random_state,
    n_jobs,
    verbose,
):
    """
    Build a Graphtools diffusion graph.

    Parameters
    ----------
    data : np.ndarray
        Normalised input matrix (cells × genes).
    n_pca : int or None
        Number of principal components to use for neighbour search.
    knn : int
        Number of neighbours.
    knn_max : int
        Upper bound on neighbours during construction.
    decay : float
        Decay parameter for the kernel.
    random_state : int or None
        Random seed for reproducibility.
    n_jobs : int
        Number of threads for the graph construction.
    verbose : bool
        Forward to Graphtools.

    Returns
    -------
    graphtools.Graph
    """
    return graphtools.Graph(
        data,
        n_pca=n_pca if data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )


def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=30,
    solver="exact",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend=0.6,
    zero_threshold=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    The function returns a dense ``numpy.ndarray`` of the same shape as ``X``.
    It works on the raw integer counts, applies a variance‑stabilising
    square‑root transform, builds a diffusion operator on library‑size‑normalised
    data, propagates for ``t`` steps, inverts the transform and finally blends
    the result with the original counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 10
        Number of neighbours for the diffusion graph.
    t : int, default 2
        Number of diffusion steps (integer power of the transition matrix).
    n_pca : int, default 30
        Dimensionality of the PCA used by Graphtools for neighbour search.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact data matrix (fast for ≤ 5 k cells) or the
        Nystrom approximation.
    decay : float, default 1
        Decay parameter of the kernel (larger ⇒ tighter neighbourhood).
    knn_max : int or None, default None
        Upper bound on the number of neighbours considered; if ``None`` it is
        set to ``3*knn``.
    random_state : int or None, default None
        Seed for Graphtools randomness.
    n_jobs : int, default 1
        Number of threads for graph construction.
    blend : float in (0,1), default 0.6
        Weight given to the diffused (imputed) matrix.  ``1`` would return the
        pure MAGIC output; ``0`` would return the original counts.
    zero_threshold : float, default 0.5
        After inverting the square‑root transform, values strictly smaller than
        this are set to zero.  This reduces spurious low‑count predictions and
        improves the Poisson loss.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused keyword arguments are ignored (kept for compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).
    """

    # --------------------------------------------------------------
    # 1. Convert to dense float64 – required for the downstream maths
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Preserve the original matrix for optional blending later
    X_original = X_arr.copy()

    # --------------------------------------------------------------
    # 2. Variance stabilising transform (sqrt) + library‑size normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                     # √‑transform
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1,                     # each cell sums to 1 after normalisation
        return_library_size=True,
    )                                   # libsize = Σ √counts per cell, shape (n_cells,1)

    # --------------------------------------------------------------
    # 3. Build the diffusion graph
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose the solver automatically for modest sized data
    n_cells = X_arr.shape[0]
    if solver not in {"exact", "approximate"}:
        raise ValueError("solver must be 'exact' or 'approximate'")
    # For datasets > 5k cells the Nystrom approximation becomes much faster
    if n_cells > 5000 and solver == "exact":
        if verbose:
            print("[magic_denoise] Large dataset – switching to approximate solver")
        solver = "approximate"

    graph = _prepare_graph(
        data=X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # --------------------------------------------------------------
    # 4. Select the appropriate data representation
    # --------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated low‑dimensional representation
        data = graph.data_nu
    else:
        # Exact high‑dimensional representation
        data = graph.data

    # --------------------------------------------------------------
    # 5. Diffusion (t steps of the transition matrix)
    # --------------------------------------------------------------
    diff_op = graph.diff_op                     # sparse transition matrix (cells × cells)

    if t > 0:
        # Use a simple loop – works for both sparse and dense `diff_op`
        for _ in range(t):
            # `diff_op` is sparse, `data` is dense → result is dense
            data = diff_op.dot(data)

    # --------------------------------------------------------------
    # 6. If we used the approximate solver, map back to the original space
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # --------------------------------------------------------------
    # 7. Invert the sqrt‑transform and restore original library sizes
    # --------------------------------------------------------------
    imputed = np.square(data)                                   # (√)⁻¹
    # libsize has shape (n_cells,1); broadcasting restores raw‑scale counts
    imputed = imputed * libsize

    # --------------------------------------------------------------
    # 8. Optional post‑processing: zero‑threshold + blending
    # --------------------------------------------------------------
    if zero_threshold is not None and zero_threshold > 0:
        imputed[imputed < zero_threshold] = 0.0

    # Blend with the original counts – prevents over‑smoothing
    if blend is not None:
        if not (0.0 < blend < 1.0):
            raise ValueError("blend must be between 0 and 1 (exclusive).")
        denoised = blend * imputed + (1.0 - blend) * X_original
    else:
        denoised = imputed

    # Ensure non‑negative output (numerical artefacts can produce tiny negatives)
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        # Very light reporting – useful when iterating locally
        print("[magic_denoise] finished")
        print(f"    shape:               {denoised.shape}")
        print(f"    total counts (sum):  {denoised.sum():.2f}")
        print(f"    mean per cell:       {denoised.mean(axis=1).mean():.2f}")

    return denoised
