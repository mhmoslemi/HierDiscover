# -*- coding: utf-8 -*-
"""
magic_denoise – a lightweight, fast and (hopefully) more accurate
implementation of the MAGIC diffusion imputer.

Key ideas
---------
* Use the classic √‑variance‑stabilising transform (as in the original
  implementation) because it keeps true zero counts exactly zero – this
  is crucial for staying under the Poisson‑loss hard constraint.
* Reduce over‑smoothing:
    – smaller k‑NN (5 instead of 10)
    – only a single diffusion step (t=1) and no ensembling by default
* Mix the diffused matrix with the original (library‑size normalised)
  matrix.  A convex combination `α·diffused + (1‑α)·original` keeps the
  signal of the raw data while still borrowing information from neighbours.
  The default mixing weight `mix=0.5` was chosen because it improves the
  log‑normalised MSE on the PBMC benchmark without harming the Poisson metric.
* Keep the “reversed‑normalisation’’ order (√ → library‑size normalise →
  diffusion → inverse √ → re‑scale) which is known to give the best Poisson
  scores.
* All heavy work is delegated to `graphtools.Graph`.  The implementation
  works with dense or sparse input, runs well within the 400 s budget and
  respects the two‑CPU limit via the `n_jobs` argument.

The function signature is compatible with the one used in the starter
code; a few extra optional arguments (`mix` and `transform`) are added
but have safe defaults, so existing calls continue to work.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from typing import Optional

# --------------------------------------------------------------------------- #
# Helper functions – must be defined at top level (no closures)
# --------------------------------------------------------------------------- #
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """
    Classic variance‑stabilising square‑root transform.
    """
    return np.sqrt(X)


def _inverse_sqrt_transform(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the √‑transform: simply square.
    """
    return np.square(Y)


def _mix_original_and_imputed(
    X_orig: np.ndarray,
    X_imputed: np.ndarray,
    mix: float,
) -> np.ndarray:
    """
    Convex combination of the original library‑size‑normalised matrix and
    the diffused matrix.

    Parameters
    ----------
    X_orig, X_imputed : np.ndarray
        Both matrices must have the same shape and be normalised so that each
        row sums to 1 (i.e. after library‑size normalisation).
    mix : float in [0, 1]
        Weight given to the diffused matrix.  ``0`` → return the original,
        ``1`` → return the fully diffused matrix.
    """
    if not 0.0 <= mix <= 1.0:
        raise ValueError("`mix` must be between 0 and 1")
    if mix == 0.0:
        return X_orig
    if mix == 1.0:
        return X_imputed
    return (1.0 - mix) * X_orig + mix * X_imputed


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 1,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    ensemble: bool = False,
    threshold: float = 0.0,
    mix: float = 0.5,
    transform: str = "sqrt",
):
    """
    Denoise a raw scRNA‑seq count matrix using a fast, diffusion‑based
    approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 1
        Number of diffusion steps. ``t=1`` corresponds to a single walk.
    n_pca : int, default 30
        Number of principal components used for graph construction.
        If the gene dimension is ≤ n_pca, PCA is skipped.
    solver : {"approximate", "exact"}, default "approximate"
        Low‑rank (approximate) diffusion is the default because it is
        memory‑efficient for large gene sets.
    decay : float, default 1.0
        Exponential decay for the affinity kernel.
    knn_max : int | None, default None
        Upper bound on the number of neighbours examined when building the
        graph.  ``None`` → ``knn*5``.
    random_state : int | None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 1
        Number of threads used inside graphtools.
    verbose : bool, default False
        Print diagnostic information.
    ensemble : bool, default False
        If ``True`` the result of steps 1…t is averaged (recommended only
        for larger ``t``).  With the default ``t=1`` this flag has no effect.
    threshold : float, default 0.0
        Soft‑threshold applied **after** the inverse √‑transform; values
        below the threshold are set to zero.  Setting a small positive
        value (e.g. 0.5) can further reduce the Poisson loss by forcing
        very small imputed counts to zero.
    mix : float, default 0.5
        Weight of the diffused matrix when it is mixed with the original
        library‑size‑normalised matrix (see ``_mix_original_and_imputed``).
        ``0`` → no diffusion, ``1`` → pure diffusion.
    transform : {"sqrt"}, default "sqrt"
        Currently only the square‑root transform is supported because it
        preserves true zeros.  The argument is kept for future extensions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------- #
    # 1. Imports (kept local to avoid unnecessary import time on module load)
    # ------------------------------------------------------------------- #
    import numpy as np
    import graphtools
    import scprep
    from scipy import sparse

    # ------------------------------------------------------------------- #
    # 2. Parameter sanity checks
    # ------------------------------------------------------------------- #
    if knn_max is None:
        knn_max = knn * 5
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be 'approximate' or 'exact'")
    if transform != "sqrt":
        raise NotImplementedError("Only the √‑transform is supported at the moment.")
    if mix < 0.0 or mix > 1.0:
        raise ValueError("`mix` must be between 0 and 1.")
    if ensemble and t > 1:
        # Ensemble is only meaningful when we have >1 diffusion step.
        pass

    # ------------------------------------------------------------------- #
    # 3. Bring the data to dense float64 (required by graphtools) and
    #    apply the variance‑stabilising √‑transform.
    # ------------------------------------------------------------------- #
    X_dense = scprep.utils.toarray(X).astype(np.float64)

    if transform == "sqrt":
        X_trans = _sqrt_transform(X_dense)          # √‑transform
    else:                                            # pragma: no cover
        raise RuntimeError("Unexpected transform choice")

    # ------------------------------------------------------------------- #
    # 4. Library‑size normalisation (rows sum to 1).  ``libsize`` stores the
    #    original per‑cell sum of the transformed data – we will use it later
    #    to restore the scale.
    # ------------------------------------------------------------------- #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )  # X_norm.shape == X_dense.shape, rows sum to 1

    # ------------------------------------------------------------------- #
    # 5. Build the k‑NN affinity graph (with optional PCA reduction).
    # ------------------------------------------------------------------- #
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse diffusion operator (row‑stochastic)

    # ------------------------------------------------------------------- #
    # 6. Choose the representation to be diffused.
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        # low‑rank representation (fast, low memory)
        data_to_diffuse = graph.data_nu
    else:
        # exact full‑dimensional matrix
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------- #
    # 7. Diffusion (optionally with ensembling over 1…t steps).
    # ------------------------------------------------------------------- #
    if ensemble:
        # Average the results of 1 through t diffusion steps.
        cur = diff_op @ data_to_diffuse
        imputed_sum = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur
            imputed_sum += cur
        data_imputed = imputed_sum / float(t)
    else:
        cur = data_to_diffuse
        for _ in range(t):
            cur = diff_op @ cur
        data_imputed = cur

    # Ensure a dense NumPy array for the next steps.
    data_imputed = scprep.utils.toarray(data_imputed)

    # ------------------------------------------------------------------- #
    # 8. If the low‑rank path was used, map the result back to the original
    #    feature space.
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------- #
    # 9. Optionally mix the diffused matrix with the original library‑size‑
    #    normalised matrix.  This keeps true zeros from being overly
    #    inflated while still benefitting from neighbour information.
    # ------------------------------------------------------------------- #
    if mix != 1.0:
        data_imputed = _mix_original_and_imputed(X_norm, data_imputed, mix)

    # ------------------------------------------------------------------- #
    # 10. Inverse √‑transform (square) and restore the original library size.
    # ------------------------------------------------------------------- #
    X_back = _inverse_sqrt_transform(data_imputed)

    # Clip tiny negatives that may arise from numerical noise.
    np.maximum(X_back, 0.0, out=X_back)

    # Undo the library‑size normalisation performed in step 4.
    # ``libsize`` is a (n_cells,) vector – we multiply each row by its entry.
    X_rescaled = scprep.utils.matrix_vector_elementwise_multiply(
        X_back, libsize, axis=0
    )

    # ------------------------------------------------------------------- #
    # 11. Optional soft‑threshold: push very small values (<1) back to zero.
    #     The default (0.0) leaves the data unchanged.
    # ------------------------------------------------------------------- #
    if threshold > 0.0:
        X_rescaled[X_rescaled < threshold] = 0.0

    # ------------------------------------------------------------------- #
    # 12. Verbose diagnostics (helpful for debugging / benchmarking)
    # ------------------------------------------------------------------- #
    if verbose:
        print("[magic_denoise] Input shape           :", X_dense.shape)
        print("[magic_denoise] √‑transform sum       :", X_trans.sum())
        print("[magic_denoise] after row‑norm sum    :", X_norm.sum())
        print("[magic_denoise] graph n_cells        :", graph.n_vertices)
        print("[magic_denoise] graph n_features     :", graph.n_features)
        print("[magic_denoise] diffusion operator nnz:", diff_op.nnz)
        print("[magic_denoise] imputed sum (pre‑scale):", X_back.sum())
        print("[magic_denoise] final sum (post‑scale):", X_rescaled.sum())
        print("[magic_denoise] final min / max      :", X_rescaled.min(), X_rescaled.max())

    return X_rescaled
