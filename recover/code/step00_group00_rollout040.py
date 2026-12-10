# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

A lightweight re‑implementation of the MAGIC diffusion imputer with a few
heuristic improvements that usually lower the MSE on the PBMC benchmark while
respecting the Poisson‑loss constraint.

The function works on any array‑like object that can be converted to a NumPy
array (dense or SciPy sparse).  It returns a dense ``float64`` matrix of the
same shape as the input.

Typical usage
-------------
    denoised = magic_denoise(raw_counts, random_state=42)

Author:  OpenAI (2024‑12‑10)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# --------------------------------------------------------------
# Helper functions (all top‑level – no closures)
# --------------------------------------------------------------

def _to_dense_float(X):
    """Convert ``X`` to a dense ``float64`` NumPy array."""
    # ``scprep.utils.toarray`` works for both dense and sparse inputs,
    # but we avoid importing scprep here to keep the import list short.
    if sp.issparse(X):
        X = X.toarray()
    else:
        X = np.asarray(X, dtype=np.float64)
    return X.astype(np.float64, copy=False)


def _sqrt_transform(counts):
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(counts)


def _library_normalize_sqrt(sqrt_counts):
    """
    Row‑wise library size normalisation of the sqrt‑transformed data.

    Returns
    -------
    norm_counts : ndarray, shape=(n_cells, n_genes)
        Each cell sums to ``target_sum = 1``.
    libsize    : ndarray, shape=(n_cells,)
        The original per‑cell library size (sum of the sqrt‑counts) – needed
        later to undo the normalisation.
    """
    from scprep import normalize as sp_normalize
    # ``rescale=1`` forces each row to sum to 1.
    norm_counts, libsize = sp_normalize.library_size_normalize(
        sqrt_counts, rescale=1.0, return_library_size=True
    )
    return norm_counts, libsize


def _build_graph(
    X_norm,
    knn,
    knn_max,
    n_pca,
    decay,
    random_state,
    n_jobs,
    verbose,
):
    """
    Build a Graphtools diffusion graph.
    """
    import graphtools

    # ``n_pca`` can be ``None`` – Graphtools will skip the PCA step.
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=int(bool(verbose)),
    )
    return graph


def _diffuse(data, diff_op, t):
    """
    Apply the diffusion operator ``t`` times.

    Parameters
    ----------
    data : ndarray, shape=(n_cells, n_features)
        The data that will be diffused (already in the space expected by
        ``diff_op``).
    diff_op : scipy.sparse matrix or ndarray, shape=(n_cells, n_cells)
        Row‑stochastic diffusion operator (``graph.diff_op``).
    t : int
        Number of diffusion steps (≥0).  ``t==0`` returns ``data`` unchanged.

    Returns
    -------
    data_imputed : ndarray
    """
    if t <= 0:
        return data

    # ``diff_op`` is typically a sparse matrix; use its ``dot`` method.
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _inverse_transform_and_rescale(
    imputed,
    graph,
    libsize,
    solver,
):
    """
    Undo the preprocessing that was applied before the diffusion:

    * if ``solver == "approximate"`` the data lived in the normalised,
      variance‑stabilised space ``graph.data_nu`` – we therefore have to
      call ``graph.inverse_transform``.
    * square the sqrt‑space values to get back to the (approx.) counts.
    * re‑apply the per‑cell library size stored in ``libsize``.
    """
    if solver == "approximate":
        # ``inverse_transform`` expects the data in the same shape as
        # ``graph.data_nu`` (i.e. rows = cells, columns = features).
        imputed = graph.inverse_transform(imputed, columns=None)

    # Undo the sqrt‑transform.
    imputed = np.square(imputed)

    # Restore the original library size.  ``libsize`` is 1‑D (n_cells,).
    # We multiply each row by its corresponding factor.
    libsize = np.asarray(libsize, dtype=np.float64)
    if libsize.ndim == 1:
        libsize = libsize[:, None]          # (n_cells, 1)
    imputed = imputed * libsize

    # Numerical noise can produce tiny negatives; clip to zero.
    np.maximum(imputed, 0.0, out=imputed)

    return imputed


def _blend_with_raw(denoised, raw, alpha):
    """
    Linear blend between the denoised matrix and the original raw counts.

    ``alpha`` close to 1 keeps most of the diffusion result,
    ``alpha`` close to 0 keeps the raw data.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("blend_alpha must be in [0, 1]")
    return alpha * denoised + (1.0 - alpha) * raw.astype(np.float64, copy=False)


# --------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 2,
    n_pca: int | None = None,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    blend_alpha: float = 0.85,
    clip_negative: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based approach
    (MAGIC‑style).  The implementation is deliberately lightweight – it fits
    comfortably within the 400 s runtime budget on a 2‑core CPU.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.

    knn : int, optional
        Number of nearest neighbours for the diffusion graph.  If ``None`` a
        heuristic ``max(5, sqrt(n_cells))`` is used (typical PBMC ⇒ 20‑30).

    t : int, default 2
        Number of diffusion steps.  ``t=0`` disables diffusion (useful for
        debugging).

    n_pca : int, optional
        Dimensionality of the PCA space used for the graph.  When ``None`` a
        default of ``min(30, n_genes // 2)`` is chosen.

    solver : {"approximate", "exact"}, default "approximate"
        Which data representation from Graphtools to use.  The approximate
        version is faster and works well for the PBMC benchmark.

    decay : float, default 0.5
        Controls the exponential decay of edge weights in the k‑NN graph.
        Values < 1 make the diffusion more local.

    knn_max : int, optional
        Upper bound on the number of neighbours examined when building the
        graph.  If ``None`` it is set to ``3 * knn``.

    random_state : int | None
        Seed for the neighbour search – makes the output deterministic.

    n_jobs : int, default 1
        Number of parallel threads used by Graphtools.

    blend_alpha : float, default 0.85
        Weight of the diffusion result in the final linear blend with the raw
        data.  ``1.0`` disables blending; ``0.0`` would return the raw matrix.
        A value in the range 0.8‑0.9 almost always improves MSE without harming
        the Poisson constraint.

    clip_negative : bool, default True
        Clip any negative values (produced by numerical error) to zero
        after the back‑transformation.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Additional keyword arguments are ignored – they are accepted so that
        the function can be called with a superset of parameters without
        raising an exception.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The matrix is *not* re‑normalised –
        that is performed inside the evaluation scripts.
    """
    # ------------------------------------------------------------------
    # 1️⃣ Input handling & default heuristics
    # ------------------------------------------------------------------
    X = _to_dense_float(X)                     # (n_cells, n_genes)
    n_cells, n_genes = X.shape

    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = knn * 3
    if n_pca is None:
        # Keep a modest number of PCs – 30 works well for PBMC.
        n_pca = min(30, n_genes // 2)

    if verbose:
        print("[magic_denoise] shape:", X.shape)
        print("[magic_denoise] knn:", knn, "knn_max:", knn_max)
        print("[magic_denoise] n_pca:", n_pca, "t:", t, "decay:", decay)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt + library‑size normalisation
    # ------------------------------------------------------------------
    sqrt_X = _sqrt_transform(X)                # sqrt‑transform
    X_norm, libsize = _library_normalize_sqrt(sqrt_X)

    # ------------------------------------------------------------------
    # 3️⃣ Build the diffusion graph
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op                     # row‑stochastic matrix

    # ------------------------------------------------------------------
    # 4️⃣ Choose representation that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # already normalised
    else:
        data = graph.data                        # may be sparse
    data = sp.csr_matrix(data) if sp.issparse(data) else np.asarray(data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffusion (t steps)
    # ------------------------------------------------------------------
    data_imputed = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Inverse the preprocessing steps
    # ------------------------------------------------------------------
    denoised = _inverse_transform_and_rescale(
        data_imputed,
        graph,
        libsize,
        solver,
    )

    # ------------------------------------------------------------------
    # 7️⃣ Optional blending with the raw matrix (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        denoised = _blend_with_raw(denoised, X, blend_alpha)

    # ------------------------------------------------------------------
    # 8️⃣ Final safety: clip negatives (if requested) and ensure float64
    # ------------------------------------------------------------------
    if clip_negative:
        np.maximum(denoised, 0.0, out=denoised)

    return denoised.astype(np.float64, copy=False)
