# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` returns a denoised matrix of the same shape as the
input raw count matrix.  It uses the exact Anscombe variance‑stabilising
transform, a reversible library‑size normalisation, diffusion on a k‑NN graph,
and (optionally) a small linear blend with the original counts.

All helper routines are defined at module level – no closures or lambdas.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Apply the exact Anscombe variance‑stabilising transform to a count matrix.

    Parameters
    ----------
    counts : np.ndarray
        Raw (non‑negative) integer counts, shape (n_cells, n_genes).

    Returns
    -------
    np.ndarray
        Transformed matrix  y = 2 * sqrt(x + 3/8), shape unchanged.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Invert the Anscombe transform.

    Parameters
    ----------
    transformed : np.ndarray
        Output of `_anscombe_transform`.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (may contain fractional values).
    """
    # (y/2)^2 - 3/8  ; clip to zero because negative values are not meaningful
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    inv[inv < 0.0] = 0.0
    return inv


def _build_graph(
    data_norm: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: int | None,
    random_state: int | np.random.RandomState | None,
    n_jobs: int,
) -> graphtools.Graph:
    """
    Build a Graphtools diffusion graph on a library‑size normalised matrix.

    This mirrors the internal graph construction used by the original MAGIC
    implementation but isolates it for clarity.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data_norm,
        n_pca=n_pca if data_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    graph: graphtools.Graph,
    t: int,
    solver: str = "approximate",
) -> np.ndarray:
    """
    Run diffusion for `t` steps on the graph and return the (still VST‑scaled)
    data matrix.

    Parameters
    ----------
    graph : graphtools.Graph
        Graph that already contains the diffusion operator.
    t : int
        Number of diffusion steps.
    solver : {"approximate", "exact"}
        Which representation of the data to use (the original MAGIC code always
        uses the “approximate” variant for speed).

    Returns
    -------
    np.ndarray
        Diffused data in the VST space, shape (n_cells, n_genes).
    """
    # data_nu is the normalised (row‑stochastic) data matrix used by MAGIC.
    if solver == "approximate":
        data = graph.data_nu    # already a dense array (n_cells, n_genes)
    else:
        # exact mode – not used in the competition but kept for completeness.
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imputed = scprep.utils.toarray(data)

    diff_op = graph.diff_op          # sparse stochastic matrix (n_cells, n_cells)

    # perform `t` diffusion steps.  Using sparse‑matrix × dense‑matrix multiplication
    # is both fast and memory‑efficient.
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # When the approximate solver is used we must map back to the original
    # (pre‑normalisation) space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    return data_imputed


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    blend_alpha: float = 0.0,
    solver: str = "approximate",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see documentation
        Parameters forwarded to the underlying diffusion graph.
    verbose : bool, default ``False``
        If true, prints a few diagnostic messages.
    blend_alpha : float in [0, 1], default ``0.0``
        Linear blend factor between the raw matrix and the denoised estimate.
        ``0.0`` returns the pure MAGIC output; ``0.1`` returns
        ``0.9·raw + 0.1·denoise``.
    solver : {"approximate", "exact"}, default ``"approximate"``
        Which data representation to use (the approximate variant is the
        original MAGIC implementation and is fast).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix that can be fed directly into the
        evaluation functions supplied by the competition.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Standardise input
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # dense float64 matrix
    if verbose:
        print("[magic_denoise] Input shape:", X.shape, "– sum:", X.sum())

    # Keep a copy of the original counts for optional blending later.
    X_raw = X.copy()

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    Y = _anscombe_transform(X)               # shape (cells, genes)
    if verbose:
        print("[magic_denoise] after Anscombe – min/mean/max:",
              Y.min(), Y.mean(), Y.max())

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation (row‑stochastic)
    # ------------------------------------------------------------------
    # `rescale=1` forces each row to sum to 1.
    Y_norm, libsize = scprep.normalize.library_size_normalize(
        Y, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] library size normalised – first row sum:",
              Y_norm[0].sum())

    # ------------------------------------------------------------------
    # 4️⃣  Build diffusion graph
    # ------------------------------------------------------------------
    graph = _build_graph(
        data_norm=Y_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if verbose:
        print("[magic_denoise] graph built – n_cells:",
              graph.n_vertices, "n_pca:", graph.n_components)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (t steps) and map back to the VST space
    # ------------------------------------------------------------------
    Y_imputed = _diffuse(graph, t=t, solver=solver)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Anscombe → estimate of raw counts (still float)
    # ------------------------------------------------------------------
    X_est = _inverse_anscombe_transform(Y_imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Optional linear blend with the raw matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        if not (0.0 <= blend_alpha <= 1.0):
            raise ValueError("blend_alpha must be in [0, 1]")
        X_est = (1.0 - blend_alpha) * X_raw + blend_alpha * X_est
        if verbose:
            print("[magic_denoise] applied blending, alpha =", blend_alpha)

    # ------------------------------------------------------------------
    # 8️⃣  Return denoised matrix (float, same shape as input)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] final denoised matrix – min/mean/max:",
              X_est.min(), X_est.mean(), X_est.max())
        print("[magic_denoise] total sum:", X_est.sum())
    return X_est
