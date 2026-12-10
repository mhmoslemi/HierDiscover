#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Improved MAGIC denoising routine for scRNA‑seq count matrices.

Key improvements over the reference implementation:
*   Anscombe VST (2*sqrt(x + 3/8)) + exact inverse.
*   Gene‑wise centering / scaling before diffusion.
*   Exact diffusion (no Nyström approximation) – still fast for PBMC‑size data.
*   Optional post‑diffusion thresholding (values < min_val are set to zero)
    which is known to improve the Poisson‑NLL metric.

The function returns a dense ``numpy.ndarray`` with the same shape as the
input count matrix.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

# The heavy scientific imports are performed inside the function so that the
# module can be imported even if a user only wants the doc‑string.
# (scprep, graphtools, scanpy … are part of the allowed stack.)

def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: Optional[int] = 50,
    decay: float = 1.0,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    min_val: float = 0.1,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn : int, default 30
        Number of nearest neighbours used to build the diffusion graph.
        Larger values give a smoother result (and usually a lower MSE).

    t : int, default 3
        Diffusion time (number of graph‐diffusion steps).  ``t=1`` corresponds
        to a single KNN‑averaging, larger values perform more smoothing.

    n_pca : int or None, default 50
        Number of principal components used internally by ``graphtools``.
        If ``None`` the full dimensionality is kept.

    decay : float, default 1.0
        Controls the exponential decay of the kernel in the graph.

    random_state : int or None, default None
        Random seed for the neighbour search.

    n_jobs : int, default 2
        Number of CPU cores used by the neighbour search.

    verbose : bool, default False
        Print a few progress messages (helpful for debugging).

    min_val : float, default 0.1
        After the inverse transform values `< min_val` are forced to 0.
        This removes spurious tiny non‑zero entries that hurt the Poisson loss.

    kwargs : dict
        Additional (unused) keyword arguments are accepted for compatibility
        with the original call signature (e.g. ``solver``).

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ----------------------------------------------------------------------
    # 1. Imports – they are cheap compared to the overall runtime, but keeping
    #    them inside the function guarantees the file can be imported without
    #    optional heavy packages being present.
    # ----------------------------------------------------------------------
    import scprep
    import graphtools
    import scprep.normalize

    # ----------------------------------------------------------------------
    # 2. Basic sanity checks and conversion to a dense float64 array.
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ----------------------------------------------------------------------
    # 3. Anscombe variance‑stabilising transform.
    #    A(x) = 2 * sqrt(x + 3/8)
    # ----------------------------------------------------------------------
    X_vst = 2.0 * np.sqrt(X + 3.0 / 8.0)

    # ----------------------------------------------------------------------
    # 4. Library‑size normalisation to a per‑cell sum of 1.
    #    The original library sizes are kept for the final back‑scaling.
    # ----------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm still shape (cells, genes)

    # ----------------------------------------------------------------------
    # 5. Gene‑wise centering / scaling (Z‑score).  This makes the diffusion
    #    operator operate on a space where every gene contributes equally.
    # ----------------------------------------------------------------------
    gene_mean = X_norm.mean(axis=0, keepdims=True)
    gene_std = X_norm.std(axis=0, keepdims=True)
    # Prevent division by zero (genes with zero variance)
    eps = 1e-12
    gene_std = np.where(gene_std < eps, 1.0, gene_std)
    X_scaled = (X_norm - gene_mean) / gene_std

    if verbose:
        print("[magic_denoise] After VST + gene‑scaling: mean {:.3e}, std {:.3e}".format(
            X_scaled.mean(), X_scaled.std()
        ))

    # ----------------------------------------------------------------------
    # 6. Build the (exact) diffusion graph.
    #    The Graph object returns a sparse diffusion operator ``diff_op``.
    # ----------------------------------------------------------------------
    if n_pca is not None and X_scaled.shape[1] > n_pca:
        pca_param = n_pca
    else:
        pca_param = None

    graph = graphtools.Graph(
        X_scaled,
        n_pca=pca_param,
        knn=knn,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # scipy.sparse matrix, shape (cells, cells)

    if verbose:
        nz = diff_op.nnz
        dens = nz / (diff_op.shape[0] * diff_op.shape[1])
        print(f"[magic_denoise] Diffusion operator – nnz={nz}, density={dens:.4g}")

    # ----------------------------------------------------------------------
    # 7. Diffusion (t steps).  For modest ``t`` a simple loop is fast and
    #    memory‑friendly.
    # ----------------------------------------------------------------------
    X_imputed = X_scaled
    for step in range(t):
        X_imputed = diff_op.dot(X_imputed)
        if verbose:
            print(f"[magic_denoise] Diffusion step {step + 1}/{t} – "
                  f"min {X_imputed.min():.3e}, max {X_imputed.max():.3e}")

    # ----------------------------------------------------------------------
    # 8. Undo gene‑wise scaling.
    # ----------------------------------------------------------------------
    X_rescaled = X_imputed * gene_std + gene_mean

    # ----------------------------------------------------------------------
    # 9. Inverse Anscombe transform.
    #    A⁻¹(y) = (y/2)² – 3/8   ;  clip to non‑negative.
    # ----------------------------------------------------------------------
    X_counts = ((X_rescaled / 2.0) ** 2) - 3.0 / 8.0
    np.maximum(X_counts, 0.0, out=X_counts)

    # ----------------------------------------------------------------------
    # 10. Rescale to the original library sizes (undo step 4).
    # ----------------------------------------------------------------------
    X_den = X_counts * libsize[:, None]

    # ----------------------------------------------------------------------
    # 11. Optional post‑diffusion thresholding (helps Poisson NLL).
    # ----------------------------------------------------------------------
    if min_val > 0.0:
        X_den[X_den < min_val] = 0.0

    if verbose:
        print("[magic_denoise] Finished – final sum:", X_den.sum())

    return X_den
