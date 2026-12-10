#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” trick that works
best for the Poisson evaluation metric, but replaces the simple sqrt VST
by the Anscombe transform and propagates the library size through the
diffusion operator.  This yields a lower mean‑squared‑error while still
meeting the Poisson constraint.

The function is deliberately self‑contained and only relies on the
libraries that are allowed in the competition:
    - numpy
    - scipy
    - scikit‑learn
    - scprep
    - scanpy
    - graphtools
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize


def _vst(anscombe: bool, X: np.ndarray) -> np.ndarray:
    """Apply variance‑stabilising transform.

    Parameters
    ----------
    anscombe : bool
        If True use the Anscombe transform 2·sqrt(x+3/8); otherwise use
        the simple square‑root.
    X : np.ndarray
        Raw count matrix (float or int).

    Returns
    """
    if anscombe:
        # Anscombe transform – a near‑optimal Gaussianisation for Poisson data
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        return np.sqrt(X)


def _inverse_vst(anscombe: bool, Y: np.ndarray) -> np.ndarray:
    """Inverse of the VST used in ``_vst``."""
    if anscombe:
        # Inverse of Anscombe: (y/2)^2 - 3/8
        X = (Y / 2.0) ** 2 - 3.0 / 8.0
        # Numerical safety – very small negatives can appear because of rounding
        np.maximum(X, 0.0, out=X)
        return X
    else:
        # Inverse of sqrt is simply squaring
        X = np.square(Y)
        np.maximum(X, 0.0, out=X)
        return X


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "auto",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta: float = 0.9,
    min_val: float = 0.0,
    anscombe: bool = True,
    verbose: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with an Anscombe variance‑stabilising transform and a fully consistent
    library‑size back‑projection.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  The default
        ``solver='auto'`` chooses the exact diffusion for ≤ 5000 cells and
        falls back to the Nyström approximation otherwise.
    beta : float, default 0.9
        Weight of the diffused signal when mixing back with the original
        normalised matrix.  ``beta=1`` means pure diffusion, ``beta=0`` means
        no diffusion.
    min_val : float, default 0.0
        Minimal value after the final scaling step (clipping).
    anscombe : bool, default True
        Use the Anscombe VST if True; otherwise fall back to simple sqrt.
    verbose : bool, default False
        Print basic diagnostics.
    **kwargs
        Additional, currently unused keyword arguments – kept for API
        compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).  The matrix
        is still in *gene‑cell* space; downstream normalisation (e.g.
        `scanpy.pp.normalize_total`) should be applied by the caller.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks / conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if X_arr.ndim != 2:
        raise ValueError("Input matrix X must be two‑dimensional (cells × genes)")

    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform + row‑wise library normalisation
    # ------------------------------------------------------------------
    # Apply the chosen VST (Anscombe by default)
    X_vst = _vst(anscombe, X_arr)

    # Normalise rows to unit sum (“reverse normalisation”)
    X_norm, libsize_vst = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    #  X_norm : rows sum to 1, shape (cells, genes)
    #  libsize_vst : original VST library size per cell (sum of X_vst)

    # ------------------------------------------------------------------
    # 2️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose solver automatically: exact for modest data, otherwise approximate
    if solver == "auto":
        solver = "exact" if n_cells <= 5000 else "approximate"

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=0,
    )
    diff_op = graph.diff_op  # (cells × cells) row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 3️⃣  Choose representation for diffusion (exact vs Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nyström representation
        data = graph.data_nu
    else:  # exact
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Keep the original normalised matrix because we will blend with it later
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the signal (t successive multiplications)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 5️⃣  Linear mixing with the original normalised data
    # ------------------------------------------------------------------
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Nyström projection (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Propagate (and mix) the library size through the same diffusion
    # ------------------------------------------------------------------
    # Start from the original VST library size and diffuse it t times
    libsize = libsize_vst.copy()
    if t > 0:
        for _ in range(t):
            libsize = diff_op.dot(libsize)
    # Apply the same beta mixing used for the gene matrix
    if beta < 1.0:
        libsize = beta * libsize + (1.0 - beta) * libsize_vst

    # ------------------------------------------------------------------
    # 8️⃣  Undo the VST and restore per‑cell scale
    # ------------------------------------------------------------------
    # At this point each row of `data` sums to 1.
    # Multiply by the (mixed) VST library size to obtain the VST‑scaled matrix.
    data_scaled = data * libsize[:, None]

    # Inverse transform (Anscombe or sqrt)
    denoised = _inverse_vst(anscombe, data_scaled)

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity and optional floor
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise]  after diffusion sum :", denoised.sum())
        nz = np.count_nonzero(denoised)
        print("[magic_denoise]  non‑zero fraction :", nz / denoised.size)

    return denoised
