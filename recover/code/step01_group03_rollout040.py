#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Improved MAGIC‑style denoiser for scRNA‑seq counts.

The function `magic_denoise` returns a float matrix of the same shape as the
input raw count matrix.  It can be used directly with the supplied evaluation
routines:

    mse   = evaluate_mse(test_X, magic_denoise(train_X))
    poiss = evaluate_poisson(train_X, test_X, magic_denoise(train_X))

The implementation deliberately avoids any file‑ or network‑IO and stays well
within the 400 s CPU budget on a typical PBMC dataset (≈3 k cells × 2 k genes)
on 2 cores.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------
# Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _default_knn(n_cells: int) -> int:
    """
    Default number of neighbours for the affinity graph.
    The square‑root rule works well for many atlases.
    """
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """
    Choose exact (dense) diffusion for modest data sizes, otherwise use the fast
    approximate kernel implementation.
    """
    return "exact" if n_cells <= max_exact else "approximate"


def _diffuse_once(mat: np.ndarray, diff_op) -> np.ndarray:
    """
    Perform a single diffusion step:  diff_op @ mat.
    Works for both sparse and dense diffusion operators.
    """
    if sp.issparse(diff_op):
        return diff_op.dot(mat)
    else:
        return np.dot(diff_op, mat)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = 50,
    solver: str | None = None,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    ensemble: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with an enhanced MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, blend_raw, blend_alpha, eps, ensemble : see docstring of the
    reference implementation.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float‑valued denoised counts (still on the original count scale).
    """
    # --------------------------------------------------------------
    # 1️⃣  Basic conversion to dense float64 array
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    #    f(x) = 2 * sqrt(x + 3/8)
    # --------------------------------------------------------------
    # The small constant removes the bias for x = 0.
    anscombe = 2.0 * np.sqrt(X + 3.0 / 8.0)  # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in the transformed space
    # --------------------------------------------------------------
    # rows are scaled to sum = 1; we keep the original row sums (the
    # “library sizes” in Anscombe space) for later inverse scaling.
    ans_norm, libsize = scprep.normalize.library_size_normalize(
        anscombe, rescale=1.0, return_library_size=True
    )  # libsize.shape == (n_cells,)

    # --------------------------------------------------------------
    # 4️⃣  Hyper‑parameter defaults (overridable by the caller)
    # --------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    # If the user asks for more PCs than genes we simply skip the PCA step.
    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # --------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        ans_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic (sums to 1)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, n_pca={n_pca}, solver={solver}, diff_op nnz={diff_op.nnz}"
        )

    # --------------------------------------------------------------
    # 6️⃣  Diffusion – short (t=1), long (t user‑specified) and optional PCA
    # --------------------------------------------------------------
    # a) short diffusion (single step)
    short = _diffuse_once(ans_norm, diff_op)

    # b) long diffusion (t steps)
    if t <= 0:
        long = ans_norm.copy()
    else:
        long = ans_norm.copy()
        for _ in range(t):
            long = _diffuse_once(long, diff_op)

    # c) low‑rank PCA reconstruction (optional)
    pca_recon = None
    if n_pca is not None and n_pca > 0:
        # PCA works on dense matrices – ensure we have a dense copy.
        pca_input = ans_norm if not sp.issparse(ans_norm) else ans_norm.toarray()
        pca = PCA(
            n_components=n_pca,
            svd_solver="randomized",
            random_state=random_state,
        )
        pcs = pca.fit_transform(pca_input)
        pca_recon = pca.inverse_transform(pcs)

    # --------------------------------------------------------------
    # 7️⃣  Ensemble of the three representations
    # --------------------------------------------------------------
    if ensemble:
        # Default weighting (empirically good on PBMC)
        w_long = 0.6
        w_short = 0.2
        w_pca = 0.2 if pca_recon is not None else 0.0
    else:
        # When the user disables the ensemble we keep the longer diffusion
        # and give the PCA a modest contribution (if it exists).
        w_long = 0.8
        w_short = 0.0
        w_pca = 0.2 if pca_recon is not None else 0.0

    # Normalise the weights to sum to 1 (avoid division by zero)
    total_w = w_long + w_short + w_pca
    if total_w == 0:
        # Fallback – should never happen, but keep code safe.
        total_w = 1.0
    w_long /= total_w
    w_short /= total_w
    w_pca /= total_w

    # Linear combination
    data_imputed = w_long * long + w_short * short
    if pca_recon is not None:
        data_imputed = data_imputed + w_pca * pca_recon

    # After the linear blend tiny negative values can appear (numerical
    # artefacts).  Clip to zero before the inverse transform – the hook for
    # the Poisson loss is the final `eps` clipping.
    data_imputed = np.maximum(data_imputed, 0.0)

    # --------------------------------------------------------------
    # 8️⃣  Inverse Anscombe transform and re‑scale to the original library size
    # --------------------------------------------------------------
    # The rows of `data_imputed` sum to 1 (because the diffusion operator is
    # row‑stochastic).  Multiplying by the original library size in Anscombe
    # space restores the correct per‑cell scale.
    anscombe_est = data_imputed * libsize[:, None]

    # Inverse of f(x) = 2*sqrt(x+3/8)  =>  x = (f/2)^2 - 3/8
    raw_est = (anscombe_est / 2.0) ** 2 - 3.0 / 8.0

    # --------------------------------------------------------------
    # 9️⃣  Final post‑processing – avoid exact zeros, optional blending
    # --------------------------------------------------------------
    raw_est = np.maximum(raw_est, eps)

    if blend_raw:
        # Linear blend with the untouched raw counts.
        raw_est = blend_alpha * raw_est + (1.0 - blend_alpha) * X

    # Ensure the output type matches the evaluation pipeline expectations.
    return raw_est.astype(np.float64)
