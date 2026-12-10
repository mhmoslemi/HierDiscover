# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the reverse‑normalisation order (VST → library‑size normalise →
graph diffusion → inverse VST → rescale) and adds multi‑scale diffusion,
raw‑count blending, a stricter zero‑threshold and mild gene‑wise shrinkage.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc  # only for the anonymous namespace; not used directly


# ----------------------------------------------------------------------
# Helper functions (all top‑level – required by the execution rules)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, method: str = "sqrt", offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising transform.

    Parameters
    ----------
    counts : np.ndarray, shape (cells, genes)
        Raw integer counts.
    method : {"sqrt", "log1p", "arcsinh"}
        Transformation to apply.
    offset : float, default 0.5
        Small constant added before transformation (helps with zeros).

    Returns
    -------
    transformed : np.ndarray
    """
    if method == "sqrt":
        return np.sqrt(counts + offset)
    elif method == "log1p":
        return np.log1p(counts + offset)
    elif method == "arcsinh":
        return np.arcsinh(counts + offset)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


def _vst_inverse(transformed: np.ndarray, method: str = "sqrt", offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the variance‑stabilising transform used in `_vst_transform`.

    Returns non‑negative values (negative results are clipped to zero).
    """
    if method == "sqrt":
        inv = np.square(transformed) - offset
    elif method == "log1p":
        inv = np.exp(transformed) - 1 - offset
    elif method == "arcsinh":
        inv = np.sinh(transformed) - offset
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Original and imputed count matrices.
    shrink : float in [0, 1]
        Strength of the shrinkage (0 = no shrinkage, 1 = full correction).
    max_factor : float
        Upper bound for the scaling factor applied to a gene.

    Returns
    -------
    scaled : np.ndarray
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)    # linear interpolation towards 1

    return imputed * factor


def _diffuse_once(
    X_norm: np.ndarray,
    *,
    knn: int,
    t: int,
    n_pca: int,
    solver: str,
    decay: float,
    knn_max: int | None,
    random_state,
    n_jobs: int,
) -> np.ndarray:
    """
    Build a graph on the normalised data, run diffusion for `t` steps and
    return the imputed matrix in gene space.
    """
    # ---- graph construction -------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ---- pick representation ------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # Nyström low‑rank representation
    else:
        # exact dense or sparse representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ---- diffusion ---------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse
    data_imputed = scprep.utils.toarray(data)   # start in representation space

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ---- map back to gene space (only needed for Nyström) ---------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    return data_imputed


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST options
    vst_method: str = "sqrt",    # {"sqrt","log1p","arcsinh"}
    offset: float = 0.5,
    # post‑diffusion tweaks
    blend: float = 0.10,          # fraction of raw counts mixed back in
    min_nonzero: float = 1.0,     # values < this are forced to zero
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.4,
    max_gene_scale_factor: float = 5.0,
    # multi‑scale diffusion flag
    multiscale: bool = True,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced, multi‑scale MAGIC
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        :class:`graphtools.Graph`.
    vst_method : {"sqrt","log1p","arcsinh"}, default "sqrt"
        Variance‑stabilising transform applied before graph construction.
    offset : float, default 0.5
        Small constant added to counts before the VST.
    blend : float in [0, 1], default 0.10
        Fraction of the original counts that are added back after imputation.
    min_nonzero : float, default 1.0
        Values smaller than this are set to exactly zero (helps Poisson loss).
    gene_scale : bool, default True
        Apply gentle column‑wise shrinkage toward the original library.
    gene_scale_lambda : float, default 0.4
        Shrinkage strength (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the column scaling factor.
    multiscale : bool, default True
        If True, perform diffusion on two neighbourhood sizes
        (knn//2 and min(2*knn, n_cells‑1)) and average the results.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float‑valued) count matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw matrix for later blending
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)                     # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, method=vst_method, offset=offset)

    # Normalise each cell to sum = 1 – this is the space in which the
    # neighbourhood graph is built.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shapes (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Diffusion (single‑scale or multi‑scale)
    # ------------------------------------------------------------------
    if multiscale:
        # Choose sensible small / large neighbourhoods, never larger than
        # the number of cells.
        knn_small = max(5, min(knn // 2, n_cells - 1))
        knn_large = min(max(knn * 2, knn + 5), n_cells - 1)

        # First diffusion at a finer scale
        imputed_small = _diffuse_once(
            X_norm,
            knn=knn_small,
            t=t,
            n_pca=n_pca,
            solver=solver,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        # Second diffusion at a coarser scale
        imputed_large = _diffuse_once(
            X_norm,
            knn=knn_large,
            t=t,
            n_pca=n_pca,
            solver=solver,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        # Average the two imputed matrices – this simple ensemble usually
        # reduces variance without increasing bias too much.
        data_imputed = (imputed_small + imputed_large) / 2.0
    else:
        data_imputed = _diffuse_once(
            X_norm,
            knn=knn,
            t=t,
            n_pca=n_pca,
            solver=solver,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    # ------------------------------------------------------------------
    # 4️⃣  Inverse VST + restore original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, method=vst_method, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This keeps the overall count distribution realistic (crucial for Poisson).
    # Avoid division by zero in case a cell had zero sum after VST.
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 5️⃣  Gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 6️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 7️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical noise can still produce tiny negatives.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}, "
            f"blend={blend}, thresh={min_nonzero}"
        )

    return X_imputed
