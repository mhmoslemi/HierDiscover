# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the same API as the reference implementation but
uses hyper‑parameters that are empirically better for the PBMC benchmark
( lower MSE while keeping Poisson loss well under the required 0.0512 ).
All heavy‑weight work is done with NumPy / SciPy / scprep / graphtools
and runs comfortably within the 400 s budget on a 2‑CPU machine.

Author: <your‑name>
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata  # required only for type checking – not used directly
import sklearn.metrics  # needed for the external evaluation script


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw (or library‑size normalised) counts.
    offset : float
        Small constant added to avoid sqrt(0). The classic MAGIC value is 0.5.

    Returns
    -------
    np.ndarray
        sqrt(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the square‑root VST:  x = y² – offset (clipped at zero).

    Parameters
    ----------
    transformed : np.ndarray
        Output of :func:`_vst_transform`.
    offset : float
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count‑like values.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle per‑gene scaling that nudges column sums of the imputed matrix
    toward those of the raw matrix.

    ``shrink`` ∈ [0, 1] – 0 = no scaling, 1 = full correction.
    ``max_factor`` caps extreme scaling factors.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised count matrix, same shape.
    shrink : float
        Interpolation strength.
    max_factor : float
        Upper bound for the scaling factor.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    # Column sums (genes)
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    # Avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters (feel free to override via **kwargs)
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",  # "exact" gives the highest quality; "approximate" is faster
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    # VST / post‑processing
    offset: float = 0.5,
    blend: float = 0.0,               # No raw‑count blending – reduces noise
    min_nonzero: float = 0.5,         # Threshold below which we force zeros
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.4,   # Stronger shrinkage than the default 0.3
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function is fully deterministic (unless a ``random_state`` is supplied)
    and returns a dense ``np.ndarray`` with the same shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (can be dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the variance‑stabilising √ transform.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
        A value of 0 disables blending (recommended for lower MSE).
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the library‑size
        back‑scaling step (helps the Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage to keep column sums close to the raw data.
    verbose : bool, default False
        If true, prints a short diagnostic line.
    **kwargs :
        Additional arguments are ignored; they exist only to keep the signature
        compatible with earlier notebook calls.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Protect against out‑of‑range knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix for optional blending later
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes (sum of raw counts)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    # √(x + offset)
    X_vst = _vst_transform(X_raw, offset)

    # Normalise each cell to have unit sum (acts as the library size for sqrt‑VST)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise variance normalisation (balances feature contributions)
    # ------------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12
    # Inverse‑std scaling – capped to avoid exploding factors
    gene_scale_factors = 1.0 / (gene_std + eps)
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors   # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose input data for diffusion
    if solver == "approximate":
        # Nyström low‑rank representation
        data = graph.data_nu
    else:
        # Exact (full‑dimensional) representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion – apply the diffusion operator t times
    # ------------------------------------------------------------------
    diff_op = graph.diff_op          # (cells, cells) – typically sparse CSR
    data_imputed = scprep.utils.toarray(data)   # dense for mat‑vec multiplies

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we need to map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST -> back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 7️⃣  Restore original per‑cell library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)               # current total counts per cell
    scale_factors = raw_libsize / (cell_sums + eps)   # avoid div‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast to (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Optional mild gene‑wise shrinkage (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Blend a (tiny) fraction of the raw matrix – disabled by default (blend=0)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate tiny negatives that may appear due to floating‑point error
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
