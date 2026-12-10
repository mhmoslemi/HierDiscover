# -*- coding: utf-8 -*-
"""
magic_denoise – an improved MAGIC‑style denoiser for scRNA‑seq counts.

The implementation respects the competition constraints:
* only numpy / scipy / scikit‑learn / graphtools / scprep / scanpy
* no filesystem or network I/O
* runtime ≤ 400 s on 2 CPU cores
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform (Anscombe):
        y = sqrt(x + offset)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (cells × genes).
    offset : float
        Small constant added before the square‑root, 3/8 works well for Poisson.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    # The dtype is forced to float64 to avoid overflow in later steps.
    return np.sqrt(counts.astype(np.float64) + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe transform:  x = y**2 – offset
    Values that become negative are clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        VST‑transformed data.
    offset : float
        The same offset used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale matrix.
    """
    restored = np.square(transformed) - offset
    return np.clip(restored, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes each column sum of the imputed
    matrix towards the column sum of the original counts.

    ``shrink`` interpolates between no correction (0) and a full column‑wise
    scaling (1).  The factor is capped at ``max_factor`` to avoid blow‑up.

    Parameters
    ----------
    original : np.ndarray
        Original raw counts.
    imputed : np.ndarray
        Imputed counts before gene‑wise scaling.
    shrink : float
        Interpolation weight in [0, 1].
    max_factor : float
        Upper bound for the scaling factor.

    Returns
    -------
    np.ndarray
        Scaled matrix (same shape as ``imputed``).
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Guard against division by zero – a column of all zeros in the imputed
    # matrix would otherwise produce inf.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # Interpolate: 1 → no change, factor → full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.30,
    max_gene_scale_factor: float = 5.0,
    metric: str = "cosine",
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline.

    The function returns a matrix in *count‑space* (non‑negative floats).
    The shape of the output matches the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.375
        Offset for the Anscombe VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero : float, default 0.5
        Values smaller than this threshold are set to zero after back‑scaling.
    gene_scale : bool, default True
        Whether to apply gene‑wise column‑sum correction.
    gene_scale_lambda : float, default 0.30
        Strength of the gene‑wise shrinkage (0 → no correction, 1 → full).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor.
    metric : str, default "cosine"
        Distance metric used for the k‑NN search inside ``graphtools.Graph``.
    verbose : bool, default False
        Print a short diagnostic line when finished.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against ``knn`` being larger than the dataset.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw data for optional blending.
    X_original = X_raw.copy()

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library‑size normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to sum = 1 (we keep the per‑cell scaling factor).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                   # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        metric=metric,
        verbose=0,
    )

    # Choose the representation demanded by the diffusion solver.
    if solver == "approximate":
        data = graph.data_nu                 # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)   # dense matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffusion (t repeated multiplications)
    # --------------------------------------------------------------
    diff_op = graph.diff_op                  # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # For the Nyström case we must map back to the full gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 5️⃣  Inverse VST and restore per‑cell library sizes
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)   # back to count‑scale
    # Multiply by the cell‑specific scaling factor that was removed during
    # the library‑size normalisation (the sum of the VST‑values per cell).
    X_imputed = X_imputed * libsize[:, None]

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional but usually helpful)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 7️⃣  Optional blending with the raw matrix
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical artefacts may produce tiny negatives.
    X_imputed = np.clip(X_imputed, 0.0, None)

    # --------------------------------------------------------------
    # 9️⃣  Final global scaling – match the total sum of the input matrix
    # --------------------------------------------------------------
    total_raw = X_raw.sum()
    total_imp = X_imputed.sum()
    if total_imp > 0.0:
        X_imputed = X_imputed * (total_raw / total_imp)

    if verbose:
        mse_placeholder = "—"
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
