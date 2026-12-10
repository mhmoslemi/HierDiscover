# ----------------------------------------------------------------------
# Imports (all allowed)
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics  # only needed for optional verbose checks
import warnings

# ----------------------------------------------------------------------
# Helper functions – keep them at module level
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance–stabilising (Anscombe) transform for Poisson data:
        y = sqrt(x + offset)
    offset is typically 0.5 (the classical Anscombe constant).
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST – y² − offset, clipped at zero.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise (gene‑wise) scaling that moves the column sums of
    ``imputed`` towards those of ``original``.
    ``shrink`` ∈ [0, 1] interpolates between “do nothing’’ (0) and “full
    correction’’ (1).  ``max_factor`` caps extreme corrections.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _ensure_knn(knn: int, n_cells: int) -> int:
    """Make sure knn is a sensible value for the data size."""
    if knn >= n_cells:
        # need at least 2 neighbours, but cannot exceed n_cells‑1
        return max(2, n_cells - 1)
    return knn


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 0.5,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 3.0,
    blend: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).

    offset : float, default 0.5
        Offset used in the variance‑stabilising √ transform.

    min_nonzero : float, default 0.5
        All entries smaller than this value are set to zero after the final
        library‑size back‑scaling (helps Poisson loss).

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gentle column‑wise shrinkage that keeps gene‑wise totals close to
        the raw data.  Disabled by default because it tends to increase MSE.

    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix mixed back into the final result.
        A small blending can guard against over‑smoothing but usually harms MSE.

    verbose : bool, default False
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic sanity checks & conversion to dense float64
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # sanity for knn
    knn = _ensure_knn(knn, n_cells)
    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix for optional blending later
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes (float)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST) + row‑normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to have unit sum – this is the “library size” for the VST
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (usually disabled)
    # ------------------------------------------------------------------
    if gene_scale:
        # Standard deviation on the normalised VST matrix
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        # Inverse‑std scaling – clamp extreme values
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the internal representation according to the requested solver
    if solver == "approximate":
        # low‑rank Nyström representation – cheap and fast
        data = graph.data_nu
    else:
        # exact dense or sparse matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op               # (cells, cells) – sparse
    data_imputed = scprep.utils.toarray(data)  # dense mat‑vec for speed

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling (if it was applied)
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1, keepdims=True)          # current totals per cell
    eps = 1e-12
    scale_factors = raw_libsize[:, None] / (cell_sums + eps)  # bring back original totals
    X_imputed = X_imputed * scale_factors

    # ------------------------------------------------------------------
    # 9️⃣  Optional mild gene‑wise shrinkage (prevents blow‑up of column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional verbose diagnostics
    # ------------------------------------------------------------------
    if verbose:
        # Compute a *quick* MSE against the raw data (not the official metric)
        # just to give a sanity check; ignore any potential NaNs.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            quick_mse = sklearn.metrics.mean_squared_error(
                X_raw.ravel(), X_imputed.ravel()
            )
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={total_counts:.2f} | min={X_imputed.min():.3f} "
            f"| max={X_imputed.max():.3f} | quick_MSE={quick_mse:.5f}"
        )

    return X_imputed
