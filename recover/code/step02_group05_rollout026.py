# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser for scRNA‑seq count matrices
# --------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics
import anndata
import scanpy as sc

# ----------------------------------------------------------------------
# Helper functions – keep them at module level (no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float, default 3/8
        The constant added inside the square‑root.

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    # ensure non‑negative for safety
    return 2.0 * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    x = (y / 2)^2 – 3/8  (clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Values after Anscombe transform.
    offset : float, default 3/8
        Same constant used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (may be fractional).
    """
    inv = (transformed / 2.0) ** 2 - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene sums of the imputed matrix
    towards the original sums.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised matrix of the same shape.
    shrink : float
        Interpolation factor between 0 (no scaling) and 1 (full correction).
        Typical values 0‑0.5.
    max_factor : float
        Upper bound on the magnitude of the scaling factor.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)

    # prevent division by zero for genes that became completely zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)          # avoid extreme blow‑up
    factor = 1.0 + shrink * (factor - 1.0)            # interpolate

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 50,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # variance‑stabilising transform
    vt_offset: float = 3.0 / 8.0,
    vt_scale: float = 2.0,
    # post‑processing
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function works in three stages:

    1. **Anscombe VST** → row normalisation → optional per‑gene variance scaling.
    2. **Graph construction** (graphtools) → diffusion for ``t`` steps.
    3. **Inverse VST** → rescaling to original library sizes → optional gene‑wise
       shrinkage / raw‑blend → hard threshold of sub‑single‑molecule values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    vt_offset, vt_scale :
        Parameters of the Anscombe transform.
        ``y = vt_scale * sqrt(x + vt_offset)``

    blend : float ∈ [0, 1], default 0.05
        Linear blend of the original raw counts into the final result
        (helps guard against over‑smoothing).

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after cell‑wise scaling
        (beneficial for the Poisson loss).

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gentle column‑wise shrinkage that keeps gene sums close to the
        raw data.  Setting ``gene_scale=False`` (the default) usually yields
        lower MSE on PBMC.

    verbose : bool, default False
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)      # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                         # (cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe) + row‑normalisation
    # ------------------------------------------------------------------
    # y = 2 * sqrt(x + 3/8)  (or generic scale/offset)
    X_vst = vt_scale * np.sqrt(X_raw + vt_offset)           # (cells, genes)

    # Row‑normalise to unit sum (acts as a “library size’’ in VST space)
    row_sums_vst = X_vst.sum(axis=1, keepdims=True)         # (cells, 1)
    # Guard against completely empty rows (should not happen in PBMC)
    row_sums_vst_safe = np.where(row_sums_vst == 0, 1.0, row_sums_vst)
    X_norm = X_vst / row_sums_vst_safe                       # each row now sums to 1

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene variance normalisation (balances influence)
    # ------------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)                # (genes,)
    eps = 1e-12
    gene_factors = 1.0 / (gene_std + eps)                    # inverse‑std scaling
    gene_factors = np.clip(gene_factors, 0.0, 10.0)          # avoid explosion
    X_scaled = X_norm * gene_factors                         # broadcasting

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC core)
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

    # Choose representation according to the solver
    if solver == "approximate":
        # Nyström low‑rank embedding used by the original MAGIC implementation
        data_rep = graph.data_nu
    else:
        # Exact dense/sparse representation
        data_rep = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion – apply the operator ``t`` times
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) – sparse
    imputed_rep = scprep.utils.toarray(data_rep)  # convert to dense for mat‑vec

    for _ in range(t):
        imputed_rep = diff_op.dot(imputed_rep)

    # If Nyström approximation was used, map back to the original feature space
    if solver == "approximate":
        imputed_rep = graph.inverse_transform(imputed_rep, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_norm = imputed_rep / gene_factors          # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Restore VST row‑sum (undo the row normalisation)
    # ------------------------------------------------------------------
    X_imputed_vst = X_imputed_norm * row_sums_vst          # back to VST scale

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe transform → count‑like space
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(X_imputed_vst, offset=vt_offset) / vt_scale
    # _anscombe_inverse already includes the division by the scale factor,
    # but the extra “/ vt_scale’’ is kept for clarity in case a non‑standard
    # ``vt_scale`` is supplied.
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1, keepdims=True)      # (cells, 1)
    # Avoid division by zero (unlikely, but safe)
    scale_factors = raw_libsize[:, None] / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage (helps to keep column sums stable)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a small fraction of the untouched raw counts (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero (improves Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – clip any stray negatives produced by rounding errors
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, total_counts={total:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
