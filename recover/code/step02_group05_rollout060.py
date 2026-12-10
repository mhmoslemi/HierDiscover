"""
Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

The function follows the “reverse normalisation” principle:
    1. Apply a variance‑stabilising √‑transform.
    2. Row‑normalise to unit library size.
    3. (Optional) select highly‑variable genes and standardise each gene
       (inverse standard deviation) – this is used only for graph construction.
    4. Build a k‑NN affinity graph with Graphtools.
    5. Diffuse the *full* normalised matrix using the diffusion operator.
    6. Inverse the VST, rescale each cell back to its original library size,
       optionally apply a mild gene‑wise shrinkage, and finally threshold tiny
       values.

The implementation is fully self‑contained, uses only the allowed libraries,
and respects the 400 s runtime budget on a standard PBMC data set.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper functions – they are deliberately kept at module level (no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑VST: y² – offset (clipped at zero)."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _row_normalise(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Divide each row by its sum (unit‑library‑size normalisation)."""
    row_sum = matrix.sum(axis=1, keepdims=True)
    return matrix / np.maximum(row_sum, eps)


def _inverse_std_scaling(
    matrix: np.ndarray,
    eps: float = 1e-12,
    max_factor: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per‑gene inverse‑std scaling factors and return the scaled matrix.
    The factors are clipped to ``max_factor`` to avoid exploding weights.
    """
    gene_std = np.std(matrix, axis=0, ddof=1)
    scale_factors = 1.0 / (gene_std + eps)
    scale_factors = np.clip(scale_factors, 0, max_factor)
    return matrix * scale_factors, scale_factors


def _select_hvg(matrix: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """
    Return indices of the ``n_hvg`` most variable genes (based on variance
    of the supplied matrix).  If ``n_hvg`` is ``None`` or larger than the
    number of genes, all genes are returned.
    """
    n_genes = matrix.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    gene_var = np.var(matrix, axis=0)
    # ``np.argpartition`` is O(n) and returns unsorted top‑k indices.
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return top_idx.astype(int)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise shrinkage that pulls the column sums of ``imputed``
    toward those of ``original``.
    ``shrink`` ∈ [0, 1] interpolates between “no scaling’’ (1.0) and the full
    correction while ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero – if a column vanished we keep the factor = 1.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


# ----------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    n_hvg: int | None = 2000,
    offset: float = 0.5,
    decay: float = 0.5,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    min_nonzero: float = 0.5,
    blend: float = 0.0,
    gene_shrink: float = 0.0,
    max_gene_shrink_factor: float = 3.0,
    max_gene_std_factor: float = 10.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an optimised MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used for graph construction.
        ``None`` → use all genes.
    offset : float, default 0.5
        Offset for the √‑VST (√(x + offset)).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
        ``0`` means no raw‑count injection (best for MSE).
    min_nonzero : float, default 0.5
        After re‑scaling, values smaller than this are forced to zero – this
        improves the Poisson loss.
    gene_shrink : float, default 0.0
        If > 0, apply a mild gene‑wise shrinkage that pushes column sums of the
        imputed matrix toward those of the raw data.  ``0`` disables the step.
    max_gene_shrink_factor : float, default 3.0
        Upper bound for the shrinkage factor.
    max_gene_std_factor : float, default 10.0
        Upper bound for the inverse‑std scaling used to build the graph.
    verbose : bool, default False
        Print a short summary of the run.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """

    # ------------------------------------------------------------------
    # 1️⃣   Load and cast input
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # shape (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot exceed ``n_cells-1``
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    # ------------------------------------------------------------------
    # 2️⃣   Variance‑stabilising transform (√) + row normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)
    X_norm = _row_normalise(X_vst).astype(np.float32)    # unit‑library per cell

    # ------------------------------------------------------------------
    # 3️⃣   (Optional) highly‑variable‑gene selection for the graph
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg)

    X_graph = X_norm[:, hvg_idx]                         # subset used for graph only

    # ------------------------------------------------------------------
    # 4️⃣   Gene‑wise inverse‑std scaling (only for graph geometry)
    # ------------------------------------------------------------------
    X_graph_scaled, _gene_std_factors = _inverse_std_scaling(
        X_graph,
        max_factor=max_gene_std_factor,
    )

    # ------------------------------------------------------------------
    # 5️⃣   Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph_scaled,
        n_pca=n_pca if X_graph_scaled.shape[1] > n_pca else None,
        knn=knn,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6️⃣   Diffuse the *full* normalised matrix using the diffusion operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                               # sparse (cells × cells)

    # ``diff_op`` is already row‑stochastic, so each multiplication spreads
    # the signal one diffusion step.
    X_imputed_norm = X_norm.copy()
    for _ in range(t):
        X_imputed_norm = diff_op.dot(X_imputed_norm)

    # ------------------------------------------------------------------
    # 7️⃣   Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_norm, offset)

    # ------------------------------------------------------------------
    # 8️⃣   Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    raw_libsize = X_raw.sum(axis=1, keepdims=True)        # (cells, 1)
    cell_sums = X_imputed.sum(axis=1, keepdims=True)
    eps = 1e-12
    scale_factors = raw_libsize / np.maximum(cell_sums, eps)
    X_imputed = X_imputed * scale_factors

    # ------------------------------------------------------------------
    # 9️⃣   (Optional) mild gene‑wise shrinkage toward original column sums
    # ------------------------------------------------------------------
    if gene_shrink > 0.0:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink,
            max_factor=max_gene_shrink_factor,
        )

    # ------------------------------------------------------------------
    # 🔟   Optional tiny blend of the raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Enforce hard threshold on sub‑single‑molecule entries
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – clip any possible negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_hvg={len(hvg_idx)}, "
            f"min_nonzero={min_nonzero:.3f}"
        )

    return X_imputed
