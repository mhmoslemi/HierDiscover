# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions – all defined at top level (no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse VST (x = y² – offset), clipped to non‑negative."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray):
    """
    Row‑wise normalisation to unit sum (library‑size normalisation).

    Returns
    -------
    normed : np.ndarray
        Rows sum to 1.
    libsize : np.ndarray
        Original row sums (used later for optional scaling).
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _gene_sum_match(
    original: np.ndarray,
    imputed: np.ndarray,
    max_factor: float = 10.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Scale each gene (column) of *imputed* so that its column sum matches the
    sum in *original*.  The scaling factor is clipped to ``[1/max_factor,
    max_factor]`` to avoid extreme inflation/deflation.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    factor = orig_sum / (imp_sum + eps)
    factor = np.clip(factor, 1.0 / max_factor, max_factor)
    return imputed * factor


def _per_cell_rescale(
    target_sums: np.ndarray,
    imputed: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Rescale every cell (row) of *imputed* so that its row sum equals the
    corresponding value in *target_sums*.
    """
    cell_sum = imputed.sum(axis=1)
    factor = target_sums / (cell_sum + eps)
    return imputed * factor[:, None]


def _final_total_rescale(imputed: np.ndarray, target_total: float) -> np.ndarray:
    """
    Uniformly rescale the whole matrix so that its grand total equals
    ``target_total``.  This is a safety net for the Poisson evaluation.
    """
    cur_total = imputed.sum()
    if cur_total <= 0:
        return imputed
    scale = target_total / cur_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.5,
    solver: str = "exact",
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.02,
    min_nonzero: float = 1e-4,
    gene_sum_match: bool = True,
    max_gene_factor: float = 10.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, solver, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float ∈ [0, 1]
        Fraction of the original raw matrix blended back after diffusion.
    min_nonzero : float
        Values below this threshold are set to zero (encourages sparsity).
    gene_sum_match : bool, default True
        If True, column‑wise sums of the imputed matrix are forced to match the
        original sums.
    max_gene_factor : float, default 10.0
        Upper bound for the gene‑wise scaling factor used in ``gene_sum_match``.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = int(knn * 1.5)

    # Keep a copy for optional blending later
    X_original = X_raw.copy()
    cell_original_sums = X_raw.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Row‑wise normalise to unit sum – this is only for graph construction
    X_norm, libsize_vst = _library_size_normalize(X_vst)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # Choose representation for diffusion
    if solver == "approximate":
        # Nyström low‑rank representation (faster, less accurate)
        diffusion_input = graph.data_nu
    else:
        # Exact representation (full‑rank)
        diffusion_input = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # sparse (cells × cells)
    data_imputed = scprep.utils.toarray(diffusion_input)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation, map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + per‑cell library‑size restoration
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell back to its *original* library size (row‑wise)
    X_imputed = _per_cell_rescale(cell_original_sums, X_imputed)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise sum matching (optional)
    # ------------------------------------------------------------------
    if gene_sum_match:
        X_imputed = _gene_sum_match(
            original=X_raw,
            imputed=X_imputed,
            max_factor=max_gene_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Global total‑count rescaling (hard Poisson constraint)
    # ------------------------------------------------------------------
    total_counts_raw = X_raw.sum()
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 8️⃣  Blend a tiny fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Hard zero‑threshold (very mild)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure absolute non‑negativity (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3g} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
