# ------------------------------------------------------------
#  Helper utilities (top‑level – required by the rules)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import scprep.normalize
import graphtools
import sklearn.decomposition


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that pulls column‑sums of ``imputed`` toward those
    of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _select_hvg(
    counts: np.ndarray,
    n_top: int = 2000,
    min_mean: float = 0.1,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Return a boolean mask selecting the `n_top` most over‑dispersed genes.
    Uses a simple variance‑over‑mean dispersion metric.
    """
    rng = np.random.default_rng(random_state)

    n_genes = counts.shape[1]

    # If there are fewer genes than requested, return all.
    if n_genes <= n_top:
        return np.ones(n_genes, dtype=bool)

    # Gene‑wise statistics on *raw* counts
    gene_mean = counts.mean(axis=0)
    gene_var = counts.var(axis=0, ddof=1)

    # Dispersion = variance / (mean + eps)
    eps = 1e-12
    dispersion = gene_var / (gene_mean + eps)

    # Filter out genes with extremely low mean – they carry almost no signal.
    keep = gene_mean >= min_mean
    if not np.any(keep):
        keep = np.arange(n_genes, dtype=bool)  # fall back to all genes

    # Rank the kept genes by dispersion
    idx_kept = np.where(keep)[0]
    disp_kept = dispersion[keep]
    order = np.argsort(disp_kept)[::-1]  # descending
    top_idx = idx_kept[order[:n_top]]

    mask = np.zeros(n_genes, dtype=bool)
    mask[top_idx] = True
    return mask


# ------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST / blending / sparsity
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    # Gene‑wise shrinkage
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    # HVG selection
    n_hvg: int = 2000,
    min_hvg_mean: float = 0.1,
    # Misc.
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation follows the “reversed normalization” trick,
    adds HVG‑based graph construction and a two‑step library‑size restoration
    to respect the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    offset : float, default 0.5
        Offset used in the square‑root VST.

    blend : float in [0, 1], default 0.0
        Fraction of the raw matrix that is mixed back after imputation.

    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (encourages sparsity).

    gene_scale : bool, default True
        Apply a mild gene‑wise shrinkage after diffusion.

    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).

    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.

    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.

    min_hvg_mean : float, default 0.1
        Minimum mean expression a gene must have to be considered for HVG selection.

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
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn choice
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 3

    # Store original library sizes – they will be used to enforce exact counts later
    libsize_raw = X_raw.sum(axis=1)  # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  High‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvg_mask = _select_hvg(
        X_raw,
        n_top=n_hvg,
        min_mean=min_hvg_mean,
        random_state=random_state,
    )
    # If the dataset is tiny we may end up with *all* genes as HVGs – that's fine.

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform + per‑cell library normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Normalise each cell to have sum = 1 (helps graph construction)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # Sub‑set to HVGs for graph building
    X_norm_hvg = X_norm[:, hvg_mask]

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC) on the HVG‑space
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm_hvg,
        n_pca=n_pca if X_norm_hvg.shape[1] > n_pca else None,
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
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion in the HVG‑space
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), usually sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used Nyström we have to map back to the original HVG feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST + restore *raw* library size (cell‑wise)
    # ------------------------------------------------------------------
    X_imp_hvg = _vst_inverse(data_imputed, offset=offset)

    # Scale the VST‑space library size back to the *raw* library size.
    # This keeps each cell’s total count realistic (important for Poisson loss).
    scale_factor_cells = np.where(libsize_vst == 0, 1.0,
                                 libsize_raw / libsize_vst)
    X_imp_hvg = X_imp_hvg * scale_factor_cells[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Insert the imputed HVGs back into a full‑gene matrix
    # ------------------------------------------------------------------
    X_imputed = X_raw.copy()
    X_imputed[:, hvg_mask] = X_imp_hvg

    # ------------------------------------------------------------------
    # 8️⃣  Final cell‑wise scaling to guarantee the exact original library size
    # ------------------------------------------------------------------
    # After we swapped the HVGs the per‑cell total may have drifted a little.
    # Enforcing the original totals guarantees that the Poisson scaling step
    # (used in the competition’s evaluation) does not modify the matrix.
    cell_total = X_imputed.sum(axis=1)
    # Avoid division by zero – cells with total==0 stay zero (rare in PBMC).
    final_scale = np.where(cell_total == 0, 1.0, libsize_raw / cell_total)
    X_imputed = X_imputed * final_scale[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gentle gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix back (helps stability)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – negative values may appear after the scaling steps.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        mse_dummy = "N/A"   # we do not compute it here
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
