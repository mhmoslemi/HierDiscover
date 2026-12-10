# ---------------------------------------------------------------
#  Enhanced MAGIC denoising implementation
# ---------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse


def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Variance‑stabilising square‑root (Anscombe) transform:
    y = sqrt(x + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe VST:
    x = y**2 - offset
    Values below zero are clipped.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling_exp(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gene‑wise exponential shrinkage.

    For each gene g we compute a scaling factor
        f_g = (sum_orig_g / sum_imp_g) ** shrink
    clipped to ``max_factor``.  The factor pulls column sums of the imputed
    matrix toward the original sums in a multiplicative (exponential) way,
    which is smoother than the linear interpolation used previously.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    factor = (orig_sum / (imp_sum + eps)) ** shrink
    factor = np.clip(factor, 0, max_factor)
    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 2,
    n_pca: int | None = None,
    solver: str | None = None,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.02,
    min_nonzero: float = 0.4,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
        If ``knn``/``n_pca``/``solver`` are left as ``None`` they are
        automatically chosen based on the size of the data.
    offset : float, default 0.375
        Offset for the Anscombe VST (sqrt(x + offset)).
    blend : float in [0, 1], default 0.02
        Fraction of the raw matrix that is mixed back after imputation.
    min_nonzero : float, default 0.4
        Values smaller than this are set to zero – encourages sparsity.
    gene_scale : bool, default True
        Whether to apply gene‑wise exponential shrinkage.
    gene_scale_lambda : float, default 0.3
        Strength of the shrinkage (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ---------- Adaptive hyper‑parameters ---------------------------------
    if knn is None:
        # common heuristic: sqrt of cell number, at least 5 neighbours
        knn = max(5, int(np.sqrt(n_cells)))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if n_pca is None:
        # keep ≤ 50 PCs, never exceed number of genes
        n_pca = min(50, n_genes, max(10, int(np.log2(n_cells))))
    else:
        n_pca = min(n_pca, n_genes)

    if solver is None:
        # exact diffusion is cheap for <~2 k cells; otherwise use Nyström
        solver = "exact" if n_cells <= 2000 else "approximate"

    # Keep a copy of the original (un‑transformed) counts for optional blending
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell library normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # sqrt(x + offset)

    # Normalise each cell to unit sum (helps graph construction).  Also
    # retrieve the per‑cell VST library size for later rescaling.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape == X_raw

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

    # Choose data representation according to the solver.
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    X_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        X_imputed = diff_op.dot(X_imputed)

    # If the Nyström approximation was used, map back to gene space.
    if solver == "approximate":
        X_imputed = graph.inverse_transform(X_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed, offset=offset)

    # Rescale each cell from the VST‑library size back to the *raw* library size.
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise exponential shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling_exp(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw counts back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against tiny negative numbers that can appear numerically
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
