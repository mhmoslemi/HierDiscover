# --------------------------------------------------------------
#  Magic‑style denoiser  –  improved version
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse
import sklearn.metrics  # only needed for the doc‑string illustration


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset, clipped to ≥ 0."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str | None = None,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.10,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    avg_steps: bool = True,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a tuned MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools docs).
    solver : {{'exact', 'approximate', None}}, optional
        ``'exact'``   – compute the full affinity matrix (more accurate, slower).<br>
        ``'approximate'`` – use Nyström (faster, scalable).<br>
        ``None`` – choose automatically: exact for ≤ 3000 cells, otherwise approximate.
    offset : float, default 0.5
        Offset for the square‑root VST.
    blend : float ∈ [0, 1], default 0.10
        Fraction of the original raw matrix that is mixed back after imputation.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero → encourages sparsity.
    gene_scale : bool, default True
        Apply mild gene‑wise shrinkage after inverse VST.
    gene_scale_lambda : float, default 0.2
        Strength of gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.
    avg_steps : bool, default True
        If True, average the representation after 0,…,t diffusion steps
        (instead of taking only the t‑step result).  This reduces over‑smoothing.
    verbose : bool, default False
        Print a one‑line diagnostic.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, still in count space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Very small matrices: return input unchanged (nothing to denoise)
    if n_cells < 2 or n_genes < 1:
        return X_raw

    # ------------------------------------------------------------------
    # 2️⃣  Choose diffusion solver automatically (exact for modest size)
    # ------------------------------------------------------------------
    if solver is None:
        solver = "exact" if n_cells <= 3000 else "approximate"

    # ------------------------------------------------------------------
    # 3️⃣  Safeguard neighbour‑hood size
    # ------------------------------------------------------------------
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 4️⃣  Keep a copy of the raw counts for optional blending later
    # ------------------------------------------------------------------
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)          # per‑cell library size

    # ------------------------------------------------------------------
    # 5️⃣  VST → per‑cell normalisation (helps graph construction)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Normalise each cell to sum = 1.  ``libsize_vst`` holds the original
    # VST library size (used later to bring the reconstruction back to raw).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 6️⃣  Build the affinity graph (MAGIC)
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

    # Choose the internal representation based on the solver
    if solver == "approximate":
        data_rep = graph.data_nu          # low‑rank Nyström representation
    else:                                 # exact diffusion
        data_rep = graph.data

    # Convert to a dense ``np.ndarray`` – required for the matrix powers.
    data_rep = scprep.utils.toarray(data_rep)

    # ------------------------------------------------------------------
    # 7️⃣  Diffusion (with optional averaging over steps)
    # ------------------------------------------------------------------
    if avg_steps:
        # Accumulate representation from step 0 (the original) up to step t
        accum = data_rep.copy()
        cur = data_rep
        for _ in range(t):
            cur = graph.diff_op.dot(cur)        # sparse × dense
            accum += cur
        data_imputed = accum / (t + 1)          # average
    else:
        cur = data_rep
        for _ in range(t):
            cur = graph.diff_op.dot(cur)
        data_imputed = cur

    # Map back to gene space if we worked in the Nyström basis
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST + restore original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell from the VST‑library size back to the raw library size.
    # This step is crucial for a realistic Poisson‑likelihood.
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise shrinkage (optional, gentle)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
