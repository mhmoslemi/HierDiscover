import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‐type variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset).  Clip at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene–wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``.  ``shrink`` interpolates between no scaling (1.0)
    and the full correction, while ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _select_hvgs(var: np.ndarray, max_hvgs: int) -> np.ndarray:
    """Return a boolean mask of the `max_hvgs` most variable genes."""
    n_genes = var.shape[0]
    if max_hvgs >= n_genes:
        return np.ones(n_genes, dtype=bool)
    # argsort descending
    idx = np.argpartition(-var, max_hvgs)[:max_hvgs]
    mask = np.zeros(n_genes, dtype=bool)
    mask[idx] = True
    return mask


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int | None = None,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    # VST
    offset: float = 0.375,  # Anscombe offset (3/8)
    # HVG selection
    max_hvgs: int | None = None,
    # post‑imputation handling
    blend: float = 0.10,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **unused_kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The implementation follows the classic MAGIC workflow but
    – builds the diffusion graph on a set of highly‑variable genes,
    – uses an Anscombe variance‑stabilising transform,
    – automatically adapts ``knn`` and the number of HVGs,
    – and blends a slightly larger fraction of the raw counts to mitigate
      over‑smoothing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset :
        Offset for the √ variance‑stabilising transform (default 3/8).
    max_hvgs :
        Upper bound on the number of highly‑variable genes used for the graph.
        If ``None`` a heuristic based on the data size is applied.
    blend :
        Weight of the original raw counts in the final output (default 0.10).
    min_nonzero :
        Values below this threshold are forced to zero after library‑size rescales.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild gene‑wise shrinkage that keeps column sums close to the raw data.
    verbose :
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & helpers
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Resolve defaults for ``knn`` and ``max_hvgs`` if not given
    if knn is None:
        # Rough heuristic: neighbourhood size grows like sqrt(#cells)
        knn = max(5, min(30, int(np.sqrt(n_cells))))
    knn = min(knn, n_cells - 1)  # cannot exceed n_cells‑1

    if knn_max is None:
        knn_max = knn * 2

    if max_hvgs is None:
        # Keep at most 2000 HVGs, but never more than half the genes
        max_hvgs = min(2000, max(100, n_genes // 2))

    # Preserve a copy of the raw matrix for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # sum of raw counts per cell

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform + row‑normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)  # √(x + offset)

    # Normalise each cell to have unit library size (the “VST library”)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise inverse‑STD scaling (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        # Clamp extreme factors to keep noise under control
        gene_scale_factors = np.clip(gene_scale_factors, 0, max_gene_scale_factor)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    gene_variance = np.var(X_scaled, axis=0, ddof=1)
    hvg_mask = _select_hvgs(gene_variance, max_hvgs)
    if not np.any(hvg_mask):
        raise ValueError("No HVG selected – check the data or max_hvgs value.")
    X_hvg = X_scaled[:, hvg_mask]

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph on the HVG space
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps) – apply to the *full* scaled matrix
    # ------------------------------------------------------------------
    diff_op = graph.diff_op.astype(np.float32)  # sparse (cells, cells)
    # Ensure dense matrix for multiplication
    X_to_diffuse = X_scaled.astype(np.float32)

    for _ in range(t):
        # shape: (cells, genes)
        X_to_diffuse = diff_op.dot(X_to_diffuse)

    X_imputed_scaled = X_to_diffuse  # still in VST‑scaled space

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = X_imputed_scaled / gene_scale_factors  # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optionally shrink gene‑wise column sums towards the raw data
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a small fraction of the original raw counts (helps MSE)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Zero‑out sub‑single‑molecule entries (helps Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety – no negative numbers
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
