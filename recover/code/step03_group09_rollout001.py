# magic_denoise_improved.py
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‑type variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST: x = y² – offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Gentle column‑wise scaling that nudges gene totals of *imputed* toward those of *original*."""
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # interpolate towards 1

    return imputed * factor


def _select_hvg(variances: np.ndarray, n_hvg: int) -> np.ndarray:
    """Return the indices of the top‑variance genes (highly‑variable genes)."""
    if n_hvg <= 0 or n_hvg >= variances.shape[0]:
        # all genes are used
        return np.arange(variances.shape[0])
    # np.argpartition is O(n) and gives the top‑n without full sorting
    part = np.argpartition(-variances, n_hvg)[:n_hvg]
    # sort the selected indices for reproducibility
    return np.sort(part)


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,          # Anscombe constant
    blend: float = 0.01,                # fraction of raw counts mixed back in
    min_nonzero: float | None = 0.5,   # values < this become 0 after rescaling
    gene_scale: bool = True,           # apply column‑wise shrink after diffusion
    gene_scale_lambda: float = 0.1,    # shrink factor (smaller = gentler)
    max_gene_scale_factor: float = 5.0,
    n_hvg: int = 2000,                  # number of highly‑variable genes for graph
    hvg_min_mean: float = 0.0,          # optional filter on mean before HVG selection
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion hyper‑parameters (see `graphtools.Graph`).

    offset : float, default 3/8
        Offset for the variance‑stabilising √ transform.

    blend : float ∈ [0, 1], default 0.01
        Fraction of the raw matrix that is mixed back into the final result
        (helps to guard against over‑smoothing).

    min_nonzero : float or None, default 0.5
        Values below this are forced to zero after library‑size back‑scaling.
        Set to ``None`` to skip this hard‑threshold.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after imputation to keep column totals
        realistic.

    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
        If the dataset contains fewer genes, all are used.

    hvg_min_mean : float, default 0.0
        Genes with a mean (after VST normalisation) below this are ignored
        for HVG selection (helps to drop pure‑noise genes).

    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load and sanity‑check the data
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape
    eps = 1e-12

    # ``knn`` cannot exceed number of cells
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for later blending / scaling
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) and per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to have unit sum (this is the “library size’’ for the
    # transformed data).  Using explicit division is faster than scprep for dense.
    row_sums = X_vst.sum(axis=1, keepdims=True) + eps
    X_norm = X_vst / row_sums                           # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes (HVG) for graph construction
    # ------------------------------------------------------------------
    gene_variance = np.var(X_norm, axis=0, ddof=1)       # variance after VST + norm
    # Optionally drop genes with extremely low mean (usually pure noise)
    if hvg_min_mean > 0.0:
        gene_means = np.mean(X_norm, axis=0)
        mask = gene_means >= hvg_min_mean
        gene_variance = gene_variance * mask

    hvg_idx = _select_hvg(gene_variance, n_hvg)
    n_hvg_used = hvg_idx.shape[0]

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (applied only to HVG)
    # ------------------------------------------------------------------
    # Compute standard deviation on the normalised VST matrix (full set)
    gene_std = np.sqrt(gene_variance + eps)

    # Build a scaling factor vector: 1 for all genes, >1 for HVG (inverse of std)
    gene_scale_factors = np.ones(n_genes, dtype=np.float64)
    # Prevent division by zero / extreme amplification
    if n_hvg_used > 0:
        scale_hvg = 1.0 / (gene_std[hvg_idx] + eps)
        scale_hvg = np.clip(scale_hvg, 0.0, max_gene_scale_factor)
        gene_scale_factors[hvg_idx] = scale_hvg

    X_scaled = X_norm * gene_scale_factors               # broadcasting

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph using only HVG features
    # ------------------------------------------------------------------
    # Sub‑matrix with only the HVG columns – this drives the neighbourhood
    X_for_graph = X_scaled[:, hvg_idx]

    # Adjust n_pca if necessary (cannot exceed number of features)
    if n_pca is not None:
        n_pca_graph = min(n_pca, X_for_graph.shape[1])
    else:
        n_pca_graph = None

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca_graph,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op   # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* scaled matrix (all genes) using the learned graph
    # ------------------------------------------------------------------
    # Choose the representation that will be diffused.
    if solver == "approximate":
        # Nyström approximation – not used in the default config
        data = graph.data_nu
    else:
        # Exact diffusion – work with the dense full matrix
        data = X_scaled

    # Perform t diffusion steps
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (only HVG were scaled)
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST – back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟  Optional gentle gene‑wise shrinkage (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw matrix (protects against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – enforce sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – discard any small negatives that may appear due to FP rounding
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"HVG={n_hvg_used}, total_counts={X_imputed.sum():.1f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
