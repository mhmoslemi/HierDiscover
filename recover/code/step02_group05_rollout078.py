#  -------------------------------------------------------------
#  Improved MAGIC‑style denoiser
#  -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp


def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform sqrt(x + offset).
    The classic offset for a Poisson distribution is 3/8.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Exact inverse of the Anscombe transform :  x = y**2 – offset.
    Values that would become negative are clipped to zero.
    """
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild, column‑wise scaling that pushes the column sums of *imputed*
    toward those of *original*.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    Optional keyword arguments (all have sensible defaults):
        knn                : number of neighbours for the graph.
        t                  : diffusion steps.
        n_pca              : number of PCs used for graph construction.
        solver             : 'exact' or 'approximate' (chosen automatically).
        decay              : diffusion decay (default 0.5).
        knn_max            : maximal neighbourhood size (default 2*knn).
        random_state       : seed for the graph construction.
        n_jobs             : parallel threads for the graph (default 1).
        offset             : offset for the √‑VST (default 0.375 = 3/8).
        min_nonzero        : values smaller than this are set to zero
                             (default 0.5 – essential for Poisson loss).
        blend              : fraction of the raw matrix mixed back in
                             (default 0.0 – we keep the pure diffusion).
        gene_scale         : whether to apply inverse‑std gene scaling
                             (default False – improves MSE).
        gene_scale_lambda  : shrinkage strength for the optional scaling.
        max_gene_scale_factor : cap for the scaling factors.
        scale_to_median    : re‑scale each cell to the median library size
                             after the inverse VST (default True).
        verbose            : print a short summary if True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Extract hyper‑parameters (fallback to robust defaults)
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", None)
    t = kwargs.get("t", None)
    n_pca = kwargs.get("n_pca", None)
    solver = kwargs.get("solver", None)
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)

    offset = kwargs.get("offset", 0.375)          # Anscombe offset
    min_nonzero = kwargs.get("min_nonzero", 0.5)  # hard‑threshold
    blend = kwargs.get("blend", 0.0)              # no raw blending
    gene_scale = kwargs.get("gene_scale", False) # off by default
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.3)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 3.0)
    scale_to_median = kwargs.get("scale_to_median", True)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2️⃣  Load data and basic statistics
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive default hyper‑parameters
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(np.sqrt(n_cells)))
    knn = min(knn, n_cells - 1)      # knn can never exceed n_cells‑1

    if knn_max is None:
        knn_max = knn * 2

    if t is None:
        t = 2 if n_cells > 5000 else 3           # fewer steps for huge data‑sets

    if n_pca is None:
        # Never ask for more PCs than genes, keep at least 5 PCs
        n_pca = max(5, min(30, n_genes))

    if solver is None:
        solver = "exact" if n_cells <= 2000 else "approximate"

    # Store original library sizes (total counts per cell) – needed only if we
    # decide to re‑scale cells later.
    raw_libsize = X_raw.sum(axis=1)

    # ------------------------------------------------------------------
    # 4️⃣  Variance‑stabilising transform (Anscombe) + row‑normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)          # √(x + offset)

    # Normalise each cell to unit sum – this turns the matrix into a proper
    # probability distribution for each cell.  The operation is cheap and
    # guarantees the diffusion operator is row‑stochastic.
    row_sums = X_vst.sum(axis=1, keepdims=True)
    # VST guarantees >0, but be safe:
    row_sums[row_sums == 0] = 1.0
    X_norm = X_vst / row_sums                       # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Optional gene‑wise inverse‑variance scaling
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_factor = 1.0 / (gene_std + eps)
        # Clamp to avoid exploding factors for near‑zero variance genes
        gene_factor = np.clip(gene_factor, 0, max_gene_scale_factor)
        X_pre = X_norm * gene_factor
    else:
        X_pre = X_norm
        gene_factor = None   # placeholder – used later if needed

    # ------------------------------------------------------------------
    # 6️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_pre,
        n_pca=n_pca if X_pre.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Choose the internal data representation (exact vs Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                         # low‑rank Nyström basis
    else:
        data = graph.data                             # dense representation

    # ------------------------------------------------------------------
    # 8️⃣  Diffusion – t repeated multiplications with the diffusion operator
    # ------------------------------------------------------------------
    # data is (cells, dim) where dim = n_pca (or the Nyström rank)
    imputed = data.copy()
    for _ in range(t):
        imputed = graph.diff_op.dot(imputed)

    # If we used the Nyström approximation we must map back to the full gene space
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scale:
        # broadcasting division – restores the original gene variance scale
        imputed = imputed / gene_factor

    # ------------------------------------------------------------------
    # 🔟  Inverse VST → back to a “count‑like’’ representation
    # ------------------------------------------------------------------
    X_denoised = _vst_inverse(imputed, offset)
    X_denoised = np.clip(X_denoised, 0, None)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – values below *min_nonzero* become exact zeros
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_denoised[X_denoised < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  (Optional) re‑scale each cell to the *median* library size
    # ------------------------------------------------------------------
    if scale_to_median:
        median_lib = np.median(raw_libsize)
        cell_sums = X_denoised.sum(axis=1)
        eps = 1e-12
        scale_factors = median_lib / (cell_sums + eps)
        X_denoised = X_denoised * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  (Optional) blend a tiny fraction of the raw matrix – default 0.0
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_denoised = (1.0 - blend) * X_denoised + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # ------------------------------------------------------------------
    X_denoised = np.clip(X_denoised, 0, None)

    if verbose:
        total = X_denoised.sum()
        print(
            f"[magic_denoise] shape={X_denoised.shape}, "
            f"total_counts={total:.2f}, min={X_denoised.min():.3f}, "
            f"max={X_denoised.max():.3f}"
        )

    return X_denoised
