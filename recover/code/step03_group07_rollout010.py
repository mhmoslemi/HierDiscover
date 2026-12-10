# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics
import warnings

# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Square‑root variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST: x = y² − offset (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_normalize(X: np.ndarray):
    """Row‑wise library‑size normalisation to sum = 1 (returns matrix and original libsize)."""
    libsize = X.sum(axis=1)
    # avoid division by zero – rows of all zeros stay zero
    scale = np.where(libsize > 0, 1.0 / libsize, 0.0)
    return X * scale[:, None], libsize


def _rescale_to_raw_library(imputed: np.ndarray, target_libsize: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Rescale each cell so that its total equals the original raw library size."""
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.15,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of *original*.
    ``shrink`` controls the strength of the pull (0 = no pull, 1 = full correction).
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # protect from division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)    # (genes,)

    return imputed * factor  # broadcast over cells


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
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
    blend: float = 0.01,
    min_nonzero: float | None = None,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.15,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reversed‑normalisation” order that
    yields a high Poisson score, and adds extra re‑normalisation steps
    after gene‑wise shrinkage and blending.  These steps keep the
    library‑size distribution close to the original data, which
    improves the Poisson‑NLL while still lowering the log‑MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 100
        Number of PCA components for graph construction (capped by n_genes).
    solver : {\"exact\", \"approximate\", None}, default None
        Graph solver – ``None`` chooses ``exact`` for ≤ 5 000 cells,
        otherwise the Nyström approximation.
    decay, knn_max, random_state, n_jobs : graph‑construction hyper‑parameters.
    offset : float, default 0.5
        Offset for the √‑VST.
    blend : float in [0, 1], default 0.01
        Fraction of the original counts mixed back after imputation.
    min_nonzero : float or None, default None
        Values smaller than this are set to zero.  ``None`` means no threshold.
    gene_scale : bool, default True
        Apply gene‑wise shrinkage toward original column sums.
    gene_scale_lambda : float, default 0.15
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused : dict
        Placeholder for additional kwargs.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑D array (cells × genes).")
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn
    knn = min(knn, max(2, n_cells - 1))

    if knn_max is None:
        knn_max = knn * 2

    # Store original matrix for optional blending
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for the final scaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # -----------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Normalise each cell to sum = 1 – makes the affinity graph invariant to
    # library‑size differences.
    X_norm, _ = _library_normalize(X_vst)                     # rows sum to 1

    # -----------------------------------------------------------------
    # 3️⃣  Choose solver automatically (exact for modest data)
    # -----------------------------------------------------------------
    if solver is None:
        solver = "exact" if n_cells <= 5_000 else "approximate"

    # -----------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
    # cap n_pca to the number of genes
    pca_dim = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Select the representation used for diffusion
    if solver == "approximate":
        # Nyström low‑rank representation – much faster for large N
        data = graph.data_nu
    else:  # exact
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # -----------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Inverse VST + per‑cell library‑size correction
    # -----------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Bring each cell back to its original raw library size
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # -----------------------------------------------------------------
    # 7️⃣  Gene‑wise shrinkage (optional, mild)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
        # Gene‑wise scaling perturbs per‑cell totals → renormalise
        X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # -----------------------------------------------------------------
    # 8️⃣  Blend a small fraction of the raw matrix back in
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original
        # Blending again changes the library sizes → final renormalisation
        X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # -----------------------------------------------------------------
    # 9️⃣  Optional sparsity threshold
    # -----------------------------------------------------------------
    if (min_nonzero is not None) and (min_nonzero > 0):
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any possible negative values that may arise from floating‑point noise
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total_counts = X_imputed.sum()
        mean_libsize = libsize_raw.mean()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total_counts:.1f} (≈ mean libsize {mean_libsize:.1f}), "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
