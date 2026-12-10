# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise version of ``_shrink_small_values``.
    ``beta_vec`` must have length equal to the number of columns in ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta_vec, dtype=np.float64, copy=False)

    # Broadcast beta over rows
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    # element‑wise: x²/(x+beta_g)
    x = X[pos_mask]
    b = beta[np.newaxis, :].repeat(X.shape[0], axis=0)[pos_mask]
    out[pos_mask] = (x * x) / (x + b)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled, scale
        Scaled matrix (same shape as ``X``) and the per‑gene scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 12,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    hvgs: int = 2000,
    variance_weighted_blend: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation, per‑gene scaling, HVG‑restricted graph construction
    and variance‑weighted blending.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  √‑VST (no library‑size normalisation).
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Select the most variable genes (HVGs) and build a k‑NN graph on them.
    4️⃣  Diffuse the √‑values (exact or Nystrom‑approximate).
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Blend raw √‑values with the diffused √‑values using a **per‑gene**
        weight proportional to the gene variance (controlled by ``alpha``).
    7️⃣  Library‑size normalise rows (sum = 1) while keeping the √‑library size.
    8️⃣  Inverse √‑transform.
    9️⃣  **Exact** rescaling to the original library sizes.
    🔟  Optional shrinkage of tiny positive values (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage.
    alpha : float, default 0.4
        Global diffusion strength; when ``variance_weighted_blend`` is True the
        actual per‑gene weight is ``alpha * (gene_var / max(gene_var))``.
    scale_features : bool, default True
        Scale each gene to unit variance in √‑space before graph construction.
    hvgs : int, default 2000
        Number of highly variable genes to use for graph building. If the dataset
        contains fewer genes, all genes are used.
    variance_weighted_blend : bool, default True
        If True, blend weights are gene‑specific and proportional to gene variance.
        If False, a uniform weight ``alpha`` is used (behaviour of the original
        implementation).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ √‑VST (no normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ HVG selection for graph construction
    # --------------------------------------------------------------
    n_genes = X_scaled.shape[1]
    if hvgs is not None and hvgs < n_genes:
        gene_var = np.var(X_sqrt, axis=0)
        # Use argpartition for speed (select top hvgs)
        hvgs_idx = np.argpartition(gene_var, -hvgs)[-hvgs:]
        # Ensure deterministic ordering for reproducibility (optional)
        hvgs_idx = np.sort(hvgs_idx)
        # Sub‑matrix for graph building
        X_graph = X_scaled[:, hvgs_idx]
        if verbose:
            print("[magic_denoise] Using %d HVGs for graph (out of %d genes)" % (hvgs, n_genes))
    else:
        hvgs_idx = None
        X_graph = X_scaled
        if verbose:
            print("[magic_denoise] Using all genes for graph construction")

    # --------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the (scaled) √‑values
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 5️⃣ Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` lives in the Nystrom subspace (low‑dim)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣ Diffuse ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        # Inverse transform only returns the features that were used to build
        # the graph (i.e. the HVGs, if hvgs_idx is not None).
        diffused_scaled_hvg = graph.inverse_transform(data, columns=None)
        diffused_scaled_hvg = scprep.utils.toarray(diffused_scaled_hvg)
        # Allocate full‑gene matrix and fill the HVG slots
        diffused_scaled = np.empty_like(X_sqrt, dtype=np.float64)
        # For HVGs, undo gene‑wise scaling
        diffused_scaled[:, hvgs_idx] = diffused_scaled_hvg * gene_scale[hvgs_idx]
        # For non‑HVGs we simply keep the raw √‑values (no diffusion)
        if hvgs_idx is not None:
            non_hvg_mask = np.ones(n_genes, dtype=bool)
            non_hvg_mask[hvgs_idx] = False
            diffused_scaled[:, non_hvg_mask] = X_sqrt[:, non_hvg_mask]
    else:
        diffused_scaled = scprep.utils.toarray(data)  # already dense
        # Undo gene‑wise scaling (exact mode operates on all genes)
        diffused_scaled = diffused_scaled * gene_scale

    # --------------------------------------------------------------
    # 8️⃣ Per‑gene variance‑based blending of raw and diffused √‑values
    # --------------------------------------------------------------
    # Compute gene variances in the original √‑space (before any scaling)
    gene_var = np.var(X_sqrt, axis=0)
    if variance_weighted_blend:
        # Normalise variance to [0,1] and multiply by global alpha
        var_max = gene_var.max()
        if var_max > 0:
            gene_weight = alpha * (gene_var / var_max)
        else:
            gene_weight = np.full_like(gene_var, alpha)
        # Clip to [0,1] (should already be ≤ alpha ≤ 1)
        gene_weight = np.clip(gene_weight, 0.0, 1.0)
    else:
        # Uniform blending (behaviour of the original code)
        gene_weight = np.full_like(gene_var, np.clip(alpha, 0.0, 1.0))

    # Broadcast gene_weight over rows
    blended_sqrt = (1.0 - gene_weight) * X_sqrt + gene_weight * diffused_scaled

    # --------------------------------------------------------------
    # 9️⃣ Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is the row‑wise sum of ``blended_sqrt`` before normalisation
    # (i.e. a proxy for the √‑library size)

    # --------------------------------------------------------------
    # 🔟 Inverse √‑transform
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Exact library‑size rescaling (restore original total counts)
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)  # shape (n_cells,)
    row_sum = denoised.sum(axis=1, keepdims=True)
    # Avoid division by zero (should not happen for real scRNA‑seq data)
    scaling = np.where(row_sum > 0, original_libsize[:, None] / row_sum, 0.0)
    denoised *= scaling

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Numerical artefacts → clip negatives
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of very small positive values.
    #      Crucial for keeping the Poisson NLL low.
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_shrink))
        # Simple constant beta works well; per‑gene β can be used by passing a vector
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
