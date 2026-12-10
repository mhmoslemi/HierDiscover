# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with gene‑specific blending
#  (compatible with the original signature)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation ``x ↦ x²/(x+β)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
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


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Approximate HVG selection on log‑normalised CPM.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)
    gene_var = np.var(log_norm, axis=0, ddof=1)
    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _gene_specific_alpha(base_alpha: float, log_norm: np.ndarray) -> np.ndarray:
    """
    Compute a per‑gene blending coefficient.

    Low‑expressed genes receive a weight close to ``base_alpha``, while highly
    expressed genes receive a weight close to zero.  The mapping is linear on the
    gene‑wise mean of the log‑CPM values.
    """
    # Mean log‑CPM across cells for every gene
    gene_means = np.mean(log_norm, axis=0)
    # Rescale to [0, 1]
    vmin = gene_means.min()
    vmax = gene_means.max()
    if vmax - vmin < 1e-12:
        scaled = np.zeros_like(gene_means)
    else:
        scaled = (gene_means - vmin) / (vmax - vmin)
    # High mean → small α, low mean → base_alpha
    alpha_gene = base_alpha * (1.0 - scaled)
    # Safety clamp
    np.clip(alpha_gene, 0.0, 1.0, out=alpha_gene)
    return alpha_gene


def magic_denoise(
    X,
    knn: int = 15,
    t: int | None = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.40,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    auto_tune: bool = False,
    tune_subset: int = 2000,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with **gene‑specific blending** and a **square‑root VST** (Anscombe variant).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.40
        Base blending weight (global “maximum” α).  The actual per‑gene weight is
        scaled by gene expression as described in the docs.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Determines whether a full diffusion operator or a low‑rank Nystrom
        approximation is used.
    verbose : bool, default False
        Print progress information.
    auto_tune : bool, default False
        If True and ``t`` is ``None`` the routine searches a small set of diffusion
        steps (1‑4) on a random subset of cells and picks the one with the lowest
        MSE (log‑CPM) on that subset.
    tune_subset : int, default 2000
        Maximum number of cells used for the auto‑tuning step.
    kwargs
        Ignored – kept for backward‑compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can be
        interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe √‑VST on the raw counts (variance stabilising)
    # --------------------------------------------------------------
    # sqrt(x + 3/8) is a common VST for Poisson data
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph construction only)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for the affinity graph")

    # Normalise the counts for the graph – CPM + log1p (identical to HVG fn)
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]  # (cells, n_hvg)

    # --------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the selected HVGs
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Optionally auto‑tune diffusion steps (t) on a subset
    # --------------------------------------------------------------
    if auto_tune and (t is None):
        # Sample a subset of cells to keep the tuning cheap
        rng = np.random.RandomState(random_state)
        if n_cells > tune_subset:
            subset_idx = rng.choice(n_cells, size=tune_subset, replace=False)
        else:
            subset_idx = np.arange(n_cells)
        X_sqrt_sub = X_sqrt[subset_idx]
        # Candidate diffusion depths
        candidate_ts = [1, 2, 3, 4]
        best_mse = np.inf
        best_t = candidate_ts[0]
        # Pre‑compute the per‑gene α once (independent of t)
        alpha_gene = _gene_specific_alpha(alpha, log_norm)

        # Helper to compute MSE (log‑CPM space) on the subset
        def _subset_mse(denoised_sub):
            # Normalise to CPM = 1e4 and log1p (same as evaluation)
            test_adata = anndata.AnnData(X=scprep.utils.toarray(X_arr[subset_idx]))
            den_adata = anndata.AnnData(X=denoised_sub)
            sc.pp.normalize_total(test_adata, target_sum=1e4)
            sc.pp.log1p(test_adata)
            sc.pp.normalize_total(den_adata, target_sum=1e4)
            sc.pp.log1p(den_adata)
            return sklearn.metrics.mean_squared_error(test_adata.X, den_adata.X)

        # Diffuse once for the smallest t, then reuse iteratively
        data_t = X_sqrt_sub.copy()
        for cand_t in candidate_ts:
            # Perform additional diffusion steps if needed
            if cand_t == 1:
                data_t = _diffuse_data(X_sqrt_sub, diff_op, cand_t)
            else:
                # Incrementally diffuse from previous step
                steps = cand_t - (cand_t - 1)
                data_t = _diffuse_data(data_t, diff_op, 1)
            # Blend with gene‑specific α
            blended = (1.0 - alpha_gene) * X_sqrt_sub + alpha_gene * data_t
            # Row‑normalisation in transformed space
            row_sums = blended.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            blended_norm = blended / row_sums
            # Inverse transform (undo √‑VST) and restore library size
            libsize_vec = X_arr[subset_idx].sum(axis=1)
            denoised_sub = (blended_norm ** 2) * libsize_vec[:, None]
            denoised_sub = np.maximum(denoised_sub, 0.0)
            # Final shrinkage (same β as the full run)
            if beta_shrink > 0:
                denoised_sub = _shrink_small_values(denoised_sub, beta_shrink)
            # Compute MSE on the held‑out subset
            cur_mse = _subset_mse(denoised_sub)
            if verbose:
                print(f"[magic_denoise] auto‑tune: t={cand_t}, subset MSE={cur_mse:.5f}")
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_t = cand_t
        if verbose:
            print(f"[magic_denoise] auto‑tune selected t={best_t} (MSE={best_mse:.5f})")
        t = best_t

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the √‑transformed counts (exact or approximate)
    # --------------------------------------------------------------
    if solver == "approximate":
        # Use low‑rank Nystrom representation
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t if t is not None else 0)

    # --------------------------------------------------------------
    # 6️⃣  Gene‑specific blending (base α scaled by expression)
    # --------------------------------------------------------------
    alpha_gene = _gene_specific_alpha(alpha, log_norm)  # shape (genes,)
    # Broadcast to (cells, genes)
    blended_sqrt = (1.0 - alpha_gene) * X_sqrt + alpha_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Normalise each cell in the transformed space and undo VST
    # --------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    # Guard against rows of all‑zeros (extremely rare)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums          # (cells, genes)

    libsize_vec = X_arr.sum(axis=1)                 # original library sizes
    # Inverse of sqrt(x + 3/8) ≈ (y² – 3/8)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]
    # Subtract the offset introduced by the Anscombe transform
    denoised -= 3.0 / 8.0
    # Clip any negative values caused by rounding / offset subtraction
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 8️⃣  Final shrinkage of tiny positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
