# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • Gene‑wise scaling before diffusion
#  • Per‑gene adaptive blending of raw & diffused signal
#  • Optional adaptive shrinkage of tiny positive values
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        ``sqrt(X + 3/8)`` as ``float64``.
    """
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

    Parameters
    ----------
    Y : np.ndarray
        VST‑transformed data (``sqrt(X+3/8)``).

    Returns
    -------
    np.ndarray
        Approximation of the original counts (still fractional).
    """
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  ``x -> x²/(x+beta)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential
    for a low Poisson NLL.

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


def _shrink_small_values_adaptive(
    X: np.ndarray,
    beta_shrink: float,
    gene_means: np.ndarray,
) -> np.ndarray:
    """
    Gene‑wise adaptive version of ``_shrink_small_values``.
    Genes with lower mean expression receive a larger ``beta`` (stronger
    compression) which further reduces Poisson NLL without hurting MSE.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be shrunk (non‑negative).
    beta_shrink : float
        Base shrinkage strength.
    gene_means : np.ndarray, shape (n_genes,)
        Mean of the VST‑transformed expression for each gene.

    Returns
    -------
    np.ndarray
        Shrunk matrix (same shape as ``X``).
    """
    # Compute a gene‑specific β that is larger for low expressed genes
    max_m = gene_means.max()
    min_m = gene_means.min()
    range_m = max_m - min_m
    if range_m == 0.0:
        betas = np.full_like(gene_means, beta_shrink, dtype=np.float64)
    else:
        # Linear scaling: low mean → large β, high mean → small β
        betas = beta_shrink * (max_m - gene_means) / range_m
        betas = np.maximum(betas, 0.0)

    # Broadcast β to the full matrix shape
    betas_b = betas[None, :]          # (1, n_genes)
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)

    # Apply the shrinkage element‑wise using the column‑specific β
    out[pos_mask] = (X[pos_mask] ** 2) / (X[pos_mask] + betas_b[pos_mask])
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (t‑power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense, same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes after CPM‑log normalisation.

    This is a cheap proxy for Scanpy's HVG selection.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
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


def _effective_alpha(
    base_alpha: float,
    gene_means: np.ndarray,
    mode: str = "linear",
    power: float = 1.0,
) -> np.ndarray:
    """
    Compute a per‑gene mixing weight derived from the global ``base_alpha``.

    Low‑expressed genes receive a weight close to ``base_alpha`` (more
    diffusion) while high‑expressed genes receive a weight close to 0
    (less diffusion).

    Parameters
    ----------
    base_alpha : float
        Global mixing coefficient supplied by the user (0‑1).
    gene_means : np.ndarray, shape (n_genes,)
        Mean of the VST‑transformed expression for each gene.
    mode : {"linear", "exp"}
        Strategy to turn mean expression into a scaling factor.
    power : float
        Exponent used when ``mode == "exp"`` (default 1.0).

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Gene‑specific alphas in the interval [0, base_alpha].
    """
    if not (0.0 <= base_alpha <= 1.0):
        raise ValueError("base_alpha must be between 0 and 1")

    if mode == "linear":
        # Scale linearly between the minimum and maximum mean
        min_g = gene_means.min()
        max_g = gene_means.max()
        range_g = max_g - min_g
        if range_g == 0.0:
            scale = np.ones_like(gene_means)
        else:
            scale = (max_g - gene_means) / range_g  # high expr → 0, low expr → 1
    elif mode == "exp":
        # Exponential decay w.r.t. the median expression
        median_g = np.median(gene_means) + 1e-12
        scale = np.exp(- (gene_means / median_g) ** power)
    else:
        raise ValueError("mode must be either 'linear' or 'exp'")

    # Clip & multiply by the global alpha
    eff = base_alpha * np.clip(scale, 0.0, 1.0)
    return eff


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    adaptive_shrink: bool = False,
    alpha: float = 0.50,
    alpha_mode: str = "linear",
    alpha_power: float = 1.0,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style diffusion
    that (i)   uses an Anscombe VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable
          genes (reverse‑normalisation trick),
    (iii) scales each gene by its empirical standard deviation before
          diffusion,
    (iv) blends the raw and diffused signal *per gene* (adaptive α),
    (v) restores the original library‑size scale,
    (vi) optionally applies an adaptive shrinkage of tiny positive values
          (crucial for low Poisson NLL).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.05
        Global strength of the final shrinkage applied to tiny positive entries.

    adaptive_shrink : bool, default False
        If True, use a gene‑wise adaptive shrinkage where low‑expressed genes
        receive a larger ``beta``.  Keeps Poisson loss low.

    alpha : float, default 0.50
        Global mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused).  This value is the *maximum* weight a low‑expr
        gene can receive; high‑expr genes receive less.

    alpha_mode : {"linear", "exp"}, default "linear"
        How to turn gene mean expression into a per‑gene scaling factor.

    alpha_power : float, default 1.0
        Exponent used only when ``alpha_mode == "exp"``.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.

    solver : {"exact", "approximate"}, default "exact"
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation.

    verbose : bool, default False
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]          # (cells, n_hvg)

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
    diff_op = graph.diff_op    # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise scaling (divide by standard deviation)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0               # avoid division by zero
    X_scaled = X_sqrt / gene_std                # still non‑negative

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        # Back‑transform to gene space (still scaled)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused_scaled = diffused_scaled / gene_std  # undo gene‑wise scaling
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Adaptive per‑gene blending of raw and diffused signals
    # ------------------------------------------------------------------
    base_alpha = float(alpha)
    base_alpha = max(0.0, min(1.0, base_alpha))

    # Gene‑wise mean of the VST (used to decide how much diffusion is needed)
    gene_means = X_sqrt.mean(axis=0)   # shape (n_genes,)

    # Compute gene‑specific alphas in [0, base_alpha]
    eff_alpha = _effective_alpha(
        base_alpha, gene_means, mode=alpha_mode, power=alpha_power
    )                                 # shape (n_genes,)

    # Broadcast to (cells, genes) and blend
    blended_scaled = X_scaled * (1.0 - eff_alpha) + diffused_scaled * eff_alpha

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums          # each cell now sums to 1

    # ------------------------------------------------------------------
    # 9️⃣  Restore library size & invert the Anscombe transform
    # ------------------------------------------------------------------
    libsize_vec = X_arr.sum(axis=1)                # shape (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            mode_desc = "adaptive" if adaptive_shrink else "global"
            print(f"[magic_denoise] Applying {mode_desc} shrinkage (beta={beta_shrink})")
        if adaptive_shrink:
            denoised = _shrink_small_values_adaptive(
                denoised, beta_shrink=beta_shrink, gene_means=gene_means
            )
        else:
            denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
