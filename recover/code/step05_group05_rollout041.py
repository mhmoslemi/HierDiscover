# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • Scanpy HVG selection on log‑CPM (more robust)
#  • Gene‑wise scaling before diffusion
#  • Gene‑specific diffusion weighting
#  • Linear blend of raw and diffused signal
#  • Undo library‑size scaling
#  • Stronger tiny‑value shrinkage to satisfy Poisson constraint
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import scanpy as sc
import sklearn.metrics  # noqa: F401  (imported for the evaluation script)


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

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
    """Inverse of the Anscombe transform.

    Parameters
    ----------
    Y : np.ndarray
        VST‑transformed data.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (still in the VST‑space;
        can be non‑integer).
    """
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  ``x -> x²/(x+beta)`` is applied; zeros stay zero.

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
    """Repeatedly apply the row‑stochastic diffusion operator.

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


def _select_hvg_scanpy(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Select highly‑variable genes using Scanpy's Seurat‑v3 method.

    The function works on raw counts – it performs total‑count (CPM)
    normalisation and log1p before HVG detection, exactly as Scanpy
    recommends.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of HVGs to return.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # Build a minimal AnnData object (no copy of X when possible).
    adata = anndata.AnnData(X=X)
    # CPM‑normalise to 1e4 and log1p – the standard preprocessing for HVG.
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Seurat‑v3 highly‑variable‑gene selection.
    # ``subset=False`` – we just want the boolean mask.
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=int(n_top),
        subset=False,
    )
    # Return column indices where ``highly_variable`` is True.
    return np.where(adata.var["highly_variable"].values)[0]


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.50,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable
          genes (reverse‑normalisation trick, now with Scanpy's HVG),
    (iii) scales each gene by its empirical standard deviation before
          diffusion (helps MSE),
    (iv) applies a **gene‑specific** diffusion weight giving stronger
          smoothing to low‑variance genes,
    (v) blends the raw and diffused signal,
    (vi) restores the original library‑size scale,
    (vii) finally compresses tiny predictions to satisfy the Poisson
          constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.50
        Global mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused).  The *effective* weight for each gene is
        ``alpha * w_gene`` where ``w_gene`` is a variance‑dependent factor.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour
        graph.

    solver : {'exact', 'approximate'}, default 'exact'
        Whether to use the full diffusion operator or the low‑rank
        Nystrom approximation.

    verbose : bool, default False
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array (needed for VST)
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

    # Ensure we do not ask for more HVGs than genes.
    n_hvg = min(int(n_hvg), n_genes)

    # Scanpy‑based HVG selection (more robust than plain variance).
    hvg_idx = _select_hvg_scanpy(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    # Compute CPM (10 000 per cell) and log1p.
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]                # (cells, n_hvg)

    # Construct the graph (graphtools handles PCA internally if n_pca is set).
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
    # 4️⃣  Gene‑wise scaling (divide by standard deviation) – prepares data for diffusion
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    # Guard against zero‑std (e.g. all‑zero genes)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std      # still non‑negative, shape (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Bring back to gene‑wise scaling.
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑specific weighted blending of raw and diffused VST values
    # ------------------------------------------------------------------
    # Compute a variance‑dependent weight w_gene ∈ (0, 1] that is larger for
    # low‑variance genes (they get more smoothing).
    # Use the median of non‑zero gene std as a robust scale.
    nonzero_std = gene_std[gene_std > 0]
    if nonzero_std.size > 0:
        gamma = np.median(nonzero_std)
    else:
        gamma = 1.0
    w_gene = gamma / (gene_std + gamma)          # (genes,)
    # Global mixing strength.
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    # Effective per‑gene weight.
    weight = alpha * w_gene                      # broadcastable (genes,)

    # Blend: B = (1‑weight)·raw + weight·diffused
    blended_scaled = X_scaled * (1.0 - weight) + diffused_scaled * weight

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums        # each cell now sums to 1 (sqrt‑space)

    # ------------------------------------------------------------------
    # 9️⃣  Undo the Anscombe VST while re‑introducing library size
    # ------------------------------------------------------------------
    # In the VST domain: sqrt(x) ≈ sqrt(original_counts / libsize)
    # ⇒ original ≈ (sqrt_norm)² * libsize
    libsize_vec = X_arr.sum(axis=1)               # shape (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying tiny‑value shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🌟  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
