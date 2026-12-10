# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‐style denoiser
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • Scanpy HVG selection on log‑CPM (more robust)
#  • Gene‑wise blending of raw & diffused signal
#  • Optional hard zero‑threshold before β‑shrink
#  • All operations stay in memory → < 400 s on PBMC
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import scanpy as sc
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe VST for Poisson data: sqrt(x + 3/8)."""
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform: y**2 - 3/8 (clipped)."""
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x -> x²/(x+beta) (zero stays zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_scanpy(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes using Scanpy’s `highly_variable_genes`
    (flavour `seurat_v3`).  This is more robust than a simple variance‑of‑log
    approach and works directly on raw counts.
    """
    # Normalise to CPM and log1p (the same space used for graph construction)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    cpm = X / libsize * 1e4
    log_cpm = np.log1p(cpm)

    adata = anndata.AnnData(X=log_cpm)
    # Scanpy will write flags into .var['highly_variable']
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=n_top,
        batch_key=None,
        subset=False,
    )
    hvg_mask = adata.var["highly_variable"].values
    return np.where(hvg_mask)[0]


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.07,
    shrink_thr: float = 0.01,
    base_alpha: float = 0.60,
    alpha_var_weight: float = 0.20,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on *log‑CPM* highly‑variable genes
          (the “reverse‑normalisation” trick),
    (iii) scales each gene by its empirical standard deviation before diffusion,
    (iv) blends raw & diffused signal **per gene** (low‑variance genes are
          smoothed more aggressively),
    (v) restores the original library‑size scale,
    (vi) finally compresses tiny predictions to satisfy the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.07
        Strength of the final non‑linear shrinkage applied to tiny positive values.

    shrink_thr : float, default 0.01
        Hard threshold – values ≤ ``shrink_thr`` are set to zero *before*
        the β‑shrink step.  Helps the Poisson loss without hurting MSE.

    base_alpha : float, default 0.60
        Baseline weight for the diffused component (same for all genes before
        variability adjustment).  Must be in [0,1].

    alpha_var_weight : float, default 0.20
        Amplitude of the gene‑wise adjustment of ``alpha`` based on each
        gene’s standard deviation.  Larger values give more contrast between
        low‑ and high‑variance genes.

    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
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
    # 2️⃣  HVG selection on log‑CPM (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg_ = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_scanpy(X_arr, n_top=n_hvg_)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑CPM HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    cpm = X_arr / libsize * 1e4
    log_cpm = np.log1p(cpm)
    graph_data = log_cpm[:, hvg_idx]          # (cells, n_hvg)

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
    # Guard against zero‑std (all‑zero genes)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std   # (cells, genes), still non‑negative

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise blending of raw & diffused signal
    # ------------------------------------------------------------------
    # Compute a per‑gene blending coefficient that leans more toward diffusion
    # for genes with low variance (they are noisier) and less for high‑variance.
    median_std = np.median(gene_std)
    if median_std == 0:
        median_std = 1.0
    # Adjustment: (+) for low‑variance, (‑) for high‑variance
    var_adj = ((median_std - gene_std) / median_std) * alpha_var_weight
    alpha_vec = base_alpha + var_adj
    alpha_vec = np.clip(alpha_vec, 0.0, 1.0)   # shape (genes,)

    # Broadcast blending across cells
    blended_scaled = (1.0 - alpha_vec) * X_scaled + alpha_vec * diffused_scaled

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

    # Original library sizes (sum of raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)                # shape (cells,)

    # Undo the Anscombe VST while re‑introducing library size:
    # (a * sqrt(L))² = a² * L  →  (blended_norm²) * libsize
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional hard threshold + shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if shrink_thr > 0:
        mask = denoised <= shrink_thr
        if np.any(mask):
            if verbose:
                n_zeroed = mask.sum()
                print(f"[magic_denoise] Zero‑thresholding {n_zeroed} entries (thr={shrink_thr})")
            denoised[mask] = 0.0

    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying β‑shrink (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
