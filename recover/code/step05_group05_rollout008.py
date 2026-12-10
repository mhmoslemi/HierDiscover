# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, higher MSE score)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import scanpy as sc
import sklearn.metrics


# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe VST for Poisson‑distributed counts."""
    return np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Simple inverse of the Anscombe transform (Y ≈ sqrt(x+3/8))."""
    X = Y * Y - 3.0 / 8.0
    np.maximum(X, 0, out=X)
    return X


def _robust_std(X: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Compute a robust estimator of the standard deviation using the
    median absolute deviation (MAD):  std ≈ 1.4826 * MAD.
    """
    median = np.median(X, axis=axis, keepdims=True)
    mad = np.median(np.abs(X - median), axis=axis)
    std = mad * 1.4826
    # Guard against zero (e.g. all‑zero genes)
    std[std == 0] = 1.0
    return np.squeeze(std, axis=axis)


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.
    For each x>0 the map  x → x²/(x+β) is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Apply the diffusion operator `n_iter` times (matrix power)."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_scanpy(
    X: np.ndarray,
    n_top: int = 2000,
    target_sum: float = 1e4,
    random_state=None,
) -> np.ndarray:
    """
    Choose highly‑variable genes using Scanpy’s Seurat flavour.
    Returns the column indices of the selected genes.
    """
    adata = anndata.AnnData(X=X.astype(np.float32, copy=False))
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    # Seurat flavour is the most widely used for PBMC‑type data.
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top,
        flavor="seurat",
        inplace=True,
        batch_key=None,
        subset=False,
    )
    # `highly_variable` is a boolean mask (cells × genes)
    return np.where(adata.var["highly_variable"].values)[0]


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.04,
    alpha: float = 0.30,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that:

    1️⃣  Applies an Anscombe square‑root VST (variance‑stabilising transform).  
    2️⃣  Builds the neighbour graph **after** log‑normalisation of highly‑variable genes
        (the “reverse‑normalisation” trick).  
    3️⃣  Scales each gene by a robust estimate of its standard deviation.  
    4️⃣  Diffuses the scaled VST matrix for ``t`` steps.  
    5️⃣  Blends the raw and diffused signals (`alpha`).  
    6️⃣  Undoes the gene‑wise scaling, restores the original library‑size scale,  
        and finally applies a mild shrinkage to ultra‑small positive entries
        (crucial for a low Poisson NLL).  
    7️⃣  Re‑scales the whole matrix so its total sum matches the original
        counts (keeps the Poisson constraint happy).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or ``scipy`` sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.04
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.30
        Linear mixing weight for the diffused signal (0 → raw VST, 1 → fully diffused).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation.
    verbose : bool, default ``False``
        Print progress information.
    kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable gene selection (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    # Use Scanpy’s HVG detection – more statistically robust than simple var‑pick
    hvg_idx = _select_hvg_scanpy(
        X_arr,
        n_top=n_hvg,
        target_sum=1e4,
        random_state=random_state,
    )
    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVG counts (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)          # shape (cells,1)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4                         # CPM
    log_norm = np.log1p(norm)                            # log‑CPM
    graph_data = log_norm[:, hvg_idx]                    # (cells, n_hvg)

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
    diff_op = graph.diff_op                              # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Robust gene‑wise scaling (divide by robust STD)
    # ------------------------------------------------------------------
    gene_std = _robust_std(X_sqrt, axis=0)               # shape (genes,)
    X_scaled = X_sqrt / gene_std                         # still non‑negative

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Bring back to the same gene‑wise scale used before diffusion.
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused scaled VST values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))  # safety clamp
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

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

    # Restore original library sizes (the square‑root VST is invertible):
    libsize_vec = X_arr.sum(axis=1)                 # (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Shrinkage of tiny positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Global sum correction – keep overall count magnitude
    # ------------------------------------------------------------------
    total_raw = X_arr.sum()
    total_pred = denoised.sum()
    if total_pred > 0:
        denoised *= (total_raw / total_pred)

    # ------------------------------------------------------------------
    # 🛡  Numerical safety – enforce non‑negativity.
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🎉  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
