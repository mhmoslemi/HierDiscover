# --------------------------------------------------------------
#  MAGIC‑plus : reverse‑normalisation MAGIC with gene‑wise blend
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance stabilising transform (sqrt(x + 3/8))."""
    return np.sqrt(X + 3.0 / 8.0)


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    Map  x → x² /(x + beta) for x>0, zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Apply the row‑stochastic diffusion operator `n_iter` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Cheap HVG selection on CPM‑log normalised counts.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    cpm = X / libsize * 1e4
    log_cpm = np.log1p(cpm)

    gene_var = np.var(log_cpm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _gene_weighted_blend(
    raw_scaled: np.ndarray,
    diffused_scaled: np.ndarray,
    gene_mean: np.ndarray,
    alpha: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Perform gene‑wise blending:
        blended = (1‑α_i)·raw + α_i·diffused
    where α_i = α·(gene_mean_i / max(gene_mean)).
    """
    max_mean = gene_mean.max()
    if max_mean < eps:
        weight = np.zeros_like(gene_mean)
    else:
        weight = gene_mean / max_mean   # ∈[0,1]

    # per‑gene effective α (broadcast over cells)
    alpha_vec = (alpha * weight)[np.newaxis, :]          # shape (1, genes)
    blended = raw_scaled * (1.0 - alpha_vec) + diffused_scaled * alpha_vec
    return blended


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.5,
    n_hvg: int = 2500,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style diffusion.

    Highlights of the improvement over the reference implementation:
      • Gene‑wise adaptive blending of raw and diffused signals.
      • Stronger tiny‑value shrinkage (beta_shrink = 0.08).
      • More HVGs (default 2500) and a slightly deeper diffusion (t = 3).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.5
        Maximum diffusion weight (per‑gene weight is α·gene_mean/ max(gene_mean)).

    n_hvg : int, default 2500
        Number of highly‑variable genes used to construct the neighbour graph.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nyström approximation.

    verbose : bool, default False
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can be
        interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Library sizes (per‑cell) – keep for later back‑scaling
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)
    libsize[libsize == 0] = 1.0                     # avoid division by zero

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe VST (sqrt) on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)           # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Log‑CPM (used for graph construction & HVG selection)
    # ------------------------------------------------------------------
    cpm = X_arr / libsize[:, None] * 1e4
    log_cpm = np.log1p(cpm)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection on log‑CPM
    # ------------------------------------------------------------------
    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)
    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 5️⃣  Build neighbour graph (reverse‑norm trick)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph_data = log_cpm[:, hvg_idx]               # (cells, n_hvg)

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
    diff_op = graph.diff_op                       # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise scaling of the VST data (divide by std)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std                  # (cells, genes)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Use the Nyström low‑rank representation (faster for very large data)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # bring back to full‑gene space
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise adaptive blending (raw vs diffused)
    # ------------------------------------------------------------------
    # Gene‑wise “importance” = mean expression in the VST space
    gene_mean = X_sqrt.mean(axis=0)                # (genes,)
    # Clip alpha to [0,1] just in case
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_scaled = _gene_weighted_blend(
        raw_scaled=X_scaled,
        diffused_scaled=diffused_scaled,
        gene_mean=gene_mean,
        alpha=alpha,
    )

    # ------------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 🔟  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    # Prevent division by zero (extremely rare)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums          # each cell now sums to 1

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Undo the Anscombe VST while re‑introducing library size:
    #        (a * sqrt(L))² = a² * L  →  (blended_norm²) * libsize
    # ------------------------------------------------------------------
    denoised = (blended_norm ** 2) * libsize[:, None]

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final tiny‑value shrinkage (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying final shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
