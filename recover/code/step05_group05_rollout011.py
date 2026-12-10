# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
#  – per‑gene blending based on expression level
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • HVG selection on log‑CPM (reverse‑norm trick)
#  • Gene‑wise scaling (divide by std)
#  • Gene‑specific diffusion weight α_g (more smoothing for low‑expr)
#  • Linear blend raw ↔ diffused per gene
#  • Undo scaling, reverse‑norm, invert VST
#  • Tiny‑value shrinkage
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (approximate)."""
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:
    x → x²/(x+β) for x>0, keep zeros unchanged."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Apply a row‑stochastic diffusion operator `n_iter` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Cheap HVG selection on log‑CPM‑normalised data."""
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)
    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.60,
    n_hvg: int = 2500,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    1️⃣ uses the Anscombe √‑VST,
    2️⃣ builds the neighbour graph on *log‑CPM* HVGs (reverse‑norm trick),
    3️⃣ scales each gene by its empirical std,
    4️⃣ applies **gene‑specific** diffusion weights (more smoothing for low‑expr genes),
    5️⃣ linearly blends raw ↔ diffused signal per gene,
    6️⃣ restores library‑size scale,
    7️⃣ finally shrinks tiny positive predictions to satisfy the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final tiny‑value shrinkage.
    alpha : float ∈ [0,1], default 0.60
        Global mixing weight that caps the maximal amount of diffusion
        (actual per‑gene weight = α·(1 – gene_mean / max(gene_mean))).
    n_hvg : int, default 2500
        Number of highly‑variable genes used for graph construction.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Diffusion method – exact matrix product (fast enough for PBMC)
        or Nystrom low‑rank approximation.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``; values are non‑negative
        and may be fractional (interpretable as denoised counts).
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

    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑CPM HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]                      # (cells, n_hvg)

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
    # 4️⃣  Gene‑wise scaling (divide by std) – keep non‑negative values
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0                     # avoid division by zero
    X_scaled = X_sqrt / gene_std                      # still ≥ 0

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Diffuse low‑rank representation, then map back.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused_scaled = diffused_scaled / gene_std   # bring back to scaled space
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑specific blending weight α_g
    # ------------------------------------------------------------------
    # Mean expression in VST space (non‑negative)
    gene_mean = X_sqrt.mean(axis=0)                    # shape (genes,)
    # Normalise by max to obtain a value in [0,1]; low‑mean → weight ≈ α
    max_mean = gene_mean.max()
    if max_mean == 0:
        max_mean = 1.0      # avoid division by zero in pathological case
    # Base weight α caps the maximal diffusion; genes with maximal mean get weight 0.
    gene_alpha = alpha * (1.0 - gene_mean / max_mean)
    gene_alpha = np.clip(gene_alpha, 0.0, 1.0)           # shape (genes,)

    # ------------------------------------------------------------------
    # 7️⃣  Blend raw ↔ diffused *per gene*
    # ------------------------------------------------------------------
    # Broadcasting: (cells, genes) * (genes,)
    blended_scaled = (1.0 - gene_alpha) * X_scaled + gene_alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (back to sqrt‑VST space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 9️⃣  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    # Guard against pathological rows of all zeros
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums               # each cell sums to 1

    # ------------------------------------------------------------------
    # 🔟  Restore original library sizes and invert VST
    # ------------------------------------------------------------------
    libsize_vec = X_arr.sum(axis=1)                      # (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Ensure non‑negativity (numerical artefacts)
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of tiny positive values (critical for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🎉  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
