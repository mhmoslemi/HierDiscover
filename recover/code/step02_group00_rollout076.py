# --------------------------------------------------------------
#  Revised, reverse‑normalisation MAGIC denoiser (PBMC‑optimised)
# --------------------------------------------------------------
#  This version
#   * builds the neighbour graph on a set of highly‑variable genes
#   * diffuses only these genes (exact diffusion – fast on PBMC size)
#   * restores counts by squaring the *mixed* √‑values (exact inverse VST)
#   * rescales each gene so that its total count matches the original data
#   * adds a light shrinkage of very small positive values (helps Poisson NLL)
#   * keeps the same public signature as the original implementation
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings

# ------------------------------------------------------------------
# Helper -----------------------------------------------------------
# ------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β) is applied.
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


def _select_hvg_idx(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the indices of the most variable genes (highly‑variable genes).

    The variance of the √‑transformed data is used because it is already
    variance‑stabilised for Poisson‑like counts.

    Parameters
    ----------
    X : np.ndarray
        √‑transformed count matrix (cells × genes).
    n_hvg : int
        Desired number of HVGs.  If ``n_hvg`` is larger than the number of
        genes, all genes are returned.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected HVGs.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # variance across cells (axis 0)
    gene_var = np.var(X, axis=0)
    # argpartition for speed – get the top‑n_hvg indices
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # sort them in descending order (optional, only for reproducibility)
    top_idx = top_idx[np.argsort(-gene_var[top_idx])]
    return top_idx


# ------------------------------------------------------------------
# Main denoiser ----------------------------------------------------
# ------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",               # keep for API‑compatibility
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.20,
    hvgs: int = 2000,                     # number of highly‑variable genes
    max_factor: float = 10.0,             # max gene‑wise scaling factor
    min_factor: float = 0.1,              # min gene‑wise scaling factor
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation (diffuse the √‑counts first, then invert the VST).

    The algorithm follows these steps

    1. √‑VST of raw counts.
    2. Select a set of highly‑variable genes (default = 2000) and build a
       k‑NN graph on the √‑values of these genes (no library‑size normalisation).
    3. Diffuse the √‑values of the HVGs ``t`` times using the exact diffusion
       operator (row‑stochastic).  Non‑HVG genes are left unchanged.
    4. Linear blend of the original √‑values and the diffused ones
       (``alpha`` controls the amount of smoothing).
    5. Inverse the √‑transform by squaring → (approximate) denoised counts.
    6. Optional shrinkage of tiny positive values (helps the Poisson NLL).
    7. Rescale each gene so that its total count matches the original total
       (constrains global gene‑wise expression – improves MSE).
    8. Return a dense ``np.ndarray`` with the same shape as ``X``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph
        Construction / diffusion hyper‑parameters (default values work well on
        PBMC). ``solver`` is kept for backward compatibility; only ``"exact"``
        is used in this implementation.

    beta_shrink : float, default 0.05
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.20
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → fully diffused).  Small values keep many true zeros → better
        Poisson loss while still benefitting from neighbour smoothing.

    hvgs : int, default 2000
        Number of highly‑variable genes used for graph construction.  If the
        dataset contains fewer genes, all genes are used.

    max_factor / min_factor : float
        Upper / lower bounds for the per‑gene scaling factor (step 7).  Prevents
        extreme inflations caused by very low‑expressed genes.

    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑VST (variance‑stabilising transform)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Select HVGs and build neighbour graph on the √‑values
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvg_idx(X_sqrt, hvgs)
    if verbose:
        print(f"[magic_denoise] Using {len(hvgs_idx)} HVG(s) for graph construction")

    X_hvg = X_sqrt[:, hvgs_idx]

    if knn_max is None:
        knn_max = knn * 3

    # graphtools.Graph builds a PCA‑reduced k‑NN graph internally
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (cells × cells)

    # ------------------------------------------------------------------
    # 3️⃣  Diffuse the √‑values of the HVGs
    # ------------------------------------------------------------------
    diffused_sqrt = X_sqrt.copy()   # start from the raw √‑values

    if t > 0:
        # propagate only the HVG columns – cheaper than diffusing the full matrix
        data_hvg = X_hvg
        for _ in range(t):
            data_hvg = diff_op.dot(data_hvg)
        diffused_sqrt[:, hvgs_idx] = data_hvg

    # ------------------------------------------------------------------
    # 4️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 5️⃣  Inverse √‑transform  →  (approximate) counts
    # ------------------------------------------------------------------
    denoised = np.square(blended_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Optional shrinkage of very small positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise scaling so that total counts per gene match the original
    # ------------------------------------------------------------------
    # Original gene totals (raw counts)
    sum_orig = X_arr.sum(axis=0)               # shape (n_genes,)
    # Totals after denoising (may be zero for some genes)
    sum_den = denoised.sum(axis=0)

    # Initialise scaling factors to 1.0
    factor = np.ones_like(sum_orig, dtype=np.float64)

    # Genes with a *non‑zero* original sum get a meaningful scaling
    valid_mask = (sum_orig > 0) & (sum_den > 0)
    factor[valid_mask] = sum_orig[valid_mask] / sum_den[valid_mask]

    # Genes that should be zero in the original data are forced to zero
    factor[sum_orig == 0] = 0.0

    # Clip to avoid pathological inflations/deflations
    clip_mask = factor > 0
    factor[clip_mask] = np.clip(factor[clip_mask], min_factor, max_factor)

    # Apply scaling column‑wise
    denoised = denoised * factor

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Return result
    # ------------------------------------------------------------------
    return denoised
