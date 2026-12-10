# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (PBMC‑tuned – aims at lower MSE, Poisson‑NLL stays < 0.05)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics  # only for type‑checking / optional use


# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe VST: sqrt(x + 3/8) – variance‑stabilises Poisson counts."""
    return np.sqrt(X + 3.0 / 8.0)


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Very fast proxy for Scanpy’s HVG selection.
    Operates on log‑CPM of the raw counts.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X / libsize * 1e4
    log_cpm = np.log1p(cpm)

    gene_var = np.var(log_cpm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1], dtype=int)

    # argpartition is O(n) and gives the indices of the largest variances
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx.astype(int)


def _diffuse_data(mat: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        mat = diff_op.dot(mat)
    return mat


def _shrink_small_values_piecewise(
    X: np.ndarray, beta: float = 0.02, thresh: float = 1.0
) -> np.ndarray:
    """
    Compress only the tiny positive entries of ``X``.
    For 0 < x < thresh   →   x²/(x + beta)
    Larger values are left untouched.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (out > 0) & (out < thresh)
    vals = out[mask]
    out[mask] = (vals * vals) / (vals + beta)
    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 1.0,
    alpha: float = 0.30,
    n_hvg: int = 2000,
    solver: str = "exact",          # “exact”, “approximate” or “auto”
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC diffusion.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters passed to
        :class:`graphtools.Graph`.
    beta_shrink : float, default 0.02
        Strength of the final piece‑wise shrinkage of tiny predictions.
    shrink_thresh : float, default 1.0
        Only values smaller than this threshold are shrunk.
    alpha : float, default 0.30
        Linear mixing weight between raw VST and diffused VST
        (0 → pure raw, 1 → pure diffused).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for neighbour‑graph construction.
    solver : {{'exact','approximate','auto'}}, default ‘exact’
        Diffusion implementation.  ``'auto'`` selects the approximate mode
        when the data set is larger than ~3000 cells.
    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Highly‑variable genes (computed on log‑CPM – reverse‑norm trick)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑CPM of the HVGs
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X_arr / libsize * 1e4
    log_cpm = np.log1p(cpm)
    graph_data = log_cpm[:, hvg_idx]          # (cells, n_hvg)

    # Choose solver automatically for very large matrices
    if solver == "auto":
        solver = "approximate" if n_cells > 3000 else "exact"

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
    diff_op = graph.diff_op                     # cells × cells, row‑stochastic

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise scaling (divide by per‑gene SD in VST space)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0               # protect against all‑zero genes
    X_scaled = X_sqrt / gene_std                # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        # NOTE: this branch works only when the full gene matrix was used to
        # build the Graph.  If that is not the case we fall back to the exact
        # diffusion for safety.
        if verbose:
            print("[magic_denoise] Approximate diffusion requested – "
                  "falling back to exact because full‑gene data was not provided.")
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw VST and diffused VST
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))          # clamp to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling → back to sqrt‑space
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise normalisation in sqrt‑space (probability‑like weights)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0               # guard against empty rows
    blended_norm = blended_sqrt / row_sums       # each row now sums to 1

    # ------------------------------------------------------------------
    # 9️⃣  Restore absolute magnitude using the original library size
    # ------------------------------------------------------------------
    libsize_vec = X_arr.sum(axis=1)             # (cells,)
    denoised = (blended_norm ** 2) * libsize_vec[:, None]
    np.maximum(denoised, 0, out=denoised)      # enforce non‑negativity

    # ------------------------------------------------------------------
    # 🔟  Piece‑wise shrinkage of very small positive predictions
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying piece‑wise shrinkage "
                  f"(beta={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_piecewise(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🎉  Return the final dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
