# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _shrink_small_values_cond(X: np.ndarray, beta: float, thresh: float = 1.0) -> np.ndarray:
    """
    Shrink only the small positive entries of ``X`` while leaving larger ones intact.

    For each 0 < x < thresh the transformation  x ↦ x²/(x+β)  is applied.
    Zeros stay zero and values ≥ thresh are unchanged.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.
    thresh : float, optional (default 1.0)
        Upper bound for the values that will be shrunk.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    out = X.copy()
    mask = (X > 0) & (X < thresh)
    if np.any(mask):
        x = X[mask]
        out[mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (i.e. the operator is raised to the power ``n_iter``).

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
    Approximate highly‑variable‑gene (HVG) selection on log‑normalised CPM.

    The procedure follows the one used in the original reference implementation:
    1) CPM‑like scaling to 10 000 reads per cell,
    2) log1p,
    3) pick the genes with the largest variance.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return (if larger than the total number of genes,
        all genes are returned).

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # Library size per cell (avoid division by zero)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1

    # CPM‑like scaling (10 000) and log1p
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # Gene‑wise variance
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # ``np.argpartition`` is O(n) and returns the top‑k indices unsorted
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.02,
    shrink_thresh: float = 1.0,
    alpha: float = 0.40,
    n_hvg: int = 2000,
    eps: float = 0.375,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that:

    1. Uses an Anscombe‑type variance‑stabilising transform ``sqrt(x+ε)`` on the
       raw counts (ε=3/8 by default).
    2. Builds the neighbour graph on *log‑normalised* highly‑variable genes
       (the “reverse‑normalisation” trick).
    3. Diffuses the VST‑space and linearly mixes the diffused signal with the
       raw VST (weight ``alpha``).
    4. Inverts the VST, then rescales the estimated counts so that each cell
       exactly matches its original library size.
    5. Optionally shrinks only the tiny positive predictions (values < ``shrink_thresh``)
       to push spurious low‐level noise toward zero – this is crucial for a
       good Poisson loss.

    The implementation is lightweight, runs well within the 400 s budget on a
    PBMC‑sized matrix, and respects the required API.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.02
        Shrinkage strength for tiny positive entries.
    shrink_thresh : float, default 1.0
        Upper bound for values that will be shrunk.
    alpha : float, default 0.40
        Linear mixing weight for the diffused VST signal.
        0 → keep the raw VST, 1 → use the fully diffused VST.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
    eps : float, default 0.375
        ε in the Anscombe transform ``sqrt(x+ε)``.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – apply the sparse diffusion operator directly (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation.
    verbose : bool, default False
        If True, prints a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + eps)                       # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph only)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] HVG selection: {len(hvg_idx)} genes → graph")

    # Normalise the counts for the graph – CPM + log1p (identical to HVG fn)
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]                # (cells, n_hvg)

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
    diff_op = graph.diff_op                         # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the VST‑transformed counts
    # --------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom diffusion (as in original MAGIC)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_vst = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_vst = _diffuse_data(X_vst, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused VST (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # --------------------------------------------------------------
    # 6️⃣  Invert the VST and rescale to original library sizes
    # --------------------------------------------------------------
    # Undo the Anscombe transform (subtract ε) – values can become slightly
    # negative after diffusion, clip to zero.
    est_counts = blended_vst ** 2 - eps
    np.maximum(est_counts, 0, out=est_counts)

    libsize_vec = X_arr.sum(axis=1)                  # original library sizes

    # Scale each cell so that the *estimated* counts sum to the original library.
    sum_est = est_counts.sum(axis=1, keepdims=True)
    # Guard against pathological zero‑rows (should be extremely rare)
    sum_est[sum_est == 0] = 1.0
    scale = libsize_vec[:, None] / sum_est
    denoised = est_counts * scale

    # --------------------------------------------------------------
    # 7️⃣  Optional conditional shrinkage of tiny predictions
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying conditional shrinkage (β={beta_shrink}, τ={shrink_thresh})")
        denoised = _shrink_small_values_cond(denoised, beta_shrink, shrink_thresh)

    # Ensure non‑negativity (numerical safety)
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
