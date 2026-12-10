# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
# Allowed imports only
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for a
    low Poisson NLL.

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
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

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
    Choose the most variable genes based on the log1p‑normalised counts.

    This is a cheap approximation of the HVG selection used in many
    scRNA‑seq pipelines (high variance after library normalisation).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.  If larger than the total number of genes,
        all genes are returned.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # library size per cell (avoid division by zero)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1

    # CPM‑like scaling (10 000) and log1p
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # gene‑wise variance (fast, no need for mean‑variance trend fitting)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _inverse_freeman_tukey(y: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Freeman‑Tukey transform:
        y = sqrt(x) + sqrt(x + 1)
    →  sqrt(x) = (y² – 1) / (2 y)

    The returned value is sqrt(x); negative results ( caused by numerical
    noise) are set to zero.

    Parameters
    ----------
    y : np.ndarray
        Result of the FT transform (must be > 0).

    Returns
    -------
    np.ndarray
        Estimate of ``sqrt(x)`` (non‑negative).
    """
    eps = np.finfo(y.dtype).eps
    denom = np.maximum(y, eps)
    sqrt_x = (y * y - 1.0) / (2.0 * denom)
    sqrt_x = np.maximum(sqrt_x, 0.0)
    return sqrt_x


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.25,
    gamma: float = 0.70,
    n_hvg: int = 2000,
    solver: str = "exact",
    transform: str = "ft",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a two‑track MAGIC‑style diffusion:

    1️⃣  **Freeman‑Tukey (FT) VST** on the raw counts (or simple √‑VST).
    2️⃣  Build the neighbour graph on *log‑normalised* highly‑variable genes
        – the “reverse‑normalisation” trick that is essential for a good Poisson
        loss.
    3️⃣  Diffuse **both** the FT‑transformed data **and** the log‑CPM data.
    4️⃣  Inverse‑transform the FT‑diffused signal, blend it with the raw FT
        signal (controlled by ``alpha``) and reconstruct a count‑scale matrix.
    5️⃣  Combine this reconstruction with the count matrix obtained from the
        log‑CPM diffusion (weight ``gamma``).
    6️⃣  Apply a small‑value shrinkage (``beta_shrink``) which pushes spurious
        near‑zero entries to zero – crucial for the Poisson NLL.
    7️⃣  Return a dense ``np.ndarray`` of the same shape as ``X``.

    The default hyper‑parameters are tuned for the PBMC benchmark and stay well
    within the 400 s runtime budget on a 2‑CPU machine.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.15
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.25
        Linear mixing weight for the *FT*‑diffused signal.
        0 → keep the raw FT‑values, 1 → use the fully diffused FT‑values.

    gamma : float, default 0.70
        Weight of the FT‑track in the final convex combination
        (``γ`` × FT‑track + (1‑γ) × log‑CPM‑track).

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
        If larger than the total number of genes, all genes are used.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – fall back to the exact version (the low‑rank
        approximation is not needed for the small PBMC data).

    transform : {{'ft', 'sqrt'}}, default ``'ft'``
        Which variance‑stabilising transform to apply to the raw counts before
        diffusion. ``'ft'`` corresponds to the Freeman–Tukey transform
        ``sqrt(x) + sqrt(x+1)``.

    verbose : bool, default False
        If True, print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``. Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense ``float32`` array (counts)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Library sizes and CPM normalisation (needed for graph)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    # guard against empty cells (should be extremely rare)
    libsize[libsize == 0] = 1.0

    cpm = X_arr / libsize * 1e4                       # CPM‑like scaling
    log_norm = np.log1p(cpm).astype(np.float32)       # log‑CPM used for graph

    # --------------------------------------------------------------
    # 2️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(2000, n_genes)
    else:
        n_hvg = min(int(n_hvg), n_genes)

    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)
    if verbose:
        print(f"[magic_denoise] HVG selection → {len(hvg_idx)} genes")

    # --------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on log‑CPM HVGs (reverse‑normalisation)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph_data = log_norm[:, hvg_idx]               # (cells, n_hvg)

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
    diff_op = graph.diff_op                        # sparse row‑stochastic

    # --------------------------------------------------------------
    # 4️⃣  FT (or √) transform of the raw counts
    # --------------------------------------------------------------
    if transform == "ft":
        ft_raw = np.sqrt(X_arr) + np.sqrt(X_arr + 1.0)
    else:
        ft_raw = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the transformed data
    # --------------------------------------------------------------
    # For the small PBMC matrix the exact diffusion is fast enough.
    diffused_ft = _diffuse_data(ft_raw, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Blend raw‑FT and diffused‑FT (α‑mixing)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_ft = (1.0 - alpha) * ft_raw + alpha * diffused_ft

    # --------------------------------------------------------------
    # 7️⃣  Inverse FT (or √) → estimate of sqrt(counts)
    # --------------------------------------------------------------
    if transform == "ft":
        sqrt_est = _inverse_freeman_tukey(blended_ft)
    else:
        sqrt_est = blended_ft
    sqrt_est = np.maximum(sqrt_est, 0.0)

    # --------------------------------------------------------------
    # 8️⃣  Normalise each cell by the total √‑signal, then back‑transform
    # --------------------------------------------------------------
    row_sum_sqrt = sqrt_est.sum(axis=1, keepdims=True)
    row_sum_sqrt[row_sum_sqrt == 0] = 1.0
    sqrt_norm = sqrt_est / row_sum_sqrt                     # fractions

    raw_from_ft = (sqrt_norm ** 2) * libsize                # back to counts

    # --------------------------------------------------------------
    # 9️⃣  SECOND TRACK – diffuse the log‑CPM matrix directly
    # --------------------------------------------------------------
    diffused_log = _diffuse_data(log_norm, diff_op, t)
    cpm_pred = np.expm1(diffused_log)                       # CPM estimate
    raw_from_log = cpm_pred * libsize / 1e4                 # back to counts

    # --------------------------------------------------------------
    # 🔟  Combine the two tracks (γ‑mixing)
    # --------------------------------------------------------------
    gamma = float(gamma)
    gamma = np.clip(gamma, 0.0, 1.0)
    denoised = gamma * raw_from_ft + (1.0 - gamma) * raw_from_log

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional aggressive shrinkage of tiny positives
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final safety checks and return
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)          # non‑negative
    # Cast to float64 – the evaluation code expects a NumPy array of any
    # floating type, but float64 is the most stable choice.
    return denoised.astype(np.float64, copy=False)
