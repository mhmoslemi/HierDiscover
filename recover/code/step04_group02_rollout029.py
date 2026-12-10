# --------------------------------------------------------------
#  MAGIC‑plus : reverse‑normalisation diffusion denoiser
# --------------------------------------------------------------
#  Dependencies – all are allowed by the competition rules
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import sklearn.metrics

# --------------------------------------------------------------
#  Helper utilities
# --------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.
    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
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
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return the *average* of all intermediate states (including the original).
    This yields a smoother estimate than using only the final power.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _select_hvg(X_counts: np.ndarray,
                min_detection: float = 0.01,
                n_hvg: int = 2000,
                random_state=None):
    """
    Choose highly‑variable genes based on the log‑normalized dispersion.
    The algorithm follows the classic Seurat/Scanpy pipeline:
    1) library‑size normalise to CPM (10 000), 2) log1p, 3) compute mean/var,
    4) dispersion = var/mean, 5) keep the top `n_hvg` genes that are detected
       in at least `min_detection` fraction of cells.

    Returns
    -------
    hvg_idx : np.ndarray, shape (n_hvg_selected,)
        Column indices of the selected genes.
    """
    # 1) CPM (counts per 10 000)
    libsize = X_counts.sum(axis=1, keepdims=True).astype(np.float64)
    # avoid division by zero for empty cells
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4

    # 2) log1p
    X_log = np.log1p(X_cpm)

    # 3) detection fraction
    detection = (X_counts > 0).mean(axis=0)

    # filter very low‑detected genes – they would give unstable dispersion
    keep = detection >= min_detection
    if not np.any(keep):
        # fall back to all genes if nothing passes the threshold
        keep = np.arange(X_counts.shape[1], dtype=bool)

    # 4) dispersion
    mean = X_log.mean(axis=0)
    var = X_log.var(axis=0)
    dispersion = var / (mean + 1e-12)

    # 5) pick top‑n HVGs among the kept genes
    candidate_idx = np.where(keep)[0]
    if len(candidate_idx) <= n_hvg:
        hvg_idx = candidate_idx
    else:
        # sort by dispersion, descending
        order = np.argsort(dispersion[candidate_idx])[-n_hvg:]
        hvg_idx = candidate_idx[order]

    return hvg_idx


# --------------------------------------------------------------
#  Main denoiser
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 5,
    n_pca: int = 50,
    n_hvg: int = 2000,
    min_detection: float = 0.01,
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.4,
    gamma: float = 1.0,
    scale_hvg: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion that
    (i) builds the neighbour graph from a set of highly‑variable genes,
    (ii) averages over all intermediate diffusion steps,
    (iii) blends the diffused and raw data with a gene‑wise weight that
         depends on detection rate,
    (iv) reverses the library‑size normalisation (square‑root transform)
    and (v) optionally shrinks tiny positive values (crucial for Poisson loss).

    The workflow is deliberately designed to maximise the log‑normalised
    MSE while still respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Standard graphtools graph parameters (see graphtools.Graph).

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the graph.

    min_detection : float, default 0.01
        Minimum fraction of cells a gene must be detected in to be
        considered for the HVG set.

    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha, gamma : float
        Gene‑wise diffusion weight = ``alpha * detection**gamma``.
        ``alpha`` caps the maximal weight (0 → no diffusion, 1 → full diffusion).

    scale_hvg : bool, default True
        If True, scale the HVG features to unit variance before graph
        construction (helps genes with large dynamic range).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (no copy if already suitable)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform  (Freeman–Tukey)
    # --------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)               # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Build a cell‑graph from highly‑variable genes (HVGs)
    # --------------------------------------------------------------
    #   a) select HVGs on the *log‑normalised* space (standard practice)
    hvg_idx = _select_hvg(
        X_counts=X_arr,
        min_detection=min_detection,
        n_hvg=n_hvg,
        random_state=random_state,
    )
    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs (out of {n_genes})")

    #   b) extract the sqrt‑transformed HVG matrix
    X_hvg = X_sqrt[:, hvg_idx]

    #   c) optional per‑gene scaling (unit variance)
    if scale_hvg:
        X_hvg_scaled, hvg_scales = _scale_features(X_hvg)
    else:
        X_hvg_scaled = X_hvg
        hvg_scales = np.ones(len(hvg_idx), dtype=np.float64)

    #   d) graph construction
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg_scaled,
        n_pca=n_pca if X_hvg_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the *full* sqrt‑matrix using the cell‑graph
    # --------------------------------------------------------------
    if t > 0:
        diffused_sqrt = _diffuse_data_average(X_sqrt, diff_op, t)
    else:
        diffused_sqrt = X_sqrt.copy()          # no diffusion

    # --------------------------------------------------------------
    # 4️⃣  Gene‑wise blending of raw and diffused values
    # --------------------------------------------------------------
    # detection fraction per gene (used for adaptive blending)
    detection = (X_arr > 0).mean(axis=0)        # shape (n_genes,)

    # clip alpha/gamma to sensible ranges
    alpha = float(alpha)
    alpha = max(0.0, min(alpha, 1.0))
    gamma = float(gamma)
    gamma = max(1e-6, gamma)                   # avoid exactly zero

    weight_gene = alpha * np.power(detection, gamma)   # ∈ [0,α]
    weight_gene = np.clip(weight_gene, 0.0, 1.0)        # safety

    # broadcasting: (cells, genes) ← (cells, genes)
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 5️⃣  Reverse normalisation (library‑size normalise → sqrt‑library‑size)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )

    # --------------------------------------------------------------
    # 6️⃣  Inverse sqrt‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    # numerical safety – no negative counts
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 7️⃣  Optional shrinkage of tiny positive values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Shrinkage of tiny values (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 8️⃣  Return dense array of the same shape as the input
    # --------------------------------------------------------------
    return denoised
