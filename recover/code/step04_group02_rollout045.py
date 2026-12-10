# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    eps : float
        Numerical threshold below which a column is considered zero‑variance.

    Returns
    -------
    X_scaled : np.ndarray
        Matrix with unit‑variance columns.
    scale : np.ndarray
        Vector of scaling factors (std dev of each column, 1 for zero‑variance).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return the *average* of all intermediate states (including the original).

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


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.5,
    gamma: float = 1.0,
    scale_features: bool = True,
    offset: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *true* reverse normalisation (sqrt‑library‑size scaling).

    The workflow (defaults tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + offset)``.
    2️⃣  Normalise each cell by the square‑root of its library size.
    3️⃣  Optional per‑gene unit‑variance scaling (helps the diffusion).
    4️⃣  Build a k‑NN graph on the transformed data.
    5️⃣  Diffuse the (optionally Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.
    6️⃣  Undo the per‑gene scaling.
    7️⃣  Compute a per‑gene diffusion weight:
           ``w_g = alpha * (detect_g ** gamma)`` where ``detect_g`` is the
           fraction of cells with a non‑zero count for gene *g*.
    8️⃣  Blend raw and diffused normalised values using ``w_g``.
    9️⃣  Inverse the √‑library‑size normalisation and the Freeman–Tukey
        transform (subtract ``offset`` after squaring).
    🔟  Optional shrinkage of tiny positive values (crucial for Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters (see ``graphtools.Graph``).

    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.5
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).

    gamma : float, default 1.0
        Exponent shaping the dependence of the weight on gene detection.
        ``gamma>1`` makes the weight rise more steeply for well‑detected genes.

    scale_features : bool, default True
        If True, each gene is scaled to unit variance **after** the √‑library‑size
        normalisation and before graph construction.

    offset : float, default 0.5
        Offset used in the Freeman–Tukey transform ``sqrt(x + offset)``.
        ``0.5`` is the standard choice for Poisson data.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Normalise each cell by √(library size)
    # ------------------------------------------------------------------
    # Library size = total counts per cell (raw, not sqrt‑transformed)
    libsize = X_arr.sum(axis=1).astype(np.float64)
    # Guard against empty cells (should not happen in practice)
    eps = 1e-12
    libsize = np.maximum(libsize, eps)
    sqrt_libsize = np.sqrt(libsize)[:, None]          # shape (cells, 1)

    # Normalised √‑data (rows sum to ≈1 after division by √L)
    X_norm = X_sqrt / sqrt_libsize

    # ------------------------------------------------------------------
    # 3️⃣ Optional per‑gene scaling (unit variance) – improves graph quality
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_norm)
    else:
        X_scaled = X_norm
        gene_scale = np.ones(X_norm.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣ Prepare the matrix to be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse and average over all intermediate diffusion steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)
    # else: keep the original matrix (no diffusion)

    # ------------------------------------------------------------------
    # 7️⃣ Project back to gene space if we used the Nystrom approximation
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣ Undo gene‑wise scaling (now back in the √‑library‑size normalised space)
    # ------------------------------------------------------------------
    diffused_norm = diffused_scaled * gene_scale  # broadcasting over columns

    # ------------------------------------------------------------------
    # 9️⃣ Compute per‑gene detection fractions and adaptive weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # shape (n_genes,)
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    gamma = float(gamma)
    gamma = max(gamma, 1e-6)  # avoid division‑by‑zero in power
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety

    # ------------------------------------------------------------------
    # 🔟 Blend raw and diffused normalised values gene‑wise
    # ------------------------------------------------------------------
    # Broadcast the gene‑wise weight to cells (cells × genes)
    w = weight_gene[None, :]          # shape (1, genes)
    blended_norm = (1.0 - w) * X_norm + w * diffused_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse the √‑library‑size normalisation and the Freeman–Tukey transform
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm * sqrt_libsize) - offset
    # Numerical safety – negative values can appear due to the subtraction
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (improves Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
