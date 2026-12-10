# --------------------------------------------------------------
#  MAGIC‑2: Correlation‑aware, weighted‑diffusion denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """Scale each column (gene) to unit standard deviation (zero‑variance columns stay 1)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_weighted_average(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted average diffusion:
        D = (∑_{i=0}^{n_iter} weight_decay**i · Tⁱ) / (∑ weight_decay**i)
    where T is the row‑stochastic diffusion operator.
    """
    data = np.asarray(data, dtype=np.float64, copy=False)
    cur = data
    w0 = 1.0
    total_weight = w0
    acc = cur * w0
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        wi = weight_decay ** i
        acc += cur * wi
        total_weight += wi
    return acc / total_weight


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,                 # graph decay (used by graphtools)
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.4,                 # maximal diffusion strength
    gamma: float = 1.0,                 # detection‑weight exponent
    scale_features: bool = True,
    offset: float = 0.5,                # Freeman–Tukey offset (√(x+½))
    average_decay: float = 0.5,         # diffusion‑step weighting decay
    preserve_original_libsize: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters (passed to ``graphtools.Graph``).

    beta_shrink : float, default 0.15
        Shrinkage strength for tiny positive values (set to 0 to disable).

    alpha, gamma : float
        Per‑gene diffusion weight: ``w_g = α·(detect_g)^γ·(1‑corr_g)``.
        ``α`` caps the maximal weight (0 → no diffusion, 1 → full diffusion).

    scale_features : bool, default True
        Scale each gene to unit variance in the √‑space before building the graph.

    offset : float, default 0.5
        Offset for the Freeman–Tukey transform.  ``sqrt(x+offset)``.

    average_decay : float, default 0.5
        Exponential decay used for the weighted‑average diffusion
        (smaller → stronger emphasis on early steps).

    preserve_original_libsize : bool, default True
        After the inverse √‑transform each cell is re‑scaled to its
        original library size.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix with fractional (denoised) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare input -------------------------------------------------
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # keep original library sizes (total UMIs per cell)
    orig_libsize = X_arr.sum(axis=1)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Freeman–Tukey) ----------------
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)   # zeros become sqrt(offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling ------------------------------------
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph ----------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic (sparse) diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose data that will be diffused (Nystrom‑approximation) -----
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Weighted‑average diffusion ------------------------------------
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_weighted_average(data, diff_op, t, weight_decay=average_decay)

    # ------------------------------------------------------------------
    # 6️⃣  Back‑transform from Nystrom space (if needed) ----------------
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to √‑space) --------------------
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting over columns

    # ------------------------------------------------------------------
    # 8️⃣  Compute gene‑wise detection and correlation ------------------
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)           # fraction of cells where gene is expressed
    # one‑step neighbour average (same operator that builds the graph)
    X_neighbor = diff_op.dot(X_sqrt)

    # Pearson correlation between raw √ values and the neighbour‑averaged √ values
    mu_X = X_sqrt.mean(axis=0)
    mu_Y = X_neighbor.mean(axis=0)
    Xc = X_sqrt - mu_X
    Yc = X_neighbor - mu_Y
    cov = np.mean(Xc * Yc, axis=0)
    var_X = np.mean(Xc ** 2, axis=0)
    var_Y = np.mean(Yc ** 2, axis=0)
    denom = np.sqrt(var_X * var_Y)
    corr = np.where(denom > 0, cov / denom, 0.0)
    corr = np.clip(corr, 0.0, 1.0)   # keep in [0,1]

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise diffusion weight ------------------------------------
    # ------------------------------------------------------------------
    detection_weight = np.power(detection, gamma)
    weight_gene = alpha * detection_weight * (1.0 - corr)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety

    # ------------------------------------------------------------------
    # 🔟  Blend raw and diffused √‑values --------------------------------
    # ------------------------------------------------------------------
    # broadcasting weight_gene (shape (n_genes,)) across cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse Freeman–Tukey transform ---------------------------
    # ------------------------------------------------------------------
    denoised = np.square(blended_sqrt) - offset
    np.maximum(denoised, 0.0, out=denoised)   # ensure non‑negative

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Restore original library size (optional) -------------------
    # ------------------------------------------------------------------
    if preserve_original_libsize:
        row_sums = denoised.sum(axis=1)
        # avoid division by zero – rows with sum 0 stay zero
        scaling = np.divide(
            orig_libsize,
            row_sums,
            out=np.zeros_like(orig_libsize),
            where=row_sums != 0,
        )
        denoised = denoised * scaling[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink tiny positive values (helps Poisson loss) ----------
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Return ----------------------------------------------------
    # ------------------------------------------------------------------
    return denoised
