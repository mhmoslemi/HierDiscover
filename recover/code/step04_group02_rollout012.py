# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse

# ------------------------------------------------------------------
#  Helper utilities
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Gene‑wise shrinkage of tiny positive entries.
    For each element x>0 the transformation
        x -> x**2 / (x + β_g)
    is applied, where β_g is a positive scalar that can differ per gene.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : np.ndarray, shape (n_genes,)
        Positive shrinkage strengths per gene.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with compressed small values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)

    # broadcast β over rows
    beta = beta[np.newaxis, :]   # (1, n_genes)
    pos = X > 0
    x = X[pos]
    b = beta[pos]

    out[pos] = (x * x) / (x + b)
    return out


def _diffuse_data_average(data, diff_op, n_iter: int):
    """
    Repeatedly apply a row‑stochastic diffusion operator and return the *average*
    of the whole trajectory (including the initial state).  This is a cheap way
    to obtain a smoother estimate than using the final power of ``diff_op`` only.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Cell‑by‑feature matrix on which diffusion is performed.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps to average over.

    Returns
    -------
    np.ndarray
        The trajectory‑averaged matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)  # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns keep scale = 1.

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _compute_gene_weights(
    detection: np.ndarray,
    mean_expr: np.ndarray,
    alpha: float,
    gamma: float,
    delta: float,
):
    """
    Combine detection fraction and mean expression into a per‑gene diffusion
    weight in the interval [0, 1].

    w_g = α·(det_g)^γ  +  δ·(mean_g / max(mean))
    """
    # normalise mean expression to the interval (0,1]
    max_mean = mean_expr.max()
    if max_mean < 1e-12:
        max_mean = 1.0
    mean_norm = mean_expr / max_mean

    w = alpha * np.power(detection, gamma) + delta * mean_norm
    w = np.clip(w, 0.0, 1.0)
    return w


# ------------------------------------------------------------------
#  Main denoiser
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = None,
    t: int = 6,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    offset: float = 0.5,
    alpha: float = 0.45,
    gamma: float = 1.0,
    delta: float = 0.2,
    scale_features: bool = True,
    metric: str = "euclidean",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion with
    reverse normalisation and gene‑wise adaptive blending.

    The pipeline (with the default parameters tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + offset)``.
    2️⃣  (Optional) scale each gene to unit variance in the transformed space.
    3️⃣  Build a k‑NN graph on the transformed data (cosine or Euclidean distance).
    4️⃣  Diffuse the data for ``t`` steps and **average** over the whole trajectory.
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Compute per‑gene diffusion weights that combine detection fraction and
        mean expression.
    7️⃣  Blend raw and diffused values gene‑wise.
    8️⃣  Library‑size normalise the blend (rows → sum = 1) while preserving the
        sqrt‑library size.
    9️⃣  Invert the Freeman‑Tukey transform **exactly** (square and subtract
        ``offset``).
    🔟  Gene‑wise shrinkage of tiny positive values (crucial for Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, optional
        Number of neighbours for the graph.  If ``None`` a data‑driven default
        ``max(10, int(np.sqrt(n_cells)))`` is used.
    t : int, default 6
        Number of diffusion steps to average over.
    n_pca : int, default 50
        Number of PCA components used by graphtools (set to ``None`` if the
        number of features is smaller).
    solver : {"approximate","exact"}, default "approximate"
        Whether to use the Nystrom (approximate) diffusion operator.
    decay : float, default 0.9
        Decay parameter for the graph (larger → more long‑range connectivity).
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building the
        graph (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Random seed for graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    beta_shrink : float, default 0.12
        Global strength of the post‑processing shrinkage.  Set to ``0`` to disable.
    offset : float, default 0.5
        Offset used in the Freeman–Tukey transform (``sqrt(x + offset)``).
    alpha, gamma, delta : float, default 0.45, 1.0, 0.2
        Parameters that shape the per‑gene diffusion weight:
        ``w = α·det^γ + δ·(mean / max(mean))``.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance before graph construction.
    metric : {"euclidean","cosine"}, default "euclidean"
        Distance metric for the k‑NN graph.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Freeman–Tukey variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the transformed data
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose data representation for diffusion (approximate vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated low‑dim representation
        data_for_diff = graph.data_nu
        use_approx = True
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)
        use_approx = False

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse & average over the whole trajectory
    # ------------------------------------------------------------------
    if t > 0:
        data_for_diff = _diffuse_data_average(data_for_diff, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Bring the diffused data back to gene space
    # ------------------------------------------------------------------
    if use_approx:
        diffused_scaled = graph.inverse_transform(data_for_diff, columns=None)
    else:
        diffused_scaled = data_for_diff
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Compute adaptive per‑gene diffusion weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells with >0 counts
    mean_expr = X_arr.mean(axis=0)                # raw mean expression per gene

    # ensure the hyper‑parameters are in a sensible range
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)

    gamma = float(gamma)
    if gamma <= 0.0:
        gamma = 1.0

    delta = float(delta)
    delta = max(0.0, delta)

    weight_gene = _compute_gene_weights(
        detection, mean_expr, alpha=alpha, gamma=gamma, delta=delta
    )   # shape (n_genes,)

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values (gene‑wise)
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – retain sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # blended_norm : (cells,genes), libsize_sqrt : (cells,)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Exact inverse Freeman–Tukey transform
    # ------------------------------------------------------------------
    # (blended_norm * libsize_sqrt[:,None])  ==  blended_sqrt
    denoised = (blended_norm * libsize_sqrt[:, None]) ** 2 - offset
    # Numerical safety: small negative numbers → 0
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # shrinkage strength is larger for low‑detectability genes
        # (β_g = β_global * (1 – detection_g) + ϵ)
        beta_gene = beta_shrink * (1.0 - detection) + 1e-6
        if verbose:
            print("[magic_denoise] Applying gene‑wise shrinkage "
                  "(beta_global = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_gene)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
