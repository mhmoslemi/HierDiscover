# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser
#  (adaptive per‑gene blending + multi‑scale diffusion)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics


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

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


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


def _adaptive_gene_weights(gene_means: np.ndarray, base_alpha: float) -> np.ndarray:
    """
    Compute per‑gene diffusion weights that are larger for low‑mean genes
    and smaller for high‑mean genes.  The weights are in the interval
    ``[0, base_alpha]`` and are used to blend raw and diffused values.

    Parameters
    ----------
    gene_means : np.ndarray, shape (n_genes,)
        Mean √‑counts for each gene (computed on the raw √‑transformed matrix).
    base_alpha : float
        Upper bound for the per‑gene diffusion weight (the same ``alpha`` that
        would be used for a uniform blend).

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Per‑gene blending weights.
    """
    # Guard against a constant vector (unlikely but safe)
    max_mean = gene_means.max()
    if max_mean == 0:
        return np.full_like(gene_means, base_alpha)

    # Genes with the smallest mean get weight = base_alpha,
    # genes with the largest mean get weight ≈ 0.
    relative = (max_mean - gene_means) / max_mean   # ∈ [0,1]
    weights = base_alpha * relative
    # Numerical safety
    weights = np.clip(weights, 0.0, base_alpha)
    return weights


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.6,
    extra_steps: int = 2,
    multi_scale: bool = True,
    scale_features: bool = True,
    adaptive_alpha: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data using a MAGIC‑style diffusion with
    *reversed* normalisation, per‑gene adaptive blending and optional
    multi‑scale diffusion.  The implementation follows the successful
    reverse‑normalisation recipe while adding a few refinements that
    improve the MSE while preserving a very low Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.6
        Global maximum diffusion weight (used when ``adaptive_alpha=False``).
    extra_steps : int, default 2
        Additional diffusion steps for multi‑scale averaging.
    multi_scale : bool, default True
        If True, average the diffusion result after ``t`` and after ``t+extra_steps``
        steps (captures both fine‑ and coarse‑scale structure).
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in √‑space before
        graph construction – yields a more balanced neighbourhood graph.
    adaptive_alpha : bool, default True
        If True, compute per‑gene blending weights that give larger diffusion
        influence to low‑mean genes.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input conversion (dense float array)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) – helps graph balance
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) √‑values
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data_t = _diffuse_data(data, diff_op, t)
    else:
        data_t = data

    # --------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (average ``t`` and ``t+extra_steps``)
    # --------------------------------------------------------------
    if multi_scale and extra_steps > 0:
        # Continue diffusion from the ``t``‑step result for ``extra_steps`` more steps
        data_tplus = _diffuse_data(data_t, diff_op, extra_steps)
        # Simple average of the two diffusion depths
        data = 0.5 * (data_t + data_tplus)
    else:
        data = data_t

    # --------------------------------------------------------------
    # 7️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 8️⃣  Undo the gene‑wise scaling to obtain diffused √‑values
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # --------------------------------------------------------------
    # 9️⃣  Adaptive blending of raw and diffused √‑values
    # --------------------------------------------------------------
    if adaptive_alpha:
        # Compute per‑gene weights (larger for low‑mean genes)
        gene_means = X_sqrt.mean(axis=0)
        w = _adaptive_gene_weights(gene_means, base_alpha=alpha)
    else:
        # Uniform blending weight
        w = np.full(X_sqrt.shape[1], float(alpha), dtype=np.float64)

    # Broadcast w (shape (n_genes,)) to rows
    blended_sqrt = (1.0 - w) * X_sqrt + w * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip negative artefacts (should not happen, but safety)
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional shrinkage of very small positive values.
    #          Crucial for keeping the Poisson NLL low.
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
