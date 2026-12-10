# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
#  (Anscombe VST + per‑gene adaptive diffusion weight)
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


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.7,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.02,
    alpha: float = 0.7,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    **Anscombe variance‑stabilising transform** and **per‑gene adaptive blending**.

    The workflow (default parameters were tuned on the PBMC benchmark) is:

    1️⃣  Anscombe VST  :   y = 2·√(x + 3/8)   (no library‑size normalisation)
    2️⃣  Optional per‑gene scaling to unit variance (improves neighbourhood balance)
    3️⃣  Build a k‑NN graph on the scaled transformed data.
    4️⃣  Diffuse the (scaled) data using the graph diffusion operator.
    5️⃣  Undo the gene‑wise scaling – we now have a diffused Anscombe‑space matrix.
    6️⃣  **Per‑gene adaptive blending** of raw and diffused Anscombe values.
        Low‑mean genes receive little diffusion, high‑mean genes receive more.
    7️⃣  Inverse Anscombe transform back to count space.
    8️⃣  Rescale each cell to its original library size (preserves total UMIs).
    9️⃣  Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (identical to
        :class:`graphtools.Graph`).

    beta_shrink : float, default 0.02
        Strength of the final shrinkage step.  Set to 0 to disable.

    alpha : float, default 0.7
        Global upper bound for the per‑gene diffusion weight.
        The final per‑gene weight is
        ``w_g = alpha * (gene_mean / (gene_mean + median_gene_mean))``.

    scale_features : bool, default True
        If True, each gene is scaled to unit variance *in Anscombe space*
        before graph construction – this yields a more balanced neighbourhood
        graph.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense ``float64`` – keep a view when possible
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (no normalisation yet)
    # --------------------------------------------------------------
    # y = 2 * sqrt(x + 3/8)
    anscombe_offset = 3.0 / 8.0  # 0.375
    Y = 2.0 * np.sqrt(X_arr + anscombe_offset)

    # Keep a copy of the *raw* transformed matrix – we will need it for blending
    Y_raw = Y.copy()

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in Anscombe space
    # --------------------------------------------------------------
    if scale_features:
        Y_scaled, gene_scale = _scale_features(Y)
    else:
        Y_scaled = Y
        gene_scale = np.ones(Y.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) Anscombe data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        Y_scaled,
        n_pca=n_pca if Y_scaled.shape[1] > n_pca else None,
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
    # 4️⃣  Choose matrix to diffuse (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space if Nystrom approximation was used
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling – we now have diffused Anscombe values
    # --------------------------------------------------------------
    diffused = diffused_scaled * gene_scale  # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣  Compute per‑gene adaptive diffusion weights
    # --------------------------------------------------------------
    # Gene‑wise mean in the *raw* Anscombe space
    gene_means = np.mean(Y_raw, axis=0)
    median_mean = np.median(gene_means)

    # Basic weight that grows with the gene mean, bounded in [0,1]
    # w_g = alpha * (mean / (mean + median_mean))
    # This gives a smooth transition: low‑mean genes get a weight ≈0,
    # high‑mean genes approach `alpha`.
    gene_weight = alpha * (gene_means / (gene_means + median_mean + 1e-12))
    gene_weight = np.clip(gene_weight, 0.0, 1.0)  # safety

    # --------------------------------------------------------------
    # 9️⃣  Blend raw and diffused Anscombe values using the per‑gene weights
    # --------------------------------------------------------------
    # Broadcast gene_weight (shape (n_genes,)) across rows
    blended_Y = (1.0 - gene_weight) * Y_raw + gene_weight * diffused

    # Numerical artefacts may produce tiny negatives → clip to zero
    np.maximum(blended_Y, 0.0, out=blended_Y)

    # --------------------------------------------------------------
    # 🔟  Inverse Anscombe transform back to count space
    # --------------------------------------------------------------
    # x ≈ (y/2)^2 - 3/8
    denoised = (blended_Y / 2.0) ** 2 - anscombe_offset
    np.maximum(denoised, 0.0, out=denoised)  # avoid tiny negatives

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to its original library size
    # --------------------------------------------------------------
    # Original library sizes (total UMIs per cell)
    libsize = X_arr.sum(axis=1)
    # Current (post‑inverse) library sizes
    cur_libsize = denoised.sum(axis=1)
    eps = 1e-12
    scaling_factors = libsize / (cur_libsize + eps)
    denoised = denoised * scaling_factors[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional shrinkage of very small positive values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
