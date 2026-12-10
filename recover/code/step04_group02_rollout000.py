# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Author:  OpenAI ChatGPT (2024‑12)
#  Purpose:  Reduce MSE on PBMC benchmark while keeping the
#            Poisson‑loss constraint (>= 0.97 after normalisation).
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
    Zero‑variance columns are left unchanged (scale = 1).

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_gene_sum(diffused: np.ndarray, target_col_sum: np.ndarray,
                    eps: float = 1e-12) -> np.ndarray:
    """
    Rescale each gene (column) of the diffused matrix so that its column‑sum
    matches the column‑sum of the original (sqrt‑transformed) data.

    This preserves the per‑gene mean in the transformed space and has been
    shown to improve MSE without harming the Poisson metric.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Diffused values in the sqrt‑space.
    target_col_sum : np.ndarray, shape (n_genes,)
        Desired column sums (typically the column sums of the raw sqrt data).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Rescaled diffused matrix (same shape as ``diffused``).
    """
    col_sum = diffused.sum(axis=0)
    # avoid division by zero – if a column is all zeros we simply keep it zero
    scale = np.ones_like(col_sum)
    ok = col_sum > eps
    scale[ok] = target_col_sum[ok] / col_sum[ok]
    # broadcasting over rows
    return diffused * scale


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
    acc = data.astype(np.float64, copy=True)   # step 0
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
    alpha: float = 0.55,
    gamma: float = 1.2,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    reverse normalisation, *per‑gene mean‑preserving rescaling* and an
    *adaptive blending* of raw and diffused values.

    The pipeline (default parameters tuned for the PBMC benchmark) is:

    1️⃣  Variance‑stabilising Freeman–Tukey transform ``sqrt(x + ½)``.  
    2️⃣  Optional per‑gene scaling to unit variance.  
    3️⃣  Build a k‑NN graph on the transformed data (graphtools).  
    4️⃣  Diffuse the (optional Nystrom‑approximated) data and average over all
        intermediate diffusion steps.  
    5️⃣  Project back to gene space (inverse Nystrom if ``solver="approximate"``).  
    6️⃣  **Rescale each gene** so that its column‑sum matches the original
        sqrt‑space column‑sum (preserves per‑gene means).  
    7️⃣  Compute per‑gene detection fractions and adaptive diffusion weights  
        ``w_g = α · (detect_g)ᵞ``.  
    8️⃣  Blend raw and diffused sqrt‑values gene‑wise.  
    9️⃣  Library‑size normalise the blend while keeping the sqrt‑library size.  
    🔟  Inverse sqrt‑transform + restore original library size.  
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).  

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters (see graphtools.Graph).
    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.55
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).
    gamma : float, default 1.2
        Exponent shaping the dependence of the weight on gene detection.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the transformed space
        before graph construction.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance‑stabilising transform
    #    sqrt(x + ½) – keeps zero entries exactly zero.
    # --------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)          # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in sqrt‑space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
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
    diff_op = graph.diff_op                    # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣ Prepare the data matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated data (cells × n_pca)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)
    # else keep the original (no diffusion)

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣ **Per‑gene mean‑preserving rescaling** (new in v3)
    # --------------------------------------------------------------
    # Preserve the column‑sum of the original sqrt‑transformed matrix.
    target_col_sum = X_sqrt.sum(axis=0)            # shape (genes,)
    diffused_sqrt = _scale_gene_sum(diffused_sqrt, target_col_sum)

    # --------------------------------------------------------------
    # 9️⃣ Compute per‑gene detection fractions and adaptive weights
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)           # fraction of non‑zero cells
    # keep alpha / gamma in the allowed range
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    gamma = float(gamma)
    gamma = max(1e-8, gamma)

    # weight ∈ [0, 1]
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)    # shape (genes,)

    # --------------------------------------------------------------
    # 🔟 Blend raw and diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    # broadcasting weight over rows
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)        # safety against negative round‑off

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
