# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Dependencies:
#      numpy, scipy, scikit‑learn, scprep, graphtools, anndata
# --------------------------------------------------------------

import numpy as np
from scipy import sparse
import sklearn.metrics
import scprep
import scprep.utils
import scprep.normalize
import graphtools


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
    Apply the diffusion operator `diff_op` repeatedly `n_iter` times and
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


def _calc_gene_weights(
    X_raw,
    detection_alpha: float,
    detection_gamma: float,
    overdisp_delta: float,
    eps: float = 1e-12,
):
    """
    Compute per‑gene diffusion weights based on detection fraction
    and gene‑wise over‑dispersion.

    Parameters
    ----------
    X_raw : np.ndarray (cells × genes)
        Raw integer counts.
    detection_alpha : float
        Upper bound for the diffusion weight (0–1).
    detection_gamma : float
        Exponent for detection dependence.
    overdisp_delta : float
        Exponent for over‑dispersion dependence.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    weight_gene : np.ndarray, shape (n_genes,)
        Values in [0, 1] – higher means “use more of the diffused signal”.
    """
    # detection = fraction of cells with a non‑zero count
    detection = (X_raw > 0).mean(axis=0)

    # gene‑wise mean / variance (raw counts)
    mean_expr = X_raw.mean(axis=0)
    var_expr = X_raw.var(axis=0)

    # over‑dispersion (variance / mean); guard against zero mean
    overdisp = var_expr / (mean_expr + eps)

    # normalise over‑dispersion to [0, 1]
    od_min = overdisp.min()
    od_max = overdisp.max()
    overdisp_norm = (overdisp - od_min) / (od_max - od_min + eps)

    # combine detection and over‑dispersion
    w = detection_alpha * (detection ** detection_gamma) * (overdisp_norm ** overdisp_delta)
    w = np.clip(w, 0.0, 1.0)
    return w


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
    # diffusion‑weighting parameters
    alpha: float = 0.5,        # upper bound for per‑gene weight
    gamma: float = 1.0,        # detection exponent
    delta: float = 0.5,        # over‑dispersion exponent
    # shrinkage parameter
    beta_shrink: float = 0.10,
    # variance‑stabilising transform
    offset: float = 0.5,       # sqrt(x + offset)
    # feature‑scaling flag
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reverse* normalisation, per‑gene adaptive blending and a proper
    inverse‑sqrt transformation.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey (≈√(x+½)) variance‑stabilising transform.
    2️⃣  Optional per‑gene scaling to unit variance (helps graph construction).
    3️⃣  Build a k‑NN graph (graphtools) on the transformed data.
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Compute a per‑gene diffusion weight that combines detection
        and over‑dispersion.
    7️⃣  Blend raw and diffused transformed values gene‑wise.
    8️⃣  Row‑wise library‑size normalise the blend (rows → sum = 1) – we keep
        the square‑root‑scale library size.
    9️⃣  Inverse the √‑transform **and** remove the offset.
    🔟  Optional shrinkage of tiny positive values (crucial for the Poisson metric).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    alpha, gamma, delta : diffusion‑weighting hyper‑parameters (see above).
    beta_shrink : strength of the post‑processing shrinkage.  Set to 0 to disable.
    offset : additive constant inside the square‑root transform (default 0.5).
    scale_features : if True, each gene is scaled to unit variance before graph construction.
    verbose : whether to print progress messages.
    **kwargs : ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Freeman–Tukey (sqrt) variance stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)   # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in sqrt‑space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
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
    # 4️⃣  Choose the matrix that will be diffused (Nystrom approx or dense)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back into gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo per‑gene scaling → back to sqrt‑space
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣  Compute per‑gene adaptive diffusion weights
    # --------------------------------------------------------------
    weight_gene = _calc_gene_weights(
        X_raw=X_arr,
        detection_alpha=alpha,
        detection_gamma=gamma,
        overdisp_delta=delta,
    )

    # --------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalise the blend (rows → sum = 1) – keep
    #      the sqrt‑library size for the inverse transform.
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # each row now sums to 1, libsize_sqrt = original row sum in sqrt‑space

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse the sqrt‑transform **and** remove the offset.
    #      Because `blended_norm * libsize_sqrt == blended_sqrt`,
    #      we can safely compute (blended_sqrt)² – offset.
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm * libsize_sqrt[:, None]) - offset
    # Clip any accidental negatives that may arise from diffusion artefacts
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
