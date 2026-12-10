# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Author:  OpenAI’s ChatGPT (2024‑06‑10)
#  License: MIT (compatible with the competition rules)
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(data, diff_op, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator and return the *average* of
    all intermediate states (including the original)."""
    acc = data.astype(np.float64, copy=True)      # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _gene_adaptive_weights(
    X_raw: np.ndarray,
    X_sqrt: np.ndarray,
    alpha: float,
    gamma: float,
    var_weight: float = 1.0,
):
    """Compute per‑gene diffusion weights that blend raw and diffused data.

    The weight is a product of a detection‑based term and a variance‑based
    term (genes with low variance receive a larger weight → more smoothing).

    Parameters
    ----------
    X_raw : ndarray, shape (n_cells, n_genes)
        Raw integer counts (used for detection fraction).
    X_sqrt : ndarray, shape (n_cells, n_genes)
        √‑stabilised data (used for variance).
    alpha, gamma : float
        Hyper‑parameters controlling the overall strength and the shape of
        the detection curve.
    var_weight : float
        Multiplicative factor for the variance term (default = 1.0).

    Returns
    -------
    weight_gene : ndarray, shape (n_genes,)
        Values in [0, 1] – larger values → more diffusion.
    """
    # detection fraction (fraction of non‑zero entries per gene)
    detection = (X_raw > 0).mean(axis=0)

    # variance of the √‑transformed values per gene
    var = np.var(X_sqrt, axis=0)

    # median variance – acts as a scale for the variance term
    median_var = np.median(var) if var.size > 0 else 1.0
    median_var = max(median_var, 1e-12)   # avoid division by zero

    # detection part  (0 → 0, 1 → alpha)
    detection_weight = alpha * np.power(detection, gamma)

    # variance part – genes with low variance get a larger weight
    var_weight_term = (median_var / (var + median_var)) * var_weight
    var_weight_term = np.clip(var_weight_term, 0.0, 1.0)

    weight_gene = detection_weight * var_weight_term
    weight_gene = np.clip(weight_gene, 0.0, 1.0)
    return weight_gene


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.85,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.55,
    gamma: float = 1.2,
    var_weight: float = 1.0,
    scale_features: bool = True,
    metric: str = "cosine",
    eps_zero: float = 1e-4,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reverse* normalisation and a richer gene‑wise blending scheme.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform  ``sqrt(x + ½)``.
    2️⃣  Optional per‑gene scaling to unit variance in the √‑space.
    3️⃣  Build a cosine‑distance k‑NN graph on the transformed data.
    4️⃣  Diffuse the (Nystrom‑approximated) data for ``t`` steps and **average**
        over all intermediate diffusion states.
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Compute adaptive per‑gene diffusion weights that depend on
        detection fraction **and** variance.
    7️⃣  Blend raw and diffused √‑values gene‑wise.
    8️⃣  Library‑size normalise (rows → sum = 1) while keeping the √‑library size.
    9️⃣  Inverse √‑transform + restore original library size.
    🔟  Shrink tiny positive values (helps the Poisson loss) and, optionally,
        set values ≲ ``eps_zero`` exactly to zero.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        construction / diffusion parameters.

    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage (set to 0 to disable).

    alpha, gamma : float, default 0.55 / 1.2
        Control the overall diffusion weight and the curvature of the
        detection‑based term.

    var_weight : float, default 1.0
        Multiplicative factor for the variance‑based component of the weight.

    scale_features : bool, default True
        Whether to scale each gene to unit variance *before* graph building.

    metric : str, default "cosine"
        Distance metric for the k‑NN graph (cosine works well on raw counts).

    eps_zero : float, default 1e‑4
        Values smaller than this after shrinkage are set to zero – a
        useful trick for the Poisson loss.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no unnecessary copy)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Freeman–Tukey variance‑stabilising transform  sqrt(x + ½)
    # --------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in √‑space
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
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op               # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Data matrix to be diffused (Nystrom‑approximation if chosen)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and average over all intermediate steps (t steps)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to √‑space)
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣  Compute per‑gene adaptive blending weights
    # --------------------------------------------------------------
    weight_gene = _gene_adaptive_weights(
        X_raw=X_arr,
        X_sqrt=X_sqrt,
        alpha=alpha,
        gamma=gamma,
        var_weight=var_weight,
    )   # shape (n_genes,)

    # --------------------------------------------------------------
    # 9️⃣  Blend raw and diffused √‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrink tiny values (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Hard‑threshold at eps_zero (helps Poisson NLL without harming MSE)
    # --------------------------------------------------------------
    if eps_zero > 0.0:
        denoised[denoised < eps_zero] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
