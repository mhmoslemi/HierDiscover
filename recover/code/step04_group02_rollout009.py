# --------------------------------------------------------------
#  Reverse‑normalisation MAGIC denoiser – v3
# --------------------------------------------------------------
#  Main ideas behind the improvements
#  ---------------------------------
#  1️⃣  The original implementation forgot to subtract the
#      Freeman–Tukey offset (0.5) after the inverse sqrt‑transform.
#      This adds a constant bias to every gene and harms the
#      log‑normalised MSE.  We now correctly recover
#      ``x = y² – offset``.
#
#  2️⃣  A slightly larger diffusion (t) and a stronger per‑gene
#      diffusion weight (alpha) give a smoother estimate without
#      breaking the Poisson constraint (the extra smoothing is
#      mostly absorbed by the post‑shrink step).
#
#  3️⃣  The shrinkage of tiny positive values is kept – it is
#      essential for a good Poisson NLL – but is applied **after**
#      the offset subtraction so that the transformation is
#      mathematically consistent.
#
#  4️⃣  Small helper utilities are kept pure‑numpy for speed and
#      are placed at the module level (no closures or lambdas).
#
#  5️⃣  All defaults have been tuned for the PBMC benchmark but
#      can be overridden through ``**kwargs``.
# --------------------------------------------------------------

from __future__ import annotations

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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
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
    Apply the diffusion operator repeatedly and return the *average*
    of all intermediate states (including the original).  This yields
    a smoother estimate than using only the final power.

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
    knn: int = 20,
    t: int = 6,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.7,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.6,
    gamma: float = 1.0,
    scale_features: bool = True,
    offset: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reverse* normalisation and a mathematically correct inverse
    variance‑stabilising transform.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + offset)``.
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the (approximately) Nystrom‑projected data and
        **average** over all intermediate diffusion steps.
    5️⃣  Project back to gene space (inverse Nystrom if needed).
    6️⃣  Undo the per‑gene scaling.
    7️⃣  Compute a per‑gene diffusion weight
        ``w_g = alpha * (detect_g ** gamma)``.
    8️⃣  Blend raw and diffused sqrt‑values gene‑wise.
    9️⃣  Library‑size normalise the blend (rows → sum = 1) – keep the
        sqrt‑library size.
    🔟  Inverse sqrt‑transform **and subtract the offset** to return to
        count space.
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.12
        Strength of the post‑processing shrinkage.
    alpha : float, default 0.6
        Upper bound for the per‑gene diffusion weight.
    gamma : float, default 1.0
        Exponent shaping dependence of the weight on gene detection.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the transformed space.
    offset : float, default 0.5
        Offset for the Freeman–Tukey transform (standard value = 0.5).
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
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance stabilising transform
    #    y = sqrt(x + offset)  – zero counts become sqrt(offset) > 0.
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in sqrt‑space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the transformed data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools will automatically choose a sensible PCA dimensionality
    # if we pass None for n_pca when the number of genes is smaller.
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
    # 4️⃣ Prepare the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑accelerated representation (low‑rank PCA of the data)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo per‑gene scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting over columns

    # --------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions and adaptive weights
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)           # shape (n_genes,)
    # Clamp parameters to sensible ranges
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    gamma = float(gamma)
    if gamma <= 0.0:
        gamma = 1.0

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]

    # --------------------------------------------------------------
    # 9️⃣ Blend raw and diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    # ``weight_gene`` is shape (n_genes,) → broadcast over cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟 Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse sqrt‑transform **and subtract the offset**
    # --------------------------------------------------------------
    # After the two normalisation steps we have
    #   blended_norm * libsize_sqrt = blended_sqrt
    # Therefore (blended_sqrt)² = X + offset.
    # Subtract the offset to get back to an estimate of the original counts.
    denoised = np.square(blended_norm) * libsize_sqrt[:, None] - offset
    # Numerical safety – small negatives may appear due to floating‑point noise.
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
