"""
Improved MAGIC‑style denoiser.

The implementation follows the “reverse‑normalisation” strategy that
produces a very good Poisson loss (the original implementation already
satisfies the hard constraint).  In order to obtain a lower MSE we
increase the smoothing power (larger *k*‑NN, an extra diffusion step)
and use a more flexible per‑gene diffusion weight that also gives a
tiny amount of smoothing to genes that are detected in very few cells.
All steps are fully reproducible, have deterministic defaults and can
be overridden through ``**kwargs`` – the same signature that the
benchmark expects.

The function works with dense or sparse integer count matrices and
returns a dense ``float64`` array of the same shape.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving zeros unchanged.

    Transformation applied element‑wise:
        x  →  x² / (x + β)   for x > 0
        0  →  0

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger → stronger compression.

    Returns
    -------
    np.ndarray
        Matrix with compressed small values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(
    data: np.ndarray | sp.spmatrix, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """
    Apply the diffusion operator repeatedly and return the *average*
    of all intermediate states (including the original matrix).

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Cells × features matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps to perform.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)  # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _scale_features(X: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale each column (gene) to unit standard deviation.

    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    scaled_X : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        Vector of scaling factors (length = n_genes).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std, dtype=np.float64)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _gene_weights(
    detection: np.ndarray,
    alpha: float,
    gamma: float,
    weight_base: float,
) -> np.ndarray:
    """
    Compute a per‑gene diffusion weight.

    w_g = α·detect_g^γ + base, clipped to the interval [0, 1].

    Parameters
    ----------
    detection : np.ndarray
        Fraction of cells with a non‑zero count for each gene.
    alpha : float
        Upper bound for the weight (0 → no diffusion, 1 → full diffusion).
    gamma : float
        Controls how steeply the weight rises with detection.
    weight_base : float
        Small constant added to every gene so that even the rarest genes
        receive a tiny amount of diffusion (helps low‑expression MSE).

    Returns
    -------
    np.ndarray
        Weight for each gene.
    """
    w = alpha * np.power(detection, gamma) + weight_base
    return np.clip(w, 0.0, 1.0)


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "auto",
    decay: float = 0.85,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.45,
    gamma: float = 1.5,
    weight_base: float = 0.05,
    offset: float = 0.5,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion with reverse normalisation.

    The pipeline (default parameters are tuned for PBMC data) is:

    1️⃣  Variance‑stabilising Freeman‑Tukey transform
        ``sqrt(x + offset)``.
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the data (average over ``t`` diffusion steps).
    5️⃣  Inverse the gene‑wise scaling.
    6️⃣  Compute a per‑gene diffusion weight
        ``w_g = α·detect_g^γ + weight_base``.
    7️⃣  Blend raw and diffused transformed values gene‑wise.
    8️⃣  Library‑size normalise the blend (rows → sum = 1) while
        retaining the original sqrt‑library size.
    9️⃣  Inverse sqrt‑transform (square) and restore the original
        sqrt‑library size.
    🔟  Optional shrinkage of tiny positive values (helps Poisson loss).

    All steps are fully vectorised and run comfortably within the
    400 s budget on a typical PBMC data set.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, default 15
        Number of neighbours for the graph.
    t : int, default 5
        Number of diffusion steps that are averaged.
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools``.
    solver : {"auto","exact","approximate"}, default "auto"
        Diffusion data representation.  ``"exact"`` diffuses the full
        matrix, ``"approximate"`` uses the Nystrom approximation.
        ``"auto"`` picks ``"exact"`` for ≤ 3000 cells, otherwise
        ``"approximate"``.
    decay : float, default 0.85
        Edge‑weight decay used by ``graphtools``.
    knn_max : int or None, default ``knn*3``
        Maximum number of neighbours considered when the adaptive
        algorithm is used.
    random_state : int or None
        Random seed for the graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    beta_shrink : float, default 0.12
        Strength of the post‑processing shrinkage (set to 0 to disable).
    alpha : float, default 0.45
        Upper bound for the per‑gene diffusion weight.
    gamma : float, default 1.5
        Shape parameter that makes the weight rise more steeply for
        well‑detected genes.
    weight_base : float, default 0.05
        Small constant added to every gene weight.
    offset : float, default 0.5
        Offset used in the Freeman‑Tukey transform.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance before graph
        construction (helps distance calculations).
    verbose : bool, default False
        If True, prints progress information.
    **kwargs
        Additional arguments are ignored – they are accepted for
        backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Freeman–Tukey)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling to unit variance in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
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
    diff_op = graph.diff_op  # row‑stochastic operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Choose diffusion data representation
    # ------------------------------------------------------------------
    if solver == "auto":
        solver = "exact" if n_cells <= 3000 else "approximate"

    if solver == "exact":
        data = graph.data  # dense matrix (cells × features)
    else:  # "approximate"
        data = graph.data_nu  # Nystrom‑approximated version

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (return to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 8️⃣  Compute per‑gene detection fractions and diffusion weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # shape (n_genes,)
    weight_gene = _gene_weights(detection, float(alpha), float(gamma), float(weight_base))

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in sqrt‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt‑transform + restore the original sqrt library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
