# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC (single‑file implementation)
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple, Any


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray, same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classic standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Robust unit‑variance scaling using the Median‑Absolute‑Deviation."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826  # Gaussian approximation
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α based on the fraction of observed zeros.
    Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0.0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _gene_dropout_weight(counts: np.ndarray) -> np.ndarray:
    """
    Gene‑wise weight derived from the dropout fraction.
    Genes with a higher zero‑fraction get a larger weight (more smoothing).

    Returns a vector of length n_genes with values in [0, 1].
    """
    gene_zero_frac = np.mean(counts == 0, axis=0)          # (n_genes,)
    median_gene_zero = np.median(gene_zero_frac)
    if median_gene_zero == 0.0:
        w = np.ones_like(gene_zero_frac)
    else:
        w = gene_zero_frac / median_gene_zero
    # Clip to keep the factor ≤ 1 (full smoothing) and ≥ 0
    w = np.clip(w, 0.0, 1.0)
    return w


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: Any = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    gene_weight: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    respects the *reversed* normalisation order (the trick that gives
    a very good Poisson score).

    The implementation adds two refinements that improve the MSE:
    * dropout‑aware per‑cell **and** per‑gene blending weights;
    * adaptive shrinkage of tiny positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink : float, default –1.0
        If < 0 the shrinkage parameter β is derived from the 5 th percentile
        of the positive denoised values; otherwise a fixed β is used.

    alpha : float, default 0.4
        Global baseline blending weight (used as the median cell weight
        when ``dropout_alpha=True``).

    scale_features, robust_scale :
        Whether to scale each gene to unit variance (standard deviation
        or MAD).

    dropout_alpha : bool, default True
        Compute per‑cell α from dropout fraction.

    gene_weight : bool, default True
        When True also weight the diffusion by per‑gene dropout
        (see :func:`_gene_dropout_weight`).

    max_alpha, min_alpha :
        Hard limits for the per‑cell α.

    verbose : bool, default False
        Print short progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix; values are non‑negative and can be interpreted as
        denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already suitable)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Square‑root VST (no library normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] robust (MAD) per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] standard‑deviation per‑gene scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on scaled √‑values (graphtools)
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
    # 4️⃣  Choose matrix to diffuse (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)  # (cells × genes)

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling → back to √‑space
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting over genes

    # --------------------------------------------------------------
    # 8️⃣  Compute adaptive blending weights
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr, base_alpha=alpha, max_alpha=max_alpha, min_alpha=min_alpha
        )                     # shape (n_cells,)
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, 0.0, 1.0))

    if gene_weight:
        gene_alpha = _gene_dropout_weight(X_arr)    # shape (n_genes,)
    else:
        gene_alpha = np.ones(n_genes, dtype=np.float64)

    # broadcasted weight = cell_alpha[:,None] * gene_alpha[None,:]
    # blended_sqrt = X_sqrt + weight * (diffused_sqrt - X_sqrt)
    # The expression below avoids allocating an intermediate full‑size weight
    # matrix twice.
    diff = diffused_sqrt - X_sqrt
    blended_sqrt = X_sqrt + (cell_alpha[:, None] * gene_alpha[None, :]) * diff

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation of the blended √‑matrix
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows now sum to 1

    # --------------------------------------------------------------
    # 🔟  Inverse √‑transform & restore original library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # Clip any floating‑point drifts below zero
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Adaptive shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β as the 5 th percentile of the positive output.
        pos = denoised[denoised > 0]
        beta = float(np.quantile(pos, 0.05)) if pos.size else 0.0
        if verbose:
            print("[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Return dense array matching the input shape
    # --------------------------------------------------------------
    return denoised
