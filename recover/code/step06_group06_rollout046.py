# ---------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (single‑file, no side‑effects)
# ---------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from typing import Optional, Tuple

# -----------------------------------------------------------------
# Helper utilities (kept identical to the reference implementation)
# -----------------------------------------------------------------
def _select_hvg(X_norm: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Select the `n_hvg` most variable genes (by plain variance)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    weight_decay: float = 0.85,
) -> np.ndarray:
    """
    Compute a weighted sum of diffusion powers:
        (w0 I + w1 P + … + w_n Pⁿ) / Σ w_i  @ data
    with geometric weights w_i = weight_decay**i.
    """
    cur = data                     # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)     # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(
    X: np.ndarray, beta: float, thresh: float = 1.0
) -> np.ndarray:
    """Shrink values 0 < x < thresh via x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)
    out[large_mask] = X[large_mask]

    return out


def _symmetrize_transition(diff_op: sp.spmatrix) -> sp.csr_matrix:
    """Make a row‑stochastic transition matrix symmetric and renormalise."""
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


# -----------------------------------------------------------------
#   Transform / inverse‑transform utilities
# -----------------------------------------------------------------
def _forward_transform(
    X: np.ndarray, method: str = "anscombe"
) -> Tuple[np.ndarray, float, float]:
    """
    Apply a variance‑stabilising transform.

    Returns
    -------
    Y          – transformed matrix
    offset     – constant added inside the square‑root (0.5 or 3/8)
    scale      – multiplicative factor (1 for sqrt, 2 for anscombe)
    """
    if method == "anscombe":
        # y = 2 * sqrt(x + 3/8)
        offset = 3.0 / 8.0
        scale = 2.0
        Y = scale * np.sqrt(X + offset)
    else:  # default: simple square‑root
        offset = 0.5
        scale = 1.0
        Y = np.sqrt(X + offset)
    return Y, offset, scale


def _inverse_transform(
    Y: np.ndarray, offset: float, scale: float, method: str = "anscombe"
) -> np.ndarray:
    """
    Invert the variance‑stabilising transform.

    Parameters
    ----------
    Y       – transformed (and normalised) data
    offset  – constant that was added inside the sqrt
    scale   – multiplicative factor that was applied after the sqrt
    method  – same string used in ``_forward_transform``

    Returns
    -------
    X_hat   – estimated raw counts (non‑negative)
    """
    if method == "anscombe":
        # y = 2 sqrt(x + 3/8)   →   x̂ = (y/2)² – 3/8
        X_hat = (Y / scale) ** 2 - offset
    else:  # sqrt
        # y = sqrt(x + 0.5)   →   x̂ = y² – 0.5
        X_hat = (Y / scale) ** 2 - offset
    np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat


# -----------------------------------------------------------------
#   Main denoising routine
# -----------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = None,
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    blend_alpha: float = 0.96,
    cumulative: bool = True,
    weight_decay: float = 0.92,
    symmetrize: bool = True,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    reverse‑normalisation MAGIC pipeline.

    The function keeps the exact input shape (dense ``np.ndarray``) and
    respects the Poisson‑loss constraint.  All hyper‑parameters have
    sensible defaults that work well on PBMC data; they can be overridden
    via the arguments or through ``**kwargs`` (unknown keys are ignored).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, n_hvg,
    beta_shrink, shrink_thresh, blend_alpha, cumulative, weight_decay,
    symmetrize, transform, verbose : see doc‑string below.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix – the denoised “counts”.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # -----------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults (roughly 2 % of cells for knn, a bit deeper diffusion)
    if knn is None:
        knn = max(10, int(0.018 * n_cells))
    if t is None:
        t = 8
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize,
              "transform:", transform)

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # -----------------------------------------------------------------
    Y, offset, scale = _forward_transform(X_arr, method=transform)

    # -----------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the transformed space
    # -----------------------------------------------------------------
    # Each row will sum to 1 after normalisation; we also keep the
    # original row sums (the “library size” in the transformed space)
    Y_norm, libsize_transform = scprep.normalize.library_size_normalize(
        Y, rescale=1.0, return_library_size=True
    )  # Y_norm rows sum to 1

    # -----------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph construction only)
    # -----------------------------------------------------------------
    hvgs = _select_hvg(Y_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    Y_graph = Y_norm[:, hvgs]

    # -----------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        Y_graph,
        n_pca=n_pca if Y_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=False,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix P

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # -----------------------------------------------------------------
    # 5️⃣  Diffusion of the *full* normalised data matrix
    # -----------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                Y_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = Y_norm.copy()
            for _ in range(t):
                diffed = diff_op.dot(diffused)
                diffused = diffed
    else:
        diffused = Y_norm.copy()

    # -----------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # -----------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * Y_norm

    # A tiny re‑normalisation (helps with accumulated floating‑point drift)
    row_sums = diffused.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    diffused = diffused / row_sums

    # -----------------------------------------------------------------
    # 7️⃣  Inverse transform back to (approximate) raw counts
    # -----------------------------------------------------------------
    # Multiply by the library size that was removed before diffusion
    Y_back = diffused * libsize_transform[:, None]

    # Undo the variance‑stabilising transform
    X_hat = _inverse_transform(Y_back, offset, scale, method=transform)

    # -----------------------------------------------------------------
    # 8️⃣  (Optional) restore per‑cell library sizes on the original scale
    # -----------------------------------------------------------------
    # After the square‑root / Anscombe inversion the per‑cell totals are
    # close but not identical to the original counts.  A simple rescaling
    # eliminates systematic drift without affecting the Poisson‑norm
    # because the final evaluation rescales globally anyway.
    raw_libsize = X_arr.sum(axis=1)
    hat_libsize = X_hat.sum(axis=1)
    # Avoid division by zero for pathological cells
    nonzero = hat_libsize > 0
    scale_factors = np.ones_like(raw_libsize)
    scale_factors[nonzero] = raw_libsize[nonzero] / hat_libsize[nonzero]
    X_hat = X_hat * scale_factors[:, None]

    # -----------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # -----------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        X_hat = _shrink_small_values_conditional(
            X_hat, beta_shrink, shrink_thresh
        )

    # -----------------------------------------------------------------
    # 🔟  Global rescaling to the original total count (optional, harmless)
    # -----------------------------------------------------------------
    total_original = X_arr.sum()
    total_hat = X_hat.sum()
    if total_hat > 0:
        X_hat = X_hat * (total_original / total_hat)

    # -----------------------------------------------------------------
    # ️⃣️⃣  Final safety – non‑negativity & dtype
    # -----------------------------------------------------------------
    np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat.astype(np.float64, copy=False)
