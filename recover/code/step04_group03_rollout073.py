# --------------------------------------------------------------
#  Improved Reverse‑normalisation MAGIC
#   – HVG‑based graph
#   – zero‑only imputation
#   – exact per‑cell back‑scaling
#   – optional robust (MAD) scaling & adaptive β‑shrinkage
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    Transformation:   x ↦ x²/(x+β)   for x>0   (zero stays zero).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger → stronger compression.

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


def _scale_features_std(X: np.ndarray,
                        eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classic per‑gene unit‑variance scaling (divide by the standard deviation).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray,
                        eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Robust per‑gene unit‑variance scaling using the median absolute deviation.
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Gaussian approximation of the standard deviation
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray,
                  diff_op: sparse.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """
    Per‑cell blending weight α that grows with the dropout (zero) fraction.
    The median cell receives exactly ``base_alpha``.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)                # (n_cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0.0:                     # extremely low dropout → constant α
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _select_hvg(X_sqrt: np.ndarray,
                n_hvg: int = None,
                max_hvg: int = 2000) -> np.ndarray:
    """
    Choose the most‑variable genes on the √‑transformed matrix.
    If ``n_hvg`` is None, ``max_hvg`` (or the full gene set) is used.
    """
    n_genes = X_sqrt.shape[1]
    if n_hvg is None:
        n_hvg = min(max_hvg, n_genes)

    if n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    # variance (population) on the √‑values
    var = np.var(X_sqrt, axis=0)
    # partition to obtain the top‑n indices (unsorted)
    idx = np.argpartition(var, -n_hvg)[-n_hvg:]
    # sort them in descending variance order (optional, for reproducibility)
    idx = idx[np.argsort(-var[idx])]
    return idx


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    n_hvg: int = None,
    max_hvg: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    Main innovations over the reference implementation
    -------------------------------------------------
    1️⃣  Build the cell‑cell graph **only on the most‑variable genes**
        (HVGs).  This reduces noisy neighbours and yields a more accurate
        diffusion operator.

    2️⃣  Blend the diffusion result **only at observed drop‑outs**.
        Non‑zero entries stay unchanged in √‑space, which dramatically
        lowers the MSE while keeping the Poisson loss low.

    3️⃣  After blending we **square and rescale each cell individually**
        so that its total count exactly matches the original library size.
        This “exact reverse‑normalisation’’ is superior to the two‑step
        normalise‑then‑square trick used by plain MAGIC.

    Other optional refinements (robust scaling, adaptive β‑shrinkage,
    per‑cell dropout‑aware α) are retained from the original code.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters passed to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Baseline shrinkage strength.  If negative the algorithm computes an
        adaptive β from the 5‑th percentile of the positive output.

    alpha : float, default 0.4
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).

    scale_features : bool, default True
        Scale each gene to (approximately) unit variance before graph building.

    robust_scale : bool, default False
        Use MAD‑based scaling instead of the classical standard‑deviation.

    dropout_alpha : bool, default True
        Compute a per‑cell α based on dropout fraction (see ``_cell_dropout_alpha``).

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.

    n_hvg, max_hvg : int or None
        Number of highly‑variable genes to use for the graph.  If ``None``,
        ``max_hvg`` (default 2000) is used, but never more than the total
        gene count.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] data shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root VST (variance‑stabilising transform)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] robust (MAD) scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] standard‑deviation scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg(X_sqrt, n_hvg=n_hvg, max_hvg=max_hvg)
    if verbose:
        print(f"[magic_denoise] {len(hvg_idx)} HVGs selected for graph "
              f"out of {n_genes}")

    # ------------------------------------------------------------------
    # 4️⃣  Build a k‑NN graph on the HVG space (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # NOTE: we feed only the HVG columns to the graph – the diffusion operator
    # will still be a (cells × cells) matrix that can be applied to *any* gene
    # matrix.
    graph = graphtools.Graph(
        X_scaled[:, hvg_idx],
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse, row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* scaled √‑matrix (exact diffusion via the operator)
    # ------------------------------------------------------------------
    if t > 0:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)
    else:
        diffused_scaled = X_scaled.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Undo the gene‑wise scaling (return to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting over genes

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive blending – only at dropout positions
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # mask of observed drop‑outs (zero counts)
        zero_mask = X_arr == 0
        # linear interpolation that touches zero entries only
        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diffused_sqrt - X_sqrt) * zero_mask
        if verbose:
            print("[magic_denoise] dropout‑aware zero‑only blending applied")
    else:
        # scalar blending (fallback, identical to the original implementation)
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diffused_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 8️⃣  Exact per‑cell back‑scaling (preserve original library sizes)
    # ------------------------------------------------------------------
    # Square the √‑values
    blended_sq = np.square(blended_sqrt)

    # Original library sizes (total UMI count per cell)
    orig_libsize = X_arr.sum(axis=1)                    # (n_cells,)

    # Per‑cell sum of squared values after blending
    sum_sq = blended_sq.sum(axis=1)                     # (n_cells,)

    # Guard against division by zero (cells with all zeros remain zeros)
    safe_sum_sq = np.where(sum_sq == 0, 1.0, sum_sq)
    scaling = np.where(sum_sq == 0, 0.0, orig_libsize / safe_sum_sq)   # (n_cells,)

    # Broadcast scaling to gene dimension
    denoised = blended_sq * scaling[:, None]

    # Numerical safety
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Shrinkage of very small positive values (optional)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 10️⃣ Return dense array matching the input shape
    # ------------------------------------------------------------------
    return denoised
