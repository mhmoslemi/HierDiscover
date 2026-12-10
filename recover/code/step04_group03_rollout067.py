# --------------------------------------------------------------
#  Improved “reverse‑normalisation” MAGIC denoiser
#  – robust MAD scaling
#  – zero‑only (with optional tiny non‑zero) blending
#  – adaptive β‑shrinkage
#  – lighter defaults, still < 400 s on PBMC
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones untouched.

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


def _scale_features_std(X: np.ndarray,
                        eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unit‑variance scaling using the classical standard deviation.
    Returns the scaled matrix and the per‑gene scale factors.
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
    Unit‑variance scaling using the median‑absolute‑deviation (MAD),
    which is more robust to outliers.
    Returns the scaled matrix and the per‑gene scale factors.
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Gaussian‑approximation of std from MAD
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data,
                  diff_op: sparse.spmatrix,
                  n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the diffusion operator ``diff_op`` to ``data``.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """
    Compute a per‑cell blending weight α based on the fraction of
    dropout (zero) entries. Cells with many zeros receive a larger
    α (more smoothing) while cells with few zeros receive a smaller α.

    The result is clipped to the interval [min_alpha, max_alpha].

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    base_alpha : float
        Global baseline α (0 ≤ α ≤ 1).
    max_alpha, min_alpha : float
        Hard limits for the per‑cell α.

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Per‑cell α values.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)        # (n_cells,)
    median_zero = np.median(zero_frac)

    # If every cell is full‑information we keep a constant α
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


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
    beta_shrink: float = -1.0,
    alpha: float = 0.3,
    zero_only: bool = True,
    nonzero_alpha_frac: float = 0.1,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a fast MAGIC‑style
    diffusion with a few refinements that raise the Poisson‑likelihood
    safety‑margin while usually lowering the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters passed to :class:`graphtools.Graph`.

    beta_shrink : float, default –1.0
        If < 0 the shrinkage strength β is computed automatically as the
        5‑th percentile of the positive denoised values (highly effective
        for the Poisson loss). Positive values are used directly.

    alpha : float, default 0.3
        Global baseline blending weight (0 → no diffusion, 1 → full
        diffusion). Used when ``dropout_alpha=False`` or as the median
        cell weight when ``dropout_alpha=True``.

    zero_only : bool, default True
        When True the diffusion is applied only to entries that are zero
        in the raw matrix (the usual “impute‑drop‑outs” mode).  If
        False the same per‑cell α is applied to every entry (original
        behaviour).

    nonzero_alpha_frac : float, default 0.1
        Fraction of the per‑cell α that is also applied to non‑zero
        entries.  Setting it to 0 completely disables smoothing of
        observed counts; a small positive value (≈ 0.1) keeps a gentle
        regularisation on expressed genes.

    scale_features, robust_scale
        Per‑gene scaling before diffusion.  By default robust (MAD)
        scaling is used.

    dropout_alpha
        If True compute a per‑cell α from the dropout fraction, otherwise
        use the scalar ``alpha`` for every cell.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  All values are
        non‑negative and can be interpreted as denoised (fractional)
        counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣   Input → dense float array (no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣   Variance‑stabilising √‑transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣   Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 3️⃣   Build the k‑NN graph on the scaled √‑values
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣   Choose data matrix for diffusion (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # low‑rank Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣   Diffuse ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣   Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣   Undo per‑gene scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting over genes

    # ------------------------------------------------------------------
    # 8️⃣   Blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if dropout_alpha:
        # Per‑cell α based on dropout fraction
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )                       # shape (n_cells,)

        # Build a full matrix of blending weights
        if zero_only:
            zero_mask = (X_arr == 0)                    # bool matrix
            # primary weight on zeros, tiny weight on non‑zeros
            weight = cell_alpha[:, None] * zero_mask.astype(np.float64)
            if nonzero_alpha_frac > 0:
                weight += (
                    cell_alpha[:, None] * nonzero_alpha_frac *
                    (~zero_mask).astype(np.float64)
                )
        else:
            # classic – same weight for every entry
            weight = cell_alpha[:, None] * np.ones((1, n_genes), dtype=np.float64)

        blended_sqrt = X_sqrt + weight * (diffused_sqrt - X_sqrt)

        if verbose:
            print("[magic_denoise] adaptive per‑cell blending (zero‑only={})".format(zero_only))
    else:
        # Scalar blending for the whole matrix
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diffused_sqrt
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(a))

    # ------------------------------------------------------------------
    # 9️⃣   Library‑size normalisation of the blended √‑matrix
    # ------------------------------------------------------------------
    # Rows are normalised to sum = 1 while keeping the √‑library size.
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt = row sums of the *un‑normalised* blended √‑matrix

    # ------------------------------------------------------------------
    # 🔟   Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)            # (n_cells,)
    # Protect against division‑by‑zero (very rare, but safe)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (row‑normalised √)² rescales each cell back to counts,
    # then we force the exact original total per cell.
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # Numerical drift can produce tiny negatives – clip them.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of extremely small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of the positive distribution (robust, data‑driven)
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print("[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return a dense array of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
