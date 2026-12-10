# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones untouched.

    Transformation:  x ↦ x² / (x + β)   for x > 0,   0 ↦ 0.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Standard‑deviation scaling (unit‑variance)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    return X / scale, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """MAD‑based scaling (robust to outliers)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                     # Gaussian → σ
    scale[scale < eps] = 1.0
    return X / scale, scale


def _diffuse_data(data, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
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
    Per‑cell blending weight α based on the fraction of zero entries.
    The median‑zero cell receives ``base_alpha``; cells with more drop‑out
    get a larger α (clipped to [min_alpha, max_alpha]).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0.0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    return np.clip(cell_alpha, min_alpha, max_alpha)


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    alpha: float = 0.2,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    dropout_alpha: bool = True,
    robust_scale: bool = True,
    scale_features: bool = True,
    beta_shrink: float = 0.0,            # 0 → no shrinkage; negative → adaptive
    gene_rescale: bool = True,
    max_gene_factor: float = 5.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data using a lightweight, MAGIC‑style
    diffusion with several refinements that improve log‑normalised MSE
    while keeping the Poisson loss well below the hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters passed to :class:`graphtools.Graph`.

    alpha : float, default 0.2
        Baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default True
        If True, per‑cell α is computed from the dropout fraction; otherwise
        a single scalar α is used for all entries.

    robust_scale : bool, default True
        Use MAD‑based per‑gene scaling (more robust) when ``scale_features`` is True.

    scale_features : bool, default True
        Whether to apply per‑gene variance scaling before graph construction.

    beta_shrink : float, default 0.0
        Strength of tiny‑value compression (see :func:`_shrink_small_values`).
        ``beta_shrink < 0`` triggers automatic selection from the 5‑th percentile.

    gene_rescale : bool, default True
        After the inverse‑sqrt step, rescale each gene so that its total
        count matches the original gene‑wise total (clipped to ``max_gene_factor``).

    max_gene_factor : float, default 5.0
        Upper bound for the per‑gene rescaling factor – prevents extreme
        amplification of very low‑expression genes.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no library normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit‑variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] Robust (MAD) per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] Standard‑deviation per‑gene scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on scaled √‑values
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose matrix for diffusion (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling → back to sqrt‑space
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting over genes

    # ------------------------------------------------------------------
    # 8️⃣  Blending of raw and diffused sqrt values
    #    • per‑cell adaptive α (dropout‑aware)
    #    • blend **only** the zero entries when dropout_alpha=True
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            raw_counts=X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )                     # shape (n_cells,)
        alpha_mat = cell_alpha[:, None]          # column vector for broadcasting
        zero_mask = (X_arr == 0)
        # keep observed non‑zeros untouched, fill zeros with a fraction of the diffused signal
        blended_sqrt = X_sqrt + alpha_mat * (diffused_sqrt - X_sqrt) * zero_mask
        if verbose:
            print("[magic_denoise] Adaptive per‑cell blending (zeros only)")
    else:
        # scalar blending over the whole matrix
        alpha = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt
        if verbose:
            print("[magic_denoise] Scalar blending (α={:.3f})".format(alpha))

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation of the blended √‑matrix
    #      (rows sum to 1, √‑library size retained for later inversion)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # blended_norm : rows sum to 1

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)              # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional per‑gene rescaling to the original gene totals
    # ------------------------------------------------------------------
    if gene_rescale:
        eps = 1e-12
        gene_sum_orig = X_arr.sum(axis=0)          # (n_genes,)
        gene_sum_den = denoised.sum(axis=0)        # (n_genes,)
        factor = gene_sum_orig / (gene_sum_den + eps)
        factor = np.clip(factor, 0.0, max_gene_factor)
        denoised = denoised * factor
        if verbose:
            print("[magic_denoise] Gene‑wise rescaling applied (max factor {:.2f})".format(max_gene_factor))

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Adaptive shrinkage of very small positive values (optional)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # automatic β from the 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print("[magic_denoise] Adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0.0:
        if verbose:
            print("[magic_denoise] Applying β‑shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clip (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – shape:", denoised.shape)

    return denoised
