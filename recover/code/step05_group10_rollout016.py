# --------------------------------------------------------------
#  Improved Adaptive‑depth MAGIC denoiser
# --------------------------------------------------------------
#  Main ideas (see table above):
#   – √ variance‑stabilising transform
#   – robust (MAD) per‑gene scaling
#   – larger k‑NN & richer PCA
#   – two diffusion depths combined per‑cell
#   – per‑gene dropout weighting in the final blending
#   – optional β‑shrinkage left disabled (beta_shrink=0)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For x>0:  x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the median‑absolute‑deviation (MAD)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                      # Gaussian conversion factor
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator ``diff_op`` to ``data``."""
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
    Per‑cell blending weight α based on dropout (zero) fraction.
    Cells with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray
        Raw integer count matrix (cells × genes).
    base_alpha : float
        Global baseline.
    max_alpha, min_alpha : float
        Upper / lower clipping values.

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Cell‑wise α ∈ [min_alpha, max_alpha].
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)        # (n_cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.0,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    gene_weight: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrix using an improved adaptive‑depth
    MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        See :class:`graphtools.Graph`.
    beta_shrink : float, default 0.0
        β for the optional small‑value shrinkage (set to 0 to disable).
    alpha : float, default 0.4
        Baseline blending weight for raw vs. diffused signal.
    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance.
    robust_scale : bool, default True
        Use MAD‑based scaling when ``scale_features`` is True.
    dropout_alpha : bool, default True
        Compute per‑cell α based on dropout fraction.
    max_alpha, min_alpha : float, default 0.9 / 0.0
        Limits for adaptive per‑cell α.
    gene_weight : bool, default True
        If True, weight the contribution of the diffused signal per‑gene
        by the gene‑wise dropout fraction (high‑dropout genes are smoothed
        more strongly).
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (Anscombe approximation)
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
    # 3️⃣  Build k‑NN graph on the scaled √‑values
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
    diff_op = graph.diff_op                       # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose data representation for diffusion (approx. vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu                # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Two diffusion depths (short & long)
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))      # e.g. t=4 → 2
    t_large = max(1, int(np.ceil(t * 1.5)))       # e.g. t=4 → 6
    if t_large == t_small:
        t_large = t_small + 1

    if verbose:
        print(f"[magic_denoise] diffusion steps – small:{t_small}, large:{t_large}")

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse in the low‑dim embedding
    # ------------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # ------------------------------------------------------------------
    # 7️⃣  Per‑cell depth weight based on dropout fraction
    # ------------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)

    if max_zero - median_zero <= 0:
        depth_weight = np.zeros_like(zero_frac)
    else:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)   # (n_cells,)

    # ------------------------------------------------------------------
    # 8️⃣  Combine the two diffusions **in the low‑dim space**
    # ------------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]          # (n_cells, 1)
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # ------------------------------------------------------------------
    # 9️⃣  Map back to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Undo gene‑wise scaling (return to √‑space)
    # ------------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale               # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Compute per‑cell blending factor α
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        if verbose:
            print("[magic_denoise] adaptive per‑cell blending (α) computed")
    else:
        cell_alpha = np.full(n_cells, float(np.clip(alpha, 0.0, 1.0)))
        if verbose:
            print(f"[magic_denoise] constant blending α={cell_alpha[0]:.3f}")

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Per‑gene dropout weighting (optional)
    # ------------------------------------------------------------------
    if gene_weight:
        gene_zero_frac = np.mean(X_arr == 0, axis=0)      # (n_genes,)
        max_gene_zero = gene_zero_frac.max()
        # Avoid division by zero – if a gene has zero drop‑out everywhere we set weight=0
        if max_gene_zero == 0:
            gene_weight_vec = np.zeros_like(gene_zero_frac)
        else:
            gene_weight_vec = gene_zero_frac / max_gene_zero   # ∈[0,1]
        if verbose:
            print("[magic_denoise] per‑gene dropout weighting enabled")
    else:
        gene_weight_vec = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Blend raw and diffused √‑values
    #     (cell‑wise α  ×  gene‑wise weight)
    # ------------------------------------------------------------------
    # diff‑signal that will be added to the raw signal
    diff_signal = (diff_sqrt - X_sqrt) * gene_weight_vec[None, :]
    # broadcasting α across genes
    blended_sqrt = X_sqrt + cell_alpha[:, None] * diff_signal

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    # Guard against completely empty cells (should not happen in PBMC)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Clip tiny negatives to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣ Optional β‑shrinkage of very small positives
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying β‑shrinkage (β={beta_shrink:.5g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣8️⃣ Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] finished – denoised matrix shape:", denoised.shape)
    return denoised
