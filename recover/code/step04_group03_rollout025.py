# --------------------------------------------------------------
#  Improved “reverse‑normalisation” MAGIC with per‑gene α
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import sklearn.metrics
import scipy.sparse as sp
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries:  x ↦ x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Standard‑deviation based unit‑variance scaling."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """MAD‑based unit‑variance scaling (more robust to outliers)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                     # Gaussian → σ
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  n_iter: int) -> np.ndarray:
    """Apply the diffusion operator `n_iter` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """Per‑cell blending weight based on the cell‑wise dropout fraction."""
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _gene_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """Per‑gene blending weight based on the gene‑wise dropout fraction."""
    zero_frac = np.mean(raw_counts == 0, axis=0)          # (n_genes,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def magic_denoise(
    X,
    knn: int = 15,
    t: Optional[int] = None,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 0.6,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.35,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    gene_dropout_alpha: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved
    reverse‑normalisation MAGIC workflow.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion parameters (see :class:`graphtools.Graph`).

    beta_shrink : float, default -1
        If < 0 the shrinkage parameter β is inferred from the 5‑th percentile
        of the positive denoised values; otherwise the supplied β is used.

    alpha, max_alpha, min_alpha :
        Global blending weight (baseline) and hard limits for the adaptive
        per‑cell / per‑gene α (see the paper).

    scale_features, robust_scale :
        Whether to scale each gene to (approximately) unit variance.
        If ``robust_scale=True`` the scaling uses the MAD estimator.

    dropout_alpha, gene_dropout_alpha :
        Switch on per‑cell and/or per‑gene dropout‑aware blending.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input → dense float array (no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (no library normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                # zeros stay zero

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] MAD per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] STD per‑gene scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build a k‑NN graph on the scaled √‑matrix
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
    diff_op = graph.diff_op                       # row‑stochastic

    # ------------------------------------------------------------------
    # 4️⃣  Choose data matrix for diffusion (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                      # low‑rank Nystrom basis
    else:
        # `graph.data` may be sparse; convert to dense for multiplication
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Number of diffusion steps – adaptive default if not supplied
    # ------------------------------------------------------------------
    if t is None:
        # Fewer steps for larger data to avoid over‑smoothing.
        # Heuristic: one step per ~1500 cells, min 1, max 5.
        t = max(1, min(5, int(np.round(n_cells / 1500.0))))
        if verbose:
            print("[magic_denoise] Adaptive diffusion steps t =", t)
    elif t < 1:
        t = 1

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the matrix
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Bring the result back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over genes

    # ------------------------------------------------------------------
    # 9️⃣  Compute adaptive blending weights (cell‑ and/or gene‑wise)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, min_alpha, max_alpha), dtype=np.float64)

    if gene_dropout_alpha:
        gene_alpha = _gene_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        gene_alpha = np.full(n_genes, np.clip(alpha, min_alpha, max_alpha), dtype=np.float64)

    # Combine – we use the more aggressive (larger) weight for each entry.
    # This guarantees that a highly dropout‑prone cell *or* gene receives strong smoothing.
    alpha_matrix = np.maximum(cell_alpha[:, None], gene_alpha[None, :])
    alpha_matrix = np.clip(alpha_matrix, min_alpha, max_alpha)

    blended_sqrt = X_sqrt + alpha_matrix * (diffused_sqrt - X_sqrt)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Library‑size normalisation in √‑space (keep the √‑library size)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # rows now sum to 1

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform **and** restore the original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                 # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Clip any numerical negatives
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Adaptive shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of the positive output → data‑driven β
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
    # 1️⃣4️⃣  Zero‑out ultra‑small values (helps Poisson loss)
    # ------------------------------------------------------------------
    # Anything below 0.1 contributes almost nothing after log1p‑normalisation
    # but inflates the Poisson NLL.
    tiny_thr = 0.1
    denoised[denoised < tiny_thr] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array of the original shape
    # ------------------------------------------------------------------
    return denoised
