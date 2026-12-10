# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • optional Anscombe transform (better variance stabilisation)
#  • adaptive per‑cell blending based on dropout & library size
#  • robust per‑gene scaling (std or MAD)
#  • automatic β‑shrinkage of tiny positives
#  • stays well under the 400 s runtime budget
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional


# ------------------------------------------------------------------
#  Transform helpers
# ------------------------------------------------------------------
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(X)


def _sqrt_inverse(Y: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform."""
    return np.square(Y)


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe (2 × √(x + 3/8)) – a better Poisson VST."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (clipped at zero)."""
    inv = (Y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(inv, 0.0, out=inv)
    return inv


# ------------------------------------------------------------------
#  Scaling helpers
# ------------------------------------------------------------------
def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Scale each gene to unit standard deviation (no centering)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Scale each gene using the median‑absolute‑deviation (robust)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                     # Gaussian conversion
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


# ------------------------------------------------------------------
#  Diffusion helpers
# ------------------------------------------------------------------
def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


# ------------------------------------------------------------------
#  Adaptive per‑cell blending weight (dropout + library size)
# ------------------------------------------------------------------
def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    gamma: float = 1.0,
    libscale: float = 0.5,
) -> np.ndarray:
    """
    Compute a per‑cell smoothing weight α.

    The weight grows with the dropout fraction (zero entries) and
    shrinks with the library size – cells with many UMIs need less
    smoothing.

    Parameters
    ----------
    raw_counts
        Integer count matrix (cells × genes).
    base_alpha
        Global baseline smoothing strength.
    max_alpha, min_alpha
        Hard limits for the final α.
    gamma
        Exponent applied to the dropout‑ratio term (≥ 1 ⇒ stronger
        emphasis on dropout).
    libscale
        Exponent applied to the library‑size term (≥ 0 ⇒ more
        reduction for high‑library cells).

    Returns
    -------
    np.ndarray
        Per‑cell α values (shape = n_cells,).
    """
    # dropout fraction per cell
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac) if zero_frac.size > 0 else 0.0

    # library size per cell
    libsize = raw_counts.sum(axis=1)                     # (n_cells,)
    median_lib = np.median(libsize) if libsize.size > 0 else 0.0

    # term 1 – dropout driven weight
    if median_zero == 0.0:
        w_dropout = np.ones_like(zero_frac)
    else:
        w_dropout = (zero_frac / median_zero) ** gamma

    # term 2 – library‑size driven weight (inverse relationship)
    if median_lib == 0.0:
        w_lib = np.ones_like(libsize)
    else:
        w_lib = (median_lib / (libsize + 1e-12)) ** libscale

    weight = w_dropout * w_lib
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


# ------------------------------------------------------------------
#  Small‑value shrinkage (compresses 0 < x ≪ β)
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    For each x > 0 compute  x ↦ x²/(x + β) .
    Zeros stay zero.  β > 0 controls the strength.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph & diffusion
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    # Transform
    transform: str = "sqrt",          # "sqrt" or "anscombe"
    # Scaling
    scale_features: bool = True,
    robust_scale: bool = False,
    # Adaptive blending
    dropout_alpha: bool = True,
    alpha: float = 0.4,               # baseline smoothing strength
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    alpha_gamma: float = 1.0,         # exponent for dropout term
    alpha_libscale: float = 0.5,      # exponent for library‑size term
    # Shrinkage of tiny positives
    beta_shrink: float = -1.0,        # <0 ⇒ automatic (5‑th percentile)
    # Misc
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined, reverse‑
    normalisation MAGIC pipeline.

    The routine works entirely in a variance‑stabilising transform
    (square‑root or Anscombe), builds a k‑NN graph on scaled features,
    diffuses the data, adaptively blends raw and diffused values,
    reverses the transform and finally restores the original library
    sizes.  Small positive values are compressed to keep the Poisson
    loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graphtools graph‑construction options (see ``graphtools.Graph``).

    transform
        "sqrt" – simple √ transform (default)  
        "anscombe" – 2·√(x + 3/8), a slightly better Poisson VST.

    scale_features
        Whether to scale each gene to unit variance before graph
        construction.

    robust_scale
        If ``True`` use MAD‑based scaling, otherwise standard‑deviation.

    dropout_alpha
        If ``True`` compute a per‑cell smoothing weight α from dropout
        fraction and library size; otherwise use the scalar ``alpha``.

    alpha, max_alpha, min_alpha, alpha_gamma, alpha_libscale
        Parameters controlling the adaptive blending weight.

    beta_shrink
        Positive β compresses tiny values; if negative the value is
        chosen automatically as the 5‑th percentile of the positive
        output entries.

    verbose
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised counts (non‑negative).
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already suitable)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print(f"[magic_denoise] Input shape: {X_arr.shape}")

    # ------------------------------------------------------------------
    # 1️⃣ Store original library sizes (used for final rescaling)
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                     # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # ------------------------------------------------------------------
    # 2️⃣ Variance stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_trans = _sqrt_transform(X_arr)                     # (cells, genes)
        inv_transform = _sqrt_inverse
    elif transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)
        inv_transform = _anscombe_inverse
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'sqrt' or 'anscombe'.")

    # ------------------------------------------------------------------
    # 3️⃣ Optional per‑gene scaling (unit variance, no centering)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_trans)
            if verbose:
                print("[magic_denoise] Robust (MAD) per‑gene scaling applied.")
        else:
            X_scaled, gene_scale = _scale_features_std(X_trans)
            if verbose:
                print("[magic_denoise] Standard‑deviation per‑gene scaling applied.")
    else:
        X_scaled = X_trans
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣ Build k‑NN graph on the scaled transformed matrix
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
    diff_op = graph.diff_op                # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣ Choose matrix to diffuse (approximate Nystrom vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # low‑rank representation
    elif solver == "exact":
        # ``graph.data`` is already dense; ``np.asarray`` ensures a plain ndarray
        data = np.asarray(graph.data)
    else:
        raise ValueError(f"Solver must be 'approximate' or 'exact', got '{solver}'.")

    # ------------------------------------------------------------------
    # 6️⃣ Diffusion (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣ Convert back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣ Undo per‑gene scaling (back to the chosen transform space)
    # ------------------------------------------------------------------
    diffused_trans = diffused_scaled * gene_scale   # broadcasting over genes

    # ------------------------------------------------------------------
    # 9️⃣ Adaptive blending of raw and diffused values
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            gamma=alpha_gamma,
            libscale=alpha_libscale,
        )
        # Blend per‑cell (broadcast over genes)
        blended_trans = X_trans + cell_alpha[:, None] * (diffused_trans - X_trans)
        if verbose:
            print("[magic_denoise] Per‑cell adaptive blending applied.")
    else:
        # Simple scalar blending
        a = np.clip(alpha, 0.0, 1.0)
        blended_trans = (1.0 - a) * X_trans + a * diffused_trans
        if verbose:
            print(f"[magic_denoise] Scalar blending (α={a:.3f}) applied.")

    # ------------------------------------------------------------------
    # 10️⃣ Row‑normalise in the transform space (preserve total mass)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_trans,
        rescale=1.0,
        return_library_size=True,
    )  # rows sum to 1

    # ------------------------------------------------------------------
    # 11️⃣ Inverse transform → raw‑count scale, then restore original lib‑size
    # ------------------------------------------------------------------
    denoised = inv_transform(blended_norm)                 # back to count‑like scale
    np.maximum(denoised, 0.0, out=denoised)               # guard against tiny negatives
    denoised = denoised * safe_original_libsize[:, None]  # exact original library size

    # ------------------------------------------------------------------
    # 12️⃣ Shrink very small positive values (β‑shrinkage)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of all positive entries gives a data‑driven β
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying β‑shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 13️⃣ Final safety clamp and return
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)   # ensure non‑negative

    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix.")

    return denoised
