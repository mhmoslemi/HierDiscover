# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """Approximate inverse of the Anscombe transform."""
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Smooth compression x → x²/(x+β) for tiny positive entries."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard scaling (unit variance) per gene."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    return X / scale, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """MAD‑based robust scaling (fallback to std if MAD≈0)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Convert MAD to an estimate of σ for a normal distribution
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    return X / scale, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)          # i = 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """Randomised SVD low‑rank reconstruction, forced non‑negative and row‑normalised."""
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    U, S, Vt = randomized_svd(
        X,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    X_approx = (U * S) @ Vt
    X_approx[X_approx < 0] = 0.0
    # Re‑normalise rows to keep the diffusion‑normalisation invariant
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def magic_denoise(
    X,
    # Graph parameters (defaults identical to the classic MAGIC implementation)
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Transform
    transform: str = "anscombe",          # "anscombe" or "sqrt"
    # Gene‑wise blending
    alpha: float = 0.7,                  # weight of diffused signal (0‑1)
    gamma: float = 1.0,
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # Diffusion weighting
    diffusion_weight_decay: float = 0.6,
    # Low‑rank post‑processing
    svd_dim: int = 25,
    svd_random_state=None,
    # Shrinkage of near‑zero predictions
    beta_shrink: float = 0.20,
    # Per‑gene marginal correction
    min_detection: float = 0.01,          # genes expressed in ≥1 % of cells are corrected
    max_scale_factor: float = 10.0,
    min_scale_factor: float = 0.1,
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced
    MAGIC‑style diffusion with reverse normalisation, robust
    variance stabilisation, adaptive gene‑wise blending and a
    marginal‑preserving post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to ``graphtools.Graph``.

    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform applied *before* graph construction.
        The Anscombe transform is the default because it gives the best
        Gaussian approximation for Poisson data.

    alpha, gamma : float
        Gene‑wise blending weight = α·(detection)ᵞ.  Larger α trusts the
        diffused signal more; γ shapes the dependence on detection fraction.

    scale_features, robust_scale : bool
        If ``scale_features`` is True the data are scaled column‑wise.
        ``robust_scale`` chooses MAD‑based scaling (default) or plain
        standard‑deviation scaling.

    diffusion_weight_decay : float
        Exponential weight for the diffusion trajectory
        ( 1 → uniform averaging, < 1 favours early steps, > 1 later steps ).

    svd_dim : int
        Number of components for optional low‑rank reconstruction (set
        ``svd_dim=0`` to skip).

    beta_shrink : float
        Strength of the x²/(x+β) shrinkage applied to tiny positive values
        (helps Poisson NLL).

    min_detection, max_scale_factor, min_scale_factor
        Controls the per‑gene marginal correction after the full
        denoising pipeline.

    verbose : bool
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
    # 1️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)
    elif transform == "sqrt":
        X_trans = np.sqrt(X_arr + 0.5)
    else:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_trans)
        else:
            X_scaled, gene_scale = _scale_features_std(X_trans)
    else:
        X_scaled = X_trans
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose matrix to diffuse (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse with exponential weighting
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else: keep original data (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to transformed space)
    # ------------------------------------------------------------------
    diffused = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)       # shape (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensure ∈[0,1]

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused transformed values (gene‑wise)
    # ------------------------------------------------------------------
    blended = (1.0 - weight_gene) * X_trans + weight_gene * diffused

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in transformed space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize = scprep.normalize.library_size_normalize(
        blended,
        rescale=1.0,
        return_library_size=True,
    )  # rows sum to 1, libsize = original row sum in transformed space

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction on the normalised matrix
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse variance‑stabilising transform + restore original library size
    # ------------------------------------------------------------------
    # Undo the normalisation: each row = blended_norm * libsize[:,None]
    # Then apply the inverse transform.
    if transform == "anscombe":
        # Undo Anscombe
        denoised = _inverse_anscombe(blended_norm * libsize[:, None])
    else:  # sqrt
        denoised = np.square(blended_norm * libsize[:, None]) - 0.5

    # Numerical safety – occasional small negatives may appear
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Shrink tiny positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Per‑gene marginal correction (match original column sums)
    # ------------------------------------------------------------------
    # Only adjust genes that are reasonably expressed (avoid inflating noise)
    gene_detected = detection >= min_detection
    orig_gene_sum = X_arr.sum(axis=0)
    cur_gene_sum = denoised.sum(axis=0)

    # Safe denominator
    denom = np.where(cur_gene_sum > 0, cur_gene_sum, 1.0)
    scale_factors = np.ones_like(orig_gene_sum, dtype=np.float64)

    # Compute scaling only for detected genes
    scale_factors[gene_detected] = orig_gene_sum[gene_detected] / denom[gene_detected]

    # Clamp extreme factors to avoid over‑amplifying noise
    scale_factors = np.clip(scale_factors, min_scale_factor, max_scale_factor)

    denoised *= scale_factors  # broadcasting over cells

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
