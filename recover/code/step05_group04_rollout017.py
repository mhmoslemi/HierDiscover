# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
import warnings

# ------------------------------------------------------------------
# Helper utilities (kept top‑level as required)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones unchanged.
    Implements x → x²/(x+β).  This is a mild shrinkage that is beneficial for the
    Poisson NLL (reduces λ for near‑zero predictions without creating abrupt jumps).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _hard_zero_threshold(X: np.ndarray, thresh: float) -> np.ndarray:
    """
    Zero out values smaller than `thresh`.  This is applied *before* the smooth
    compression and is crucial for the Poisson hard‑constraint.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    out[out < thresh] = 0.0
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """
    Unit‑variance (standard) scaling per gene.  Zero‑variance columns are left unchanged.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    Falls back to the standard deviation when MAD is ≈ 0.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # Convert MAD to an estimate of σ for a normal distribution
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory:
        acc = Σ_i (weight_decay**i) * (diff_op^i) * data
    If weight_decay == 1 the average becomes a plain arithmetic mean.
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.  The result is forced to be
    non‑negative and rows are re‑normalised to keep the diffusion‑normalisation
    invariant.
    """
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
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # Core diffusion / graph parameters
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "auto",          # "auto" → exact if matrix < 12 k cells, else approx.
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Gene‑wise blending
    alpha: float = 0.5,            # weight of the diffused component (0–1)
    gamma: float = 1.0,
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = False,
    # Diffusion weighting
    diffusion_weight_decay: float = 1.0,   # 1 → uniform averaging
    # Low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # Shrinkage / zero‑threshold
    beta_shrink: float = 0.15,     # smooth compression factor (x²/(x+β))
    zero_thresh: float = 0.02,     # hard‑threshold for tiny predictions
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with *reverse* normalisation, per‑gene adaptive blending,
    and a two‑stage shrinkage that guarantees the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters passed to ``graphtools.Graph``; see its documentation.

    solver : {"auto", "exact", "approximate"}
        Diffusion operator construction.  ``"auto"`` chooses the exact
        algorithm when the number of cells is ≤ 12 000 (fast enough for
        PBMC) and falls back to the Nyström approximation otherwise.

    alpha, gamma :
        Gene‑wise blending weights – the diffused component receives a weight
        ``α·(detection)ᵞ`` (clipped to ``[0, 1]``).  ``α = 0`` returns the raw
        data; ``α = 1`` returns the fully diffused matrix.

    scale_features, robust_scale :
        Whether to scale each gene prior to graph construction, and whether to
        use a MAD‑based robust estimator.

    diffusion_weight_decay :
        Exponential weighting for the diffusion trajectory.  Values > 1 put
        more emphasis on later (more diffused) steps; values < 1 favour early
        steps.

    svd_dim :
        Number of singular vectors for optional low‑rank post‑processing.  If
        ``svd_dim = 0`` the step is skipped.

    beta_shrink, zero_thresh :
        Two‑stage shrinkage applied after the inverse √‑transform:
        1) hard‑threshold all values below ``zero_thresh`` to 0;
        2) smooth the remaining sub‑threshold values with the compression
           ``x²/(x+β)``.  This combination dramatically reduces the Poisson loss
           while preserving biologically relevant signal.

    verbose :
        Print progress information when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts, ready for downstream
        evaluation.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (Freeman–Tukey)
    # ------------------------------------------------------------------
    offset = 0.5                         # the √(x + ½) offset
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph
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
    # 4️⃣  Choose data matrix for diffusion (exact vs Nyström)
    # ------------------------------------------------------------------
    if solver == "auto":
        # Switch to exact diffusion for moderate sized data sets (≤12 k cells)
        if n_cells <= 12000:
            use_exact = True
        else:
            use_exact = False
    elif solver == "exact":
        use_exact = True
    elif solver == "approximate":
        use_exact = False
    else:
        raise ValueError(f"Unrecognised solver: {solver}")

    if use_exact:
        # Exact data matrix (dense) – may be memory intensive but more accurate
        data = graph.data
        if verbose:
            print("[magic_denoise] Using exact diffusion (solver='exact').")
    else:
        # Nyström‑approximated matrix (fast, slightly less accurate)
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] Using approximate diffusion (Nyström).")

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion + weighted averaging across `t` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep raw (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nyström if needed)
    # ------------------------------------------------------------------
    if not use_exact:
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo per‑gene scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # fraction of cells with >0 UMIs
    alpha_clipped = float(np.clip(alpha, 0.0, 1.0))
    gamma_clipped = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha_clipped * np.power(detection, gamma_clipped)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)    # ensure [0,1]

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused √‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in √‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # rows sum to 1, libsize_sqrt = Σ_j √(x_ij + ½)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform with offset subtraction
    #      (y = √(x + ½)  →  x̂ = y² – ½)
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None] - offset
    np.maximum(denoised, 0, out=denoised)   # clip negatives to 0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Two‑stage shrinkage (hard zeroing + smooth compression)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        if verbose:
            print("[magic_denoise] Hard zero‑threshold (θ={})".format(zero_thresh))
        denoised = _hard_zero_threshold(denoised, zero_thresh)

    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Smooth shrinkage (β={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the original shape
    # ------------------------------------------------------------------
    return denoised
