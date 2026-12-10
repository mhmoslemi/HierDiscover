# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import NMF
import warnings

# ------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones unchanged.
    The map  x → x²/(x+β) reduces Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """
    Standard‑scale each gene (column) to unit variance.
    Zero‑variance columns are left unchanged (scale = 1).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std, dtype=np.float64)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    For genes with MAD≈0 we fall back to the standard deviation.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    # fall back to std where MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i (i = 0 … n_iter).  When weight_decay=1.0
    the average reduces to an un‑weighted mean (the classic MAGIC).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)   # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i                # weight for step i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.
    Enforces non‑negativity and (optionally) re‑normalises rows.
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
    return X_approx


def _nmf_approx(X, n_components=30, max_iter=200, random_state=None):
    """
    Non‑negative low‑rank reconstruction via NMF (Frobenius loss).
    Returns a non‑negative matrix of the same shape as ``X``.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    model = NMF(
        n_components=n_components,
        init='nndsvda',
        solver='cd',
        beta_loss='frobenius',
        max_iter=max_iter,
        random_state=random_state,
        tol=1e-4,
    )
    # NMF expects non‑negative input
    X_nonneg = np.clip(X, 0, None)
    W = model.fit_transform(X_nonneg)        # (cells × k)
    H = model.components_                     # (k × genes)
    return np.dot(W, H)


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # 0️⃣ graph / diffusion parameters
    knn: int = 20,
    t: int = 4,
    n_pca: int = 30,
    solver: str = "approximate",  # ["approximate", "exact"]
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # 1️⃣ variance‑stabilising transform
    offset: float = 0.5,                     # Freeman‑Tukey offset
    # 2️⃣ gene‑wise scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # 3️⃣ diffusion weighting
    diffusion_weight_decay: float = 1.0,      # 1.0 → uniform averaging
    # 4️⃣ detection‑aware blending
    alpha: float = 0.7,                       # proportion of diffused signal for detected genes
    gamma: float = 1.5,                       # exponent on detection fraction
    # 5️⃣ post‑processing low‑rank approximations
    svd_dim: int = 0,                         # set >0 to enable SVD reconstruction
    svd_random_state=None,
    use_nmf: bool = False,
    nmf_dim: int = 30,
    nmf_max_iter: int = 200,
    # 6️⃣ shrinkage for very small values (crucial for Poisson loss)
    beta_shrink: float = 0.15,
    # 7️⃣ final inverse transform behaviour
    inverse_transform: str = "original",      # "original" (scale to original lib‑size) or "sqrt_norm"
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several refinements that improve log‑normalised MSE while
    respecting the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Arguments passed to :class:`graphtools.Graph`.

    offset :
        Offset used in the Freeman‑Tukey variance‑stabilising transform
        ``sqrt(x + offset)``.

    scale_features, robust_scale :
        Whether to scale genes before graph construction and which scaling
        method to use (standard deviation or MAD).

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory.
        ``1.0`` → classic un‑weighted averaging.

    alpha, gamma :
        Gene‑wise diffusion weight = ``alpha * detection**gamma``.
        ``alpha`` ∈ [0, 1]; ``gamma`` > 0.

    svd_dim, use_nmf, nmf_dim, nmf_max_iter :
        Optional low‑rank post‑processing.  Either a randomized SVD
        or a non‑negative matrix factorisation can be applied to the
        denoised counts.

    beta_shrink :
        Strength of the smooth shrinkage mapping
        ``x → x²/(x+β)`` applied to the final output.

    inverse_transform :
        * ``"original"`` – inverse the Freeman‑Tukey transform and
          rescale each cell to its *original* library size
          (recommended for lowest MSE).
        * ``"sqrt_norm"`` – the original MAGIC‑v4 behaviour
          (normalize sqrt‑values to sum = 1, then square).

    verbose :
        If true, prints a few progress messages.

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
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 0.5 Store original library sizes (sum of raw counts per cell)
    # ------------------------------------------------------------------
    libsize_original = X_arr.sum(axis=1).astype(np.float64)  # (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣ Freeman‑Tukey (√) variance‑stabilising transform
    # ------------------------------------------------------------------
    vst = np.sqrt(X_arr + offset)          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit‑variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            vst_scaled, gene_scale = _scale_features_robust(vst)
        else:
            vst_scaled, gene_scale = _scale_features_std(vst)
    else:
        vst_scaled = vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) sqrt‑data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        vst_scaled,
        n_pca=n_pca if vst_scaled.shape[1] > n_pca else None,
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
    # 4️⃣ Choose the matrix that will be diffused (approx. Nystrom or exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse (weighted average of t steps)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )

    # ------------------------------------------------------------------
    # 6️⃣ Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo the per‑gene scaling to obtain diffused sqrt‑values
    diffused_sqrt = diffused_scaled * gene_scale    # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣ Gene‑wise detection fractions → diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells where gene is detected
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # shape (1, n_genes)

    # ------------------------------------------------------------------
    # 8️⃣ Zero‑aware blending of raw and diffused sqrt‑values
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - wg) * vst + wg * diffused_sqrt
    # For entries that were originally zero we keep the diffused estimate
    zero_mask = X_arr == 0
    blended_sqrt[zero_mask] = diffused_sqrt[zero_mask]

    # ------------------------------------------------------------------
    # 9️⃣ Inverse Freeman‑Tukey transform + library‑size rescaling
    # ------------------------------------------------------------------
    if inverse_transform == "original":
        # Inverse sqrt transform (x -> x² - offset) and then
        # rescale each cell to its original library size.
        counts_est = np.square(blended_sqrt) - offset
        np.maximum(counts_est, 0, out=counts_est)          # enforce non‑negativity
        # Rescale rows to original total counts
        row_sum = counts_est.sum(axis=1)                   # (cells,)
        eps = 1e-12
        scale_factors = (libsize_original + eps) / (row_sum + eps)
        denoised = counts_est * scale_factors[:, None]
    elif inverse_transform == "sqrt_norm":
        # The original MAGIC‑v4 behaviour (kept for reproducibility)
        blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
            blended_sqrt, rescale=1.0, return_library_size=True
        )  # rows sum to 1, libsize_sqrt = sum(sqrt(counts+offset))
        denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    else:
        raise ValueError("inverse_transform must be 'original' or 'sqrt_norm'")

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Optional low‑rank reconstruction (SVD)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        denoised = _lowrank_approx(
            denoised, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional NMF low‑rank reconstruction (non‑negative)
    # ------------------------------------------------------------------
    if use_nmf:
        if verbose:
            print("[magic_denoise] Low‑rank NMF (k=%d, max_iter=%d)" % (nmf_dim, nmf_max_iter))
        denoised = _nmf_approx(
            denoised,
            n_components=nmf_dim,
            max_iter=nmf_max_iter,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Smooth shrinkage of very small positive values (critical for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta=%.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Final sanity checks
    # ------------------------------------------------------------------
    # Ensure no negative entries have crept in (should not happen)
    np.maximum(denoised, 0, out=denoised)

    return denoised
