# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import scanpy as sc
from scipy.sparse.linalg import eigsh
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import NMF


# ----------------------------------------------------------------------
#  Helper utilities (all top‑level – no closures)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while keeping larger ones unchanged.
    The smooth map   x → x²/(x+β)   reduces the Poisson NLL for near‑zero predictions."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene (column) to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std, dtype=np.float64)
    good = std > eps
    scale[good] = std[good]
    return X / scale, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using the median absolute deviation (MAD)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826  # MAD → σ for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)   # fall back to std when MAD≈0
    scale[scale < eps] = 1.0
    return X / scale, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """Weighted average of a diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter)."""
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X: np.ndarray, n_components: int = 30, random_state=None):
    """Randomised SVD low‑rank reconstruction (non‑negative, row‑normalised)."""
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
    row_sum = X_approx.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return X_approx / row_sum


def _anscombe_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Freeman–Tukey / Anscombe variance‑stabilising transform."""
    return np.sqrt(counts + offset)


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    # core diffusion parameters ------------------------------------------------
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage ----------------------------------------------------
    beta_shrink: float = 0.15,
    alpha: float = 0.6,          # larger diffusion weight than the v3 default
    gamma: float = 1.0,          # detection exponent
    delta: float = 1.0,          # variance exponent
    # feature scaling ---------------------------------------------------------
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting -----------------------------------------------------
    diffusion_weight_decay: float = 1.2,  # >1 → later steps get more influence
    # optional low‑rank post‑processing ---------------------------------------
    svd_dim: int = 30,
    use_nmf: bool = False,
    nmf_max_iter: int = 200,
    # misc --------------------------------------------------------------------
    verbose: bool = False,
    offset: float = 0.5,  # √(counts+offset) – 0.5 = Freeman–Tukey, 0.375 = Anscombe
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion.

    The pipeline follows the “reverse‑normalisation” philosophy that works best
    for Poisson‑based loss:
        * variance‑stabilise raw counts (√ transformed)
        * optional robust per‑gene scaling
        * build a k‑NN graph (PCA‑reduced, optional Nystrom approx)
        * diffusion with optional exponential weighting of later steps
        * gene‑wise adaptive blending of raw and diffused signals
        * library‑size normalisation **in the transformed space**
        * optional low‑rank reconstruction (SVD or NMF)
        * back‑transform to counts and compress tiny positives

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    The remaining arguments are described in the docstring; most of them keep
    the defaults from the previous version but have been slightly tuned
    (e.g. `alpha=0.6`, `diffusion_weight_decay=1.2`, `robust_scale=True`).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no unnecessary copy)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Freeman–Tukey / Anscombe)
    # --------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr, offset=offset)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust MAD by default)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix (low‑rank)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (exponential weighting)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else – keep the original (no diffusion)

    # --------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over cells

    # --------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and variance for adaptive blending
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                     # (n_genes,)
    # Normalised variance (0‑1)
    variance = np.var(X_sqrt, axis=0)
    var_min = variance.min()
    var_max = variance.max()
    var_norm = (variance - var_min) / (var_max - var_min + 1e-12)

    # Blend raw & diffused sqrt‑values gene‑wise
    # weight = α·det^γ + (1‑α)·var^δ  → ∈[0,1]
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = max(gamma, 0.0)
    delta = max(delta, 0.0)
    weight_gene = alpha * np.power(detection, gamma) + (1.0 - alpha) * np.power(var_norm, delta)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)       # safety

    # Broadcast weight_gene (shape (n_genes,)) across cells
    blended_sqrt = X_sqrt * (1.0 - weight_gene) + diffused_sqrt * weight_gene

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑space
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # rows sum to 1, libsize_sqrt = Σ sqrt(count+offset) per cell

    # --------------------------------------------------------------
    # 🔟  Optional low‑rank reconstruction (SVD or NMF)
    # --------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank reconstruction (dim=%d, NMF=%s)" %
                  (svd_dim, use_nmf))
        if use_nmf:
            # NMF respects non‑negativity; initialise with NNDSVD for speed
            nmf = NMF(
                n_components=svd_dim,
                init="nndsvda",
                max_iter=nmf_max_iter,
                random_state=random_state,
            )
            W = nmf.fit_transform(blended_norm)      # (cells × svd_dim)
            H = nmf.components_                       # (svd_dim × genes)
            blended_norm = np.dot(W, H)
            # Re‑normalise rows (the NMF factors are not guaranteed to sum to 1)
            row_sum = blended_norm.sum(axis=1, keepdims=True)
            row_sum[row_sum == 0] = 1.0
            blended_norm = blended_norm / row_sum
        else:
            blended_norm = _lowrank_approx(
                blended_norm,
                n_components=svd_dim,
                random_state=random_state,
            )

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse Freeman–Tukey / Anscombe transform + restore library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Shrink tiny positive predictions (crucial for Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Final clean‑up (optional hard zeroing of ultra‑small values)
    # --------------------------------------------------------------
    eps_zero = 1e-8
    denoised[denoised < eps_zero] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
