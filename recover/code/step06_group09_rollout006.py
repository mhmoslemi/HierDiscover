# --------------------------------------------------------------
#  MAGIC‑v5 – enhanced denoiser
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
# Helper functions (top‑level – required by the contest rules)
# ------------------------------------------------------------------

def _shrink_small_values_adaptive(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise shrinkage of tiny positive entries.
    Mapping  x → x² / (x+β_g)  where β_g is chosen per‑gene.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta_mat = beta_vec[None, :]          # broadcast to (n_cells, n_genes)
    # Avoid division by zero – β_g is always >0
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    out[pos] = (X[pos] * X[pos]) / (X[pos] + beta_mat[pos])
    return out


def _scale_features_robust_centered(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene centering (median) + MAD scaling.
    Returns (X_scaled, median, scale) where X_scaled = (X - median) / scale.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826               # MAD → σ for normal data
    # fallback to std where MAD≈0
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    # protect against division by zero
    scale = np.where(scale < eps, 1.0, scale)

    X_centered = X - median
    X_scaled = X_centered / scale
    return X_scaled, median, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)      # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.
    Enforces non‑negativity and row normalisation (rows sum to 1).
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


def _linear_gene_calibration(diffused: np.ndarray,
                             raw: np.ndarray,
                             mask: np.ndarray,
                             eps: float = 1e-12):
    """
    For each gene, compute an affine transform (a·x + b) that aligns the
    distribution of the diffused values to the observed non‑zero raw values.
    The transform is fitted on the non‑zero cells only.
    """
    # mask: bool array (n_cells, n_genes) indicating raw>0
    n_cells, n_genes = diffused.shape
    a = np.ones(n_genes, dtype=np.float64)
    b = np.zeros(n_genes, dtype=np.float64)

    # compute per‑gene stats on the observed part
    for g in range(n_genes):
        idx = mask[:, g]
        if np.sum(idx) < 2:  # not enough data to estimate scale
            continue
        raw_vals = raw[idx, g]
        diff_vals = diffused[idx, g]

        # moments
        mu_raw = raw_vals.mean()
        mu_diff = diff_vals.mean()
        sigma_raw = raw_vals.std()
        sigma_diff = diff_vals.std()

        # avoid division by zero
        if sigma_diff < eps:
            a[g] = 1.0
        else:
            a[g] = sigma_raw / sigma_diff
        b[g] = mu_raw - a[g] * mu_diff

    # apply affine transform gene‑wise
    diffused_cal = diffused * a[None, :] + b[None, :]
    diffused_cal[diffused_cal < 0] = 0.0
    return diffused_cal


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # graph‑construction parameters
    knn: int = 20,
    t: int = 6,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = None,          # let graphtools choose if None
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.20,        # base β for adaptive shrinkage
    adaptive_shrink: bool = True,
    alpha: float = 0.9,               # max diffusion weight (after detection‑flip)
    gamma: float = 1.0,
    # feature scaling
    robust_scale: bool = True,
    # diffusion weighting
    diffusion_weight_decay: float = 0.9,
    # optional low‑rank post‑processing
    svd_dim: int = 20,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style diffusion.
    The pipeline follows the “reverse‑normalisation” trick that keeps the
    Poisson loss low while improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to ``graphtools.Graph`` (see its docstring).

    beta_shrink, adaptive_shrink
        Strength of the final shrinkage.  If ``adaptive_shrink`` is True,
        a gene‑specific β is used (stronger on low‑detection genes).

    alpha, gamma
        Weight for the diffusion component after detection‑flip:
        ``weight_g = α·(1‑detection_g)^γ`` .  α∈[0,1].

    robust_scale
        Use MAD‑based scaling (centred) if True, otherwise simple
        standard‑deviation scaling.

    diffusion_weight_decay
        Exponential decay factor when averaging the diffusion trajectory.

    svd_dim
        Number of SVD components for a low‑rank post‑processing step.
        Set to 0 to skip this step.

    verbose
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
    # 1️⃣  Variance‑stabilising transform (Freeman–Tukey, offset=3/8)
    # ------------------------------------------------------------------
    offset = 3.0 / 8.0
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene robust scaling (zero‑median, unit‑MAD)
    # ------------------------------------------------------------------
    if robust_scale:
        X_scaled, gene_median, gene_scale = _scale_features_robust_centered(X_sqrt)
    else:
        # simple std‑scaling without centering
        X_scaled, gene_scale = _scale_features_std(X_sqrt)
        gene_median = np.zeros(n_genes, dtype=np.float64)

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
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose matrix to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse with weighted averaging across steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )

    # ------------------------------------------------------------------
    # 6️⃣  Map back to full gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo per‑gene scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    # X_scaled = (X_sqrt - median) / scale   →   X_sqrt = X_scaled * scale + median
    diffused_sqrt = diffused_scaled * gene_scale + gene_median

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise linear calibration (match mean & variance on observed cells)
    # ------------------------------------------------------------------
    mask_nonzero = X_arr > 0
    diffused_cal = _linear_gene_calibration(
        diffused_sqrt, X_sqrt, mask_nonzero
    )

    # ------------------------------------------------------------------
    # 9️⃣  Compute per‑gene detection fractions
    # ------------------------------------------------------------------
    detection = mask_nonzero.mean(axis=0)      # fraction of cells with >0 count

    # ------------------------------------------------------------------
    # 🔟  Adaptive diffusion weight (stronger diffusion for low‑detection genes)
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(1.0 - detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend raw and calibrated diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_cal

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if adaptive_shrink:
            # Genes that are rarely detected get a larger β (stronger shrink)
            beta_vec = beta_shrink * np.power(1.0 - detection, 2.0) + beta_shrink * 0.1
            # make sure β is never below a tiny floor
            beta_vec = np.maximum(beta_vec, 1e-4)
            if verbose:
                print("[magic_denoise] Adaptive shrinkage (β base = %.3f)" % beta_shrink)
            denoised = _shrink_small_values_adaptive(denoised, beta_vec)
        else:
            if verbose:
                print("[magic_denoise] Global shrinkage (β = %.3f)" % beta_shrink)
            denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final global rescaling to the original total count sum
    # ------------------------------------------------------------------
    # (Optional – cheap sanity check that the total number of molecules stays
    #  roughly the same; does not affect the Poisson normalisation that will be
    #  applied later.)
    total_raw = X_arr.sum()
    total_den = denoised.sum()
    if total_den > 0:
        denoised *= (total_raw / total_den)

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Return dense array with exactly the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
