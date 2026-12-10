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


def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise compression of tiny positive entries.
    For each gene g, x → x² / (x + βg).  Larger βg → stronger shrinkage.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta_mat = beta_vec.reshape(1, -1)               # (1, n_genes)
    # denominator broadcasted over rows
    denom = X + beta_mat
    # keep zeros as zeros, otherwise apply the shrinkage formula
    out = np.where(X > 0, (X * X) / denom, 0.0)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene to unit variance (ignoring zero‑variance columns)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Scale each gene by its MAD (fallback to std when MAD≈0)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826                     # ≈ σ for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i , i = 0 … n_iter .
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)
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
    The reconstruction is forced non‑negative and rows are re‑normalised.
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


def magic_denoise(
    X,
    # core diffusion parameters
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "exact",               # “exact” (full graph) is now default
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.15,           # base shrinkage strength
    eta_shrink: float = 0.5,              # gene‑wise exponent for βg
    alpha: float = 0.5,
    gamma: float = 1.0,
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # misc
    offset: float = 0.5,                 # VST offset (√(x+offset))
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with reverse normalisation, robust per‑gene scaling, adaptive
    gene‑wise shrinkage and an optional low‑rank post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters passed to ``graphtools.Graph``.

    beta_shrink : float, default 0.15
        Base strength of the post‑processing shrinkage (x²/(x+β)).
    eta_shrink : float, default 0.5
        Exponent that turns the per‑gene detection fraction into a
        gene‑specific β (βg = βshrink / (detection^η + ε)).

    alpha, gamma : float, default 0.5 / 1.0
        Gene‑wise diffusion weight = α·detection^γ  (α∈[0,1]).

    scale_features, robust_scale : bool, default True / True
        Whether to scale genes before graph construction.
        ``robust_scale`` uses MAD‑based scaling; otherwise standard‑deviation scaling.

    diffusion_weight_decay : float, default 1.0
        Exponential weighting factor for the diffusion trajectory.
        >1 emphasises later (more diffused) steps; <1 favours early steps.

    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    offset : float, default 0.5
        Constant added before the square‑root variance‑stabilising transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to a dense float array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform  –  √(x + offset)
    # ------------------------------------------------------------------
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
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # If the matrix is larger than ~5 k cells we automatically fall back
    # to the approximate Nystrom solver to stay within the 400 s budget.
    if solver == "exact" and n_cells > 5000:
        if verbose:
            print("[magic_denoise] Falling back to approximate solver for >5k cells.")
        solver = "approximate"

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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep the original data (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # shape (n_genes,)
    # Clip α and γ to sensible ranges
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)        # ∈[0,1]

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused √‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation of the √‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # rows sum to 1

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (denoises residual noise)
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
    # 1️⃣2️⃣ Inverse Freeman–Tukey (square) transform + restore original
    #       library size (the sum of √‑transformed raw counts)
    # ------------------------------------------------------------------
    # Original library size measured in the √‑domain:
    orig_libsize_sqrt = X_sqrt.sum(axis=1)               # shape (n_cells,)
    denoised = np.square(blended_norm) * orig_libsize_sqrt[:, None]
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # Compute gene‑specific βg = βshrink / (detection^η + ε)
        eps = 1e-12
        beta_vec = beta_shrink / (np.power(detection, eta_shrink) + eps)
        # Genes never detected get an astronomically large β → zero‑out
        beta_vec = np.where(np.isfinite(beta_vec), beta_vec, 1e12)
        if verbose:
            print("[magic_denoise] Gene‑wise shrinkage (beta_shrink=%.3g, η=%.3g)" %
                  (beta_shrink, eta_shrink))
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Global re‑scaling so that the total number of molecules
    #       matches the original raw sum (keeps the Poisson normalisation
    #       factor ≈ 1 and protects the hard constraint).
    # ------------------------------------------------------------------
    total_raw = X_arr.sum()
    total_den = denoised.sum()
    if total_den > 0:
        denoised *= total_raw / total_den

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
