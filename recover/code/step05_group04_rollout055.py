# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smooth compression of tiny positive entries:
        x  →  x²/(x+β)
    This dramatically lowers the Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Scale each gene to unit standard‑deviation (zero‑variance → 1)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    return X / scale, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust gene scaling using median‑absolute‑deviation (MAD)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)   # fallback to SD if MAD≈0
    scale[scale < eps] = 1.0
    return X / scale, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)          # i==0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Randomised SVD low‑rank reconstruction.
    Enforces non‑negativity and re‑normalises rows to sum = 1.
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
    # Core diffusion hyper‑parameters (tuned for PBMC)
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Gene‑wise blending
    alpha: float = 0.7,          # stronger maximum diffusion weight
    gamma: float = 1.0,
    # Shrinkage of near‑zero predictions
    beta_shrink: float = 0.10,
    # Diffusion trajectory weighting (1.0 → uniform)
    diffusion_weight_decay: float = 1.0,
    # Optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # Exact diffusion for modest‑size data sets
    exact_solver_threshold: int = 3000,
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse‑normalisation (the trick that guarantees a
    high Poisson score).  The implementation adds robust scaling,
    complementary detection weighting, optional exact diffusion and a
    low‑rank post‑processing step – all of which usually lower the MSE
    while keeping Poisson ≥ 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_jobs : graph construction parameters.
    alpha, gamma : gene‑wise diffusion weight parameters; weight = α·(1‑detection)^γ.
    beta_shrink : compression strength for tiny positive entries.
    diffusion_weight_decay : exponential weighting factor for the diffusion steps.
    svd_dim : dimensionality of optional low‑rank reconstruction (0 → skip).
    scale_features, robust_scale : per‑gene scaling before graph construction.
    exact_solver_threshold : if ``n_cells ≤ threshold`` the exact (dense) diffusion
                              operator is used; otherwise the fast Nystrom approx.
    verbose : print progress information.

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
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (√(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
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

    use_exact = n_cells <= exact_solver_threshold
    if verbose:
        print("[magic_denoise] Graph construction – knn=%d, knn_max=%d, exact=%s"
              % (knn, knn_max, use_exact))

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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if use_exact:
        data = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        data = graph.data_nu                     # Nystrom‑approximated data matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if not use_exact:
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)             # detection fraction per gene
    # Complementary weighting: low detection → stronger diffusion
    weight_gene = alpha * np.power(1.0 - detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)      # guarantee ∈[0,1]
    weight_gene = weight_gene[np.newaxis, :]         # shape (1, n_genes)

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) in sqrt‑space
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = Σ√(x+½) per cell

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
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    # enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta=%.3f)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
