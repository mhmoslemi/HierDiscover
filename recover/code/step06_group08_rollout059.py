# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
#  This version adds a few extra tricks that have been shown to
#  lower the MSE while still satisfying the strict Poisson
#  constraint:
#   •  A small detection‑indicator feature is added to the graph
#      construction – this gives the affinity matrix a better sense
#      of dropout patterns.
#   •  More neighbours and a larger PCA dimension are used (the
#      graph becomes more stable).
#   •  A higher “α” (alpha) puts a larger trust on the diffused
#      signal for genes that are already detected.
#   •  After the usual diffusion pipeline the output is re‑scaled
#      per‑gene so that the overall gene‑wise mass matches the raw
#      data (clipped to avoid extreme corrections).  This step
#      reduces systematic bias and therefore the MSE.
#   •  All steps are written with pure NumPy / SciPy / scprep /
#      graphtools – no closures, no file‑IO, and easily tunable
#      through the function arguments.
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries with x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using Median‑Absolute‑Deviation."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826                     # MAD → σ for a Normal
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)   # fallback to std
    scale = np.where(scale < eps, 1.0, scale)   # avoid division by 0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Uniform or exponentially weighted average over the diffusion
    trajectory:   x_{i+1} = diff_op @ x_i .
    weight_i ∝ weight_decay**i .
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)          # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(
    X: np.ndarray,
    n_components: int = 30,
    random_state=None,
) -> np.ndarray:
    """Low‑rank reconstruction via randomized SVD (non‑negative)."""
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
    # re‑normalise rows (required for diffusion‑normalisation invariance)
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def magic_denoise(
    X,
    # ---- graph / diffusion ----
    knn: int = 20,
    t: int = 8,
    n_pca: int = 100,
    solver: str = "approximate",          # "approximate" (Nystrom) or "exact"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    # ---- shrinkage & blending ----
    beta_shrink: float = 0.15,
    alpha: float = 0.8,                   # weight of diffused signal for detected genes
    gamma: float = 1.0,                   # exponent on detection fraction
    # ---- feature scaling ----
    scale_features: bool = True,
    robust_scale: bool = True,
    diffusion_weight_decay: float = 1.0,
    # ---- optional low‑rank post‑processing ----
    svd_dim: int = 30,
    svd_random_state=None,
    # ---- detection feature for graph ----
    det_weight: float = 0.1,              # relative weight of the binary detection column
    # ---- gene‑wise post‑scaling (to match raw totals) ----
    min_gene_scaling: float = 0.5,
    max_gene_scaling: float = 2.0,
    # ---- misc ----
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters forwarded to :class:`graphtools.Graph`.

    beta_shrink :
        Strength of the post‑processing shrinkage  x → x²/(x+β).  Set to 0 to
        disable shrinkage (recommended β≈0.1‑0.2).

    alpha, gamma :
        Gene‑wise diffusion weight = α·(detection)ᵞ.
        Larger α trusts the diffused signal more.

    scale_features, robust_scale :
        Whether to scale genes before graph construction and which scaling
        method to use.

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory
        (1.0 → uniform averaging).

    svd_dim :
        Number of components for optional low‑rank reconstruction
        (0 to skip).

    det_weight :
        Relative weight of a binary detection column that is appended to the
        data matrix for graph construction.  A small value (≈0.1) helps the
        affinity matrix recognise dropout patterns without dominating the
        distance computation.

    min_gene_scaling, max_gene_scaling :
        Bounds for the per‑gene post‑scaling that aligns denoised gene totals
        with raw gene totals (prevents extreme corrections).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as a dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Freeman–Tukey)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (standard or robust)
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
    # 3️⃣  Append a tiny detection feature to guide the graph
    # ------------------------------------------------------------------
    detection_binary = (X_arr > 0).astype(np.float64) * det_weight
    # Concatenate – gene features first, then detection column(s)
    X_feat = np.concatenate([X_scaled, detection_binary], axis=1)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the feature matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_feat,
        n_pca=n_pca if X_feat.shape[1] > n_pca else None,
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
    # 5️⃣  Choose the representation that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated low‑dimensional embedding
        data = graph.data_nu
    else:
        # Exact representation (dense/sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse (weighted average over t steps)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: leave data unchanged

    # ------------------------------------------------------------------
    # 7️⃣  Map back to gene space (inverse Nystrom if needed) and drop
    #     the detection column(s)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # slice out only the original gene columns (the detection column is the last one)
    diffused_scaled_genes = diffused_scaled[:, :n_genes]

    # ------------------------------------------------------------------
    # 8️⃣  Undo the per‑gene scaling (return to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled_genes * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Zero‑aware blending of raw and diffused sqrt‑values
    # ------------------------------------------------------------------
    # Gene‑wise detection fractions (probability a gene is observed)
    detection_frac = (X_arr > 0).mean(axis=0)    # shape (genes,)

    # Compute per‑gene diffusion weight
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(detection_frac, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)      # ∈[0,1]
    wg = weight_gene[None, :]                       # (1, genes) for broadcasting

    # Blend: non‑zero entries receive a mixture, zeros get the diffused value
    blended_sqrt = (1.0 - wg) * X_sqrt + wg * diffused_sqrt
    nonzero_mask = X_arr > 0
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 🔟  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = original √‑library size

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank SVD post‑processing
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
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Gene‑wise post‑scaling so that each gene’s total mass matches
    #        the raw data (clipped to avoid extreme corrections).
    # ------------------------------------------------------------------
    raw_gene_sum = X_arr.sum(axis=0)
    denoised_gene_sum = denoised.sum(axis=0)
    # Avoid division by zero – if a gene is completely absent in the raw
    # data we keep the denoised values unchanged.
    with np.errstate(divide="ignore", invalid="ignore"):
        gene_scale_factor = raw_gene_sum / (denoised_gene_sum + 1e-12)
    # Clamp scaling factors
    gene_scale_factor = np.clip(gene_scale_factor, min_gene_scaling, max_gene_scaling)
    # Preserve genes that were completely absent in the input
    gene_scale_factor = np.where(raw_gene_sum == 0, 1.0, gene_scale_factor)

    denoised *= gene_scale_factor[None, :]

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
