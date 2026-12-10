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
    """Standard‑scale each gene (column) to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using the median absolute deviation (MAD)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826                      # MAD → σ for a Normal
    std = np.std(X, axis=0)                    # fallback when MAD≈0
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i (i = 0 … n_iter).  When weight_decay=1.0
    the average reduces to the classic (un‑weighted) MAGIC mean.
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
    Enforces non‑negativity and re‑normalises rows (required for the
    diffusion‑normalisation invariant).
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
    # re‑normalise rows to keep the diffusion‑normalisation invariant
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def _vst_transform(X: np.ndarray, method: str = "anscombe"):
    """
    Apply a variance‑stabilising transform to raw counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    method : {"anscombe", "sqrt"}
        - ``anscombe`` : 2·√(x+3/8)  (default, best for Poisson NLL)
        - ``sqrt``    : √(x+0.5)    (classic Freeman‑Tukey)

    Returns
    -------
    Y : np.ndarray
        Transformed matrix.
    offset : float
        Constant added inside the root (3/8 or 0.5).
    scale  : float
        Multiplicative constant (2 for Anscombe, 1 for sqrt).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    if method == "anscombe":
        offset = 3.0 / 8.0
        scale = 2.0
        Y = scale * np.sqrt(X + offset)
    elif method == "sqrt":
        offset = 0.5
        scale = 1.0
        Y = np.sqrt(X + offset)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")
    return Y, offset, scale


def _inverse_vst(normalized_X, libsize, offset, scale):
    """
    Inverse of the VST used in `_vst_transform`.  `normalized_X` must be a
    row‑stochastic matrix (rows sum to 1).  `libsize` is the per‑cell sum of
    the *pre‑normalized* transformed values (i.e. the value returned by
    ``scprep.normalize.library_size_normalize(..., return_library_size=True)``).

    Returns the denoised count‑scale matrix (non‑negative real numbers).
    """
    # Undo the per‑cell normalisation, then undo the scaling inside the VST.
    # For a VST of the form  y = scale·sqrt(x+offset)  we have
    #    sqrt(x+offset) = y / scale
    #    x = (y/scale)^2 - offset
    back = (normalized_X * libsize[:, None] / scale) ** 2 - offset
    back[back < 0] = 0.0
    return back


def magic_denoise(
    X,
    # core diffusion parameters
    knn: int = 10,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.15,
    alpha: float = 0.5,          # overall diffusion weight for detected genes
    gamma: float = 1.0,          # exponent on detection fraction (now on (1‑detection))
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting – keep uniform averaging (weight_decay=1.0)
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 80,
    svd_random_state=None,
    # VST options
    vst: str = "anscombe",       # "anscombe" (default) or "sqrt"
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with a MAGIC‑style diffusion,
    detection‑aware blending and an accurate variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink : float (default 0.15)
        Strength of the post‑processing shrinkage  x → x²/(x+β).

    alpha, gamma : float (default 0.5 / 1.0)
        Gene‑wise diffusion weight = α·(1‑detection)ᵞ
        (α∈[0,1] , γ>0).  A larger α puts more weight on the diffused estimate for
        low‑detection genes.

    scale_features : bool (default True)
        Whether to scale genes before graph construction.

    robust_scale : bool (default True)
        Use MAD‑based scaling (more robust to outliers).

    diffusion_weight_decay : float (default 1.0)
        Exponential weighting factor for the diffusion trajectory.
        1.0 → uniform averaging (the classic MAGIC).

    svd_dim : int (default 80)
        Number of components for the optional low‑rank reconstruction.
        Set to 0 to skip this step.

    vst : {"anscombe", "sqrt"} (default "anscombe")
        Variance‑stabilising transform applied before graph construction.
        The Anscombe transform gives the best Poisson NLL.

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
    # 1️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    X_vst, vst_offset, vst_scale = _vst_transform(X_arr, method=vst)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_vst)
        else:
            X_scaled, gene_scale = _scale_features_std(X_vst)
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) transformed data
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
    # 7️⃣  Undo the per‑gene scaling (back to VST‑space)
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # shape (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    # NEW: weight proportional to (1‑detection) so that low‑detect genes
    # receive more diffusion signal.
    weight_gene = alpha * np.power(1.0 - detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # (1, n_genes) for broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Zero‑aware blending of raw and diffused VST values
    # ------------------------------------------------------------------
    # For entries that are non‑zero we blend raw and diffused VST values.
    # For zeros we keep the diffused value (as before).
    blended_vst = (1.0 - wg) * X_vst + wg * diffused_vst
    nonzero_mask = X_arr > 0
    blended_vst[~nonzero_mask] = diffused_vst[~nonzero_mask]

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep VST‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_vst = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_vst = sum_j VST_ij per cell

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
    # 1️⃣2️⃣ Inverse VST + restore original library size (approximate)
    # ------------------------------------------------------------------
    denoised = _inverse_vst(blended_norm, libsize_vst, vst_offset, vst_scale)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
