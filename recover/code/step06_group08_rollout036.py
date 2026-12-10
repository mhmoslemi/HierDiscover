# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
#  – Uses a variance‑stabilising transform (sqrt or Anscombe)
#  – Adds a cell‑wise detection weighting to the gene‑wise blending
#  – Performs a post‑hoc per‑gene scaling towards the original means
#  – Keeps the robust‑MAD feature scaling and optional low‑rank SVD
#  – Retains the shrink‑to‑zero step that is crucial for Poisson NLL
#  – All heavy work stays inside the 400 s / 2‑CPU budget
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


# ------------------------------------------------------------------
#  Helper utilities
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Smoothly compress very small positive entries.
    The map  x → x²/(x+β) reduces Poisson NLL for near‑zero predictions."""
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
    scale = mad * 1.4826                # MAD → σ estimate for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter)."""
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)   # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                # one diffusion step
        w = weight_decay ** i                 # exponential weight for step i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """Low‑rank reconstruction via randomized SVD.
    Enforces non‑negativity and re‑normalises rows (required for the
    diffusion‑normalisation invariant)."""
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


def _vst_transform(X: np.ndarray, method: str = "sqrt", offset: float = None) -> np.ndarray:
    """Variance‑stabilising transform.
    * ``sqrt``  –  √(x + ½) (Freeman‑Tukey).  
    * ``anscombe`` –  √(x + 3/8)."""
    X = np.asarray(X, dtype=np.float64)
    if method == "sqrt":
        off = 0.5 if offset is None else offset
    elif method == "anscombe":
        off = 3.0 / 8.0 if offset is None else offset
    else:
        raise ValueError(f"Unsupported VST method: {method}")
    return np.sqrt(X + off)


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------
def magic_denoise(
    X,
    # core diffusion arguments (defaults tuned for PBMC)
    knn: int = 30,
    t: int = 6,
    n_pca: int = 80,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.10,
    alpha: float = 0.40,          # baseline gene‑wise diffusion weight
    gamma: float = 1.0,           # exponent on gene‑wise detection fraction
    delta: float = 0.5,           # exponent on cell‑wise detection fraction
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting (uniform averaging by default)
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 60,
    svd_random_state=None,
    # post‑hoc per‑gene scaling (drives MSE down)
    posthoc_gene_scaling: bool = True,
    gene_scale_clip: tuple = (0.5, 2.0),
    # variance‑stabilising transform
    transform: str = "sqrt",      # "sqrt" or "anscombe"
    offset: float = None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion with
    several refinements that keep the Poisson loss low while improving
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink : float (default 0.10)
        Strength of the post‑processing shrinkage  x → x²/(x+β).
        Set to 0 to disable shrinkage.

    alpha, gamma, delta : float (defaults 0.40 / 1.0 / 0.5)
        Blending weight = α·(gene_det ^ γ)·(cell_det ^ δ).
        All weights are clipped to ``[0, 1]``.

    scale_features, robust_scale :
        Whether and how to scale genes before graph construction.

    diffusion_weight_decay :
        Exponential weighting factor for diffusion steps (1 → uniform).

    svd_dim :
        Number of components for optional low‑rank reconstruction
        (set to 0 to skip).

    posthoc_gene_scaling :
        If True, rescales each gene towards its original mean after all
        other processing (clipped to ``gene_scale_clip``).  This step
        reduces the log‑normalised MSE without harming the Poisson norm.

    transform, offset :
        Variant of variance‑stabilising transform.  ``offset`` overrides the
        built‑in default for the chosen method.

    verbose :
        Print intermediate timing / shape information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Prepare raw counts as dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (square‑root or Anscombe)
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_arr, method=transform, offset=offset)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (MAD or standard‑dev)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_vst)
        else:
            X_scaled, gene_scale = _scale_features_std(X_vst)
    else:
        X_scaled = X_vst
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep original data (no diffusion)

    # --------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo per‑gene scaling (back to VST‑space)
    # --------------------------------------------------------------
    diffused = diffused_scaled * gene_scale  # broadcasting

    # --------------------------------------------------------------
    # 8️⃣  Detection fractions (genes and cells) for adaptive blending
    # --------------------------------------------------------------
    gene_detection = (X_arr > 0).mean(axis=0)          # (n_genes,)
    cell_detection = (X_arr > 0).mean(axis=1)          # (n_cells,)

    # Blend weight = α·(gene_det)^γ·(cell_det)^δ  ∈ [0,1]
    wg_gene = np.power(gene_detection, gamma)
    wg_cell = np.power(cell_detection, delta)
    weight_matrix = alpha * wg_gene[None, :] * wg_cell[:, None]
    weight_matrix = np.clip(weight_matrix, 0.0, 1.0)

    # --------------------------------------------------------------
    # 9️⃣  Zero‑aware blending of raw and diffused VST values
    # --------------------------------------------------------------
    # start from diffused VST values, then linearly blend where we have
    # observed counts; for true zero entries we keep the diffused estimate.
    blended = (1.0 - weight_matrix) * X_vst + weight_matrix * diffused
    nonzero_mask = X_arr > 0
    blended[~nonzero_mask] = diffused[~nonzero_mask]

    # --------------------------------------------------------------
    # 🔟  Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended, rescale=1.0, return_library_size=True
    )
    # blended_norm rows already sum to 1; libsize_sqrt = Σ sqrt(original counts)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (helps remove residual noise)
    # --------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse VST transform (approximate) and restore library size
    # --------------------------------------------------------------
    #   denoised ≈ (blended_norm)² * libsize_sqrt
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (β = {:.3f})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Post‑hoc per‑gene scaling towards original means (MSE boost)
    # --------------------------------------------------------------
    if posthoc_gene_scaling:
        orig_means = X_arr.mean(axis=0)
        pred_means = denoised.mean(axis=0)
        # avoid division by zero for genes that vanished after processing
        scale_factors = np.where(pred_means > 0, orig_means / pred_means, 1.0)
        lo, hi = gene_scale_clip
        scale_factors = np.clip(scale_factors, lo, hi)
        if verbose:
            print("[magic_denoise] Post‑hoc gene scaling (clip = %s)" % str(gene_scale_clip))
        denoised *= scale_factors

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
