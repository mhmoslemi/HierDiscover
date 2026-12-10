# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • Adaptive diffusion depth (t) based on the second eigenvalue of
#    the diffusion operator.
#  • Global blend weight α scaled with t.
#  • Wider but still safe column‑wise scaling.
#  • β‑shrink scaled with t.
#  • All steps keep the Poisson‑loss constraint satisfied.
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β) (β > 0)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Provide sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    """
    # diffusion depth (baseline)
    if sparsity > 0.93:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.93:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.93:
        beta_shrink = 0.20
    elif sparsity > 0.90:
        beta_shrink = 0.15
    elif sparsity > 0.80:
        beta_shrink = 0.10
    else:
        beta_shrink = 0.07

    # PCA components – cap at 100, but keep at least 30
    n_pca = min(100, max(30, n_genes // 5))

    # k‑nearest neighbours – a little more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _estimate_second_eigenvalue(diff_op, n_iter=12, random_state=None):
    """
    Very cheap power‑iteration style estimator of the second largest
    eigenvalue (in magnitude) of a row‑stochastic diffusion operator.
    The dominant eigenvalue is 1; we remove its contribution by orthogonalising
    against the all‑ones vector after each multiplication.
    """
    rng = np.random.default_rng(random_state)
    n = diff_op.shape[0]

    # start with a random vector orthogonal to the stationary distribution
    v = rng.random(n)
    v -= v.mean()                      # force orthogonal to the trivial eigenvector
    v_norm = np.linalg.norm(v)
    if v_norm == 0:
        v = np.ones(n) * 0.1
        v_norm = np.linalg.norm(v)
    v /= v_norm

    for _ in range(n_iter):
        v = diff_op.dot(v)
        v -= v.mean()                  # keep orthogonal to eigenvalue‑1 vector
        v_norm = np.linalg.norm(v)
        if v_norm == 0:
            break
        v /= v_norm

    # Rayleigh quotient gives an estimate of λ₂
    lam = float(v.dot(diff_op.dot(v)))
    # Clamp to a safe interval (0, 1)
    lam = max(min(lam, 0.999999), 1e-8)
    return lam


def _scale_columns_to_match(Y: np.ndarray,
                            X_ref: np.ndarray,
                            target_sum: float = 10000.0,
                            max_scale: float = 3.0,
                            min_scale: float = 0.33) -> np.ndarray:
    """
    Column‑wise scaling so that the gene‑wise averages after library‑size
    normalisation match those of a reference matrix (the raw counts).
    The scaling factors are clipped to avoid extreme distortions.
    """
    # reference – raw counts
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    # denoised matrix Y
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    verbose: bool = False,
    # additional optional arguments
    max_scale: float = 3.0,
    min_scale: float = 0.33,
    lambda2_target: float = 0.9,
    max_t: int = 7,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    respects the “reverse‑normalisation” trick and adds a few data‑driven
    refinements (adaptive diffusion depth, adaptive blend weight, wider
    column‑wise scaling, depth‑scaled shrinkage).
    The output has the same shape as the input and can be directly fed to the
    provided evaluation functions.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to dense float matrix (fast enough for PBMC)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven baseline hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    baseline = _adaptive_params(sparsity, n_cells, n_genes)

    # Use explicit arguments if provided, otherwise baseline
    knn = knn if knn is not None else baseline["knn"]
    n_pca = n_pca if n_pca is not None else baseline["n_pca"]
    t_base = t if t is not None else baseline["t"]
    alpha_base = alpha if alpha is not None else baseline["alpha"]
    beta_base = beta_shrink if beta_shrink is not None else baseline["beta_shrink"]
    if knn_max is None:
        knn_max = knn * 3  # generous safety margin

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation – reverse‑normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building Graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Estimate the second eigenvalue λ₂ (cheap power iteration)
    # --------------------------------------------------------------
    try:
        lam2 = _estimate_second_eigenvalue(diff_op,
                                           n_iter=12,
                                           random_state=random_state)
        if verbose:
            print("[magic_denoise] Estimated λ₂ ≈ {:.5f}".format(lam2))
    except Exception as e:
        warnings.warn(f"Failed to estimate λ₂ ({e}); falling back to baseline t.")
        lam2 = None

    # --------------------------------------------------------------
    # 5️⃣  Choose diffusion depth t (adaptive)
    # --------------------------------------------------------------
    if lam2 is not None:
        # If λ₂ is small (< target) we can afford a larger t;
        # if λ₂ is close to 1 we keep the baseline to avoid over‑smoothing.
        if lam2 < lambda2_target:
            # Desired reduction: λ₂**t ≤ 0.2  =>  t ≥ log(0.2)/log(λ₂)
            t_est = int(np.ceil(np.log(0.2) / np.log(lam2)))
            t_est = max(1, min(max_t, t_est))
            # Blend baseline and estimate – prefer the larger (more smoothing)
            t = max(t_base, t_est)
        else:
            t = t_base
    else:
        t = t_base

    if verbose:
        print(f"[magic_denoise] Diffusion steps t set to {t}")

    # --------------------------------------------------------------
    # 6️⃣  Adjust blend weight α and shrinkage β proportionally to t
    # --------------------------------------------------------------
    # α grows with t (more diffusion → more weight on the diffused signal)
    if t_base > 0:
        alpha = np.clip(alpha_base * (t / t_base), 0.0, 1.0)
    else:
        alpha = np.clip(alpha_base, 0.0, 1.0)

    # β grows with t to shrink more tiny post‑diffusion values
    beta_shrink = beta_base * (t / t_base) if t_base > 0 else beta_base

    if verbose:
        print(f"[magic_denoise] Blending weight α = {alpha:.3f}")
        print(f"[magic_denoise] Small‑value shrinkage β = {beta_shrink:.3f}")

    # --------------------------------------------------------------
    # 7️⃣  Diffuse the √‑values t times
    # --------------------------------------------------------------
    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 8️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 9️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟  Row‑wise library‑size normalisation of the √‑matrix
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Exact reverse‑normalisation (√ → counts)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original per‑cell totals
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise scaling to match the reference library‑size means
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise scaling to match training means")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=max_scale,
        min_scale=min_scale,
    )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Shrink tiny positive values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final safeguarding of non‑negativity & finiteness
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised[np.isnan(denoised)] = 0.0
    denoised[np.isinf(denoised)] = 0.0

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
