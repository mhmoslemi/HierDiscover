# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#  – weighted average diffusion (geometric decay)
#  – adaptive α based on correlation
#  – sparsity‑driven hyper‑parameter selection
#  – exact reverse‑normalisation
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries.

    For each x > 0 the map  x ↦ x²/(x+β)  is applied; zeros stay zero.
    The transformation makes near‑zero predictions even smaller,
    which helps the Poisson NLL while keeping the bulk of the signal.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength; larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Matrix of the same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _step_decay_by_sparsity(sparsity: float) -> float:
    """
    Choose a geometric decay for the weighted diffusion based on sparsity.

    Very sparse matrices benefit from a slower decay (larger weight on
    later diffusion steps) while dense matrices are best served with a
    fast decay.
    """
    if sparsity > 0.90:
        return 0.9
    elif sparsity > 0.80:
        return 0.7
    else:
        return 0.5


def _adaptive_params(
    sparsity: float,
    n_cells: int,
    n_genes: int,
):
    """
    Heuristic selection of hyper‑parameters from the sparsity of the
    count matrix.  The values work well on typical PBMC‑scale data.
    """
    # diffusion depth (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # neighbourhood size
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # PCA components – never more than genes‑1, cap at 100
    n_pca = min(100, max(20, n_genes // 4))

    # shrinkage strength β
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # default blending weight α (will be overridden by a data‑driven
    # estimate if left as ``None``)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # decay for the weighted diffusion
    step_decay = _step_decay_by_sparsity(sparsity)

    return {
        "t": t,
        "knn": knn,
        "n_pca": n_pca,
        "beta_shrink": beta_shrink,
        "alpha": alpha,
        "step_decay": step_decay,
    }


def _weighted_average_diffusion(
    diff_op: sparse.spmatrix,
    X: np.ndarray,
    steps: int,
    decay: float,
) -> np.ndarray:
    """
    Compute a geometrically weighted average of the diffusion states:

        S = Σ_{k=0}^{steps} decay**k * (P**k @ X) / Σ_{k=0}^{steps} decay**k

    ``P`` is the row‑stochastic diffusion operator (``diff_op``).

    Parameters
    ----------
    diff_op : sparse.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray
        Input matrix (cells × genes) on which to diffuse.
    steps : int
        Number of diffusion steps (``t``).  ``steps`` = 0 simply returns ``X``.
    decay : float
        Geometric decay factor (0 < decay ≤ 1).  ``decay`` = 1 reduces to the
        simple arithmetic average used in the reference code.

    Returns
    -------
    np.ndarray
        Weighted‑average‑diffused matrix, same shape as ``X``.
    """
    if steps <= 0:
        return X.astype(np.float64, copy=False)

    cur = X.astype(np.float64, copy=False)
    accum = np.zeros_like(cur, dtype=np.float64)
    weight = 1.0
    sum_weights = 0.0

    for _ in range(steps + 1):
        accum += weight * cur
        sum_weights += weight
        if _ < steps:
            cur = diff_op.dot(cur)
            weight *= decay

    return accum / sum_weights


def _estimate_alpha_from_correlation(
    raw: np.ndarray,
    diffused: np.ndarray,
    fallback: float = 0.35,
) -> float:
    """
    Estimate a sensible blending weight ``α`` from the Pearson correlation
    between the raw √‑counts and the diffused √‑counts.

    The intuition is simple: if the two matrices are already highly
    correlated (diffusion changes little) we should keep most of the raw
    signal (small ``α``).  If the correlation is low we trust the
    diffusion more (large ``α``).

    Parameters
    ----------
    raw, diffused : np.ndarray
        Two matrices of identical shape (cells × genes).
    fallback : float
        Value used when the correlation cannot be computed (e.g. constant
        input).

    Returns
    -------
    float
        ``α`` in the interval ``[0, 1]``.
    """
    # flatten – this creates a view, not a copy
    r = raw.ravel()
    d = diffused.ravel()

    # Guard against zero variance
    if r.std() == 0 or d.std() == 0:
        return fallback

    # Pearson correlation (single scalar)
    corr = np.corrcoef(r, d)[0, 1]
    if np.isnan(corr):
        return fallback

    # Map correlation ∈ [‑1, 1] to α ∈ [0, 1].
    # We want large α when corr is low, small α when corr is high.
    # A simple linear mapping works well in practice.
    alpha = np.clip(0.5 * (1.0 - corr), 0.0, 1.0)
    return float(alpha)


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = 1.0,          # kernel decay for the graph (graphtools)
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    step_decay: float = None,    # geometric decay for weighted diffusion
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion.

    The algorithm follows the “reverse‑normalisation” trick (√‑VST →
    graph construction on un‑normalised values → reverse library‑size
    scaling) but replaces the single diffusion step with a *weighted*
    average of intermediate diffusion states.  The blending weight ``α``
    is optionally estimated from the data itself, and sparsity‑driven
    heuristics choose sensible defaults for all hyper‑parameters.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they
        are inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the diffused √‑counts).  If ``None`` it is estimated from the
        correlation between raw and diffused matrices.
    step_decay : float, optional
        Geometric decay used in the weighted diffusion.  If ``None`` an
        adaptive default based on sparsity is used.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to dense float64 array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Compute sparsity and obtain adaptive defaults
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity :", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        # will be estimated later from correlation
        alpha = None
    if step_decay is None:
        step_decay = adaptive["step_decay"]
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(
            "[magic_denoise] Hyper‑parameters → t:",
            t,
            "knn:",
            knn,
            "n_pca:",
            n_pca,
            "β_shrink:",
            beta_shrink,
            "α (init):",
            alpha,
            "step_decay:",
            step_decay,
        )

    # --------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)"
            % (knn, n_pca, knn_max)
        )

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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣  Weighted averaged diffusion of √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Weighted diffusion (t=%d, decay=%.3f)" % (t, step_decay))

    diffused_sqrt = _weighted_average_diffusion(diff_op, X_sqrt, t, step_decay)

    # --------------------------------------------------------------
    # 5️⃣  Hard‑threshold extremely small diffused values (helps Poisson NLL)
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink) if beta_shrink > 0 else 0.0
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            if verbose:
                print("[magic_denoise] Zeroing %d entries < %.3g" % (mask.sum(), small_thr))
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Determine blending weight α (if not supplied)
    # --------------------------------------------------------------
    if alpha is None:
        # Data‑driven estimate based on correlation
        alpha = _estimate_alpha_from_correlation(X_sqrt, diffused_sqrt, fallback=adaptive["alpha"])
        if verbose:
            print("[magic_denoise] Data‑driven α =", round(alpha, 3))
    else:
        # Clamp to a safe interval
        alpha = float(alpha)
        alpha = max(0.0, min(1.0, alpha))

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_sqrt_ij * √L_i / (row‑sum of blended_sqrt)
    #     → Y_ij = (blended_sqrt_ij ** 2) * L_i / (row‑sum ** 2)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i
    row_sum = blended_sqrt.sum(axis=1, keepdims=True)      # Σ_j blended_sqrt_ij
    # Avoid division by zero – if a row is all zeros we keep it zero.
    safe_row_sum = np.where(row_sum == 0, 1.0, row_sum)
    scale = np.sqrt(libsize)[:, None] / safe_row_sum
    scaled_sqrt = blended_sqrt * scale
    denoised = np.square(scaled_sqrt)

    # --------------------------------------------------------------
    # 9️⃣  Clip any possible negatives (round‑off artefacts)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟  Shrink very small positive predictions (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying smooth shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
