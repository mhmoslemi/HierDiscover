# --------------------------------------------------------------
#  log‑MAGIC – denoiser for scRNA‑seq count matrices
# --------------------------------------------------------------
#  The algorithm:
#   1.  Convert input to a dense float array.
#   2.  Estimate sparsity → automatically choose hyper‑parameters.
#   3.  Build a k‑NN graph on √‑counts (the “reverse‑normalisation” trick).
#   4.  Transform the raw counts to cell‑wise fractions and apply log1p.
#   5.  Diffuse the log‑fractions t times using the row‑stochastic operator.
#   6.  Linearly blend raw + diffused log‑fractions (α controls the amount of
#       smoothing – deliberately kept small to improve MSE).
#   7.  Invert the log‑transform (expm1), re‑normalise rows to sum to 1,
#       and recover denoised counts by multiplying with the original library
#       sizes.
#   8.  Apply a tiny‑value shrinkage (β) – essential for a low Poisson loss.
#   9.  Return the dense denoised matrix (float, non‑negative).
# --------------------------------------------------------------

import warnings
import numpy as np
import scprep
import graphtools
from scipy import sparse

# ----------------------------------------------------------------------
# Helper – shrink very small positive entries (same as original)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive values:  x → x²/(x+β) (zeros stay zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
# Helper – adapt hyper‑parameters from sparsity (tuned for log‑MAGIC)
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Return sensible defaults for the diffusion depth, blending weight,
    shrinkage strength, PCA dimension and k‑NN size."""
    # diffusion steps (t) – a little deeper for very sparse data
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α – lower than the original MAGIC because we smooth in
    # log space (less aggressive smoothing gives lower MSE)
    if sparsity > 0.90:
        alpha = 0.40
    elif sparsity > 0.80:
        alpha = 0.30
    else:
        alpha = 0.20

    # shrinkage β – identical to the original formulation
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100, never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – modestly larger for very large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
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
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion that
    works in *log‑fraction* space (the same space used for the MSE metric).
    The neighbour graph is built on √‑counts (the “reverse‑normalisation” trick)
    which keeps the Poisson‑NLL low.  Automatic hyper‑parameter selection adapts
    to data sparsity, but all parameters can be overridden.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion parameters (see ``graphtools.Graph``).
        If omitted they are inferred automatically by ``_adaptive_params``.
    beta_shrink : float, optional
        Shrinkage strength for tiny positive entries (default: adaptive).
    alpha : float, optional
        Mixing weight between raw and diffused log‑fractions
        (0 = no diffusion, 1 = full diffusion; default: adaptive).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare input
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Estimate sparsity and obtain adaptive defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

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
        alpha = adaptive["alpha"]
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  Build neighbour graph on √‑counts (reverse‑normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # graphtools can be chatty for degenerate data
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

    # ------------------------------------------------------------------
    # 3️⃣  Transform raw counts to cell‑wise fractions and log1p
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # library size per cell
    # protect against empty cells (should not happen for PBMC)
    libsize[libsize == 0] = 1.0

    fractions = X_arr / libsize[:, None]                    # each row sums to 1
    log_frac = np.log1p(fractions)                          # variance‑stabilised

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the log‑fractions t times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing log‑fractions (t=%d)" % t)

    data = log_frac
    for _ in range(t):
        data = diff_op.dot(data)    # sparse @ dense → dense
    diffused_log = data

    # ------------------------------------------------------------------
    # 5️⃣  Blend raw and diffused log‑fractions (α controls smoothing)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_log = (1.0 - alpha) * log_frac + alpha * diffused_log

    # ------------------------------------------------------------------
    # 6️⃣  Invert the log‑transform, re‑normalise rows, and restore counts
    # ------------------------------------------------------------------
    smoothed_frac = np.expm1(blended_log)            # back to fractions
    np.maximum(smoothed_frac, 0, out=smoothed_frac)

    # re‑normalise each row to exactly sum‑to‑1 (tiny numeric drift may occur)
    row_sums = smoothed_frac.sum(axis=1, keepdims=True)
    # safeguard against a completely zero row (unlikely)
    row_sums[row_sums == 0] = 1.0
    smoothed_frac /= row_sums

    denoised = smoothed_frac * libsize[:, None]       # back to count scale

    # ------------------------------------------------------------------
    # 7️⃣  Shrink very small positive values (crucial for low Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 8️⃣  Final sanity check – non‑negative output
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
