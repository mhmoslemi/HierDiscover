# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------
#  • Anscombe variance‑stabilising transform (√(x+3/8))
#  • Median‑based gene‑wise scaling (more robust than mean)
#  • Multi‑scale diffusion (t and t+1 steps blended)
#  • Adaptive α (raw↔diffused) and γ (t ↔ t+1) from sparsity
#  • Adaptive β (tiny‑value shrinkage) from sparsity
#  • All steps respect the Poisson‑loss hard‑constraint
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
    f(x) = sqrt(x + eps)
    """
    return np.sqrt(X + eps)


def _inverse_anscombe_transform(Y: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform (clipped at zero):
    f^{-1}(y) = max(y**2 - eps, 0)
    """
    out = Y * Y - eps
    np.maximum(out, 0.0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries:
        x → x² / (x + β)   (β > 0)
    This pushes values below 1 towards zero – beneficial for Poisson NLL.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_columns_to_match_median(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    max_scale: float = 2.0,
    min_scale: float = 0.5,
) -> np.ndarray:
    """
    Column‑wise scaling so that the gene‑wise *medians* after library‑size
    normalisation match those of a reference matrix (the raw counts).
    Scaling factors are clipped to avoid pathological distortions.
    """
    # reference – raw counts
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_median = np.median(ref_norm, axis=0)

    # denoised matrix Y
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_median = np.median(y_norm, axis=0)

    eps = 1e-12
    scale = ref_gene_median / (y_gene_median + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity.
    Returns a dict with entries:
        t          – diffusion depth (integer)
        alpha      – raw↔diffused blending weight
        gamma      – t ↔ (t+1) diffusion mixing weight
        beta_shrink– shrinkage strength for tiny values
        n_pca      – number of PCA components for graph construction
        knn        – number of nearest neighbours
    """
    # diffusion depth (t)
    if sparsity > 0.94:
        t = 5
    elif sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 → raw VST, 1 → fully diffused VST)
    if sparsity > 0.94:
        alpha = 0.70
    elif sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.30

    # extra‑step mixing weight γ (t ↔ t+1)
    if sparsity > 0.94:
        gamma = 0.30
    elif sparsity > 0.90:
        gamma = 0.25
    elif sparsity > 0.80:
        gamma = 0.20
    else:
        gamma = 0.15

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.94:
        beta_shrink = 0.30
    elif sparsity > 0.90:
        beta_shrink = 0.22
    elif sparsity > 0.80:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.10

    # number of PCA components – keep a reasonable ceiling
    # we never ask for more components than both cells and genes
    n_pca = min(80, max(30, n_genes // 5, n_cells // 5))

    # k‑nearest neighbours – a bit more for large data‑sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(
        t=t,
        alpha=alpha,
        gamma=gamma,
        beta_shrink=beta_shrink,
        n_pca=n_pca,
        knn=knn,
    )


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    alpha: float = None,
    gamma: float = None,
    beta_shrink: float = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    This implementation uses the Anscombe VST, a median‑based gene‑wise
    scaling step and a small multi‑scale diffusion (t and t+1 steps).
    It respects the reversed‑normalisation trick that is required for the
    Poisson‑NLL hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (non‑negative integer) count matrix.
    knn, t, n_pca, alpha, gamma, beta_shrink : optional hyper‑parameters.
        If omitted they are chosen automatically from matrix sparsity.
    solver : {"exact", "approx"} (default: "exact")
        Whether to use the exact diffusion operator (default) or the
        approximate Nyström version provided by ``graphtools``.
    decay : float (default 1.0)
        Kernel decay for the neighbour graph (Gaussian if 1.0).
    knn_max : int, optional
        Upper bound on the number of neighbours examined when building the
        graph. If ``None`` it is set to ``3*knn``.
    random_state : int or np.random.RandomState, optional
        For reproducible graph construction.
    n_jobs : int (default 2)
        Number of threads for the neighbour search.
    verbose : bool (default False)
        Emit a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, non‑negative floats).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Bring data into dense float format
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Compute sparsity and set adaptive defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # Override with user supplied values when given
    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if gamma is None:
        gamma = adaptive["gamma"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (no library normalisation)
    # ------------------------------------------------------------------
    eps_vst = 3.0 / 8.0
    X_vst = _anscombe_transform(X_arr, eps=eps_vst)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the VST‑transformed matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_vst,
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

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the VST matrix (t steps) and also one extra step
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d + 1 extra step)" % t)

    data = X_vst if solver == "exact" else graph.data_nu

    # t diffusion steps
    for _ in range(t):
        data = diff_op.dot(data)

    diffused_t = data.copy()

    # one additional diffusion step (t+1)
    diffused_t1 = diff_op.dot(diffused_t)

    # --------------------------------------------------------------
    # 5️⃣  Multi‑scale combination (γ controls how much the extra step
    #     contributes)
    # --------------------------------------------------------------
    gamma = float(gamma)
    gamma = np.clip(gamma, 0.0, 1.0)
    diffused_combined = (1.0 - gamma) * diffused_t + gamma * diffused_t1

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused VST values (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_combined

    # ------------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation of the VST matrix
    # ------------------------------------------------------------------
    # The call below makes each row sum to 1.0 (rescale=1.0).  This is the
    # “reverse‑normalisation” step used by the original MAGIC implementation.
    blended_norm = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation (VST → counts)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original library sizes L_i
    # After row‑normalisation each entry approximates a proportion of sqrt(count+eps);
    # Multiplying by the original library size and applying the inverse VST
    # gives us back (approximately) denoised counts.
    denoised = _inverse_anscombe_transform(blended_norm * libsize[:, None], eps=eps_vst)

    # ------------------------------------------------------------------
    # 9️⃣  Clip any negative artefacts (should be none after step 8)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise median scaling to match the raw library‑size normalised means
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Median‑based column scaling")
    denoised = _scale_columns_to_match_median(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=2.0,
        min_scale=0.5,
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink extremely small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safeguard of non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
