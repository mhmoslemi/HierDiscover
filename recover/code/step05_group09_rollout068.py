# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (improved MSE)
# --------------------------------------------------------------
#  • Full diffusion of the √‑VST matrix (α = 1)
#  • Adaptive diffusion depth & neighbourhood size
#  • Median‑based column scaling (robust to outliers)
#  • Extra per‑cell library‑size re‑normalisation
#  • Smooth shrinkage of very small values (β‑shrink)
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
from typing import Any, Dict, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Smoothly compress tiny positive entries:
    x → x² / (x + β)   (β > 0).

    The transformation leaves larger values almost unchanged
    (x²/(x+β) ≈ x for x ≫ β) while pushing very small numbers
    towards zero – this is crucial for a low Poisson‑NLL.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10_000.0,
    max_scale: float = 2.0,
    min_scale: float = 0.5,
    use_median: bool = True,
) -> np.ndarray:
    """
    Scale each gene (column) of ``Y`` so that its library‑size‑normalised
    mean (or median) matches that of the reference matrix ``X_ref``.
    The scaling factors are clipped to avoid pathological magnifications.
    """
    # reference – raw counts
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    if use_median:
        ref_gene_stat = np.median(ref_norm, axis=0)
    else:
        ref_gene_stat = np.mean(ref_norm, axis=0)

    # matrix to be scaled
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    if use_median:
        y_gene_stat = np.median(y_norm, axis=0)
    else:
        y_gene_stat = np.mean(y_norm, axis=0)

    eps = 1e-12
    scale = ref_gene_stat / (y_gene_stat + eps)
    scale = np.clip(scale, min_scale, max_scale)

    return Y * scale


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> Dict[str, Any]:
    """
    Choose sensible defaults for the most important hyper‑parameters
    based on matrix sparsity and size.
    """
    # diffusion depth – more steps for sparser data
    if sparsity > 0.95:
        t = 6
    elif sparsity > 0.90:
        t = 5
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # shrinkage strength – stronger when data are very sparse
    if sparsity > 0.95:
        beta_shrink = 0.25
    elif sparsity > 0.90:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.10

    # neighbourhood size – a bit larger for big data‑sets
    knn = 20 if n_cells > 5_000 else 15

    # number of PCA components used for the graph
    # keep it modest ( ≤ 80 ) to stay fast yet expressive
    n_pca = min(80, max(30, n_genes // 10))

    # we blend fully (α = 1) – i.e. use the pure diffused √‑matrix
    alpha = 1.0

    return dict(t=t, beta_shrink=beta_shrink, knn=knn, n_pca=n_pca, alpha=alpha)


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: Optional[float] = None,
    alpha: Optional[float] = None,
    verbose: bool = False,
    **_: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The pipeline:

    1️⃣  √‑VST (no library‑size normalisation).
    2️⃣  Build a K‑NN graph on the √‑values (reverse‑normalisation).
    3️⃣  Diffuse the √‑matrix *t* times.
    4️⃣  (Optional) linearly blend raw and diffused √‑values (default α=1 → fully diffused).
    5️⃣  Row‑wise library‑size normalisation (each cell → sum = 1).
    6️⃣  Square the normalised matrix and re‑multiply by the original library sizes.
    7️⃣  Gene‑wise median‑based scaling to match the reference library‑size‑normalised means.
    8️⃣  Per‑cell re‑normalisation to the original total counts.
    9️⃣  Smooth shrinkage of tiny positive entries (β‑shrink) to keep Poisson loss low.
    🔟  Clip negatives and return the denoised matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or scipy sparse).
    knn, t, n_pca, beta_shrink, alpha : optional
        Hyper‑parameters – if omitted they are chosen automatically from
        matrix sparsity and size.
    solver : {{'exact', 'approx'}}
        Diffusion solver – ``'exact'`` uses the exact diffusion operator
        (fast for the moderate‑size PBMC data).
    decay, knn_max, random_state, n_jobs : passed to :class:`graphtools.Graph`.
    verbose : bool
        Print a few progress messages when ``True``.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) expression estimates.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float matrix
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Estimate sparsity and pick adaptive hyper‑parameters
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Hyper‑parameters → t:", t,
              "knn:", knn, "n_pca:", n_pca,
              "beta_shrink:", beta_shrink, "alpha:", alpha)

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (variance‑stabilising transformation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build a neighbour graph on the √‑matrix (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building Graph (knn={}, n_pca={}, knn_max={})".format(
            knn, n_pca, knn_max))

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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (CSR)

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values *t* times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t = {})".format(t))

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Blend raw and diffused √‑values (α controls the blend)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣  Row‑wise library‑size normalisation of the √‑matrix
    # --------------------------------------------------------------
    # each cell → sum = 1 (rescale=1.0)
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 7️⃣  Reverse‑normalisation (√ → counts) using the original library sizes
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)      # original per‑cell totals
    denoised = np.square(blended_norm) * libsize[:, None]   # shape (cells, genes)

    # --------------------------------------------------------------
    # 8️⃣  Column‑wise scaling to match reference gene‑wise statistics
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise median scaling")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10_000.0,
        max_scale=2.0,
        min_scale=0.5,
        use_median=True,
    )

    # --------------------------------------------------------------
    # 9️⃣  Per‑cell re‑normalisation to the original library sizes
    # --------------------------------------------------------------
    # After the column scaling the total counts per cell may have drifted;
    # we restore the original per‑cell total to keep the global Poisson scaling
    # well behaved.
    row_sums = denoised.sum(axis=1)
    eps = 1e-12
    row_scale = libsize / (row_sums + eps)
    denoised = denoised * row_scale[:, None]

    # --------------------------------------------------------------
    # 🔟  Shrink very small positive values (β‑shrink)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.4g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safeguard – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – output shape:", denoised.shape)

    return denoised
