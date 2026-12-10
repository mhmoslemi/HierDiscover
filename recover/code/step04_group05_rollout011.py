# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with gene‑wise weighting
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential
    for a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Choose diffusion depth, blending weight and shrinkage based on sparsity."""
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # global blending weight α (0 = raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100, but never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _gene_weights(zero_frac: np.ndarray, alpha: float, gamma: float = 1.0) -> np.ndarray:
    """
    Compute a per‑gene diffusion weight.

    Genes that are expressed in few cells (high zero fraction) receive a larger
    diffusion contribution.  The exponent ``gamma`` controls how steep the
    weighting curve is (γ=0.5 → sqrt, γ=1 → linear, γ=2 → quadratic).

    Parameters
    ----------
    zero_frac : np.ndarray, shape (n_genes,)
        Fraction of cells with a zero count for each gene.
    alpha : float
        Global diffusion mixing weight (0–1) used as an upper bound.
    gamma : float, default 1.0
        Exponent for the zero‑fraction power transform.

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Gene‑wise mixing coefficients in the interval [0, α].
    """
    # Raise to a power to accentuate or soften the effect of sparsity.
    gene_alpha = np.clip(zero_frac ** gamma, 0.0, 1.0) * alpha
    return gene_alpha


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
    zero_weight_gamma: float = 0.5,
    multi_scale: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √ variance‑stabilising transform, builds a neighbour
    graph on the un‑normalised values (the “reverse‑normalisation” trick) and
    finally restores the count scale using the exact library sizes.

    This implementation adds two refinements over the baseline:

    * **Gene‑wise diffusion weighting** – genes with many zero entries are
      smoothed more aggressively, preserving sharp marker‑gene signals.
    * **Multi‑scale diffusion** – the result after `t` steps is averaged with
      the result after `t‑1` steps, limiting over‑smoothing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data (see ``_adaptive_params``).

    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.

    alpha : float, optional
        Global linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.

    zero_weight_gamma : float, default 0.5
        Exponent controlling how strongly gene‑wise zero‑fraction influences the
        per‑gene diffusion weight (γ < 1 emphasises sparsity, γ > 1 de‑emphasises).

    multi_scale : bool, default True
        If ``True`` the diffused matrix after ``t`` steps is averaged with the
        matrix after ``t‑1`` steps (a cheap multi‑scale smoothing).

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
    # 0️⃣ Convert to dense float array (required for diffusion)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 2️⃣ √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣ Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4️⃣ Diffuse the √‑values t times (optionally keep t‑1 result)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    # initialise diffusion with the raw √‑matrix
    data = X_sqrt.copy()
    prev_data = None  # will hold the (t‑1) result

    for step in range(t):
        prev_data = data
        data = diff_op.dot(data)

    # data now = diffusion after t steps
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣ Multi‑scale averaging (t and t‑1) – mitigates over‑smoothing
    # --------------------------------------------------------------
    if multi_scale and t > 1:
        # prev_data contains the state after (t‑1) steps
        diffused_t_minus1 = prev_data if solver == "exact" else graph.inverse_transform(prev_data)
        diffused_sqrt = 0.5 * diffused_sqrt + 0.5 * diffused_t_minus1

    # --------------------------------------------------------------
    # 6️⃣ Gene‑wise diffusion weighting (based on zero‑fraction)
    # --------------------------------------------------------------
    zero_frac = (X_sqrt == 0).mean(axis=0)  # shape (n_genes,)
    gene_alpha = _gene_weights(zero_frac, alpha, gamma=zero_weight_gamma)  # (n_genes,)

    # broadcast gene_alpha across cells
    blend_factor = gene_alpha[None, :]  # shape (1, n_genes)
    blended_sqrt = (1.0 - blend_factor) * X_sqrt + blend_factor * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣ Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣ Exact reverse‑normalisation:
    #    sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i  (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 9️⃣ Remove any possible negatives caused by rounding errors
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟 Shrink very small positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁 Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
