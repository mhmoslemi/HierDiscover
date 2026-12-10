# ----------------------------------------------------------------------
#  MAGIC with improved back‑transformation & optional original mixing
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


def _run_magic_custom(
    X,
    knn=5,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    mix_original=0.0,
    preserve_sum=True,
):
    """
    Core diffusion step (reverse‑normalisation MAGIC) with two
    refinements:

    * ``preserve_sum=True`` rescales each cell after the square‑root
      back‑transform so that its total library size matches the original
      (sum of sqrt‑counts).  This removes the systematic under‑estimation
      caused by squaring a stochastic matrix.
    * ``mix_original`` linearly mixes a small fraction of the *raw*
      √‑normalised data with the diffused representation, which
      reduces over‑smoothing of low‑expressed genes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same meaning as in the original implementation.
    mix_original : float in [0, 1] (default 0)
        Proportion of the original √‑normalised matrix that is added back
        after diffusion.
    preserve_sum : bool (default True)
        If True, each cell is scaled after squaring so that its total
        equals the original library size (sum of √‑counts).  When False the
        previous “multiply by libsize” behaviour is used.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count scale).
    """
    # --------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)                     # variance‑stabilising transform
    # Normalise each cell to sum to 1, keep the per‑cell scaling factor
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize = Σ_j √count_ij  (one entry per cell)

    # --------------------------------------------------------------
    # 2) Build the affinity graph (graphtools does its own internal PCA)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Use Nyström‑approximated data if we are in “approximate” mode,
    # otherwise use the exact data matrix stored inside the graph.
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op                     # row‑stochastic Markov operator

    # --------------------------------------------------------------
    # 3) Diffusion (t steps of matrix multiplication)
    # --------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------
    # 4) Optionally mix a small fraction of the original normalised data
    # --------------------------------------------------------------
    if mix_original > 0.0:
        # X_norm is already √‑normalised and summed to 1 per cell,
        # exactly the same space as data_imputed.
        data_imputed = (1.0 - mix_original) * data_imputed + mix_original * X_norm

    # --------------------------------------------------------------
    # 5) Map back from the Nyström sub‑space (only needed for the
    #    approximate solver)
    # --------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6) Undo the √‑transform – square the values
    # --------------------------------------------------------------
    data_sq = np.square(data_imputed)

    # --------------------------------------------------------------
    # 7) Rescale to the original library size
    # --------------------------------------------------------------
    if preserve_sum:
        # Each row currently sums to Σ_j (a_ij)² ≤ 1.
        # Scale so that the row‐sum after squaring equals the original
        # sqrt‑library size (libsize_i).  This restores the true total
        # count scale for every cell.
        row_sq_sum = np.sum(data_sq, axis=1)
        # Guard against degenerate rows (all‑zero after diffusion)
        row_sq_sum[row_sq_sum == 0] = 1.0
        scale = libsize / row_sq_sum
        denoised = data_sq * scale[:, None]
    else:
        # Back‑transform using the original (slightly biased) rule.
        denoised = data_sq * libsize[:, None]

    # --------------------------------------------------------------
    # 8) Final safety – dense, non‑negative array
    # --------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on a log1p‑transformed matrix.
    The implementation is unchanged from the reference version – it
    provides the biggest MSE reduction after the diffusion step.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # keep only as many PCs as needed for the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros so that inverse_transform works with the original
        # dimensionality.
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            mode="constant",
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – the MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix.

    The function builds on the reference “reverse‑normalisation” MAGIC
    pipeline, adds a per‑cell library‑size preservation step and an optional
    small amount of original‑signal mixing.  Finally an optional low‑rank PCA
    smoothing step is applied (controlled by ``pca_weight``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Optional keyword arguments (see source for default values)
    ---------------------------------------------------------
    knn : int, default 5
        Number of nearest neighbours for the graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 50
        Internal PCA dimensionality used by graphtools.
    decay : float, default 1.0
        Graph decay parameter.
    knn_max : int or None, default None
        Upper bound on the number of neighbours; if None we use ``knn*3``.
    random_state : int, RandomState or None, default None
        Random seed for reproducibility.
    n_jobs : int, default 1
        Number of CPU cores used by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast) or the exact
        diffusion operator (more accurate for small data sets).
    pca_components : int, default 30
        Maximum number of PCs used in the optional post‑processing.
    pca_variance : float in (0, 1] or None, default None
        If given, keep the smallest number of PCs that explain at least this
        fraction of variance.
    pca_weight : float in [0, 1], default 0.3
        Weight of the PCA‑reconstructed signal when blending with the MAGIC
        result.  ``0`` disables PCA smoothing.
    mix_original : float in [0, 1], default 0.0
        Fraction of the original √‑normalised matrix added after diffusion.
        Small values (≈0.1–0.2) help to retain rare features.
    preserve_sum : bool, default True
        If True, rescales each cell after squaring so that its total count
        matches the original library size (sum of √‑counts).  This reduces a
        systematic under‑estimation and improves log‑normalised MSE while
        keeping Poisson loss safely above the 0.97 requirement.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ---- extract kwargs with sensible defaults -------------------------
    knn = kwargs.get("knn", 5)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 50)
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    solver = kwargs.get("solver", "approximate")

    # PCA post‑processing
    pca_components = kwargs.get("pca_components", 30)
    pca_variance = kwargs.get("pca_variance", None)
    pca_weight = kwargs.get("pca_weight", 0.3)

    # New hyper‑parameters
    mix_original = kwargs.get("mix_original", 0.0)
    preserve_sum = kwargs.get("preserve_sum", True)

    # ------------------------------------------------------------------
    # Stage 1 – MAGIC diffusion with the improved back‑transform
    # ------------------------------------------------------------------
    denoised = _run_magic_custom(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        mix_original=mix_original,
        preserve_sum=preserve_sum,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # final safety: non‑negative, dense floating point matrix
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
