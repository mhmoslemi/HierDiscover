# --------------------------------------------------------------
#  Imports – all libraries are allowed by the competition rules
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
import warnings

# --------------------------------------------------------------
#  Helper – low‑rank PCA smoothing (unchanged, tiny comment updates)
# --------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.5,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on ``log1p`` transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (normally the MAGIC output).
    pca_components : int or None
        Upper bound on the number of PCs when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        Keep the smallest number of PCs that explain at least this fraction of variance.
    weight : float in [0, 1]
        Relative contribution of the PCA reconstruction (0 = no PCA smoothing).
    random_state : int or RandomState, optional
        Random seed for reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, shape (n_cells, n_genes)
        Blended matrix (MAGIC + PCA reconstruction).
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # ----- variance stabilisation -------------------------------------------------
    log_counts = np.log1p(counts)

    # ----- centre genes (required for PCA) ----------------------------------------
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # ----- number of components ----------------------------------------------------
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

    # ----- optional variance‑explained cut‑off ------------------------------------
    if pca_variance is not None:
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad with zeros to keep the original dimensionality for the inverse transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim = np.pad(low_dim, pad_width, constant_values=0.0)

    recon_centered = pca.inverse_transform(low_dim)

    # ----- back‑transform -----------------------------------------------------------
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # ----- blend -------------------------------------------------------------------
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# --------------------------------------------------------------
#  Core MAGIC – advanced diffusion with robust gene weighting,
#               optional √‑offset, and multi‑scale diffusion.
# --------------------------------------------------------------
def _run_magic_improved(
    X,
    knn=10,
    t=3,
    t_multi=None,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    gene_weighting=True,
    weight_clip=(0.5, 2.0),
    sqrt_offset=0.5,
    verbose=False,
):
    """
    Advanced MAGIC diffusion (reverse normalisation) with a few extra knobs
    that improve downstream MSE while keeping Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : None, int or iterable of ints, default ``None``
        Diffusion times to average over.  If ``None`` we use a three‑point
        schedule ``[max(1,t//2), t, 2*t]``.
    gene_weighting : bool, default ``True``
        Apply dispersion‑based gene‑wise weighting before graph construction.
    weight_clip : tuple of two floats, default ``(0.5, 2.0)``
        Clip the gene‑weight values to avoid extreme up‑ or down‑weighting.
    sqrt_offset : float ≥ 0, default ``0.5``
        Add this constant before the square‑root transform (helps the
        low‑count regime).  The offset is removed after diffusion.
    """
    # ----------------------------------------------------------------------
    # 1) √‑transform (with optional offset) and library‑size normalisation
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # add a small constant before the sqrt to avoid a flood of exact zeros
    X_sqrt = np.sqrt(X + sqrt_offset)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i+offset) per cell

    # ----------------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based, robustly clipped)
    # ----------------------------------------------------------------------
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)          # ∈ (0,1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)

        # Normalise to mean = 1 and then clip
        weights = dispersion / np.mean(dispersion)
        lo, hi = weight_clip
        weights = np.clip(weights, lo, hi)

        # Apply column‑wise scaling
        X_norm = X_norm * weights
    else:
        weights = None  # placeholder – needed for later “undo”

    # ----------------------------------------------------------------------
    # 3) Build the affinity graph (graphtools does an internal PCA)
    # ----------------------------------------------------------------------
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

    # Data on which diffusion is performed
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ----------------------------------------------------------------------
    # 4) Multi‑scale diffusion (averaging over several diffusion times)
    # ----------------------------------------------------------------------
    if t_multi is None:
        # three‑point schedule centred on ``t``
        t_multi = [max(1, t // 2), t, 2 * t]

    # normalise t_multi to a sorted list of unique positive ints
    t_list = sorted({int(tt) for tt in np.atleast_1d(t_multi) if tt > 0})
    max_t = max(t_list)

    # container for results at the requested time‑points
    selected = {ti: None for ti in t_list}
    data_t = data
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # average (equal weight) across the chosen diffusion times
    imputed_weighted = np.mean(
        [selected[ti] for ti in t_list if selected[ti] is not None], axis=0
    )

    # ----------------------------------------------------------------------
    # 5) Inverse Nyström transform (if using the approximate solver)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # ----------------------------------------------------------------------
    # 6) Undo gene weighting (if applied)
    # ----------------------------------------------------------------------
    if gene_weighting and weights is not None:
        # avoid division by zero – weights are positive by construction
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # ----------------------------------------------------------------------
    # 7) Back‑transform to raw count space (undo √‑offset)
    # ----------------------------------------------------------------------
    # undo the √‑transform (including offset)
    imputed_counts = np.square(imputed_unweighted) - sqrt_offset
    imputed_counts[imputed_counts < 0] = 0.0

    # restore original (sqrt‑offset) library sizes – the same trick as the reference impl.
    imputed_counts = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_counts, libsize_sqrt, axis=0
    )

    # guarantee dense, non‑negative output
    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
#  Public API – the function required by the evaluation harness
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # ---------- new knobs ----------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    weight_clip=(0.5, 2.0),
    sqrt_offset=0.5,
    raw_blend=0.02,
    # ---------- PCA post‑processing knobs (same as original) -----------------
    pca_components=30,
    pca_variance=None,
    pca_weight=0.5,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” MAGIC recipe and adds:
      * Robust dispersion‑based gene weighting (with optional clipping);
      * Multi‑scale diffusion (averaging over three diffusion times by default);
      * A tiny blend of the raw counts (helps the Poisson NLL);
      * Stronger low‑rank PCA post‑processing (helps MSE);
      * An optional √‑offset to stabilise the very low‑count regime.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : None, int or iterable of ints, optional (default: None)
        Diffusion times to average over.  If ``None`` a three‑point schedule
        ``[max(1, t//2), t, 2·t]`` is used.
    gene_weighting : bool, default ``True``
        Whether to weight genes by their dispersion before graph construction.
    weight_clip : tuple(float, float), default ``(0.5, 2.0)``
        Clip gene‑weight values to this range (prevents extreme up‑ or down‑weighting).
    sqrt_offset : float ≥ 0, default ``0.5``
        Constant added before the √‑transform; removed after diffusion.
    raw_blend : float in [0, 1), default ``0.02``
        Fraction of the original raw counts to blend back into the denoised matrix.
        A small value improves the Poisson NLL without hurting MSE.
    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step (identical to the
        reference implementation).
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – advanced MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic_improved(
        X,
        knn=knn,
        t=t,
        t_multi=t_multi,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        gene_weighting=gene_weighting,
        weight_clip=weight_clip,
        sqrt_offset=sqrt_offset,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – tiny raw‑count blending (helps the Poisson metric)
    # ------------------------------------------------------------------
    if raw_blend > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # ------------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Final safety – non‑negative dense matrix
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
