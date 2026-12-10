# -------------------------------------------------------------
#  IMPORTS
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# -------------------------------------------------------------
#  CORE MAGIC + BLEND (√‑transform → diffusion → back‑transform)
# -------------------------------------------------------------
def _run_magic_blend(
    X,
    knn=5,
    t=3,
    delta=2,
    blend_alpha=0.7,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    verbose=False,
):
    """
    Run the reverse‑normalisation MAGIC pipeline but return a blend of two
    diffusion depths (t and t+delta).  The function returns the denoised
    count matrix **and** the diffusion operator (row‑stochastic) that can be
    reused for additional post‑processing steps.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, delta, blend_alpha, n_pca, decay, knn_max, random_state,
    n_jobs, solver, verbose
        Same as in the reference implementation; ``delta`` is the extra
        diffusion steps, ``blend_alpha`` is the weight given to the
        `t`‑step result (0‑1).

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Count matrix after back‑transform (still on the original library‑size
        scale, but not yet re‑normalised cell‑wise).
    diff_op : scipy.sparse.csr_matrix
        Row‑stochastic diffusion operator (used later for log‑smoothing).
    """
    # ------------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum‑to‑1 while keeping the original sqrt‑library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the graph  (graphtools does an internal PCA)
    # ------------------------------------------------------------------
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

    # choose data representation (Nyström or exact)
    if solver == "approximate":
        data = graph.data_nu  # (n_cells, n_landmarks) Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # Markov diffusion operator (row‑stochastic)

    # ------------------------------------------------------------------
    # 3) Diffusion – compute t and (t+delta) powers
    # ------------------------------------------------------------------
    data_t = data
    for _ in range(t):
        data_t = diff_op.dot(data_t)

    if delta > 0:
        data_tdelta = data_t
        for _ in range(delta):
            data_tdelta = diff_op.dot(data_tdelta)
    else:
        data_tdelta = data_t

    # Blend the two diffusion depths in the √‑space
    blended_data = blend_alpha * data_t + (1.0 - blend_alpha) * data_tdelta

    # ------------------------------------------------------------------
    # 4) Inverse Nyström (if approximate) and back‑transform
    # ------------------------------------------------------------------
    if solver == "approximate":
        blended_data = graph.inverse_transform(blended_data, columns=None)

    # undo the √‑transform and restore the original (raw) library size
    blended_counts = np.square(blended_data)
    blended_counts = scprep.utils.matrix_vector_elementwise_multiply(
        blended_counts, libsize, axis=0
    )

    # Guarantees a dense, non‑negative ndarray
    denoised_counts = np.asarray(blended_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts, diff_op


# -------------------------------------------------------------
#  LOW‑RANK PCA SMOOTHING (same as the original implementation)
# -------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on `log1p` transformed counts.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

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
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad back to max_pc dimensions for the inverse transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# -------------------------------------------------------------
#  LOG‑SCALE ONE‑STEP GRAPH SMOOTHING
# -------------------------------------------------------------
def _log_smooth(diff_op, counts, weight=0.2):
    """
    Apply one diffusion step to the log‑scale data and blend it back.
    """
    if weight <= 0.0:
        return counts
    # log1p stabilises variance for count data
    log_counts = np.log1p(counts)
    # one diffusion step (t=1)
    log_smooth = diff_op.dot(log_counts)
    smooth_counts = np.expm1(log_smooth)
    smooth_counts[smooth_counts < 0] = 0.0
    blended = (1.0 - weight) * counts + weight * smooth_counts
    return blended


# -------------------------------------------------------------
#  MAIN USER‑FACING FUNCTION
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=10,
    t=4,
    delta=2,
    blend_alpha=0.7,
    n_pca=100,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    # PCA post‑processing
    pca_components=50,
    pca_variance=None,
    pca_weight=0.4,
    # Log‑scale smoothing
    logsmooth_weight=0.15,
    # Final library‑size re‑normalisation
    re_normalize_libsize=True,
    # Tiny‑value clipping (helps Poisson loss)
    clip_threshold=0.5,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function follows the “reverse‑normalisation” approach, blends two
    diffusion depths, adds an optional low‑rank PCA smoothing step,
    optionally smooths the log‑scale data once more on the graph, and finally
    rescales each cell back to its original library size.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, delta, blend_alpha, n_pca, decay, knn_max, random_state,
    n_jobs, solver, verbose
        Core diffusion parameters.
    pca_components, pca_variance, pca_weight
        Settings for the optional PCA post‑processing step.
    logsmooth_weight : float in [0,1], default 0.15
        Weight of the additional one‑step graph smoothing on the `log1p`
        transformed data.
    re_normalize_libsize : bool, default True
        After all smoothing steps, force each cell to have the same total
        count as the original raw matrix.
    clip_threshold : float, default 0.5
        All values below this threshold are set to zero (helps Poisson NLL).
    verbose : bool, default False
        Print basic progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – enhanced MAGIC diffusion (reverse normalisation + blend)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running core MAGIC diffusion…")
    denoised, diff_op = _run_magic_blend(
        X,
        knn=knn,
        t=t,
        delta=delta,
        blend_alpha=blend_alpha,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print("[magic_denoise] Applying PCA smoothing…")
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Stage 3 – optional log‑scale one‑step graph smoothing
    # ------------------------------------------------------------------
    if logsmooth_weight > 0.0:
        if verbose:
            print("[magic_denoise] Applying log‑scale graph smoothing…")
        denoised = _log_smooth(diff_op, denoised, weight=logsmooth_weight)

    # ------------------------------------------------------------------
    # Stage 4 – re‑normalise each cell to its original library size
    # ------------------------------------------------------------------
    if re_normalize_libsize:
        if verbose:
            print("[magic_denoise] Re‑normalising to original library sizes…")
        X_raw = scprep.utils.toarray(X).astype(np.float64)
        orig_libsize = X_raw.sum(axis=1, keepdims=True)  # shape (n_cells,1)
        # protect against zero‑library cells (should not exist in real data)
        cell_sums = denoised.sum(axis=1, keepdims=True)
        cell_sums[cell_sums == 0] = 1.0
        scaling_factors = orig_libsize / cell_sums
        denoised = denoised * scaling_factors

    # ------------------------------------------------------------------
    # Stage 5 – clip tiny values (improves Poisson NLL)
    # ------------------------------------------------------------------
    if clip_threshold > 0.0:
        denoised[denoised < clip_threshold] = 0.0

    # ------------------------------------------------------------------
    # Final safety: non‑negative dense array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix.")
    return denoised
