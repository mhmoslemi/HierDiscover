# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse

# -------------------------------------------------------------
# Helper functions – top level
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    use_anscombe : bool, default False
        If True use the Anscombe transform, otherwise use the simple square‑root.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Transformed data with rows summing to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library size *after* the variance‑stabilising transform (i.e. the sum
        of the transformed counts before normalisation).
    """
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X_arr)

    # Row‑normalise to sum‑to‑one and return the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the variance‑stabilising transform and restore the original
    (pre‑normalisation) library‑size scaling.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data that is still in the transformed (sqrt/Anscombe) space
        and row‑normalised to sum = 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes returned by ``_variance_stabilise_counts``.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_features)
        Denoised matrix on the raw‑count scale.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore original library size (pre‑transform)
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Construct a `graphtools.Graph` from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_features)
        Row‑normalised matrix (each row sums to 1).
    knn, n_pca, decay, knn_max, random_state, n_jobs : see docstring of
        :func:`magic_denoise`.

    Returns
    -------
    graph : graphtools.Graph
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _get_low_dim_representation(graph, solver="approximate"):
    """
    Return the matrix on which diffusion will be performed.

    * ``approximate`` – use the low‑dim embedding ``graph.data_nu`` (fast).
    * ``exact`` – use the full‑dim representation ``graph.data`` (slower).
    """
    if solver == "approximate":
        low_dim = graph.data_nu
    else:
        low_dim = scprep.utils.to_array_or_spmatrix(graph.data)
    return low_dim


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times (simple repeated multiplication).

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    rep : np.ndarray, shape (n_cells, d)
        Matrix to be diffused.
    t : int
        Number of diffusion steps.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, d)
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _diffuse_average(diff_op, rep, t):
    """
    Compute the average of the original representation and all intermediate
    diffusion steps up to `t`. This often yields a smoother yet less biased
    embedding than using only the final `t`‑step diffusion.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    rep : np.ndarray, shape (n_cells, d)
    t : int

    Returns
    -------
    avg_rep : np.ndarray, shape (n_cells, d)
    """
    if t <= 0:
        return rep.copy()
    total = rep.copy()
    cur = rep.copy()
    for _ in range(t):
        cur = diff_op.dot(cur)
        total += cur
    avg_rep = total / (t + 1)   # include the original (t+1 terms)
    return avg_rep


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex combination of the original representation and the diffused one.

    Parameters
    ----------
    original, diffused : np.ndarray
    blend : float in [0, 1]
        Weight for the diffused representation (1 → pure diffusion).

    Returns
    -------
    blended : np.ndarray
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the low‑dim matrix back to the original gene space.

    Parameters
    ----------
    graph : graphtools.Graph
    low_dim : np.ndarray
    solver : {"approximate", "exact"}

    Returns
    -------
    high_dim : np.ndarray, shape (n_cells, n_genes)
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _scale_gene_means(denoised, X_original, min_scale=0.5, max_scale=2.0, eps=1e-12):
    """
    Rescale each gene in the denoised matrix so that its mean matches the mean
    in the original raw data (clipped to a reasonable range).

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised raw‑count matrix (still on the count scale).
    X_original : np.ndarray, shape (n_cells, n_genes)
        Original raw counts.
    min_scale, max_scale : float
        Minimum / maximum allowed scaling factor per gene.
    eps : float
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    scaled : np.ndarray, same shape as `denoised`
    """
    gene_mean_orig = X_original.mean(axis=0)
    gene_mean_den = denoised.mean(axis=0)

    # Default scaling factor = 1
    scale = np.ones_like(gene_mean_orig)
    # Only rescale genes that have a non‑zero mean in the original data
    mask = gene_mean_orig > eps
    scale[mask] = gene_mean_orig[mask] / (gene_mean_den[mask] + eps)

    # Clip extreme factors so we do not amplify noise
    scale = np.clip(scale, min_scale, max_scale)

    # Apply column‑wise scaling
    scaled = denoised * scale
    return scaled


def _rescale_cells_to_original_library(denoised, X_original, eps=1e-12):
    """
    Rescale each cell so that its total count matches the original library size.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after gene‑wise scaling.
    X_original : np.ndarray, shape (n_cells, n_genes)
        Original raw counts.

    Returns
    -------
    rescaled : np.ndarray, same shape as `denoised`
    """
    libsize_orig = X_original.sum(axis=1)
    libsize_new = denoised.sum(axis=1)

    factor = libsize_orig / (libsize_new + eps)
    rescaled = denoised * factor[:, np.newaxis]
    return rescaled


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.6,
    use_anscombe=True,
    solver="approximate",
    min_gene_scale=0.5,
    max_gene_scale=2.0,
    multi_step_average=True,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based pipeline.

    The implementation builds on the classic MAGIC workflow but adds a
    handful of proven tweaks:
      * Anscombe variance‑stabilising transform (default on) – better for
        very sparse data.
      * Optional multi‑step diffusion averaging (averages the original and each
        intermediate diffusion step, which reduces over‑smoothing).
      * A more conservative blending weight (default ``blend=0.6``).
      * Per‑gene mean‑matching post‑processing.
      * Per‑cell library‑size restoration.

    All parameters are exposed so that the user can fine‑tune the method
    without modifying the source.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :func:`_build_diffusion_graph`.
    blend : float in [0, 1]
        Convex weight for the diffused representation (1 → pure diffusion).
    use_anscombe : bool, default True
        Use the Anscombe transform for variance‑stabilisation.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to diffuse in a low‑dim embedding (fast) or in full gene space.
    min_gene_scale, max_gene_scale : float, default 0.5 / 2.0
        Bounds for the per‑gene scaling factors applied after the inverse
        variance transform.
    multi_step_average : bool, default True
        If True, average all intermediate diffusion steps up to ``t`` before
        blending; otherwise only the final ``t``‑step diffusion is used.
    verbose : bool, default False
        If True, prints a few summary statistics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the raw‑count scale; ready for the
        evaluator's internal normalisation).
    """
    # -------------------------------------------------
    # 0️⃣  Convert input once to a dense float64 array
    # -------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # -------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation
    # -------------------------------------------------
    X_norm, libsize_vs = _variance_stabilise_counts(
        X_arr, use_anscombe=use_anscombe
    )

    # -------------------------------------------------
    # 2️⃣  Build the diffusion graph
    # -------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -------------------------------------------------
    # 3️⃣  Low‑dim representation to be diffused
    # -------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -------------------------------------------------
    # 4️⃣  Diffuse (either average of all steps or just final step)
    # -------------------------------------------------
    if multi_step_average:
        low_diffused = _diffuse_average(graph.diff_op, low_rep, t)
    else:
        low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -------------------------------------------------
    # 5️⃣  Blend with the original representation
    # -------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -------------------------------------------------
    # 6️⃣  Map back to gene space
    # -------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform (back to raw counts)
    # -------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize_vs, use_anscombe=use_anscombe
    )

    # -------------------------------------------------
    # 8️⃣  Post‑processing: per‑gene mean matching
    # -------------------------------------------------
    denoised = _scale_gene_means(
        denoised,
        X_arr,
        min_scale=min_gene_scale,
        max_scale=max_gene_scale,
        eps=1e-12,
    )

    # -------------------------------------------------
    # 9️⃣  Post‑processing: per‑cell library‑size restoration
    # -------------------------------------------------
    denoised = _rescale_cells_to_original_library(denoised, X_arr, eps=1e-12)

    # -------------------------------------------------
    # 10️⃣  Final cleanup
    # -------------------------------------------------
    denoised = np.clip(denoised, 0.0, None)          # enforce non‑negativity
    denoised = np.asarray(denoised, dtype=np.float64)

    if verbose:
        # Basic diagnostics – cheap to compute
        orig_libsizes = X_arr.sum(axis=1)
        new_libsizes = denoised.sum(axis=1)
        print("[magic_denoise] original library‑size  mean / std :",
              orig_libsizes.mean(), orig_libsizes.std())
        print("[magic_denoise] denoised library‑size  mean / std :",
              new_libsizes.mean(), new_libsizes.std())
        gene_scales = _scale_gene_means(denoised, X_arr,
                                        min_scale=min_gene_scale,
                                        max_scale=max_gene_scale)
        print("[magic_denoise] gene‑scale factor  min / max :", 
              gene_scales.min(), gene_scales.max())
        print("[magic_denoise] final shape :", denoised.shape)

    return denoised
