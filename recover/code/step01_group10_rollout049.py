# -------------------------------------------------------------
# Imports – only the whitelisted packages
# -------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scprep.utils
import scprep.normalize


# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then normalise each cell to unit sum.

    Returns the transformed matrix (rows sum to 1) and the library sizes
    (row sums before the final normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)  – Anscombe transform for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one and keep the library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform and restore the original
    library‑size scaling.
    """
    if use_anscombe:
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore the per‑cell library size (the scale that was removed by normalisation)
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
    Build a graphtools.Graph from a row‑normalised matrix.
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
    Retrieve the matrix on which diffusion will be performed.
    """
    if solver == "approximate":
        return graph.data_nu
    else:
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _sparse_power(mat, exponent):
    """
    Compute mat**exponent for a sparse CSR matrix using binary exponentiation.
    """
    if exponent == 1:
        return mat
    result = scipy.sparse.identity(mat.shape[0], dtype=mat.dtype, format="csr")
    base = mat
    e = exponent
    while e > 0:
        if e & 1:
            result = result.dot(base)
        base = base.dot(base)
        e >>= 1
    return result


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times.
    """
    if t <= 0:
        return rep.copy()
    if t == 1:
        return diff_op.dot(rep)
    # Compute diff_op**t once (fast for small t) and multiply
    diff_op_t = _sparse_power(diff_op, t)
    return diff_op_t.dot(rep)


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend of the original low‑dim representation and the diffused one.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the (possibly low‑dim) diffused matrix back to the original gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        # In the exact case `low_dim` already lives in gene space
        return low_dim


def _auto_use_anscombe(X):
    """
    Decide automatically whether the Anscombe transform is beneficial.
    Heuristic: if the median of non‑zero counts is < 1.5 → use Anscombe.
    """
    X_arr = scprep.utils.toarray(X)
    nz = X_arr[X_arr > 0]
    if nz.size == 0:
        return False
    median = np.median(nz)
    return median < 1.5


def _blend_normalized(original_norm, denoised_norm, final_blend):
    """
    Blend two row‑normalised matrices.  The result also sums to 1 per cell.
    """
    return final_blend * denoised_norm + (1.0 - final_blend) * original_norm


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=None,
    use_anscombe=None,
    solver="approximate",
    final_blend=0.70,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph parameters.
    blend : float in [0,1] (default 0.90)
        Convex weight for the diffused low‑dim representation.
    use_anscombe : bool or None (default None → auto‑detect)
        Whether to apply the Anscombe variance‑stabilising transform.
    solver : {"approximate", "exact"} (default "approximate")
        Representation used for diffusion – low‑dim approx is fast.
    final_blend : float in [0,1] (default 0.70)
        Weight for the *row‑normalised* diffused matrix when it is blended
        with the original raw matrix (step 7).  Larger values give more smoothing.
    verbose : bool (default False)
        Print a short diagnostic summary.
    kwargs : dict
        Additional unused keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will re‑normalise it.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity checks / conversion
    # -----------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape
    total_counts = X_arr.sum()

    # -----------------------------------------------------------------
    # 1️⃣  Choose sensible defaults (adaptive to dataset size)
    # -----------------------------------------------------------------
    if knn is None:
        # heuristic:  sqrt(N) but bounded
        knn = max(30, int(np.sqrt(n_cells)))
        knn = min(knn, 150)            # avoid overly dense graphs
    if t is None:
        t = 3                           # a little deeper diffusion than the baseline
    if n_pca is None:
        n_pca = min(50, n_genes)       # keep fast for very small gene sets
    if decay is None:
        decay = 0.5                     # a bit tighter kernel, improves Poisson norm
    if blend is None:
        blend = 0.90                    # strong diffusion signal, still anchored

    # -----------------------------------------------------------------
    # 2️⃣  Automatic choice of variance‑stabilising transform
    # -----------------------------------------------------------------
    if use_anscombe is None:
        use_anscombe = _auto_use_anscombe(X_arr)

    # -----------------------------------------------------------------
    # 3️⃣  Variance‑stabilisation + per‑cell normalisation (rows sum to 1)
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X_arr, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 4️⃣  Build diffusion graph on the normalised transformed data
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 5️⃣  Choose the representation on which we will diffuse
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 6️⃣  Diffuse (t steps) in the chosen space
    # -----------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 7️⃣  Convex blend of the original low‑dim representation & the diffused one
    # -----------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -----------------------------------------------------------------
    # 8️⃣  Map back to gene space
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -----------------------------------------------------------------
    # 9️⃣  Inverse variance‑stabilising transform → raw‑count scale (still biased by libsize)
    # -----------------------------------------------------------------
    denoised_raw = _inverse_variance_transform(high_imputed, libsize, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 10️⃣  Row‑normalise both the original and the denoised matrices.
    # -----------------------------------------------------------------
    #   The normalisation makes the two matrices comparable for the final blend.
    #   We keep the per‑cell library sizes only for reporting – the final
    #   matrix will be globally re‑scaled to the original total count.
    original_norm, _ = scprep.normalize.library_size_normalize(
        X_arr, rescale=1, return_library_size=True
    )
    denoised_norm, _ = scprep.normalize.library_size_normalize(
        denoised_raw, rescale=1, return_library_size=True
    )

    # -----------------------------------------------------------------
    # 11️⃣  Blend the *normalized* matrices (anchoring to observed counts)
    # -----------------------------------------------------------------
    final_norm = _blend_normalized(original_norm, denoised_norm, final_blend)

    # -----------------------------------------------------------------
    # 12️⃣  Rescale to the original total count sum (so that Poisson scaling is stable)
    # -----------------------------------------------------------------
    current_total = final_norm.sum()
    if current_total > 0:
        scaling_factor = total_counts / current_total
    else:
        scaling_factor = 1.0
    final_denoised = final_norm * scaling_factor

    # -----------------------------------------------------------------
    # 13️⃣  Clip any tiny negatives (should not happen) and cast
    # -----------------------------------------------------------------
    final_denoised = np.clip(final_denoised, 0.0, None)

    if verbose:
        print("[magic_denoise] cells / genes :", n_cells, n_genes)
        print("[magic_denoise] knn =", knn, "t =", t, "blend =", blend)
        print("[magic_denoise] use_anscombe =", use_anscombe)
        print("[magic_denoise] final_blend (norm) =", final_blend)
        print("[magic_denoise] total counts before/after :", total_counts, final_denoised.sum())
        # Quick per‑cell stats
        per_cell_mean = final_denoised.mean(axis=1)
        print("[magic_denoise] per‑cell mean / std :", per_cell_mean.mean(), per_cell_mean.std())

    return np.asarray(final_denoised, dtype=np.float64)
