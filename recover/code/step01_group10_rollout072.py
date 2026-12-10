# -------------------------------------------------------------
# Imports (top‑level – allowed libraries only)
# -------------------------------------------------------------
import time
import numpy as np
import graphtools
import scprep
import scipy.sparse
import sklearn.metrics  # needed only for optional verbose checks


# -------------------------------------------------------------
# Helper functions – unchanged or slightly adapted
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (square‑root or Anscombe)
    to raw counts and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Transformed data with rows summing to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library size in the transformed space (sum of sqrt / Anscombe
        values before the row normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)                      # simple sqrt VST

    # Row‑normalise to sum‑to‑one, keep the original transformed library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform while assuming that
    ``X_normed`` is **row‑normalised to sum = 1** (enforced in the main
    routine).  This returns the “raw‑count / sqrt‑library‑size” matrix
    required by the Poisson evaluator.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_genes)
        Data still in the transformed (sqrt/Anscombe) space with rows
        summing to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes that were obtained in ``_variance_stabilise_counts``.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix on the raw‑count scale (actually raw / sqrt‑libsize).
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Multiply by the transformed library size (the same factor that was
    # divided during the forward VST).
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _standardize_features(X):
    """
    Zero‑center and unit‑scale each gene (column) across cells.
    Returns the standardized matrix together with the per‑gene mean and
    standard deviation needed for the inverse operation.
    """
    col_mean = X.mean(axis=0)
    col_std = X.std(axis=0)
    # Avoid division by zero for completely constant genes
    col_std[col_std == 0] = 1.0
    X_std = (X - col_mean) / col_std
    return X_std, col_mean, col_std


def _unstandardize_features(X_std, col_mean, col_std):
    """
    Undo the gene‑wise standardisation performed by ``_standardize_features``.
    """
    return X_std * col_std + col_mean


def _build_diffusion_graph(
    X,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Construct a graphtools.Graph from a (possibly standardised) cell‑by‑gene
    matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X,
        n_pca=n_pca if X.shape[1] > n_pca else None,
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
    """
    if solver == "approximate":
        low_dim = graph.data_nu                     # dense low‑dim embedding
    else:
        low_dim = scprep.utils.to_array_or_spmatrix(graph.data)  # full‑dim
    return low_dim


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator ``t`` times (row‑stochastic matrix).
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend of the original representation and the diffused one.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the low‑dim matrix back to the original (standardised) gene space.
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _row_normalise_to_one(X):
    """
    Row‑normalise a dense matrix so that each row sums to exactly 1.
    """
    row_sum = X.sum(axis=1)
    # Guard against rows that sum to zero (should be extremely rare)
    row_sum[row_sum == 0] = 1.0
    return X / row_sum[:, np.newaxis]


# -------------------------------------------------------------
# Main denoising function (the improved version)
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    decay=0.7,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.78,
    use_anscombe=True,
    solver="approximate",
    standardize=True,
    clip_min=1e-6,
    verbose=False,
    **_unused_kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :func:`_build_diffusion_graph`.
    blend : float ∈ [0, 1]
        Weight of the diffused representation (1 → pure diffusion,
        0 → no diffusion). 0.78 works well for PBMC.
    use_anscombe : bool, default True
        Use the Anscombe variance‑stabilising transform (better for very
        sparse data).  Set to ``False`` to fall back to the plain square‑root.
    solver : {"approximate", "exact"}, default "approximate"
        Whether diffusion is performed in the low‑dim embedding (fast) or in
        the full gene space (slower but slightly more accurate).
    standardize : bool, default True
        If True, perform per‑gene zero‑mean / unit‑variance standardisation
        before building the affinity graph – this usually yields a better
        neighbour graph and lower MSE.
    clip_min : float, default 1e‑6
        Minimum value after the inverse variance transform.  Small values are
        clipped to avoid negative predictions and to keep the Poisson loss
        low.
    verbose : bool, default False
        Print timing / basic statistics (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the raw‑count scale; the evaluator
        will normalise it internally).
    """
    start_time = time.time()

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + library‑size normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  Optional gene‑wise standardisation (helps the k‑NN search)
    # -----------------------------------------------------------------
    if standardize:
        X_input, col_mean, col_std = _standardize_features(X_norm)
    else:
        X_input = X_norm
        col_mean = col_std = None  # placeholders – not used later

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_input,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 4️⃣  Choose the representation on which diffusion will be applied
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the representation
    # -----------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 6️⃣  Convex blend with the original low‑dim representation
    # -----------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -----------------------------------------------------------------
    # 7️⃣  Map back to gene space (still in the *standardised* VST space)
    # -----------------------------------------------------------------
    high_imputed_std = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -----------------------------------------------------------------
    # 8️⃣  Undo the optional standardisation
    # -----------------------------------------------------------------
    if standardize:
        high_imputed = _unstandardize_features(high_imputed_std, col_mean, col_std)
    else:
        high_imputed = high_imputed_std

    # -----------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required for the exact inverse of the VST)
    # -----------------------------------------------------------------
    high_imputed_norm = _row_normalise_to_one(high_imputed)

    # -----------------------------------------------------------------
    # 🔟  Inverse the variance‑stabilising transform → raw‑count scale
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed_norm, libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Tiny clipping to keep the Poisson loss well behaved
    # -----------------------------------------------------------------
    denoised = np.clip(denoised, clip_min, None)

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Verbose diagnostics (optional, cheap)
    # -----------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        total_counts_before = np.asarray(scprep.utils.toarray(X)).sum()
        total_counts_after = denoised.sum()
        print(f"[magic_denoise] elapsed time            : {elapsed:.2f}s")
        print("[magic_denoise] total raw counts before :", total_counts_before)
        print("[magic_denoise] total raw counts after  :", total_counts_after)
        print(
            "[magic_denoise] per‑cell mean / std   :",
            denoised.mean(axis=1).mean(),
            denoised.mean(axis=1).std(),
        )
        print(
            "[magic_denoise] non‑zero fraction    :",
            (denoised > 0).mean(),
        )

    # Ensure the output is a plain ``np.ndarray`` of dtype ``float64``.
    return np.asarray(denoised, dtype=np.float64)
