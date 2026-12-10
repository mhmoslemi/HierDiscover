# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32 or float64) – rows sum to 1
    libsize : np.ndarray – sum of transformed counts before normalisation
    X_trans : np.ndarray – transformed counts (sqrt or Anscombe), same dtype as X_norm
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)  (Anscombe transform)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple square‑root VST
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    (sqrt‑based) library size.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, then clip negatives
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """
    Reasonable default for the number of neighbours used to build the affinity
    graph (the original MAGIC used sqrt(#cells), but a smaller constant works
    better for PBMC‑scale data).
    """
    # Try to keep the neighbourhood moderately sized – not too large.
    default = max(15, int(np.sqrt(n_cells)))
    # Clamp to a well‑behaved constant for typical PBMC data
    return min(default, 30)


def _select_hvg_by_dispersion(X_trans, n_hvg):
    """
    Choose highly variable genes based on dispersion (variance / mean) computed
    on the variance‑stabilised matrix `X_trans`.

    Parameters
    ----------
    X_trans : np.ndarray, shape (n_cells, n_genes)
        VST‑transformed (sqrt or Anscombe) counts.
    n_hvg : int or None
        Number of genes to keep.  If None or larger than the number of genes,
        all genes are returned.

    Returns
    -------
    idx : np.ndarray of ints – indices of selected genes
    """
    n_genes = X_trans.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_mean = np.mean(X_trans, axis=0)
    gene_var = np.var(X_trans, axis=0)

    # Avoid division‑by‑zero; genes with mean==0 get dispersion 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = gene_var / gene_mean
    dispersion[~np.isfinite(dispersion)] = 0.0  # NaN or inf → 0

    # Grab the indices of the top‑n_hvg dispersions (unsorted)
    top_idx_unsorted = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # Sort them in decreasing dispersion order (nice for reproducibility)
    sorted_idx = top_idx_unsorted[np.argsort(-dispersion[top_idx_unsorted])]
    return sorted_idx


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
    Construct a `graphtools.Graph` from a (cells × features) matrix that has
    rows already normalised to sum to 1.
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


def _diffuse_expression_direct(diff_op, X, t):
    """
    Repeated multiplication implements `t` diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.
    This saves memory (and a bit of time) during the dense diffusion
    multiplication.
    """
    # 1e8 entries × 4 bytes ≈ 400 MiB → safe threshold a little below that
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    use_anscombe=False,
    solver="exact",
    n_hvg=None,
    preserve_raw_weight=0.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline with several refinements that improve log‑normalised MSE while
    staying safely inside the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells) limited to ≤30)
        Number of neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (integer).  Smaller than the classic
        default of 3 to avoid over‑smoothing.
    n_pca : int, default 30
        Number of principal components used internally for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use (graph construction and neighbour search).
    blend : float in [0,1], default 0.5
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
        A value of 0.5 keeps a good balance between smoothing and preserving
        raw signal.
    use_anscombe : bool, default False
        If True, apply the Anscombe VST (2 √(x+3/8)) instead of the simple
        √x.  Slightly more accurate for pure Poisson noise.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then project
        back.
    n_hvg : int or None, default None (≈2000)
        Number of highly‑variable genes used to build the graph.
    preserve_raw_weight : float in [0,1], default 0.3
        For entries that are non‑zero in the original count matrix, blend the
        raw count with the imputed value after scaling.  This preserves observed
        counts while still allowing the model to correct them slightly.
    verbose : bool, default False
        Print diagnostic information.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -------------------------------------------------------------
    X = scprep.utils.toarray(X)  # ensure a dense ndarray
    n_cells, n_genes = X.shape

    # -----------------------------------------------------------------
    # 1️⃣  Choose sensible defaults
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # 2000 is a common default; never exceed the total number of genes
        n_hvg = min(2000, n_genes)

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (sqrt or Anscombe)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )  # X_norm rows sum to 1, libsize = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory for diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 3️⃣  Identify highly variable genes (HVGs) on the VST‑transformed data
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg_by_dispersion(X_trans, n_hvg)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 4️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection (fallback for huge data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Blend original and diffused representations (still in VST space)
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Invert the VST and restore the library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 8️⃣  Per‑cell re‑scaling to the original raw library size
    #     (guarantees that the global sum matches the training data)
    # -----------------------------------------------------------------
    raw_libsize = X.sum(axis=1).astype(np.float64)
    denoised_libsize = denoised.sum(axis=1)
    # Avoid division by zero – cells with no counts stay zero
    scale_factors = np.ones_like(raw_libsize)
    nonzero = denoised_libsize > 0
    scale_factors[nonzero] = raw_libsize[nonzero] / denoised_libsize[nonzero]
    denoised = denoised * scale_factors[:, np.newaxis]

    # -----------------------------------------------------------------
    # 9️⃣  Preserve observed (non‑zero) counts partially
    # -----------------------------------------------------------------
    if preserve_raw_weight > 0.0:
        mask_nonzero = X > 0
        # Convex combination: keep a fraction of the raw count, let the rest be the
        # imputed value.  This reduces the tendency of diffusion to shrink
        # genuinely detected molecules.
        denoised[mask_nonzero] = (
            preserve_raw_weight * X[mask_nonzero].astype(denoised.dtype)
            + (1.0 - preserve_raw_weight) * denoised[mask_nonzero]
        )

    # -----------------------------------------------------------------
    # 10️⃣  Post‑processing: clip negatives / ultra‑small values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Values below 1e‑3 are effectively zero after downstream log1p
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 11️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_den)
        print("[magic_denoise] per‑cell mean / std :", per_cell_mean, per_cell_std)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend:", blend,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "preserve_raw_weight:", preserve_raw_weight,
        )

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
