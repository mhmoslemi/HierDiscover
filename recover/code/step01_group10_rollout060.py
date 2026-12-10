# -------------------------------------------------------------
# Imports (allowed libraries only)
# -------------------------------------------------------------
import time
import numpy as np
import graphtools
import scprep
import scipy.sparse
from sklearn.decomposition import TruncatedSVD


# -------------------------------------------------------------
# Helper functions – top level
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw
    integer counts and normalise each cell to unit sum.

    Returns the transformed, row‑normalised matrix and the library size
    (the sum of the transformed counts before normalisation).
    """
    # convert to dense float32 – saves memory and speeds up later ops
    X = scprep.utils.toarray(X).astype(np.float32)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑sum‑to‑one and keep the original “library size” (sum of transformed counts)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm.astype(np.float32), np.asarray(libsize, dtype=np.float32)


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the variance‑stabilising transform and restore the original
    library‑size scaling.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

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
    """
    if solver == "approximate":
        # fast low‑dim embedding computed by graphtools
        return graph.data_nu
    else:
        # exact diffusion in the original gene space
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times (simple repeated multiplication).
    """
    if t <= 0:
        return rep.copy()

    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend of the original and the diffused representation.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the low‑dim matrix back to the original gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        # In the exact case the representation already lives in gene space.
        return low_dim


def _low_rank_denoise(X, n_components=30, random_state=None):
    """
    Additional denoising via a truncated‑SVD (low‑rank) approximation.
    The input rows are assumed to sum to 1 and to be non‑negative.
    """
    X = np.asarray(X, dtype=np.float32)
    n_cells, n_genes = X.shape
    max_components = min(n_cells - 1, n_genes - 1, n_components)
    if max_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=max_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)                 # (cells × k)
    X_approx = reduced @ svd.components_            # (cells × genes)

    X_approx = np.clip(X_approx, 0, None)

    # Renormalise rows to unit sum – required for the inverse VST step
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_normed = X_approx / row_sums
    return X_normed


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=50,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.9,
    use_anscombe=True,
    solver="approximate",
    low_rank=True,
    lr_n_components=30,
    budget_s=380.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline
    plus an optional low‑rank post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 50
        Number of neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 100
        Number of principal components used by ``graphtools``.
    decay : float, default 1.0
        Kernel decay parameter for the graph.
    knn_max : int or None, default None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for neighbour search and low‑rank SVD.
    n_jobs : int, default 2
        Number of CPU threads for the graph construction.
    blend : float, default 0.9
        Weight for the diffused representation (``blend=1`` → pure diffusion).
    use_anscombe : bool, default True
        Use the Anscombe variance‑stabilising transform (better for very sparse data).
    solver : {"approximate", "exact"}, default "approximate"
        Whether diffusion is performed in the low‑dim embedding (fast) or in the full gene space.
    low_rank : bool, default True
        Apply an additional low‑rank (Truncated‑SVD) denoising step after graph diffusion.
    lr_n_components : int, default 30
        Rank of the low‑rank approximation.
    budget_s : float, default 380.0
        Approximate time budget (seconds). If the low‑rank step would push the
        total runtime beyond this value it is skipped (protects the 400 s limit).
    verbose : bool, default False
        Print timing / diagnostic information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix on the raw‑count scale (floating point, dtype=float64).
    """
    start_time = time.time()

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + library‑size normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph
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
    # 3️⃣  Representation on which diffusion will be performed
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse
    # -----------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused – prevents over‑smoothing
    # -----------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -----------------------------------------------------------------
    # 6️⃣  Map back to gene space (still in the VST‑normalised space)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -----------------------------------------------------------------
    # 7️⃣  Optional low‑rank denoising (Truncated‑SVD)
    # -----------------------------------------------------------------
    elapsed = time.time() - start_time
    if low_rank and (elapsed + 30.0) < budget_s:  # give ~30 s cushion for SVD
        if verbose:
            print("[magic_denoise] low‑rank denoising (rank={})".format(lr_n_components))
        high_imputed = _low_rank_denoise(
            high_imputed,
            n_components=lr_n_components,
            random_state=random_state,
        )
    else:
        if verbose and low_rank:
            print("[magic_denoise] low‑rank step skipped (time budget)")

    # -----------------------------------------------------------------
    # 8️⃣  Inverse variance transform → raw‑count scale
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(high_imputed, libsize, use_anscombe=use_anscombe)

    if verbose:
        total_time = time.time() - start_time
        print("[magic_denoise] total runtime {:.1f} s".format(total_time))
        print("[magic_denoise] output shape:", denoised.shape, "dtype:", denoised.dtype)

    # The evaluator expects a dense float64 matrix.
    return np.asarray(denoised, dtype=np.float64)
