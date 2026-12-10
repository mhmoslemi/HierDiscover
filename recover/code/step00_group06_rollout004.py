# ----------------------------------------------------------------------
#  Helper functions (top‑level – required by the competition rules)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _filter_low_info_genes(X, min_cells_frac=0.01):
    """
    Remove genes that are expressed (count > 0) in fewer than
    ``min_cells_frac * n_cells`` cells.  Returns the filtered matrix
    and a boolean mask that can be used to reconstruct the full matrix.
    """
    if not 0 < min_cells_frac <= 1:
        raise ValueError("min_cells_frac must be in (0, 1]")
    n_cells = X.shape[0]
    thresh = int(np.ceil(min_cells_frac * n_cells))
    gene_mask = np.ravel(np.sum(X > 0, axis=0) >= thresh)
    if gene_mask.all():
        return X, gene_mask, None          # nothing filtered
    X_filt = X[:, gene_mask]
    return X_filt, gene_mask, X[:, ~gene_mask]   # keep the dropped part for later


def _sqrt_transform(X):
    """Variance stabilising square‑root transform (non‑negative input)."""
    return np.sqrt(X)


def _library_normalise_sqrt(X):
    """
    Apply library‑size normalisation to the square‑root transformed data.
    Returns the normalised matrix and the per‑cell library sizes (the ones
    computed *before* the square‑root, i.e. the original library sizes).
    """
    # library_size_normalize rescales each row to have sum == rescale (here 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1.0, return_library_size=True, axis=1
    )
    return X_norm, libsize


def _build_magic_graph(
    X_norm,
    knn,
    n_pca,
    knn_max,
    decay,
    random_state,
    n_jobs,
    verbose,
):
    """
    Construct the Graphtools diffusion graph used by MAGIC.
    Returns the graph object.
    """
    # ``knn_max`` defaults to 3×knn if not supplied (same convention as the
    # reference implementation)
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (X_norm.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    return graph


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` to ``data`` for ``n_iter`` steps.
    Handles both dense and sparse diffusion operators.
    """
    if n_iter <= 0:
        return data

    # If the operator fits in memory we could use matrix_power, but the
    # iterative version works well for both dense and sparse matrices.
    X = data
    for _ in range(n_iter):
        X = diff_op.dot(X)
    return X


def _blend_original_imputed(
    X_original_norm,
    X_imputed_norm,
    blend,
):
    """
    Linear blend of the original normalised matrix with the imputed one.
    ``blend`` is the weight of the original data (α in the description).
    """
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    return blend * X_original_norm + (1.0 - blend) * X_imputed_norm


def _undo_transform_and_rescale(
    X_norm,
    libsize,
):
    """
    Undo the square‑root transform (square) and rescale by the per‑cell
    library sizes that were saved before normalisation.
    """
    X_sq = np.square(X_norm)
    # Multiply each row (cell) by its original library size
    X_rescaled = scprep.utils.matrix_vector_elementwise_multiply(
        X_sq, libsize, axis=0
    )
    # Numerical noise can create tiny negative values – clip them.
    X_rescaled = np.maximum(X_rescaled, 0.0)
    return X_rescaled


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend=0.5,
    min_cells=0.01,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 15
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Diffusion power (how many times the transition matrix is applied).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used inside the graph.
    solver : {"approximate", "exact"}, default "approximate"
        Which representation of the graph to use for diffusion.
    decay : float, default 1
        Exponential decay applied to the kernel (same meaning as in
        ``graphtools.Graph``).
    knn_max : int or None
        Upper bound on the number of neighbours examined while building the
        approximate k‑NN graph. If ``None`` it is set to ``3*knn``.
    random_state : int, np.random.RandomState or None
        Random seed for reproducibility of the neighbour search.
    n_jobs : int
        Number of parallel threads for neighbour search (max 2 in the
        competition environment).
    blend : float in [0, 1], default 0.5
        Weight of the *original* normalized matrix in the final blend
        (α in the description). ``0`` → pure MAGIC, ``1`` → no diffusion.
    min_cells : float in (0,1], default 0.01
        Minimum fraction of cells a gene must be expressed in to be kept
        for graph construction.
    verbose : bool
        If ``True`` prints a few diagnostic messages.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (same shape as the input).
    """
    # ------------------------------------------------------------------
    # 1)  Input handling & gene filtering
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)  # ensure dense & float64
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    X_filt, gene_mask, X_dropped = _filter_low_info_genes(
        X_arr, min_cells_frac=min_cells
    )
    if verbose:
        n_removed = X_arr.shape[1] - X_filt.shape[1]
        print(f"[magic_denoise] kept {X_filt.shape[1]} genes, removed {n_removed}")

    # ------------------------------------------------------------------
    # 2)  Square‑root variance‑stabilising transform + library normalisation
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X_filt)
    X_norm, libsize = _library_normalise_sqrt(X_sqrt)

    # ------------------------------------------------------------------
    # 3)  Build diffusion graph (GRAPHTOOLS)
    # ------------------------------------------------------------------
    graph = _build_magic_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4)  Choose the representation used for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:  # exact – uses the full dense matrix after PCA
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5)  Diffusion (t steps)
    # ------------------------------------------------------------------
    X_diffused = _diffuse_data(data_for_diffusion, diff_op, t)

    # ------------------------------------------------------------------
    # 6)  Inverse transform back to the original (sqrt‑normalised) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        X_diffused = graph.inverse_transform(X_diffused, columns=None)

    # ------------------------------------------------------------------
    # 7)  Blend with the original normalised matrix to avoid over‑smoothing
    # ------------------------------------------------------------------
    X_blended = _blend_original_imputed(X_norm, X_diffused, blend=blend)

    # ------------------------------------------------------------------
    # 8)  Undo sqrt & re‑scale by original library sizes
    # ------------------------------------------------------------------
    X_denoi_filt = _undo_transform_and_rescale(X_blended, libsize)

    # ------------------------------------------------------------------
    # 9)  Re‑insert the low‑info genes (kept as their original counts)
    # ------------------------------------------------------------------
    if gene_mask.all():
        # no genes were filtered – everything is ready
        denoised = X_denoi_filt
    else:
        # allocate full matrix and fill
        denoised = np.zeros_like(X_arr)
        denoised[:, gene_mask] = X_denoi_filt
        # keep the dropped genes unchanged (they are extremely sparse and
        # contribute little to the loss)
        denoised[:, ~gene_mask] = X_dropped

    # ------------------------------------------------------------------
    # 10) Final sanity checks
    # ------------------------------------------------------------------
    if np.any(np.isnan(denoised)):
        warnings.warn("[magic_denoise] NaNs detected in output – replacing by 0")
        denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] output shape:", denoised.shape)
        print("[magic_denoise] total counts before / after:",
              X_arr.sum(), denoised.sum())

    return denoised
