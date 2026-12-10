# --------------------------------------------------------------
#  magic_denoise – reverse‑normalisation MAGIC with a few upgrades
# --------------------------------------------------------------
#  1.  √‑VST of the raw counts (variance‑stabilising)
#  2.  Optional library‑size normalisation *before* graph construction
#      (keeps the neighbour graph from being dominated by library size)
#  3.  Variable‑gene selection for graph building (default = use all genes)
#  4.  Exact diffusion (t diffusion steps) on the *normalised* √‑matrix
#  5.  Linear blend of raw and diffused √‑values (α controls how strong the
#      smoothing is)
#  6.  Final library‑size normalisation, inverse √‑transform and a
#      small‑value shrinkage step that is crucial for the Poisson loss.
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse

# ----------------------------------------------------------------------
# Helper functions (must be top‑level – no closures)
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    Transformation:   x → x² / (x + β)   (zero stays zero)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Strength of the compression; larger β → stronger shrinkage.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply a row‑stochastic diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (the operator is applied `n_iter` times).

    Returns
    ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_variable_genes(X: np.ndarray, n_top: int | None) -> np.ndarray | None:
    """
    Return column indices of the `n_top` most variable genes.
    If `n_top` is ``None`` or larger than the number of genes, ``None`` is
    returned (i.e. no selection).

    Parameters
    ----------
    X : np.ndarray
        Data matrix (cells × genes).
    n_top : int | None
        Number of genes to keep.

    Returns
    -------
    np.ndarray | None
        1‑D array of column indices or ``None``.
    """
    if n_top is None:
        return None
    n_genes = X.shape[1]
    if n_top >= n_genes:
        return None
    # variance is a fast proxy for “highly variable”
    gene_var = np.var(X, axis=0)
    # argpartition gives the top‑n without full sort
    idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return idx


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    n_top_genes: int | None = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: float = 0.20,
    pre_normalise: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reversed* normalisation and a few carefully chosen tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, default 10
        Number of neighbours for the k‑NN graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of PCA components used internally by ``graphtools``.
    n_top_genes : int or None, default None
        If given, the graph is built on the `n_top_genes` most variable
        genes (computed on the √‑transformed data).  The diffusion operator
        is then applied to **all** genes.
    solver : {\"exact\", \"approximate\"}, default \"exact\"
        ``\"exact\"`` uses the full diffusion operator; ``\"approximate\"``
        switches to the Nystrom approximation (faster on very large data).
    decay : float, default 1.0
        Decay parameter for the diffusion kernel.
    knn_max : int or None, default None
        Upper bound on the number of neighbours examined by ``graphtools``.
    random_state : int, RandomState or None
        Random seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of CPU threads used by ``graphtools``.
    beta_shrink : float, default 0.10
        Strength of the post‑processing shrinkage (see
        :func:`_shrink_small_values`).  Set to 0 to disable.
    alpha : float, default 0.20
        Linear mixing weight for the diffused signal (0 = raw, 1 = fully
        diffused).  Small values keep many true zeros → better Poisson loss.
    pre_normalise : bool, default True
        Normalise the √‑matrix to unit row‑sum *before* graph construction.
        This removes library‑size bias from the neighbour graph while still
        keeping the reverse‑normalisation workflow.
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
    # ------------------------------------------------------------------
    # 0️⃣  Convert to a dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size norm yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise √‑library sizes (used later to restore scale)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Avoid division by zero – a cell with no counts stays zero.
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Optional pre‑normalisation (unit row‑sum) for graph construction
    # ------------------------------------------------------------------
    if pre_normalise:
        X_graph_input = X_sqrt / libsize_sqrt_safe[:, None]
    else:
        X_graph_input = X_sqrt

    # ------------------------------------------------------------------
    # 4️⃣  Variable‑gene selection for the graph (does NOT reduce the final
    #     output – the diffusion operator is later applied to all genes)
    # ------------------------------------------------------------------
    if n_top_genes is not None:
        top_idx = _select_variable_genes(X_graph_input, n_top_genes)
        if top_idx is not None:
            X_graph = X_graph_input[:, top_idx]
        else:
            X_graph = X_graph_input
    else:
        X_graph = X_graph_input

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph on the (optionally normalised) sqrt matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (cells × cells)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the **full** √‑matrix (not just the genes used for the graph)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Use the low‑dimensional representation from the Nystrom step.
        data_to_diffuse = graph.data_nu
    else:
        # Exact diffusion – just use the (normalised) sqrt matrix.
        data_to_diffuse = X_graph_input

    # Apply the diffusion operator `t` times.
    if t > 0:
        data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)

    # If we used the Nystrom approximation we must map back to the original
    # gene space.  For the exact case the matrix is already in gene space.
    if solver == "approximate":
        # The inverse transform brings the low‑dim data back to the space we
        # used for graph construction (i.e. X_graph_input).
        diffused_norm = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_norm = data_to_diffuse

    # ------------------------------------------------------------------
    # 7️⃣  Return to the √‑scale (undo the optional pre‑normalisation)
    # ------------------------------------------------------------------
    if pre_normalise:
        # multiply each cell by its original √‑library size
        diffused_sqrt = diffused_norm * libsize_sqrt_safe[:, None]
    else:
        diffused_sqrt = diffused_norm

    # ------------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalise the blended matrix (rows → sum = 1)
    #     Keep the original per‑cell sums for the inverse VST step.
    # ------------------------------------------------------------------
    blended_norm, libsize_blend = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore the original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_blend[:, None]

    # Numerical imprecision can produce tiny negatives – clip them.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of very small positive entries (helps Poisson‑NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # Return a dense ``np.ndarray`` with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
