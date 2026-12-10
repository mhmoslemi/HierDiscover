import numpy as np
import graphtools
import scprep
import scipy.sparse as sp


def _scale_genes(mat, eps=1e-12):
    """
    Scale each gene (column) by its standard deviation.
    Returns the scaled matrix and the scaling factors.
    """
    # standard deviation per gene (avoid division by zero)
    gene_std = np.std(mat, axis=0, ddof=0)
    gene_std[gene_std < eps] = 1.0
    scaled = mat / gene_std
    return scaled, gene_std


def _reverse_scale_genes(mat, gene_std):
    """Undo the gene‑wise scaling."""
    return mat * gene_std


def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=100,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="exact",
    transform="sqrt",
    weight_original=0.0,
    clip_negative=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix with an improved MAGIC‑style algorithm.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : Graph construction
        parameters (see ``graphtools.Graph``).
    solver : {{'exact', 'approximate'}}
        Use the exact diffusion operator (default) or the fast Nystroem
        approximation.
    transform : {{'sqrt', 'log'}}
        Variance‑stabilising transform applied before diffusion.
    weight_original : float in [0, 1]
        Linear interpolation weight toward the original (raw) counts after
        diffusion. ``0`` = pure imputed values, ``1`` = no diffusion.
    clip_negative : bool
        After reversing the variance stabilisation, set any negative values to
        zero before re‑squaring / exponentiating.
    verbose : bool
        Print a few diagnostics when ``True``.
    **kwargs
        Unused – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  The matrix is not normalised;
        downstream evaluation normalises it internally.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic checks & conversion
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # ensure a dense float array
    n_cells, n_genes = X.shape

    if knn_max is None:
        knn_max = knn * 3

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (sqrt or log1p)
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_trans = np.sqrt(X)
    elif transform == "log":
        X_trans = np.log1p(X)
    else:
        raise ValueError("transform must be one of {'sqrt', 'log'}")

    # ----------------------------------------------------------------------
    # 3.  Gene‑wise scaling (equalises feature variance)
    # ----------------------------------------------------------------------
    X_scaled, gene_std = _scale_genes(X_trans)

    # ----------------------------------------------------------------------
    # 4.  Build the affinity graph (on the *raw* transformed data)
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse diffusion operator (rows sum to 1)

    # ----------------------------------------------------------------------
    # 5.  Choose the matrix on which diffusion is applied
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Nystroem approximation – data lives in the reduced (NU) space
        data = graph.data_nu
        need_inverse = True
    else:
        # Exact diffusion – we diffuse the data that we gave to the graph
        data = graph.data   # already the scaled matrix
        need_inverse = False

    # ----------------------------------------------------------------------
    # 6.  Diffusion (t steps)
    # ----------------------------------------------------------------------
    data_imputed = data
    # For small t a simple loop is fast and numerically stable
    for i in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the approximation we must map back to the original space
    if need_inverse:
        data_imputed = graph.inverse_transform(data_imputed)

    # ----------------------------------------------------------------------
    # 7.  Undo gene scaling
    # ----------------------------------------------------------------------
    X_trans_imputed = _reverse_scale_genes(data_imputed, gene_std)

    # ----------------------------------------------------------------------
    # 8.  Reverse the variance‑stabilising transform
    # ----------------------------------------------------------------------
    if clip_negative:
        X_trans_imputed = np.clip(X_trans_imputed, a_min=0.0, a_max=None)

    if transform == "sqrt":
        X_imputed = np.square(X_trans_imputed)
    else:   # log
        X_imputed = np.expm1(X_trans_imputed)

    # ----------------------------------------------------------------------
    # 9.  Global re‑scaling to preserve the original library size sum
    # ----------------------------------------------------------------------
    total_original = X.sum()
    total_imputed = X_imputed.sum()
    if total_imputed > 0:
        X_imputed *= total_original / total_imputed

    # ----------------------------------------------------------------------
    # 10. Optional shrinkage toward the raw counts
    # ----------------------------------------------------------------------
    if weight_original > 0.0:
        X_imputed = (1.0 - weight_original) * X_imputed + weight_original * X

    # ----------------------------------------------------------------------
    # 11. Final safety net
    # ----------------------------------------------------------------------
    X_imputed = np.maximum(X_imputed, 0.0)

    if verbose:
        mse_dummy = None  # placeholder – user can compute later
        print(
            f"[magic_denoise] finished: shape={X_imputed.shape}, "
            f"sum={X_imputed.sum():.4f}, "
            f"weight_original={weight_original}"
        )

    return X_imputed
