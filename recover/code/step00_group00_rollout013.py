import numpy as np
import graphtools
import scprep
import scprep.utils
import scipy.sparse.linalg


def _gene_scale(X, eps=1e-12):
    """
    Gene‑wise centering and scaling (z‑score).

    Parameters
    ----------
    X : ndarray (n_cells, n_genes)
        Input matrix (already library‑size normalised).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_scaled : ndarray
        Scaled matrix.
    gene_means : ndarray (n_genes,)
        Per‑gene means.
    gene_stds : ndarray (n_genes,)
        Per‑gene standard deviations (≥ eps).
    """
    gene_means = X.mean(axis=0)
    gene_stds = X.std(axis=0)
    gene_stds = np.maximum(gene_stds, eps)
    X_scaled = (X - gene_means) / gene_stds
    return X_scaled, gene_means, gene_stds


def _gene_unscale(X_scaled, gene_means, gene_stds):
    """
    Undo the gene‑wise z‑score scaling.

    Parameters
    ----------
    X_scaled : ndarray
        Scaled matrix.
    gene_means : ndarray
        Per‑gene means (as returned by ``_gene_scale``).
    gene_stds : ndarray
        Per‑gene stds (as returned by ``_gene_scale``).

    Returns
    -------
    X : ndarray
        Matrix in the original (pre‑scaled) space.
    """
    return X_scaled * gene_stds + gene_means


def _apply_diffusion(diff_op, data, t):
    """
    Diffuse ``data`` with the diffusion operator ``diff_op`` for ``t`` steps.
    ``diff_op`` is a sparse (cells × cells) transition matrix.

    Parameters
    ----------
    diff_op : scipy.sparse matrix
        Diffusion (Markov) operator.
    data : ndarray (cells, genes)
        Data to be diffused (dense).
    t : float
        Diffusion time.  Integer part is applied as repeated multiplication.
        Fractional part (if any) is approximated with a low‑rank eigendecomposition
        (max 100 eigenvectors).  For most use‑cases ``t`` is an integer, so the
        latter branch is rarely needed.

    Returns
    -------
    data_t : ndarray
        Diffused data.
    """
    # Integer part ---------------------------------------------------------
    int_t = int(np.floor(t))
    data_t = data
    for _ in range(int_t):
        data_t = diff_op.dot(data_t)

    # Fractional part -------------------------------------------------------
    frac = t - int_t
    if frac > 1e-8:
        # Use a low‑rank eigendecomposition of the transition matrix.
        # Only a few eigenvectors are needed because the spectrum decays fast.
        n_cells = diff_op.shape[0]
        n_eig = min(100, n_cells - 1)
        try:
            # Largest eigenvalues (closest to 1) dominate the diffusion.
            vals, vecs = scipy.sparse.linalg.eigsh(diff_op, k=n_eig, which="LM")
            # Build P^frac = V Λ^frac Vᵀ
            lam_frac = np.power(vals, frac)
            diff_frac = vecs @ (lam_frac[:, None] * vecs.T)
            data_t = diff_frac.dot(data_t)
        except Exception:  # fallback – one extra integer step
            data_t = diff_op.dot(data_t)

    return data_t


def magic_denoise(
    X,
    knn=10,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC workflow.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t : float, default 2
        Diffusion time (larger → smoother).
    n_pca : int, default 50
        Number of PCA components used internally by Graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the fast approximate diffusion (default) or the exact one.
    decay : float, default 1
        Exponential decay factor for the kernel.
    knn_max : int or None, default None
        Upper bound on the number of neighbours searched.
    random_state : int, RandomState or None
        Seed for the neighbour search.
    n_jobs : int, default 1
        Number of parallel threads.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) expression matrix.  The matrix is on the original
        count scale (no log‑transform), ready for the evaluation functions.
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Input → dense float matrix
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ----------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation (each cell sums to 1)
    # ----------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize.shape == (n_cells,)

    # ----------------------------------------------------------------------
    # 4️⃣  Gene‑wise z‑scoring  (the new improvement)
    # ----------------------------------------------------------------------
    X_scaled, gene_means, gene_stds = _gene_scale(X_norm)

    # ----------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse (cells × cells)

    # ----------------------------------------------------------------------
    # 6️⃣  Choose the data matrix that matches the solver
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Faster – uses a numerically‑scaled version of the data
        data = graph.data_nu
    else:
        # Exact mode – works on the raw (scaled) matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 7️⃣  Diffuse
    # ----------------------------------------------------------------------
    data_dense = scprep.utils.toarray(data)  # dense for the multiplication loop
    if verbose:
        print("[magic_denoise] diffusion start (t = {:.2f})".format(t))
    data_diffused = _apply_diffusion(diff_op, data_dense, t)

    # ----------------------------------------------------------------------
    # 8️⃣  Inverse the internal Graphtools normalisation (only for approximate)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_unscaled = graph.inverse_transform(data_diffused, columns=None)
    else:
        data_unscaled = data_diffused

    # ----------------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling
    # ----------------------------------------------------------------------
    data_unscaled = _gene_unscale(data_unscaled, gene_means, gene_stds)

    # ----------------------------------------------------------------------
    # 10️⃣  Inverse √‑VST (square) and restore original library sizes
    # ----------------------------------------------------------------------
    denoised = np.square(data_unscaled)          # back from sqrt‑transform
    denoised = denoised * libsize[:, None]       # bring back original library size

    # Numerical safety – no negative expression
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – sum of output: {:.6f}".format(denoised.sum()))
    return denoised
