import numpy as np
import graphtools
import scprep
import scipy.sparse as sp


def magic_denoise(
    X,
    knn=20,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    threshold=0.5,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    while respecting the “denoise‑first, normalise‑later” rule.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 20
        Number of nearest neighbours for the diffusion graph.
    t : int, default 2
        Number of diffusion steps (graph diffusion power).
    n_pca : int or None, default 50
        Dimensionality of the internal PCA space. ``None`` disables PCA.
    solver : {"approximate", "exact"}, default "approximate"
        Use the low‑rank approximation (`approximate`) or the full
        diffusion operator (`exact`).  The default is fast and works
        for the PBMC dataset.
    decay : float, default 1
        Decay of the diffusion kernel (the original MAGIC decay).
    knn_max : int or None
        Upper bound for the number of neighbours examined during the
        approximate neighbour search.  If ``None`` it is set to ``3*knn``.
    random_state : int or None
        Seed for the ANN (approximate) neighbour search.
    n_jobs : int, default 1
        Number of CPUs passed to the neighbour‑search routine.
    threshold : float or None, default 0.5
        Values smaller than ``threshold`` are forced to zero after the
        inverse‑sqrt step (helps Poisson NLL).  Set to ``None`` to disable.
    verbose : bool, default False
        Print a few progress statements.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count scale).
    """
    # ------------------------------------------------------------------
    # 1.  Convert to dense float64 and store the original library sizes
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    libsize = X.sum(axis=1)                                 # shape (cells,)

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (square‑root)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                                     # still raw depth‑biased

    # ------------------------------------------------------------------
    # 3.  Build the diffusion graph on the *sqrt* matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # shape (cells, cells), usually sparse

    # ------------------------------------------------------------------
    # 4.  Choose which representation of the data to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank representation (fast)
        data = graph.data_nu
    else:
        # full‑dimensional representation (exact)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5.  Diffuse (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    # Ensure we work with a dense matrix for the multiplication loop
    data_imputed = scprep.utils.toarray(data)

    # Iterative multiplication is faster & more memory‑friendly than
    # a full matrix power for moderate t (here t ≤ 5)
    for step in range(t):
        if sp.issparse(diff_op):
            data_imputed = diff_op.dot(data_imputed)
        else:
            data_imputed = np.dot(diff_op, data_imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t} done")

    # ------------------------------------------------------------------
    # 6.  (Optional) map the low‑rank representation back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7.  Inverse the sqrt transform → back to a count‑like scale
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 8.  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    # row sums after the inverse‑sqrt step
    row_sums = data_imputed.sum(axis=1, keepdims=True)
    # Avoid division by zero (cells that became all‑zero after diffusion)
    row_sums[row_sums == 0] = 1.0
    scale_factors = (libsize[:, None] / row_sums)
    data_imputed = data_imputed * scale_factors

    # ------------------------------------------------------------------
    # 9.  Hard‑threshold tiny values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if threshold is not None:
        data_imputed[data_imputed < threshold] = 0.0

    # ------------------------------------------------------------------
    # 10.  Return a dense numpy array of the same shape as the input
    # ------------------------------------------------------------------
    denoised_X = np.asarray(data_imputed, dtype=np.float64)

    if verbose:
        print("[magic_denoise] finished")
        print(f"    shape: {denoised_X.shape}, total sum: {denoised_X.sum():.6f}")

    return denoised_X
