import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils

def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)

def _inverse_anscombe(Y):
    """
    Approximate unbiased inverse of the Anscombe transform.
    x̂ = (y/2)^2 - 3/8   (values < 0 are clipped to 0)
    """
    X_hat = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical artefacts may produce tiny negatives → clip
    np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat

def _diffuse(diff_op, data, n_iter):
    """
    Diffuse `data` with the diffusion operator `diff_op` `n_iter` times.
    Works with dense or sparse diff_op (the multiplication is done with a
    dense matrix `data` – this is fast for the usual PBMC sized data).
    """
    if n_iter <= 0:
        return data
    # Convert to CSR for fast row‑wise multiplication if sparse
    if sp.issparse(diff_op):
        diff_op = diff_op.tocsr()
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out

def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    transform="anscombe",
):
    """
    Denoise raw scRNA‑seq count data using a diffusion‑based approach
    (MAGIC) with an Anscombe variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion time – number of times the diffusion operator is applied.
    n_pca : int, default 50
        Number of PCA components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the low‑rank approximation (`graph.data_nu`) or the
        full data matrix.
    decay : float, default 1.0
        Kernel decay parameter for graph construction.
    knn_max : int or None, default None
        Maximum number of neighbours considered during graph building.
    random_state : int, RandomState or None
        Seed for the stochastic steps of graph construction.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Which variance‑stabilising transform to apply before diffusion.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (floating point) expression matrix.
    """
    # ------------------------------------------------------------------
    # 1. Prepare the raw data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense float64")
    X = scprep.utils.toarray(X).astype(np.float64)   # ensures dense np.ndarray

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        if verbose:
            print("[magic_denoise] applying Anscombe transform")
        X_trans = _anscombe_transform(X)
    elif transform == "sqrt":
        if verbose:
            print("[magic_denoise] applying simple sqrt transform")
        X_trans = np.sqrt(X)
    else:
        raise ValueError(f"unknown transform {transform}")

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (rows sum to 1) – keep original libsize
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    # libsize has shape (n_cells, 1); we keep it for later rescaling

    # ------------------------------------------------------------------
    # 4. Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3   # default used by the original implementation

    if verbose:
        print("[magic_denoise] building graphtools Graph")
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

    # ------------------------------------------------------------------
    # 5. Choose the data representation on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank (PCA‑whitened) representation – fast and memory‑efficient
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op   # transition matrix (row‑stochastic)

    if verbose:
        print(
            f"[magic_denoise] data shape {data.shape}, diff_op shape {diff_op.shape}"
        )

    # ------------------------------------------------------------------
    # 6. Diffuse the data
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusion with t={t}")
    data_imputed = _diffuse(diff_op, data, t)

    # ------------------------------------------------------------------
    # 7. Transform back from the low‑rank representation (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] applying inverse_transform to get back to gene space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        if verbose:
            print("[magic_denoise] applying inverse Anscombe transform")
        data_imputed = _inverse_anscombe(data_imputed)
    else:  # sqrt
        if verbose:
            print("[magic_denoise] applying inverse sqrt (square) transform")
        data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 9. Rescale to original library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling to original library sizes")
    # libsize has shape (n_cells, 1); broadcasting works column‑wise
    denoised = data_imputed * libsize

    # Ensure the returned object is a plain NumPy array (not a scipy matrix)
    denoised = np.asarray(denoised)

    if verbose:
        print(f"[magic_denoise] finished – output sum {denoised.sum():.4f}")
    return denoised
