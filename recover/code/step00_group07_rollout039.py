import numpy as np
import scprep
import graphtools

def _anscombe_transform(counts):
    """Anscombe variance‑stabilising transform for Poisson data."""
    return np.sqrt(counts + 3.0 / 8.0)

def _anscombe_inverse(transformed):
    """Inverse of the Anscombe transform (may produce tiny negatives)."""
    return np.square(transformed) - 3.0 / 8.0

def _per_cell_rescale(denoised, target_libsizes):
    """
    Rescale each cell so that its total count equals the supplied target
    library sizes (typically the original library sizes).
    """
    current = denoised.sum(axis=1, keepdims=True)
    # avoid division by zero – rows with sum 0 stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.divide(target_libsizes[:, None],
                          current,
                          out=np.zeros_like(current),
                          where=current != 0)
    return denoised * scale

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
    threshold=0.5,
    use_anscombe=True,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    
    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours used to construct the graph.
    t : int, default 2
        Diffusion power (number of diffusion steps).
    n_pca : int, default 50
        Number of principal components kept for the diffusion operator.
    solver : {"approximate", "exact"}, default "approximate"
        Which data representation to diffuse. ``approximate`` works in the
        low‑dimensional PCA space (much faster).
    decay : float, default 1
        Kernel decay parameter passed to :class:`graphtools.Graph`.
    knn_max : int or None, default None
        Upper bound for the number of neighbours searched internally.
    random_state : int or None, default None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Parallel jobs for graph building.
    verbose : bool, default False
        Print progress information.
    threshold : float, default 0.5
        Values smaller than this are forced to zero after the inverse VST.
    use_anscombe : bool, default True
        Whether to use the Anscombe (sqrt(x+3/8)) transform instead of a
        plain square‑root.
    
    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float array and keep the original library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    original_libsizes = X_arr.sum(axis=1)          # per‑cell library size
    
    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------
    if use_anscombe:
        X_vst = _anscombe_transform(X_arr)
    else:
        X_vst = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build the diffusion graph (no library‑size normalisation beforehand)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building graph (knn={}, knn_max={}, n_pca={})".format(
            knn, knn_max, n_pca))
    
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    
    # ------------------------------------------------------------------
    # 4️⃣  Choose the representation that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑dimensional PCA space (graph.data_nu)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)   # full‑dim

    diff_op = graph.diff_op   # sparse diffusion operator (cells × cells)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse for `t` steps
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data)   # ensure dense for numpy ops
    if verbose:
        print("[magic_denoise] Starting diffusion (t={})".format(t))
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print("   step {} done, sum={:.6f}".format(step + 1, data_imputed.sum()))
    
    # ------------------------------------------------------------------
    # 6️⃣  Map back to the original (VST) gene space if needed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # inverse_transform brings the low‑dimensional result back to the
        # original high‑dimensional VST space.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] Inverse transformed to VST space, sum={:.6f}".format(
                data_imputed.sum()))
    
    # ------------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform → estimated counts
    # ------------------------------------------------------------------
    if use_anscombe:
        denoised = _anscombe_inverse(data_imputed)
    else:
        denoised = np.square(data_imputed)

    # Clip possible tiny negatives introduced by the inverse transform
    denoised = np.maximum(denoised, 0.0)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell back to its original library size
    # ------------------------------------------------------------------
    denoised = _per_cell_rescale(denoised, original_libsizes)

    # ------------------------------------------------------------------
    # 9️⃣  Optional low‑value thresholding (helps Poisson NLL)
    # ------------------------------------------------------------------
    if threshold is not None:
        low_mask = denoised < threshold
        if verbose:
            n_low = low_mask.sum()
            print("[magic_denoise] Zero‑thresholding {} values < {:.2f}".format(
                n_low, threshold))
        denoised[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 10️⃣  Return final denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
