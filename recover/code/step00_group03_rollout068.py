# ----------------------------------------------------------------------
#  Magic‑like denoiser with reversed normalisation + Anscombe VST
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD


def _vst_transform(X, method):
    """Variance stabilising transform."""
    if method == "sqrt":
        return np.sqrt(X)
    if method == "anscombe":
        # 2*sqrt(x + 3/8)  – Anscombe transform for Poisson data
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    if method == "log1p":
        return np.log1p(X)
    raise ValueError(f"Unsupported transform '{method}'. Choose 'sqrt', 'anscombe' or 'log1p'.")


def _vst_inverse(Y, method):
    """Inverse VST."""
    if method == "sqrt":
        return Y ** 2
    if method == "anscombe":
        # (y/2)^2 - 3/8
        return (Y / 2.0) ** 2 - 3.0 / 8.0
    if method == "log1p":
        return np.expm1(Y)
    raise ValueError(f"Unsupported transform '{method}'. Choose 'sqrt', 'anscombe' or 'log1p'.")


def _diffuse(data, diff_op, n_iter):
    """
    Diffuse the data by repeatedly applying the (row‑stochastic) diffusion operator.
    Parameters
    ----------
    data : np.ndarray  (n_cells, n_features)
        Input matrix on which diffusion is performed.
    diff_op : scipy.sparse matrix (n_cells, n_cells)
        Sparse transition matrix returned by ``graphtools.Graph``.
    n_iter : int
        Number of diffusion steps (graph power).  ``n_iter=0`` returns the input unchanged.
    Returns
    -------
    np.ndarray
        Diffused data of the same shape as ``data``.
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    n_components=30,
    transform="anscombe",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    blend=True,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 30
        Number of nearest neighbours for the diffusion graph.
    t : int, default 3
        Diffusion steps (graph power).
    n_pca : int, default 50
        Number of PCA components used internally by ``graphtools`` (if the gene
        dimension exceeds ``n_pca``).
    n_components : int or None, default 30
        If not ``None`` a truncated SVD with this many components is applied
        to the denoised matrix as a final low‑rank denoising step.
    transform : {"sqrt", "anscombe", "log1p"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.
    decay : float, default 1
        Decay exponent for the diffusion kernel.
    knn_max : int or None
        Upper bound on the number of neighbours explored.  If ``None`` it is
        set to ``3*knn``.
    random_state : int or None
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores handed to the neighbour‑search routine.
    verbose : bool, default False
        Print progress messages.
    blend : bool, default True
        If ``True`` the algorithm runs both the “raw‑graph” (no
        library‑size normalisation) and the classic “norm‑graph”
        (library‑size normalisation before diffusion) and averages the two
        results.  Setting ``False`` keeps only the classic pipeline.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) counts – the same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1.  Basic preprocessing – keep a dense float copy of the input.
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape

    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 2.  Choose VST and its inverse.
    # ------------------------------------------------------------------
    forward = lambda a: _vst_transform(a, transform)
    backward = lambda a: _vst_inverse(a, transform)

    # ------------------------------------------------------------------
    # 3.  Helper for building a graph & diffusing.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    def _run_graph_and_diffuse(Y, do_norm):
        """Build graph, (optionally) library‑size normalise, diffuse and invert."""
        if do_norm:
            # Library‑size normalisation (row sums set to 1) while staying in VST space.
            Y_norm, libsize = scprep.normalize.library_size_normalize(
                Y, rescale=1.0, return_library_size=True
            )
            data_for_graph = Y_norm
        else:
            libsize = None
            data_for_graph = Y

        # Build the neighbour graph.
        graph = graphtools.Graph(
            data_for_graph,
            n_pca=n_pca if data_for_graph.shape[1] > n_pca else None,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=0,
        )
        # Diffuse.
        diffused = _diffuse(data_for_graph, graph.diff_op, t)

        # Undo normalisation (if any) before the inverse VST.
        if do_norm:
            # Re‑apply the saved library size (row‑wise multiplication).
            diffused = scprep.utils.matrix_vector_elementwise_multiply(
                diffused, libsize[:, None], axis=0
            )
        # Inverse VST to return to count space.
        denoised = backward(diffused)
        # Numerical artefacts may introduce tiny negatives – clip.
        denoised = np.maximum(denoised, 0.0)
        return denoised

    # ------------------------------------------------------------------
    # 4.  Two diffusion routes
    #        a) raw‑graph  – no library‑size normalisation (reversed order)
    #        b) norm‑graph – classic MAGIC order
    # ------------------------------------------------------------------
    Y = forward(X)                                 # VST of the raw counts

    if verbose:
        print("[magic_denoise] Starting diffusion on raw VST data (no lib‑size norm).")
    denoised_raw = _run_graph_and_diffuse(Y, do_norm=False)

    if blend:
        if verbose:
            print("[magic_denoise] Starting diffusion on library‑size normalised VST data.")
        denoised_norm = _run_graph_and_diffuse(Y, do_norm=True)
        # Simple average of the two estimates.
        denoised = (denoised_raw + denoised_norm) / 2.0
    else:
        denoised = denoised_raw

    # ------------------------------------------------------------------
    # 5.  Optional low‑rank (truncated SVD) post‑processing.
    # ------------------------------------------------------------------
    if n_components is not None:
        max_comp = int(min(n_components, min(denoised.shape) - 1))
        if max_comp > 0:
            if verbose:
                print(f"[magic_denoise] Low‑rank reconstruction with {max_comp} components.")
            # Center each gene (column) to zero mean – SVD works on centred data.
            col_mean = denoised.mean(axis=0, keepdims=True)
            centered = denoised - col_mean

            svd = TruncatedSVD(
                n_components=max_comp,
                algorithm="randomized",
                random_state=random_state,
            )
            U = svd.fit_transform(centered)          # (cells, max_comp)
            V = svd.components_                       # (max_comp, genes)

            recon = U @ V + col_mean
            # Force non‑negativity again after reconstruction.
            denoised = np.maximum(recon, 0.0)

    if verbose:
        total = denoised.sum()
        print(f"[magic_denoise] Finished. Output sum={total:.6f}")

    return denoised.astype(np.float64)
