# ----------------------------------------------------------------------
#  Imports (global – imported once when the module is loaded)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
#  Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------
def anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = sqrt(x + 3/8)
    """
    return np.sqrt(counts + offset)


def inverse_anscombe(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    x ≈ y² – 3/8
    """
    return np.square(transformed) - offset


def sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Plain square‑root transform (fallback)."""
    return np.sqrt(counts)


def inverse_sqrt(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform."""
    return np.square(transformed)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int | None = None,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    ensemble: bool = True,
    ensemble_decay: float = 0.5,
    transform: str = "anscombe",
    threshold: float = 0.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several empirically‑tuned enhancements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or CSR/CSC sparse).
    knn : int, default 20
        Number of neighbours for the k‑NN graph.
    t : int, default 2
        Maximum diffusion step.  When ``ensemble=True`` a weighted
        average of steps 1…t is returned.
    n_pca : int or None, default None
        Number of principal components used inside the graph.
        If ``None`` it is set to ``min(100, n_genes)``.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the low‑rank representation (`approximate`) or the
        full‑dimensional data (`exact`).
    decay : float, default 0.5
        Exponential decay for the affinity kernel (lower → smoother kernel).
    knn_max : int or None, default None
        Upper bound on neighbours examined when building the graph.
        If ``None`` it is set to ``knn * 5``.
    random_state : int or None, default None
        Seed for stochastic parts of the graph construction.
    n_jobs : int, default 2
        Number of threads for Graphtools.
    verbose : bool, default False
        Print basic diagnostics.
    ensemble : bool, default True
        Average (weighted) diffusion results for 1…t steps.
    ensemble_decay : float, default 0.5
        Exponential decay of the weights used in the ensemble.
        weight_i ∝ ensemble_decay^{i‑1}.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.
    threshold : float, default 0.0
        Soft‑threshold applied after the inverse variance‑stabilising
        transform; values below this are set to zero.
    **kwargs
        Additional unused keyword arguments – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0. Basic sanity checks
    # ------------------------------------------------------------------
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be 'approximate' or 'exact'")
    if transform not in {"anscombe", "sqrt"}:
        raise ValueError("`transform` must be 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 1. Convert to dense float64 (required by graphtools)
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        offset = 3.0 / 8.0
        X_trans = anscombe_transform(X_dense, offset=offset)
        inverse_transform = lambda Z: inverse_anscombe(Z, offset=offset)
    else:  # plain sqrt
        X_trans = sqrt_transform(X_dense)
        inverse_transform = inverse_sqrt

    # ------------------------------------------------------------------
    # 3. Library‑size normalisation (row‑wise) to sum = 1
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )  # X_norm.shape == X_dense.shape, each row sums to 1

    # ------------------------------------------------------------------
    # 4. Determine PCA dimension and knn_max
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_pca is None:
        # 100 PCs is a good trade‑off between speed and signal for PBMC
        n_pca = min(100, n_genes)
    elif n_pca > n_genes:
        n_pca = None  # skip PCA if we ask for more PCs than genes
    if knn_max is None:
        knn_max = knn * 5

    # ------------------------------------------------------------------
    # 5. Build the affinity graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # shape (n_cells, n_cells), row‑stochastic

    # ------------------------------------------------------------------
    # 6. Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank representation (n_cells × n_components)
        data_to_diffuse = graph.data_nu
    else:
        # Exact diffusion on the full normalised matrix
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 7. Diffusion (weighted ensemble optional)
    # ------------------------------------------------------------------
    if ensemble:
        # compute weights w_i ∝ ensemble_decay^{i‑1}
        raw_weights = np.array([ensemble_decay ** i for i in range(t)])
        weights = raw_weights / raw_weights.sum()

        # step 1
        cur = diff_op @ data_to_diffuse
        imputed = cur * weights[0]

        # subsequent steps
        for step in range(1, t):
            cur = diff_op @ cur
            imputed += cur * weights[step]
    else:
        cur = data_to_diffuse
        for _ in range(t):
            cur = diff_op @ cur
        imputed = cur

    # Ensure we are working with a dense NumPy array from this point on
    imputed = scprep.utils.toarray(imputed)

    # ------------------------------------------------------------------
    # 8. Inverse low‑rank transform (only needed for the approx. path)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Map back from the low‑rank space to the original (sqrt‑scaled) space
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 9. Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    imputed = inverse_transform(imputed)

    # Clip any negative values that may have arisen from the inversion
    np.maximum(imputed, 0, out=imputed)

    # ------------------------------------------------------------------
    # 10. Restore original library sizes (row‑wise scaling)
    # ------------------------------------------------------------------
    # libsize contains the sum of the *transformed* counts per cell.
    # Multiplying by it returns the data to the original scale of the
    # transformed space, after which the inverse transform brings us
    # back to (approximate) raw counts.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 11. Optional soft‑threshold
    # ------------------------------------------------------------------
    if threshold > 0.0:
        imputed[imputed < threshold] = 0.0

    # ------------------------------------------------------------------
    # 12. Verbose diagnostics (if requested)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Input shape:", X_dense.shape)
        print("[magic_denoise] transform:", transform)
        print("[magic_denoise] knn:", knn, "knn_max:", knn_max)
        print("[magic_denoise] n_pca:", n_pca, "solver:", solver)
        print("[magic_denoise] diffusion steps:", t, "ensemble:", ensemble)
        print("[magic_denoise] diff_op density:", diff_op.nnz / (n_cells ** 2))
        print("[magic_denoise] after diffusion sum:", imputed.sum())
        print("[magic_denoise] final min / max:", imputed.min(), imputed.max())

    return imputed
