import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson counts."""
    # 2*sqrt(x + 3/8)
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (exact, then clip to ≥0)."""
    # (y/2)^2 - 3/8
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(x, 0.0, out=x)
    return x


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.0,
    alpha: float = 0.2,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The implementation adds an Anscombe transform and a small
    self‑regularisation term (α·raw + (1‑α)·imputed) to improve MSE while
    preserving the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, ensemble, threshold : see original implementation.
    alpha : float, default 0.2
        Weight of the original raw counts in the final linear blend.
        ``alpha=0`` gives a pure diffusion result, ``alpha=1`` returns the
        raw matrix. Small positive values (0.1–0.3) usually give the best
        trade‑off between denoising and preserving true signal.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1.  Basic checks & parameter handling
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5
    if t < 1:
        raise ValueError("`t` must be >= 1")
    if solver not in {"approximate", "exact"}:
        raise ValueError("`solver` must be 'approximate' or 'exact'")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("`alpha` must be between 0 and 1")

    # ------------------------------------------------------------------
    # 2.  Convert to dense float64 (graphtools expects dense input)
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Keep a copy of the raw counts for the later blending step.
    X_raw = X_dense.copy()

    # ------------------------------------------------------------------
    # 3.  Anscombe variance‑stabilising transform + library‑size normalise
    # ------------------------------------------------------------------
    # Transform each entry
    X_ans = _anscombe_transform(X_dense)

    # Normalise each cell to sum = 1.0 (store the original per‑cell sums)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )  # X_norm.shape == X_dense.shape

    # ------------------------------------------------------------------
    # 4.  Build the k‑NN affinity graph (optionally reduced by PCA)
    # ------------------------------------------------------------------
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse diffusion operator (row‑stochastic)

    # ------------------------------------------------------------------
    # 5.  Choose data to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu          # low‑rank representation
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6.  Diffusion (with optional ensembling of steps 1…t)
    # ------------------------------------------------------------------
    if ensemble:
        cur = diff_op @ data_to_diffuse            # step 1
        imputed_sum = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur                    # step k
            imputed_sum += cur
        data_imputed = imputed_sum / float(t)
    else:
        cur = data_to_diffuse
        for _ in range(t):
            cur = diff_op @ cur
        data_imputed = cur

    # Ensure a dense NumPy array for the remainder of the pipeline
    data_imputed = scprep.utils.toarray(data_imputed)

    # ------------------------------------------------------------------
    # 7.  Map back from the low‑rank space (only needed for the approx path)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8.  Undo the library‑size normalisation and the Anscombe transform
    # ------------------------------------------------------------------
    # Undo the per‑cell normalisation (multiply each row by its original
    # Anscombe library size).
    data_unscaled = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Inverse Anscombe (variance‑stabilising) transform
    imputed_counts = _inverse_anscombe(data_unscaled)

    # ------------------------------------------------------------------
    # 9.  Linear blend with the original raw counts (self‑regularisation)
    # ------------------------------------------------------------------
    denoised = (1.0 - alpha) * imputed_counts + alpha * X_raw

    # ------------------------------------------------------------------
    # 10.  Post‑processing – non‑negative & optional soft‑threshold
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if threshold > 0.0:
        denoised[denoised < threshold] = 0.0

    # ------------------------------------------------------------------
    # 11.  Optional diagnostics (useful while developing)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] input shape:", X_dense.shape)
        print("[magic_denoise] total counts before:", X_dense.sum())
        print("[magic_denoise] after Anscombe & lib‑norm, per‑cell sum≈1")
        print("[magic_denoise] graph cells/feat:", graph.n_vertices, graph.n_features)
        print("[magic_denoise] diffusion operator density:",
              diff_op.nnz / (diff_op.shape[0] * diff_op.shape[1]))
        print("[magic_denoise] total counts after imputation:",
              denoised.sum())
        print("[magic_denoise] min / max:", denoised.min(), denoised.max())

    return denoised
