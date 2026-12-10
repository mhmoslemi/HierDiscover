# --------------------------------------------------------------
#  Imports – only the packages that are allowed in the competition
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from scprep.utils import toarray, matrix_vector_elementwise_multiply


# --------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# --------------------------------------------------------------
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    Z = 2 * sqrt(counts + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe(z: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    X_hat = (Z/2)^2 - 3/8   (values < 0 are set to 0 later)
    """
    return np.square(z / 2.0) - 3.0 / 8.0


def _choose_knn(n_cells: int, user_knn: int | None) -> int:
    """
    Simple heuristic for the number of neighbours.
    Small datasets – use at least 5; for larger ones return
    roughly log2 of the size (capped at 15 to keep the graph sparse).
    """
    if user_knn is not None:
        return int(user_knn)
    # log2 works well for a wide range of cell numbers
    knn = max(5, min(15, int(np.log2(max(n_cells, 2)))))
    return knn


def _choose_t(n_cells: int, user_t: int | None) -> int:
    """
    Choose diffusion time.  One step is enough for most PBMC data;
    for very small data sets a second step can be beneficial.
    """
    if user_t is not None:
        return int(user_t)
    return 1 if n_cells > 500 else 2


def _choose_beta(user_beta: float | None) -> float:
    """
    Mixing weight for the diffused signal.
    A value of ~0.8 keeps most of the smoothing while still anchoring
    the result to the original data.
    """
    if user_beta is not None:
        return float(user_beta)
    return 0.8


# --------------------------------------------------------------
#  The improved denoising routine
# --------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    beta: float | None = None,
    min_val: float = 0.0,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq UMI count matrix using a MAGIC‑style diffusion
    with a variance‑stabilising Anscombe transform and lighter smoothing.
    The implementation respects the “reverse‑normalisation” trick that is
    crucial for a high Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, beta : optional
        If omitted they are set automatically from the data size (see the
        private helpers above).  The defaults (knn≈5, t=1, beta≈0.8) work well
        for the PBMC benchmark.
    n_pca : int, default 30
        Number of principal components used internally by graphtools.
    solver : {"approximate", "exact"}, default "approximate"
        Approximate (Nyström) diffusion is faster and usually accurate enough.
    decay : float, default 1.0
        Distance decay for the affinity matrix.
    knn_max : int or None, default None
        Upper limit for the number of neighbours considered.
    random_state, n_jobs : as in graphtools.Graph.
    min_val : float, default 0.0
        Floor applied after the final inverse transform (to avoid negative
        counts after the Anscombe inversion).
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Which variance‑stabilising transform to use.
    verbose : bool, default False
        Print a few diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point, same shape as X).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data and infer dimensions
    # ------------------------------------------------------------------
    X_arr = toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2️⃣  Pick (or compute) sensible hyper‑parameters
    # ------------------------------------------------------------------
    knn = _choose_knn(n_cells, knn)
    t = _choose_t(n_cells, t)
    beta = _choose_beta(beta)

    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] knn:", knn, "t:", t, "beta:", beta, "transform:", transform)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # Z = 2 * sqrt(count + 3/8)
        X_trans = anscombe_transform(X_arr)
    elif transform == "sqrt":
        eps = 1e-8
        X_trans = np.sqrt(X_arr + eps)
    else:
        raise ValueError(f"Unknown transform '{transform}'. Use 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------
    # 4️⃣  Row‑wise library‑size normalisation (reverse‑normalisation)
    # ------------------------------------------------------------------
    # After this step each row sums to 1 and we keep the original row sums
    # (the “library size” of the transformed data) for later rescaling.
    X_norm, libsize = library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 5️⃣  Build the diffusion graph (graphtools does the heavy lifting)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # (cells × cells) sparse matrix

    # ------------------------------------------------------------------
    # 6️⃣  Choose the matrix on which diffusion will act
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (fast)
        data = graph.data_nu
    else:
        # Exact diffusion in the full gene space
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Keep a copy of the *original* normalised matrix for later mixing.
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse (t matrix multiplications)
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 8️⃣  Linear blend with the original normalised signal
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 9️⃣  If we used the Nyström approximation, project back to the full space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 10️⃣  Undo the library‑size normalisation (multiply by the stored row sums)
    # ------------------------------------------------------------------
    # rows × libsize (broadcasted)
    data_rescaled = matrix_vector_elementwise_multiply(data, libsize, axis=0)

    # ------------------------------------------------------------------
    # 11️⃣  Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        denoised = inverse_anscombe(data_rescaled)
    else:  # sqrt
        denoised = np.square(data_rescaled)

    # ------------------------------------------------------------------
    # 12️⃣  Numerical safety – enforce a non‑negative floor
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise] total counts after denoise :", denoised.sum())
        print("[magic_denoise] fraction non‑zero :", np.count_nonzero(denoised) / denoised.size)

    return denoised
