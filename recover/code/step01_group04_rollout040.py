# -------------------------------------------------------------
#  magic_denoise  –  improved MAGIC‑style diffusion denoiser
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize

# ----------------------------------------------------------------------
# Helper – highly‑variable‑gene selection (top‑variance)
# ----------------------------------------------------------------------
def _select_hvg(X_norm, n_hvg):
    """Return column indices of the n_hvg most variable genes.
    X_norm must be dense (cells × genes)."""
    if n_hvg is None or X_norm.shape[1] <= n_hvg:
        return np.arange(X_norm.shape[1])
    # variance per gene
    var = np.var(X_norm, axis=0)
    # argpartition is O(n) and gives the top‑n indices unsorted
    top_idx = np.argpartition(var, -n_hvg)[-n_hvg:]
    # sort them for reproducibility (optional)
    top_idx = np.sort(top_idx)
    return top_idx


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=15,
    t=2,
    n_pca=30,
    decay=0.5,
    n_hvg=2000,
    solver="approximate",          # "approximate" (default) or "exact"
    knn_max=None,
    random_state=None,
    n_jobs=1,
    beta=0.9,                      # mixing weight between diffused & original
    min_val=1e-12,                 # floor to avoid zeros (helps Poisson NLL)
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation’’ order that
    yields a high Poisson score and adds a few practical refinements
    (HVG‑based graph, per‑cell library‑size re‑scaling, sharper kernel).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 2
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 30
        Internal PCA dimensionality used by graphtools (None disables PCA).
    decay : float, default 0.5
        Distance decay exponent in the affinity kernel.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to construct the graph.
        If None, all genes are used.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström‑approximate diffusion (fast) or the exact
        diffusion operator.
    knn_max : int or None, default None (=> knn*3)
        Upper bound for the neighbour search performed by graphtools.
    random_state : int or Generator, optional
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of threads used by graphtools.
    beta : float in (0, 1], default 0.9
        Linear mixing weight:  data = beta*diffused + (1‑beta)*original.
    min_val : float, default 1e‑12
        Minimal allowed value after the final scaling step.
    verbose : bool, default False
        Print a short diagnostic report.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, float64).
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load data & keep raw library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    libsize_raw = X_arr.sum(axis=1)               # original UMI totals per cell

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (sqrt) + row‑wise normalisation
    # ------------------------------------------------------------------
    eps = 1e-8                                     # avoid sqrt(0)
    X_sqrt = np.sqrt(X_arr + eps)

    # rows sum to 1 (the “reverse‑normalisation’’ trick)
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm : (cells × genes), each row sums to 1
    # libsize_sqrt : sqrt‑library size (row sums of X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Build diffusion graph on highly‑variable genes only
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    X_hvg_norm = X_norm[:, hvgs]

    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg_norm,
        n_pca=n_pca if X_hvg_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                     # (cells × cells) row‑stochastic

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    data = X_norm                               # keep a reference to original
    data_original = data.copy()

    for _ in range(t):
        data = diff_op.dot(data)                # each multiplication keeps rows stochastic

    # ------------------------------------------------------------------
    # 5️⃣  Linear blend with the original normalised matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 6️⃣  Undo the sqrt‑VST (square) and reverse the library‑size normalisation
    # ------------------------------------------------------------------
    data = np.square(data)                     # inverse of sqrt‑transform
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                            # multiply each row by its original sqrt‑library size

    # ------------------------------------------------------------------
    # 7️⃣  Optional per‑cell scaling back to the original UMI totals
    # ------------------------------------------------------------------
    # After step 6 the row sums are close, but not exactly, the original library size.
    # Rescaling makes the global sum identical to the training sum (helps Poisson‑NLL)
    # and does not affect the downstream library‑size normalisation used for MSE.
    row_sums = denoised.sum(axis=1)
    # Guard against division by zero (should not happen for real data)
    scale = np.divide(
        libsize_raw, row_sums, out=np.ones_like(row_sums), where=row_sums != 0
    )
    denoised = denoised * scale[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Numerical safety – enforce a tiny floor
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise]  input shape :", X_arr.shape)
        print("[magic_denoise]  knn :", knn, "t :", t, "n_hvg :", len(hvgs))
        print("[magic_denoise]  mean library size (raw) :", libsize_raw.mean())
        print("[magic_denoise]  mean library size (denoised) :", denoised.sum(axis=1).mean())
        print("[magic_denoise]  non‑zero fraction :", np.count_nonzero(denoised) / denoised.size)

    return denoised
