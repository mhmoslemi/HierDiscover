import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize


def _row_scale_to_target(mat, target, eps=1e-8):
    """
    Scale each row of ``mat`` so that its sum equals the corresponding entry
    in ``target``.  ``target`` must be a 1‑D array of length ``mat.shape[0]``.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    scale = target[:, None] / (row_sum + eps)
    return mat * scale


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    beta: float = 0.8,
    min_val: float = 0.0,
    shrink_threshold: float = 1.0,
    shrink_factor: float = 0.5,
    gene_min_counts: int = 3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    several tweaks that improve log‑normalised MSE while retaining a high
    Poisson‑norm score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion parameters (see :mod:`graphtools`).
    beta : float in (0, 1]
        Weight of the diffused signal versus the original normalised matrix.
        Smaller values keep more of the original signal (helps MSE).
    min_val : float, default 0.0
        Minimal value after the final scaling step (clipping floor).
    shrink_threshold : float, default 1.0
        Values below this threshold are shrunk toward zero.
    shrink_factor : float in (0, 1), default 0.5
        Multiplicative factor applied to values ``< shrink_threshold``.
    gene_min_counts : int, default 3
        Genes with a total count < this value are removed before building the
        diffusion graph (they are re‑added as all‑zero columns afterwards).
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).
    **kwargs :
        Accepted for backward compatibility; ignored.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load raw matrix and compute per‑cell library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)  # dense float64
    libsize_raw = X_arr.sum(axis=1)                     # original UMI totals

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene filtering (remove pure‑noise genes)
    # ------------------------------------------------------------------
    if gene_min_counts > 0:
        gene_mask = X_arr.sum(axis=0) >= gene_min_counts
        # Ensure we keep at least one gene – fallback to all genes
        if not np.any(gene_mask):
            gene_mask = np.ones(X_arr.shape[1], dtype=bool)
    else:
        gene_mask = np.ones(X_arr.shape[1], dtype=bool)

    X_filt = X_arr[:, gene_mask]

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (square‑root) and reverse‑norm.
    # ------------------------------------------------------------------
    eps = 1e-8
    X_sqrt = np.sqrt(X_filt + eps)

    # Row‑wise normalisation to sum = 1 (the “reverse‑normalisation” trick)
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt = ∑_g sqrt(count_ig) for each cell i

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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
    diff_op = graph.diff_op  # (cells × cells) sparse Markov matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose data representation (exact vs Nyström approx.)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_original = data.copy()       # keep original normalised matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the signal (t repeated multiplications)
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend with the original normalised matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 8️⃣  Inverse the Nyström projection (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 9️⃣  Undo the sqrt variance‑stabilising transform
    # ------------------------------------------------------------------
    data = np.square(data)  # back to count‑like scale (still normalised)

    # ------------------------------------------------------------------
    # 🔟  Re‑scale to original √‑library size, then to original library size
    # ------------------------------------------------------------------
    denoised_filt = data * libsize_sqrt[:, None]      # undo step 2
    # Force each cell to have exactly the original UMI total
    denoised_filt = _row_scale_to_target(denoised_filt, libsize_raw, eps=eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Soft‑threshold tiny values (helps log‑MSE)
    # ------------------------------------------------------------------
    if shrink_factor < 1.0:
        tiny_mask = denoised_filt < shrink_threshold
        # Apply shrinkage in‑place
        denoised_filt[tiny_mask] *= shrink_factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negative floor
    # ------------------------------------------------------------------
    np.maximum(denoised_filt, min_val, out=denoised_filt)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Re‑assemble full‑gene matrix (zero‑filled for filtered genes)
    # ------------------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=denoised_filt.dtype)
    denoised[:, gene_mask] = denoised_filt

    if verbose:
        n_cells, n_genes = X_arr.shape
        kept_genes = gene_mask.sum()
        print("[magic_denoise]  cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise]  genes kept after filter:", kept_genes)
        print("[magic_denoise]  total UMI (raw): {:.2e}".format(libsize_raw.sum()))
        print("[magic_denoise]  total UMI (denoised): {:.2e}".format(denoised.sum()))
        print("[magic_denoise]  non‑zero fraction:", np.count_nonzero(denoised) / denoised.size)

    return denoised
