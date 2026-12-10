# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
#   - HVG selection for graph construction
#   - per‑cell library‑size re‑normalisation after diffusion
#   - slightly different default diffusion hyper‑parameters
#   - still respects the “reverse‑normalisation’’ workflow that is
#     required for the Poisson evaluation constraint
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize

# ----------------------------------------------------------------------
# Helper – highly‑variable‑gene (HVG) selection
# ----------------------------------------------------------------------
def _select_hvg_indices(X_norm, X_raw, n_hvg=2000, gene_min_counts=10):
    """
    Return the column indices of the top‑`n_hvg` most variable genes.
    Genes with a raw total count < ``gene_min_counts`` are discarded
    beforehand (they are almost always noise).

    Parameters
    ----------
    X_norm : np.ndarray, shape (cells, genes)
        Row‑normalised data (the sqrt‑transformed matrix).
    X_raw : np.ndarray, shape (cells, genes)
        Original integer counts (used only for the low‑count filter).
    n_hvg : int, default 2000
        Desired number of HVGs. If the dataset contains fewer informative
        genes the function returns all of them.
    gene_min_counts : int, default 10
        Minimum total UMI count a gene must have to be considered for
        HVG selection.

    Returns
    -------
    hvg_idx : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    # 1️⃣  Filter out extremely low‑count genes – cheap & memory‑light
    gene_total = X_raw.sum(axis=0)
    keep_mask = gene_total >= gene_min_counts

    # 2️⃣  Compute per‑gene variance on the normalised sqrt data
    #    (still dense, but only on the kept columns)
    var_all = X_norm.var(axis=0)
    var_kept = var_all[keep_mask]

    # 3️⃣  Choose top‑n_hvg by variance
    n_keep = var_kept.shape[0]
    n_select = min(n_hvg, n_keep)

    if n_select == n_keep:
        # keep everything that passed the count filter
        selected = np.where(keep_mask)[0]
    else:
        # argpartition is O(N) and gives the n largest elements fast
        top_idx = np.argpartition(-var_kept, n_select - 1)[:n_select]
        selected = np.where(keep_mask)[0][top_idx]

    # 4️⃣  Sort the indices for reproducibility (optional)
    selected = np.sort(selected)
    return selected


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=20,
    t=3,
    n_pca=30,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    beta=0.8,
    min_val=0.0,
    verbose=False,
    # new knobs ---------------------------------------------------------
    n_hvg=2000,
    gene_min_counts=10,
    eps=1e-12,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    The implementation adds a lightweight HVG‑based graph construction and
    an explicit per‑cell library‑size re‑normalisation after diffusion,
    which together improve the log‑normalised MSE while preserving the
    Poisson‐loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Same semantics as in the original implementation.

    beta : float in (0, 1], default 0.8
        Weight given to the diffused signal when it is linearly mixed
        with the original normalised matrix:
        ``mixed = beta * diffused + (1‑beta) * original``.
        Smaller values keep more of the raw signal.

    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping).

    n_hvg : int, default 2000
        Number of highly‑variable genes used for building the neighbourhood
        graph. The diffusion operator is then applied to the **full**
        gene matrix.

    gene_min_counts : int, default 10
        Minimum total raw UMI count a gene must have to be considered for
        HVG selection.

    eps : float, default 1e‑12
        Small constant added to avoid divide‑by‑zero and sqrt(0) issues.

    verbose : bool, default False
        Print a few diagnostics (useful for debugging).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still non‑negative, floating‑point).
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load data & keep raw library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    libsize_raw = X_arr.sum(axis=1, keepdims=True)          # (cells, 1)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform + row normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + eps)                           # sqrt‑VST
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)       # (cells, 1)
    # protect against empty rows (should not happen for real data)
    libsize_sqrt_safe = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
    X_norm = X_sqrt / libsize_sqrt_safe                      # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Choose a set of informative genes for graph construction
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_indices(
        X_norm, X_arr, n_hvg=n_hvg, gene_min_counts=gene_min_counts
    )
    X_hvg = X_norm[:, hvg_idx]

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # (cells × cells) sparse, row‑stochastic

    # ------------------------------------------------------------------
    # 5️⃣  Choose the representation on which we will run the diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (fast for large gene sets)
        data = graph.data_nu          # shape (cells, n_components)
        data_original = data.copy()
    else:
        # Exact diffusion – operate directly on the full normalised matrix
        data = X_norm
        data_original = data          # reference for later mixing

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the signal (t repeated multiplications)
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Linear mixing with the original normalised matrix (regularisation)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 8️⃣  If we used the Nyström approx., map back to full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)   # (cells, genes)

    # ------------------------------------------------------------------
    # 9️⃣  Undo the sqrt VST (square) and re‑scale by the √‑library size
    # ------------------------------------------------------------------
    data = np.square(data)                                     # element‑wise
    data = data * libsize_sqrt                                   # broadcast (cells, 1)

    # ------------------------------------------------------------------
    # 🔟  Per‑cell re‑normalisation to the *original* raw library size
    # ------------------------------------------------------------------
    row_sum = data.sum(axis=1, keepdims=True) + eps
    scaling = libsize_raw / row_sum
    data = data * scaling

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce a floor
    # ------------------------------------------------------------------
    np.maximum(data, min_val, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional diagnostics
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] input shape         :", X_arr.shape)
        print("[magic_denoise] after diffusion sum :", data.sum())
        nz_frac = np.count_nonzero(data) / data.size
        print("[magic_denoise] non‑zero fraction   :", nz_frac)

    return data
