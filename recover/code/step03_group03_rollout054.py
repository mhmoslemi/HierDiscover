# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑optimised)
# --------------------------------------------------------------
#  Author:  ChatGPT – 2024‑12‑10
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_gene_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene (column) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    gene_std : np.ndarray
        Scaling factors (standard deviations).
    """
    gene_std = np.std(X, axis=0)
    # avoid division by zero
    scale = np.where(gene_std > eps, gene_std, 1.0)
    X_scaled = X / scale
    return X_scaled, scale


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.06,
    alpha: float = 0.4,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    **reversed** normalisation, per‑cell library‑size scaling, per‑gene
    variance scaling and a gene‑specific diffusion weight.

    The pipeline (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Square‑root variance‑stabilising transform (no library‑size normalisation).
    2️⃣  Per‑gene scaling to unit standard deviation (optional).
    3️⃣  Divide each cell by √(library size) – this removes depth effects
        before graph construction.
    4️⃣  Build a k‑NN graph on the scaled √‑values.
    5️⃣  Diffuse the scaled √‑values (exact or Nystrom‑approximate).
    6️⃣  Undo cell‑wise scaling and per‑gene scaling → diffused √‑values.
    7️⃣  Compute a **gene‑specific** diffusion weight  w_g = α·σ_g / max(σ)
       (σ_g = gene standard deviation after step 1).
    8️⃣  Blend raw √‑values and diffused √‑values using the gene‑specific weight.
    9️⃣  Library‑size normalise the blend (rows → sum = 1) – keep the √‑library size.
    🔟  Inverse √‑transform + restore the original library size.
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.06
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.4
        Upper bound for the gene‑specific diffusion weight.  α=0 → no diffusion,
        α=1 → maximal diffusion for the most variable genes.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in √‑space before
        graph construction – a more balanced neighbourhood graph.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_std = _scale_gene_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_std = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Cell‑wise library‑size scaling (divide by √(library size))
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1)                     # original counts per cell
    libsize_sqrt = np.sqrt(libsize + 1e-12)[:, None]    # (n_cells, 1)
    X_scaled_cell = X_scaled / libsize_sqrt          # shape (cells, genes)

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the (scaled) √‑values
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools will perform its own PCA internally; we just pass the
    # (cells × genes) matrix.
    graph = graphtools.Graph(
        X_scaled_cell,
        n_pca=n_pca if X_scaled_cell.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 5️⃣  Choose matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣  Diffuse ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    # Ensure dense ndarray for later arithmetic
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 8️⃣  Undo cell‑wise scaling (multiply by √(library size))
    # --------------------------------------------------------------
    diffused_unscaled = diffused_scaled * libsize_sqrt  # (cells, genes)

    # --------------------------------------------------------------
    # 9️⃣  Undo per‑gene scaling
    # --------------------------------------------------------------
    diffused_sqrt = diffused_unscaled * gene_std  # broadcast over columns

    # Clip any negative artefacts that can arise from the diffusion on
    # the variance‑stabilised data.
    np.maximum(diffused_sqrt, 0, out=diffused_sqrt)

    # --------------------------------------------------------------
    # 🔟  Gene‑specific diffusion weight
    # --------------------------------------------------------------
    # We want a weight w_g ∈ [0, α] that is larger for more variable genes.
    # Normalise by the maximum gene‑wise std to obtain values in [0,1].
    gene_std_max = gene_std.max()
    if gene_std_max == 0:
        gene_std_max = 1.0
    w_gene = alpha * (gene_std / gene_std_max)
    # Broadcast to cells × genes
    w = w_gene[np.newaxis, :]  # shape (1, n_genes)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Linear blend of raw and diffused √‑values (per‑gene weight)
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - w) * X_sqrt + w * diffused_sqrt

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑size
    # --------------------------------------------------------------
    blended_norm, row_sum_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``row_sum_sqrt`` is the sum of the *sqrt* values for each cell.
    # The next step inverses the √‑transform while preserving the original
    # (sqrt) library size information.

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * row_sum_sqrt[:, None]

    # Numerical artefacts may produce tiny negatives → clip
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Optional shrinkage of very small positive values.
    #       Crucial for keeping the Poisson NLL low.
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
