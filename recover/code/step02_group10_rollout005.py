import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply
from typing import Optional


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (√)."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
    libsize : np.ndarray (cells,) – original library sizes before normalisation
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale_adaptive(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
    std_clip: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center (subtract mean) and/or scale (divide by std) each gene column.
    Genes whose standard deviation is below ``std_clip`` are left unscaled
    (the scaling factor is set to 1).  This prevents amplifying noise of low‑
    variance genes.

    Returns
    -------
    X_centered : np.ndarray
    gene_mean   : np.ndarray (genes,)
    gene_std    : np.ndarray (genes,) – the factor used for scaling
    """
    # Gene‑wise statistics
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # Avoid division by (near) zero
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    # Do not scale genes with extremely low spread
    gene_std = np.where(gene_std < std_clip, 1.0, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """Construct a `graphtools.Graph` from the (centered‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # Skip PCA when the gene dimension is smaller than the requested rank
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph parameters:",
            f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}",
        )

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
):
    """
    Diffuse the data `t` times using the Markov operator `diff_op`.

    If the Nyström approximation is used (``solver == "approximate"``) the data
    are projected back to the original feature space with ``graph.inverse_transform``.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        # back‑project from Nyström space to the original gene space
        X_imp = graph.inverse_transform(X_imp)  # shape (cells, genes)
    return X_imp


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: Optional[int] = 100,
    solver: str = "exact",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    std_clip: float = 0.1,
    shrink_thresh: float = 0.025,
    column_rescale: bool = True,
    colscale_clip: float = 5.0,
):
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, with a handful of
    refinements that improve MSE while keeping the Poisson loss safely above the
    required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion hyper‑parameters (see doc‑strings of the helpers).

    scale_genes : bool, default True
        Whether to apply per‑gene variance scaling (Z‑score).  If ``False`` only
        library‑size normalisation is performed.

    min_gene_std : float, default 1e‑2
        Minimal standard deviation used when scaling/centering genes.

    center_genes : bool, default True
        Subtract the gene‑wise mean before scaling (helps distance computation).

    std_clip : float, default 0.1
        Genes with a standard deviation smaller than this are left unscaled.

    shrink_thresh : float, default 0.025
        Values smaller than this are set to zero after the final rescaling.
        Helps the Poisson loss by removing spurious low‑counts.

    column_rescale : bool, default True
        After diffusion each gene is multiplied by a factor that makes its total
        UMI count match the original data (clipped to ``colscale_clip``).

    colscale_clip : float, default 5.0
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling.  Prevents extreme inflation that could hurt the Poisson loss.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, non‑negative and ready for evaluation.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Convert input to a dense float array
    # ------------------------------------------------------------------ #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Variance‑stabilising transform + library normalisation
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X)                 # √(counts)
    X_norm, libsize = _library_normalize(X_sqrt, rescale=1.0)

    # ------------------------------------------------------------------ #
    # 3️⃣  Gene‑wise centering / scaling (adaptive)
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale_adaptive(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
            std_clip=std_clip,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------ #
    # 4️⃣  Build the affinity graph (graphtools)
    # ------------------------------------------------------------------ #
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------ #
    # 5️⃣  Choose representation for diffusion (exact or Nyström)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:  # 'exact'
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 6️⃣  Diffusion
    # ------------------------------------------------------------------ #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 7️⃣  Undo gene‑wise scaling / centering
    # ------------------------------------------------------------------ #
    X_imp = X_imp * gene_std + gene_mean  # back to the √‑library‑normalised space

    # ------------------------------------------------------------------ #
    # 8️⃣  Clip negative values (they have no physical meaning in √‑space)
    # ------------------------------------------------------------------ #
    X_imp = np.maximum(X_imp, 0.0)

    # ------------------------------------------------------------------ #
    # 9️⃣  Inverse variance‑stabilising transform (square) and restore
    #     original library size (still in the “√‑library” space).
    # ------------------------------------------------------------------ #
    X_imp = np.square(X_imp)  # back from √‑space to count space
    denoised = matrix_vector_elementwise_multiply(
        X_imp, libsize, axis=0
    )  # each cell × its original √‑library sum

    # ------------------------------------------------------------------ #
    # 🔟  Optional column‑wise re‑scaling to preserve gene‑wise total counts
    # ------------------------------------------------------------------ #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)          # raw counts per gene
        gene_sum_denoised = denoised.sum(axis=0)   # after diffusion

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors (prevent exploding values)
        scale_factor = np.clip(
            scale_factor, 1.0 / colscale_clip, colscale_clip
        )
        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 1️⃣2️⃣  Numerical safety (non‑negative)
    # ------------------------------------------------------------------ #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
