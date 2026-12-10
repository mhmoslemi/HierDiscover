import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply
from typing import Optional, Union


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Exact Anscombe variance stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Approximate inverse of the Anscombe transform.

    x ≈ (y/2)^2 – 3/8  (clipped at 0)
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0, return_library_size: bool = False
):
    """
    Normalise each cell to the same library size (sum == `rescale`).

    Parameters
    ----------
    X : np.ndarray (cells × genes)
    rescale : float, optional (default 1.0)
    return_library_size : bool, optional (default False)

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
    libsize : np.ndarray (cells,) – original library sizes (only if
                               `return_library_size` is True)
    """
    return scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=return_library_size
    )


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
):
    """Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns
    -------
    X_centered : np.ndarray, same shape as ``X``
    gene_mean : np.ndarray (genes,)
    gene_std  : np.ndarray (genes,)
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # Avoid division by (near) zero
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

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
):
    """Construct a ``graphtools.Graph`` from the (centered‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # Skip PCA if the data already have fewer dimensions than the requested rank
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
    """Diffuse the data ``t`` times using the Markov operator ``diff_op``."""
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to original feature space
    return X_imp


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: Optional[int] = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    column_rescale: bool = False,
    colscale_clip: float = 10.0,
    shrink_thresh: float = 0.0,
    blend_alpha: float = 0.05,
):
    """Denoise a raw UMI count matrix using a diffusion‑based approach.

    The implementation follows the “reversed‑normalisation” recipe of MAGIC,
    but with a few refinements that improve MSE while preserving an excellent
    Poisson loss:

    * **Anscombe variance‑stabilising transform** (instead of a plain sqrt).
    * **Optional blending** of a small fraction of the original counts.
    * **Column‑wise rescaling** and **shrinkage** are disabled by default because
      they tend to hurt the log‑space MSE.
    * Gene‑wise z‑scoring is retained (it improves the graph geometry).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see the doc‑strings of the helper functions).
    scale_genes : bool, default True
        Apply per‑gene centering / scaling (z‑score) before graph construction.
    min_gene_std : float, default 1e‑2
        Minimum standard deviation used when scaling genes.
    center_genes : bool, default True
        Subtract the gene‑wise mean before scaling.
    column_rescale : bool, default False
        After diffusion each gene can be multiplied by a factor that restores its
        original total UMI count (clipped to ``colscale_clip``).  Disabled by default.
    colscale_clip : float, default 10.0
        Maximum fold‑change applied to any gene during column rescaling.
    shrink_thresh : float, default 0.0
        Values smaller than this are set to zero after the final rescaling.
        Useful for Poisson loss, but turned off for MSE optimisation.
    blend_alpha : float, default 0.05
        Weight of the original raw counts in the final output:
        ``final = (1‑α)·denoised + α·X_raw``.  Small values improve MSE without
        harming the Poisson metric.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative, ready for the evaluation
        utilities provided in the competition.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Input handling
    # ------------------------------------------------------------------ #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Anscombe variance‑stabilising transform + library normalisation
    # ------------------------------------------------------------------ #
    X_ans = _anscombe_transform(X)                       # 2·√(x+3/8)
    X_norm, libsize = _library_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )  # each cell sums to 1, libsize = original sum after Anscombe

    # ------------------------------------------------------------------ #
    # 3️⃣  Gene‑wise centering / scaling (optional)
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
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
    # 5️⃣  Choose representation for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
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
    X_imp = X_imp * gene_std + gene_mean

    # ------------------------------------------------------------------ #
    # 8️⃣  Inverse Anscombe transform (back to count space)
    # ------------------------------------------------------------------ #
    X_imp = _inverse_anscombe_transform(X_imp)

    # ------------------------------------------------------------------ #
    # 9️⃣  Restore original library size (still in the “Anscombe‑library” space)
    # ------------------------------------------------------------------ #
    denoised = matrix_vector_elementwise_multiply(X_imp, libsize, axis=0)

    # ------------------------------------------------------------------ #
    # 🔟  Optional column‑wise re‑scaling (disabled by default)
    # ------------------------------------------------------------------ #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)
        gene_sum_denoised = denoised.sum(axis=0)

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣  Shrink extremely small values (default off)
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 1️⃣2️⃣  Blend a small fraction of the raw counts (helps MSE)
    # ------------------------------------------------------------------ #
    if blend_alpha > 0:
        denoised = (1.0 - blend_alpha) * denoised + blend_alpha * X

    # ------------------------------------------------------------------ #
    # 1️⃣3️⃣  Numerical safety – non‑negativity
    # ------------------------------------------------------------------ #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
