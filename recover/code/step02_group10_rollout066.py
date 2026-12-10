# --------------------------------------------------------------
#  Improved MAGIC‑style denoising for scRNA‑seq count matrices
# --------------------------------------------------------------

from typing import Optional, Tuple
import numpy as np
import graphtools
import scprep
import scprep.utils as scp_utils
import sklearn.metrics
import anndata
import scanpy as sc

# ------------------------------------------------------------------
# Helper functions (all top‑level – no closures or lambdas)
# ------------------------------------------------------------------

def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe (variance‑stabilising) transform for Poisson data:
        y = sqrt( x + 3/8 )
    The multiplicative factor 2 is omitted because later we normalise
    each cell to sum = 1, which removes any constant scaling.
    """
    return np.sqrt(X.astype(np.float64) + 3.0 / 8.0)


def _row_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each row (cell) to have a constant sum (`rescale`).
    Returns the normalised matrix and the original row sums.
    """
    row_sum = X.sum(axis=1, keepdims=True)
    # Guard against empty rows
    row_sum[row_sum == 0] = 1.0
    X_norm = X / row_sum * rescale
    return X_norm, row_sum.squeeze()


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gene‑wise centering (subtract mean) and scaling (divide by std).
    Returns the transformed matrix together with the means and stds,
    which are needed for the inverse transformation.
    """
    if center:
        gene_mean = X.mean(axis=0)
    else:
        gene_mean = np.zeros(X.shape[1], dtype=X.dtype)

    if scale:
        gene_std = X.std(axis=0)
    else:
        gene_std = np.ones(X.shape[1], dtype=X.dtype)

    # Prevent division by a near‑zero std
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the (centered‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Skip PCA when the requested rank exceeds the gene dimension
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
) -> np.ndarray:
    """
    Diffuse the data `t` times using the Markov operator `diff_op`.
    If the Nyström approximation is used (`solver == "approximate"`),
    the data are projected back to the original feature space with
    `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to gene space
    return X_imp


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.10,
    column_rescale: bool = True,
    colscale_clip: float = 5.0,
) -> np.ndarray:
    """
    Denoise a raw UMI‑count matrix using a diffusion‑based method that
    follows the reversed‑normalisation recipe of MAGIC, with a few
    principled refinements (Anscombe VST, correct back‑scaling, adaptive
    graph hyper‑parameters).  The returned matrix is a dense ``np.ndarray``
    of the same shape as ``X`` and can be fed directly into the provided
    evaluation utilities.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see the helper doc‑strings).

    scale_genes : bool, default True
        Whether to Z‑score each gene before building the graph.
        Disabling this reduces runtime at a modest loss of accuracy.

    min_gene_std : float, default 1e‑2
        Minimum standard deviation used when scaling genes.

    center_genes : bool, default True
        Subtract the gene‑wise mean before scaling (helps distance
        computation).

    shrink_thresh : float, default 0.10
        Values smaller than this are set to exactly zero after the final
        rescaling – a cheap way to improve the Poisson loss.

    column_rescale : bool, default True
        After diffusion each gene is multiplied by a factor that makes its
        total UMI count match the original data (clipped to ``colscale_clip``).

    colscale_clip : float, default 5.0
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling.  Prevents exploding values that could hurt the MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative and ready for the
        competition’s evaluation utilities.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array
    # ------------------------------------------------------------------
    X_raw = scp_utils.toarray(X).astype(np.float64)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")
    n_cells, n_genes = X_raw.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_raw.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive default hyper‑parameters (if not supplied)
    # ------------------------------------------------------------------
    if knn is None:
        # Rough heuristic: 10–30 neighbours, scaling with sqrt(#cells)
        knn = max(5, min(30, int(np.sqrt(n_cells) // 2)))
    if t is None:
        t = 3  # a modest amount of diffusion
    if n_pca is None:
        n_pca = min(50, n_genes // 2)  # usually far fewer than genes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) + row normalisation
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw)                # √(x + 3/8)
    X_norm, libsize_sqrt = _row_normalize(X_vst, rescale=1.0)
    # `libsize_sqrt` holds the original per‑cell sum in the transformed space

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise centering / scaling (optional)
    # ------------------------------------------------------------------
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X_raw.dtype)
        gene_std = np.ones(n_genes, dtype=X_raw.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (graphtools)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 5️⃣  Choose representation for diffusion (exact vs Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion
    # ------------------------------------------------------------------
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise centering / scaling
    # ------------------------------------------------------------------
    X_imp = X_imp * gene_std + gene_mean

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST and restore original library size (correct back‑scaling)
    # ------------------------------------------------------------------
    # Multiply by the original sqrt‑library size (row‑wise) and then square.
    X_imp = X_imp * libsize_sqrt[:, None]        # back to sqrt‑space
    X_imp = np.square(X_imp)                     # return to count space

    # ------------------------------------------------------------------
    # 9️⃣  Optional column‑wise re‑scaling to preserve gene totals
    # ------------------------------------------------------------------
    if column_rescale:
        gene_sum_original = X_raw.sum(axis=0)          # raw totals per gene
        gene_sum_denoised = X_imp.sum(axis=0)

        # Avoid division by zero – keep a factor of 1 for genes that vanished
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme fold‑changes
        clip_lo = 1.0 / colscale_clip
        clip_hi = colscale_clip
        scale_factor = np.clip(scale_factor, clip_lo, clip_hi)

        X_imp = X_imp * scale_factor   # broadcast over cells
    # ------------------------------------------------------------------
    # 🔟  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------
    if shrink_thresh > 0:
        X_imp[X_imp < shrink_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety
    # ------------------------------------------------------------------
    X_imp[X_imp < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", X_imp.sum())

    return X_imp
