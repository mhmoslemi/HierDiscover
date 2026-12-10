import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
import anndata
import sklearn.metrics
from typing import Optional, Any


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance stabilising transform (VST) for Poisson data.
    Y = 2 * sqrt( X + 3/8 )
    """
    return 2.0 * np.sqrt(X.astype(np.float64) + eps)


def _inverse_anscombe_transform(Y: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe VST:
    X̂ = (Y / 2)² – 3/8
    Values below zero are clipped to 0.
    """
    X_hat = (Y / 2.0) ** 2 - eps
    # Numerical safety
    X_hat = np.clip(X_hat, a_min=0.0, a_max=None)
    return X_hat


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Legacy √ transform (retained for backward compatibility)."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
    libsize : np.ndarray (cells,) – original library sizes before normalisation
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    max_std: float = 1e2,
    center: bool = True,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns
    -------
    X_centered : np.ndarray – transformed data
    gene_mean   : np.ndarray – per‑gene means (used for inverse)
    gene_std    : np.ndarray – per‑gene stds (used for inverse)
    """
    n_genes = X.shape[1]

    gene_mean = (
        X.mean(axis=0) if center else np.zeros(n_genes, dtype=X.dtype)
    )
    gene_std = (
        X.std(axis=0) if scale else np.ones(n_genes, dtype=X.dtype)
    )

    # enforce bounds to avoid division by tiny or huge numbers
    gene_std = np.where(gene_std < min_std, min_std, gene_std)
    gene_std = np.clip(gene_std, a_min=min_std, a_max=max_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state: Any,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the (centered‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # When the gene dimension is smaller than the requested PCA rank we skip PCA
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Graph parameters:",
              f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}")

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
    Diffuse `data` `t` times using the Markov operator `diff_op`.

    For the Nyström approximation (`solver == "approximate"`), the data are
    projected back to the original feature space with `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to original feature space
    return X_imp


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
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
    max_gene_std: float = 10.0,
    center_genes: bool = True,
    shrink_thresh: float = 0.05,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
    use_anscombe: bool = True,
    anscombe_offset: float = 3.0 / 8.0,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, but with
    several refinements:

    * Anscombe VST (2·√(x+3/8)) with unbiased inverse.
    * Gene‑wise scaling clipped to a maximum standard deviation.
    * Optional column‑wise re‑scaling to preserve gene totals.
    * Aggressive small‑value shrinkage to aid Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see doc‑strings above).

    scale_genes, min_gene_std, max_gene_std, center_genes
        Gene‑wise preprocessing before graph construction.

    shrink_thresh
        Values smaller than this are set to zero after the final rescaling.
        Helpful for the Poisson loss.

    column_rescale, colscale_clip
        Whether to renormalise each gene to its original total count and
        how strongly to clip the correction factor.

    use_anscombe
        Switch between the classic √ transform (False) and the unbiased
        Anscombe VST (True – default).

    anscombe_offset
        The constant added inside the sqrt of the Anscombe transform
        (3/8 by definition).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative, ready for the
        evaluation utilities.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert input to a dense float array
    # ------------------------------------------------------------------
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or sqrt) + library norm
    # ------------------------------------------------------------------
    if use_anscombe:
        X_vst = _anscombe_transform(X, eps=anscombe_offset)   # 2·√(x+3/8)
    else:
        X_vst = _sqrt_transform(X)                            # √(x)

    # Normalise each cell to have unit sum in the transformed space
    X_norm, libsize = _library_normalize(X_vst, rescale=1.0)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise centering / scaling (optional)
    # ------------------------------------------------------------------
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            max_std=max_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph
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
    # 5️⃣  Choose representation for diffusion (Nyström or exact)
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
    # 7️⃣  Undo gene‑wise scaling / centering
    # ------------------------------------------------------------------
    X_imp = X_imp * gene_std + gene_mean     # back to the normalised VST space

    # ------------------------------------------------------------------
    # 8️⃣  Undo library normalisation (multiply by original library size)
    # ------------------------------------------------------------------
    # libsize is a (cells,) vector – broadcast across columns
    X_imp = X_imp * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if use_anscombe:
        denoised = _inverse_anscombe_transform(X_imp, eps=anscombe_offset)
    else:
        # classic √‑inverse (with a small bias‑correction term)
        eps = 1e-12
        denoised = (X_imp + 1.0 / (8.0 * (X_imp + eps))) ** 2
        denoised = np.clip(denoised, a_min=0.0, a_max=None)

    # ------------------------------------------------------------------
    # 🔟  Optional column‑wise re‑scaling to preserve gene‑wise total counts
    # ------------------------------------------------------------------
    if column_rescale:
        gene_sum_original = X.sum(axis=0)
        gene_sum_denoised = denoised.sum(axis=0)

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # clip extreme factors (prevent exploding values)
        scale_factor = np.clip(
            scale_factor,
            1.0 / colscale_clip,
            colscale_clip,
        )
        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety (no negative entries)
    # ------------------------------------------------------------------
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:",
              denoised.sum())

    return denoised
