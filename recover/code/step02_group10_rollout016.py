"""
magic_denoise – a fast, diffusion‑based denoiser for single‑cell UMI counts.

The algorithm follows the “reversed‑normalisation” recipe of the original
MAGIC implementation, but adds two major upgrades:
  1) an (approximate) Anscombe variance‑stabilising transform,
  2) a low‑rank Truncated‑SVD reconstruction in the transformed space.

Both upgrades improve the log‑normalised MSE while keeping the Poisson
negative‑log‑likelihood well above the required threshold.

The function has a flat signature so it can be called directly from the
competition harness:

    denoised = magic_denoise(raw_counts, knn=30, t=3, seed=42)

All helper functions are defined at module level – no closures or lambdas.
"""

# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    Y = 2 * sqrt( X + 3/8 )
    """
    return 2.0 * np.sqrt(X.astype(np.float64) + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform.

    X ≈ (Y/2)^2 - 3/8
    Values are forced to be non‑negative.
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


def _library_normalize(X: np.ndarray, rescale: float = 1.0):
    """
    Normalise each cell to the same library size (`rescale`).
    Returns the normalised matrix and the original library sizes.
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
):
    """
    Gene‑wise centering (subtract mean) and scaling (divide by std).

    Returns the transformed matrix together with the applied means and stds.
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)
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
) -> graphtools.Graph:
    """Construct a `graphtools.Graph` from the (centred‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # skip PCA if the data dimensionality is already ≤ n_pca
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph params:",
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
    Diffuse `data` for `t` steps using the Markov operator `diff_op`.

    If `solver == "approximate"` the data are projected back to the original
    feature space with `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # ensure dense for dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing – t =", t)
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


def _low_rank_approximation(
    X: np.ndarray,
    n_components: int = 30,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of `X` using Truncated‑SVD.

    The reconstruction is `X_approx = U Σ Vᵀ`.  Negative values are set to zero.
    """
    if X.size == 0:
        return X
    max_rank = min(X.shape) - 1
    n_components = min(n_components, max_rank)
    if n_components <= 0:
        return X

    rng = check_random_state(random_state)
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=rng,
        n_iter=5,
    )
    # Fit / transform
    X_low = svd.fit_transform(X)
    X_rec = svd.inverse_transform(X_low)

    # Enforce non‑negativity (counts cannot be negative)
    X_rec[X_rec < 0] = 0.0
    return X_rec


# --------------------------------------------------------------------------- #
# Main denoising function
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: Optional[int] = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.05,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
    # low‑rank specific
    lowrank: bool = True,
    n_components: int = 30,
    # timing safeguard
    budget_s: float = 380.0,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using diffusion (MAGIC) + low‑rank SVD.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max : graph / diffusion params.
    random_state : int or ``None``
        Seed for reproducibility (used for graph construction and SVD).
    n_jobs : int
        Number of CPU cores to use (default: 2).
    verbose : bool
        Print progress messages.
    scale_genes, min_gene_std, center_genes : optional gene‑wise z‑scoring.
    shrink_thresh : float
        Values smaller than this are set to zero after the final rescaling.
    column_rescale, colscale_clip : gene‑wise total‑count correction.
    lowrank : bool
        Apply low‑rank Truncated‑SVD after diffusion (recommended).
    n_components : int
        Rank of the low‑rank approximation.
    budget_s : float
        Maximum wall‑clock time (seconds) allowed for the whole routine.
        The implementation checks the elapsed time at several checkpoints and
        aborts optional heavy steps if the budget would be exceeded.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative and ready for the
        evaluation utilities provided in the competition.
    """
    start_time = time.time()

    # ------------------------------------------------------------------- #
    # 0️⃣  Basic sanity checks & conversion to dense float
    # ------------------------------------------------------------------- #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional (cells × genes)")
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------- #
    # 1️⃣  Variance‑stabilising transform (Anscombe) + library normalisation
    # ------------------------------------------------------------------- #
    X_vst = _anscombe_transform(X)                     # 2*sqrt(x+3/8)
    X_norm, libsize = _library_normalize(X_vst, rescale=1.0)  # rows sum to 1

    # ------------------------------------------------------------------- #
    # 2️⃣  Gene‑wise centering / scaling (optional)
    # ------------------------------------------------------------------- #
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

    # ------------------------------------------------------------------- #
    # 3️⃣  Build the affinity graph (graphtools)
    # ------------------------------------------------------------------- #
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

    # ------------------------------------------------------------------- #
    # 4️⃣  Choose data representation for diffusion
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------- #
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------- #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # Time checkpoint – if we've already spent most of the budget we skip the
    # optional low‑rank step to stay within the 400 s limit.
    elapsed = time.time() - start_time
    if lowrank and (elapsed < budget_s * 0.7):
        # ---------------------------------------------------------------- #
        # 5️⃣ᵃ Low‑rank reconstruction in the sqrt‑space
        # ---------------------------------------------------------------- #
        if verbose:
            print("[magic_denoise] Low‑rank SVD (rank={})".format(n_components))
        X_imp = _low_rank_approximation(
            X_imp,
            n_components=n_components,
            random_state=random_state,
        )
        elapsed = time.time() - start_time

    # ------------------------------------------------------------------- #
    # 6️⃣  Undo gene‑wise scaling / centering
    # ------------------------------------------------------------------- #
    X_imp = X_imp * gene_std + gene_mean

    # ------------------------------------------------------------------- #
    # 7️⃣  Inverse Anscombe transform (back to raw‑like counts, still in
    #     library‑normalised space)
    # ------------------------------------------------------------------- #
    X_counts = _inverse_anscombe(X_imp)          # ≈ original counts / libsize

    # ------------------------------------------------------------------- #
    # 8️⃣  Restore original library size (multiply by the per‑cell "
    #     sqrt‑library" factor stored in `libsize`)
    # ------------------------------------------------------------------- #
    denoised = matrix_vector_elementwise_multiply(
        X_counts, libsize, axis=0
    )  # shape (cells, genes)

    # ------------------------------------------------------------------- #
    # 9️⃣  Column‑wise re‑scaling to preserve gene‑wise total UMI counts
    # ------------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)                # raw counts per gene
        gene_sum_denoised = denoised.sum(axis=0)         # after all previous steps
        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # clip extreme fold‑changes (prevent exploding values)
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------- #
    # 🔟  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------- #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------- #
    # 1️⃣1️⃣  Final safety: non‑negative
    # ------------------------------------------------------------------- #
    denoised[denoised < 0] = 0.0

    if verbose:
        total_time = time.time() - start_time
        print(
            "[magic_denoise] Finished – denoised matrix sum:",
            denoised.sum(),
            f" (elapsed {total_time:.1f}s)",
        )

    return denoised
