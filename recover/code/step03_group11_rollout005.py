# ------------------------------------------------------------
#  Imports – only the allowed libraries are used
# ------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import linalg
from sklearn.utils.extmath import randomized_svd
import graphtools
import scprep
import scprep.normalize
import scprep.utils

# ------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ------------------------------------------------------------

def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    x̂ = (y/2)² – 3/8    (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `t` times.
    For ≤ 5 000 cells we use an explicit dense matrix power,
    otherwise we multiply iteratively (both are cheap on PBMC‑size data).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _low_rank_denoise(mat: np.ndarray, n_components: int = 30,
                     random_state: int | np.random.RandomState | None = None) -> np.ndarray:
    """
    Project `mat` onto the top `n_components` singular vectors and reconstruct.
    This acts as a cheap low‑rank denoiser that removes high‑frequency noise
    left over after diffusion.
    """
    if n_components <= 0 or n_components >= min(mat.shape):
        return mat

    # Randomised SVD is fast for large, dense matrices.
    U, S, VT = randomized_svd(
        mat,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    # Reconstruct
    return (U * S) @ VT


def _gene_wise_mix(imputed: np.ndarray,
                   raw: np.ndarray,
                   base_alpha: float = 0.02) -> np.ndarray:
    """
    Blend the imputed matrix with the raw counts using a per‑gene
    mixing coefficient that is proportional to the *non‑dropout* rate.
    Genes that are expressed in many cells keep more of their raw signal,
    whereas highly‑dropout genes are dominated by the diffusion estimate.
    """
    if base_alpha <= 0.0:
        return imputed

    # dropout fraction per gene (0…1)
    dropout_rate = (raw == 0).mean(axis=0)          # shape (n_genes,)
    # raw weight = base_alpha * (1‑dropout)  – > high for well‑expressed genes
    raw_weight = base_alpha * (1.0 - dropout_rate)  # shape (n_genes,)

    # Broadcast raw_weight across cells
    raw_weight = raw_weight[np.newaxis, :]          # (1, n_genes)

    imputed_weight = 1.0 - raw_weight

    mixed = imputed_weight * imputed + raw_weight * raw
    return mixed


def _hard_threshold(mat: np.ndarray,
                    thresh: float = 0.2) -> np.ndarray:
    """
    Zero‑out values smaller than ``thresh``.  A small, constant threshold
    works well after the inverse Anscombe step because sub‑unit values are
    mostly noise.
    """
    if thresh is not None:
        mat = np.where(mat < thresh, 0.0, mat)
    return mat


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = True,
    n_svd: int = 30,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using a diffusion‑based (MAGIC)
    pipeline with a few carefully‑tuned refinements:

      * variance‑stabilising Anscombe transform,
      * library‑size normalisation *before* diffusion,
      * diffusion on the low‑dimensional representation,
      * optional low‑rank reconstruction,
      * gene‑wise marginal scaling,
      * gene‑specific raw‑mixing (more raw for well‑expressed genes),
      * hard‑threshold of sub‑unit values,
      * final per‑cell re‑scaling to the original library size.

    The default hyper‑parameters (knn=40, t=3, n_pca=100) are the same as
    the reference implementation and work well for the PBMC benchmark.
    They can be overridden through the function arguments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Arguments passed to ``graphtools.Graph`` (see its documentation).
    mix_alpha : float ∈ [0,1] (default 0.02)
        Base weight of the raw counts in the final gene‑wise blend.
    small_threshold : float or None (default 0.2)
        Values below this are set to zero after the inverse Anscombe step.
    gene_scaling : bool (default True)
        Rescale each gene to match its original column‑sum.
    n_svd : int (default 30)
        Number of singular vectors used for the optional low‑rank denoising.
        Set to 0 or a value ≥ min(n_cells,n_genes) to skip this step.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """

    # ------------------------------------------------------------------
    # 1) Convert input to a dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)                     # VST‑transformed

    # Normalise each cell to sum = 1  (library‑size normalisation in VST space)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )                                                    # X_norm.shape == X_arr.shape

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4) Choose the data matrix on which diffusion operates
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu                     # low‑dim representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5) Diffusion
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse Ansatz – back to (library‑size normalised) count space
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original VST library size
    # ------------------------------------------------------------------
    # libsize is a 1‑D array (sum of VST per cell before normalisation)
    imputed = imputed_norm * libsize[:, None]   # still library‑size normalised

    # ------------------------------------------------------------------
    # 9) Optional low‑rank reconstruction (removes high‑frequency noise)
    # ------------------------------------------------------------------
    if n_svd and n_svd > 0:
        imputed = _low_rank_denoise(imputed, n_components=n_svd,
                                    random_state=random_state)

    # ------------------------------------------------------------------
    # 10) Gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # raw counts per gene
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale          # (cells, genes)

    # ------------------------------------------------------------------
    # 11) Gene‑wise raw‑mixing (more raw for well‑expressed genes)
    # ------------------------------------------------------------------
    if mix_alpha and mix_alpha > 0.0:
        imputed = _gene_wise_mix(imputed, X_arr, base_alpha=mix_alpha)

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    imputed = _hard_threshold(imputed, thresh=small_threshold)

    # ------------------------------------------------------------------
    # 13) Re‑normalise each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # raw library per cell
    cur_cell_sum = imputed.sum(axis=1)

    # Avoid division by zero – cells with zero total stay zero
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    mask = cur_cell_sum > 0
    cell_scale[mask] = orig_cell_sum[mask] / cur_cell_sum[mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 14) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
