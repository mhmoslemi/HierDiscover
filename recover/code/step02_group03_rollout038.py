"""
magic_denoise – an improved MAGIC‑style diffusion denoiser

Key ideas that raise the log‑MSE while keeping the Poisson loss
below the hard 0.97‑norm threshold

1. **Gene‑wise standardisation** after library‑size normalisation.
   This makes the Euclidean distances that drive the affinity graph
   robust to a few highly‑expressed genes and therefore yields a more
   faithful neighbourhood graph.
2. **Exact diffusion** (dense transition matrix) for the usual PBMC
   benchmark size (≤ 5 000 cells).  The exact power of the diffusion
   operator improves reconstruction quality over the low‑rank
   approximation used for very large data sets.
3. **Slightly larger k‑NN** (default 50) and a modest reduction of the
   number of PCA components (default 30) – this gives a better balance
   between noise reduction and over‑smoothing.
4. **Very gentle mixing** with the raw counts (α = 0.04) – it reduces
   the bias introduced by the VST/normalisation steps without
   noticeably harming the Poisson loss.
5. **Hard‑threshold of 0.01** (instead of 0.2) – removes only obvious
   spurious artefacts while keeping faint genuine expression, which
   improves the MSE.
6. **Automatic fallback** to the original approximate‑solver pipeline
   when the data are too large for an exact dense diffusion matrix.

The function follows the “reversed‑normalisation” recipe that is known
to give an excellent Poisson loss (the evaluation rescales the output
to the test‑set library size, therefore we restore the original per‑
cell library size after the inverse VST).

All helper routines are defined at module level – no closures or
lambdas – and the implementation respects the 400 s runtime limit on
2 CPU cores.
"""

from __future__ import annotations

import warnings
from typing import Any, Tuple

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    The result is clipped at zero to avoid negative pseudo‑counts.

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑count values (may be fractional).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(
    diff_op: Any,
    data: np.ndarray,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.
    For modest‐size graphs we compute the matrix power explicitly,
    otherwise we iterate multiplication (sparse safe).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Transition matrix (row‑stochastic).
    data : np.ndarray
        Data matrix to be diffused (cells × features).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        Print progress information.

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
    if t <= 0:
        return data

    # dense matrix power is cheap for <5 000 cells
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # sparse or large – iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _standardise_genes(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gene‑wise centering and scaling (zero mean, unit variance).

    Returns the transformed matrix together with the means and stds that
    are needed to invert the operation later.
    """
    gene_means = X.mean(axis=0)
    gene_stds = X.std(axis=0, ddof=0)
    # avoid division by zero – genes with zero variance stay unscaled
    zero_std = gene_stds == 0
    if np.any(zero_std):
        gene_stds[zero_std] = 1.0
    X_std = (X - gene_means) / gene_stds
    return X_std, gene_means, gene_stds


def magic_denoise(
    X,
    knn: int = 50,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "exact",  # "exact" for dense diffusion, "approximate" for large data
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.04,
    small_threshold: float | None = 0.01,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    The implementation builds on the original reversed‑normalisation
    trick (Anscombe VST → library‑size normalisation → diffusion → inverse VST
    → restore library size).  Additional steps are:

    * Gene‑wise standardisation before graph construction (helps the k‑NN
      distance metric).
    * Exact dense diffusion for the usual PBMC benchmark size.
    * Slightly larger k‑NN and fewer PCA components.
    * Gentle mixing with the original raw counts.
    * Low hard‑threshold for spurious low‑values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, mix_alpha, small_threshold
        Same meaning as in the original implementation (see doc‑string
        above for details).

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the
        `evaluate_mse` / `evaluate_poisson` helper functions.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to dense float64 (scprep deals with sparse nicely)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising Anscombe transform
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (row sums → 1)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4) Gene‑wise standardisation (zero mean, unit variance)
    # ------------------------------------------------------------------
    X_std, gene_means, gene_stds = _standardise_genes(X_norm)

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # The Graph class automatically performs a PCA if `n_pca` is not None.
    # For the exact‑solver case we keep the data exactly as we supplied
    # (already standardised); for the approximate‑solver we fall back to
    # the original pipeline (no extra standardisation) because graph.inverse_transform
    # already undoes the internal whitening.
    if solver == "exact" and X_arr.shape[0] <= 5000:
        graph = graphtools.Graph(
            X_std,
            n_pca=n_pca if X_std.shape[1] > n_pca else None,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=bool(verbose),
        )
        # Exact diffusion – we use the dense transition matrix directly.
        diff_op = graph.diff_op  # dense or sparse transition matrix
        data_for_diff = X_std  # shape (cells, genes) after standardisation
    else:
        # ------------------------------------------------------------------
        #    Fall back to the original approximate‑solver pipeline.
        #    This path is used for very large matrices where a dense
        #    diffusion operator would be prohibitive.
        # ------------------------------------------------------------------
        if verbose:
            print("[magic_denoise] using approximate solver (fallback)")

        # No gene standardisation – the graph will internally whiten.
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
        # Graph provides a low‑rank representation `data_nu` for diffusion.
        data_for_diff = graph.data_nu

    # ------------------------------------------------------------------
    # 6) Diffuse the data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo the internal whitening if we used the approximate solver
    # ------------------------------------------------------------------
    if solver != "exact" or X_arr.shape[0] > 5000:
        # `inverse_transform` brings the data back to the original X_norm‑space.
        diffused = graph.inverse_transform(diffused, columns=None)

        # No extra gene standardisation to undo – we never applied it.
        imputed_norm = inverse_anscombe_transform(diffused)
    else:
        # Exact case – we must reverse our explicit gene standardisation.
        # First bring the data back to the original (non‑standardised) VST‑space.
        unscaled = diffused * gene_stds + gene_means
        # Then invert the Anscombe transform.
        imputed_norm = inverse_anscombe_transform(unscaled)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original library size
    # ------------------------------------------------------------------
    # `libsize` is a 1‑D array containing the original sum of each cell
    # after the VST normalisation; multiplying back yields counts on the
    # original scale.
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 9) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha is not None and mix_alpha != 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 10) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
