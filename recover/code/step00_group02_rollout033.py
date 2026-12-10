# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

Key ideas
---------
* Use the Anscombe variance–stabilising transform (2*sqrt(x + 3/8))
  instead of the plain square‑root.  This reduces the bias for low
  counts while keeping the transformation invertible.
* Keep the “reverse‑normalisation” order that is essential for a good
  Poisson score (VST → library‑size normalisation → diffusion → inverse
  normalisation → inverse VST).
* Optional low‑rank (Truncated‑SVD) backup imputation that can be mixed
  with the diffusion result – this often lowers the MSE without hurting
  the Poisson loss.
* All heavy work is done with the fast “approximate’’ Nystrom solver of
  graphtools, and default parameters are chosen to give a good trade‑off
  between speed and quality on typical PBMC data (≈10 k cells, 20 k genes).

The function follows the exact signature required by the competition
and only uses the allowed libraries.
"""

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import TruncatedSVD
from scprep.utils import (
    matrix_vector_elementwise_multiply,
    toarray,
)


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inv_anscombe_transform(y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    x̂ = (y/2)² – 3/8   (clipped at 0)
    """
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(x, 0.0)


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    svd_components: int | None = None,
    svd_weight: float = 0.0,
    metric: str = "euclidean",
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw count matrix `X` (cells × genes) using a
    MAGIC‑style diffusion on variance‑stabilised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, metric :
        Parameters forwarded to :class:`graphtools.Graph`.  The defaults have
        been tuned for PBMC data.
    solver : {"approximate", "exact"}
        Whether to use the Nystrom approximation (fast, lower memory) or the
        exact diffusion matrix.
    svd_components, svd_weight :
        If ``svd_weight>0`` a low‑rank reconstruction based on
        ``svd_components`` PCs is computed and mixed with the diffusion
        result (final = svd_weight·svd + (1‑svd_weight)·magic).
        Setting both to ``None/0`` disables the SVD backup.
    verbose : bool
        Print a few diagnostics when ``True``.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) counts.  The array is non‑negative and can be
        directly fed to the competition’s evaluation functions.
    """

    # ----------------------------------------------------------------------
    # 1.  Prepare input ----------------------------------------------------
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert to a dense floating‑point matrix (required by downstream code)
    X_arr = toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 2.  Variance stabilisation + library‑size normalisation --------------
    # ----------------------------------------------------------------------
    # Anscombe transform (2*sqrt(x + 3/8)) – better than plain sqrt
    X_vst = _anscombe_transform(X_arr)

    # Normalise each cell to have total 1 (the scale is irrelevant because we
    # later restore the original library sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    if verbose:
        print("[magic_denoise] after VST + lib‑size norm – "
              f"shape {X_norm.shape}, mean per‑cell sum {X_norm.sum(axis=1).mean():.4f}")

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph ----------------------------------------
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op

    # Choose representation for diffusion (approximate is the default)
    if solver == "approximate":
        data = graph.data_nu          # Nystrom‑approximated low‑dim data
    else:
        # Exact diffusion works on the full PCA space
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 4.  Diffusion (t steps) ----------------------------------------------
    # ----------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for i in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                print(f"[magic_denoise] diffusion step {i+1}/{t}")

    # If we used the approximate representation we must go back to the
    # original VST space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 5.  Undo library normalisation & invert the variance‑stabiliser -------
    # ----------------------------------------------------------------------
    # Multiply each row by its original library size (the values are still in
    # the Anscombe‑VST space)
    data_unscaled = matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Inverse Anscombe → approximate raw counts
    magic_counts = _inv_anscombe_transform(data_unscaled)

    # Clip any tiny negative rounding artefacts
    magic_counts = np.maximum(magic_counts, 0.0)

    # ----------------------------------------------------------------------
    # 6.  Optional low‑rank SVD backup --------------------------------------
    # ----------------------------------------------------------------------
    if svd_weight > 0.0 and svd_components is not None and svd_components > 0:
        if verbose:
            print("[magic_denoise] computing low‑rank SVD backup")

        svd = TruncatedSVD(
            n_components=svd_components,
            algorithm="randomized",
            random_state=random_state,
        )
        lowrank = svd.fit_transform(X_norm)
        X_svd_norm = svd.inverse_transform(lowrank)

        X_svd_unscaled = matrix_vector_elementwise_multiply(
            X_svd_norm, libsize, axis=0
        )
        svd_counts = _inv_anscombe_transform(X_svd_unscaled)
        svd_counts = np.maximum(svd_counts, 0.0)

        # Weighted linear blend
        denoised = svd_weight * svd_counts + (1.0 - svd_weight) * magic_counts
        if verbose:
            print(f"[magic_denoise] blended with svd_weight={svd_weight:.2f}")
    else:
        denoised = magic_counts

    # ----------------------------------------------------------------------
    # 7.  Final clean‑up ----------------------------------------------------
    # ----------------------------------------------------------------------
    # Return as a dense float64 array – identical shape to input.
    denoised = np.asarray(denoised, dtype=np.float64)

    if verbose:
        print("[magic_denoise] finished – "
              f"total sum {denoised.sum():.2f}, "
              f"fraction zero {np.mean(denoised == 0):.4f}")

    return denoised
