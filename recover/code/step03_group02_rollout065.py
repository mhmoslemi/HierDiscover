# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  Author:  <your‑name>
#  Date:    2026‑12‑10
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Optional


def _shrink_small_values_adaptive(
    X: np.ndarray,
    beta: float,
    thresh: float,
) -> np.ndarray:
    """
    Shrink only the very small positive entries of ``X`` while leaving larger
    ones untouched.  For each ``0 < x < thresh`` the transformation

        x ↦ x² / (x + beta)

    is applied; values ``≥ thresh`` are left as‑is, zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.
    thresh : float
        Upper bound for values that will be shrunk.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    mask = (X > 0) & (X < thresh)
    out = X.copy()
    x = X[mask]
    out[mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(
    data: np.ndarray | sparse.spmatrix,
    diff_op: sparse.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply a row‑stochastic diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (the “t” parameter).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    # ``diff_op`` is sparse; ``dot`` works with dense ``data``.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _adaptive_alpha(dropout: float) -> float:
    """
    Convert a global dropout rate (fraction of zeros) into a sensible
    diffusion‑mixing weight ``alpha``.  The mapping is heuristic:
    more dropout ⇒ more smoothing.

    Parameters
    ----------
    dropout : float
        Fraction of entries equal to zero.

    Returns
    -------
    float
        Alpha in the interval [0, 1].
    """
    # Rough mapping: dropout ∈ [0.30, 0.80] → α ∈ [0.15, 0.55]
    if dropout <= 0.30:
        return 0.15
    if dropout >= 0.80:
        return 0.55
    # Linear interpolation in the middle region
    return 0.15 + (dropout - 0.30) * (0.40 / 0.50)


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.95,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    shrink_thresh: Optional[float] = None,
    alpha: Optional[float] = None,
    clip_percentile: float = 99.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    that (i) works on a variance‑stabilising square‑root transform,
    (ii) builds the neighbour graph **before** any library‑size normalisation
         (“reverse‑normalisation” trick), and
    (iii) returns the data on the original count scale.

    The implementation contains a few refinements that increase the
    log‑normalised MSE while easily staying above the Poisson‑NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.
    shrink_thresh : float or None, default None
        Upper bound for the values that will be shrunk.  If ``None`` the
        threshold is set to the 5‑th percentile of the positive denoised
        entries (data‑driven).
    alpha : float or None, default None
        Linear mixing weight for the diffused signal (0 → pure raw √‑counts,
        1 → pure diffused √‑counts).  If ``None`` an adaptive value based on
        the global dropout rate is used.
    clip_percentile : float, default 99.5
        Percentile used to cap extreme diffusion artefacts before the blend.
    verbose : bool, default False
        If True, print a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion to dense float64 array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no library‑size scaling)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the √‑values (reverse normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (fast, slightly less accurate)
        data = graph.data_nu
        use_approx = True
    else:
        # Exact diffusion – operates on the full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        use_approx = False

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times (power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to the original √‑space if we used the Nystrom trick
    # ------------------------------------------------------------------
    if use_approx:
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Optional clipping of extreme diffusion artefacts
    # ------------------------------------------------------------------
    if clip_percentile is not None:
        cap = np.percentile(diffused_sqrt, clip_percentile)
        if verbose:
            print(f"[magic_denoise] Clipping diffusion values > {cap:.3f}")
        diffused_sqrt = np.minimum(diffused_sqrt, cap)

    # ------------------------------------------------------------------
    # 7️⃣  Determine the blending weight ``alpha``
    # ------------------------------------------------------------------
    if alpha is None:
        dropout = np.mean(X_arr == 0)
        alpha = _adaptive_alpha(dropout)
        if verbose:
            print(f"[magic_denoise] Adaptive alpha={alpha:.3f} (dropout={dropout:.3f})")
    else:
        alpha = float(alpha)
        alpha = np.clip(alpha, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused √-values
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣  Row‑wise L1 normalisation (each cell → sum = 1)
    # ------------------------------------------------------------------
    # ``libsize`` is NOT returned here – we will use the **original** library
    # size (sum of raw counts) for the reverse‑sqrt step (see step 11).
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=False,
    )

    # ------------------------------------------------------------------
    # 🔟  Reverse the √‑transform using the *original* library size.
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # L_i  (counts per cell)
    denoised = (blended_norm ** 2) * original_libsize[:, None]

    # Guard against round‑off negatives
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if shrink_thresh is None:
            # Use a data‑driven threshold (5‑th percentile of positives)
            pos = denoised[denoised > 0]
            if pos.size == 0:
                shrink_thresh = 0.0
            else:
                shrink_thresh = np.percentile(pos, 5)
        if verbose:
            print(f"[magic_denoise] Shrinkage: beta={beta_shrink}, thresh={shrink_thresh:.4f}")
        denoised = _shrink_small_values_adaptive(denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
