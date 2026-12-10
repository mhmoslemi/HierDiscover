# --------------------------------------------------------------
#  Reverse‑normalisation MAGIC –  Anscombe version
# --------------------------------------------------------------
#  Author:  your‑name  (2024‑12‑10)
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation ``x ↦ x²/(x+β)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – essential for a low
    Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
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


def _diffuse_data(
    data: np.ndarray | sp.spmatrix, diff_op: sp.spmatrix, n_iter: int
) -> np.ndarray:
    """Repeatedly apply a row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x̂ = (y/2)² - 3/8
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.40,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a variance‑stabilising transform, builds the neighbour
    graph on the *un‑normalised* transformed values (the “reverse‑normalisation”
    trick) and finally restores the original count scale.

    The implementation is completely self‑contained, uses only the allowed
    packages and respects the 400 s runtime budget on a PBMC‑sized matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries
        (see :func:`_shrink_small_values`).

    alpha : float, default 0.40
        Linear mixing weight for the diffused signal.
        0 → keep the raw transformed values, 1 → use only the fully diffused values.

    transform : {\"anscombe\", \"sqrt\"}, default \"anscombe\"
        Which variance‑stabilising transform to use.  ``\"anscombe\"`` (2·√(x+3/8))
        is statistically optimal for Poisson data.

    verbose : bool, default False
        If True, print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic conversion and bookkeeping
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # store original per‑cell library sizes for later rescaling
    libsize = X_arr.sum(axis=1)          # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)
        if verbose:
            print("[magic_denoise] Using Anscombe VST")
    elif transform == "sqrt":
        X_trans = np.sqrt(X_arr)
        if verbose:
            print("[magic_denoise] Using square‑root VST")
    else:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the *raw* transformed values
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``Graph`` runs an optional PCA internally – this is the cheap “Nystrom”
    # trick that the original implementation also uses.
    graph = graphtools.Graph(
        X_trans,
        n_pca=n_pca if n_genes > n_pca else None,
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
    # 3️⃣  Choose the matrix that will be diffused (low‑rank or full)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank Nystrom representation (fast)
        data = graph.data_nu
    else:
        # exact diffusion on the full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to the original transformed space (if Nystrom was used)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_trans = graph.inverse_transform(data, columns=None)
    else:
        diffused_trans = data

    diffused_trans = scprep.utils.toarray(diffused_trans)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused transformed values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_trans = (1.0 - alpha) * X_trans + alpha * diffused_trans

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST → (approximately) denoised integer‑like counts
    # ------------------------------------------------------------------
    if transform == "anscombe":
        denoised = _inverse_anscombe(blended_trans)
    else:  # sqrt
        denoised = blended_trans ** 2

    # Numerical safety – negatives are artefacts of the inverse transform
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Restore the original per‑cell library size (reverse normalisation)
    # ------------------------------------------------------------------
    # ``libsize`` may contain zeros for pathological cells; avoid division by zero.
    row_sums = denoised.sum(axis=1)
    # scaling factor = original_sum / current_sum (1 for rows with sum==0)
    scale_factors = np.divide(
        libsize,
        row_sums,
        out=np.ones_like(libsize),
        where=row_sums != 0,
    )
    denoised = denoised * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
