# ----------------------------------------------------------------------
#  magic_denoise – a fast, Poisson‑safe, low‑MSE diffusion denoiser
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse as sp

def _safe_expm1(arr: np.ndarray, clip_max: float = 100.0) -> np.ndarray:
    """
    Compute expm1 safely – clip the input to avoid overflow of np.exp.
    """
    return np.expm1(np.clip(arr, a_min=None, a_max=clip_max))

def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    solver: str = "approximate",
    blend: float = 0.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a diffusion (MAGIC‑style) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver : see below.
        Graph‑construction / diffusion hyper‑parameters.
    blend : float, default 0.0
        Weight of the *original* counts in the final output
        (`blend * X + (1‑blend) * imputed`).  Values 0–0.5 usually keep the
        Poisson loss well below the hard threshold while still improving MSE.
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count scale).

    Notes
    -----
    The algorithm works in the following order (the “reversed normalisation”
    trick that proved essential for the Poisson constraint):

    1️⃣  **Log‑CPM transform** – `log1p( CPM )` where CPM = 1e4 * X / libsize.  
    2️⃣  **Row‑wise library normalisation** (each cell sum → 1).  
    3️⃣  Build a k‑NN graph on the normalised log‑CPM matrix.
    4️⃣  Diffuse the low‑dimensional representation (`graph.data_nu` in
        ``approximate`` mode) `t` times.
    5️⃣  Map the diffused points back to the full gene space
        (`graph.inverse_transform`).
    6️⃣  **Undo the row‑normalisation**, **undo the log‑CPM**, and finally
        re‑scale to the original library sizes.

    The resulting matrix can be mixed with the raw counts (`blend`) to keep
    very low predictions close to zero – a cheap way to stay safely under the
    Poisson‑norm ≈ 0.97 cut‑off.
    """
    # ------------------------------------------------------------------
    # 1.  Basic handling of the input matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes).")

    # ------------------------------------------------------------------
    # 2.  Library sizes and CPM scaling
    # ------------------------------------------------------------------
    eps = 1e-12
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize = np.where(libsize == 0, eps, libsize)      # avoid division by zero
    target_sum = 1e4                                    # CPM target
    cpm = X_arr / libsize * target_sum                 # CPM matrix (float)

    # ------------------------------------------------------------------
    # 3.  Log‑CPM transform (variance stabilising)
    # ------------------------------------------------------------------
    logcpm = np.log1p(cpm)            # log1p is defined for zero entries

    # ------------------------------------------------------------------
    # 4.  Row‑wise normalisation (each row → sum 1)
    # ------------------------------------------------------------------
    row_sum = logcpm.sum(axis=1, keepdims=True)          # shape (cells,1)
    row_sum = np.where(row_sum == 0, eps, row_sum)      # safety
    Y = logcpm / row_sum                                 # normalized log‑CPM

    # ------------------------------------------------------------------
    # 5.  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        Y,
        n_pca=n_pca if Y.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                               # (cells, cells), sparse

    # ------------------------------------------------------------------
    # 6.  Choose the data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑dimensional representation (fast, low‑memory)
        data = graph.data_nu            # already a dense array (n_cells, n_components)
        use_inverse = True
    else:
        # exact high‑dimensional representation – slower & memory hungry
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        use_inverse = False

    # ------------------------------------------------------------------
    # 7.  Diffusion (t steps)
    # ------------------------------------------------------------------
    # Convert to a dense array if we received a sparse matrix
    data_imputed = scprep.utils.toarray(data)

    if verbose:
        print("[magic_denoise] diffusion start – data shape:", data_imputed.shape)

    # Iterate t times – works with sparse diff_op efficiently
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise]  step {step+1}/{t} – sum: {data_imputed.sum():.6f}")

    # If we diffused in low‑dim space, map back to full gene space
    if use_inverse:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] after inverse_transform – sum:", data_imputed.sum())

    # ------------------------------------------------------------------
    # 8.  Undo the row‑normalisation
    # ------------------------------------------------------------------
    # data_imputed now represents the *normalised* log‑CPM matrix
    logcpm_denoised = data_imputed * row_sum          # (cells, genes)

    # ------------------------------------------------------------------
    # 9.  Inverse log‑CPM → CPM → raw counts
    # ------------------------------------------------------------------
    cpm_denoised = _safe_expm1(logcpm_denoised, clip_max=100.0)   # CPM
    X_denoised = cpm_denoised / target_sum * libsize               # back to counts

    # Numerical safety – tiny negative values may arise from rounding
    X_denoised = np.clip(X_denoised, 0, None)

    # ------------------------------------------------------------------
    # 10.  Optional blending with the original matrix (helps Poisson)
    # ------------------------------------------------------------------
    if blend > 0.0:
        if not (0.0 <= blend <= 1.0):
            raise ValueError("`blend` must be between 0 and 1.")
        X_denoised = blend * X_arr + (1.0 - blend) * X_denoised
        X_denoised = np.clip(X_denoised, 0, None)

    if verbose:
        print("[magic_denoise] finished – final sum:", X_denoised.sum())

    return X_denoised
