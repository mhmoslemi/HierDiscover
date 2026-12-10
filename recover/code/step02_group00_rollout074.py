# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  Author : ChatGPT (2024‑12‑10)
#  Licence: MIT
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple


def _vst_transform_counts(
    X,
    offset: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Variance‑stabilising sqrt transform with a small pseudo‑count.

    For each non‑zero entry x → √(x + offset). Zeros stay zero.

    Returns
    -------
    X_sqrt : np.ndarray (dense) – transformed matrix (cells × genes)
    libsize_sqrt : np.ndarray – per‑cell sum of the transformed values
    """
    if sp.issparse(X):
        # keep sparsity for the forward transform
        X_sqrt = X.copy()
        X_sqrt.data = np.sqrt(X_sqrt.data + offset)
        # row sums (still sparse)
        libsize_sqrt = np.asarray(X_sqrt.sum(axis=1)).ravel()
        X_sqrt = scprep.utils.toarray(X_sqrt)   # need dense for diffusion
    else:
        X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
        mask = X_arr > 0
        X_sqrt = np.zeros_like(X_arr, dtype=np.float64)
        X_sqrt[mask] = np.sqrt(X_arr[mask] + offset)
        libsize_sqrt = X_sqrt.sum(axis=1)
    return X_sqrt, libsize_sqrt


def _inverse_vst(
    Y: np.ndarray,
    offset: float = 0.5,
) -> np.ndarray:
    """
    Inverse of the VST used in ``_vst_transform_counts``.
    Returns non‑negative values.
    """
    den = Y ** 2 - offset
    np.maximum(den, 0, out=den)
    return den


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries:  x ↦ x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg(
    X,
    n_hvg: int = 2000,
) -> np.ndarray:
    """
    Very fast HVG selection based on variance‑to‑mean ratio.
    Works for dense or sparse matrices.
    """
    if sp.issparse(X):
        # compute mean and second moment without materialising dense matrix
        mu = np.squeeze(np.asarray(X.mean(axis=0)))
        X_sq = X.multiply(X)                     # element‑wise square
        mu2 = np.squeeze(np.asarray(X_sq.mean(axis=0)))
        var = mu2 - mu ** 2
    else:
        X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
        mu = X_arr.mean(axis=0)
        var = X_arr.var(axis=0)

    # avoid division by zero – genes with mu==0 get dispersion=0
    disp = var / (mu + 1e-12)

    # pick the top‑ranked genes
    n_hvg = min(n_hvg, disp.shape[0])
    idx = np.argsort(disp)[::-1][:n_hvg]
    return idx


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.20,
    alpha: float = 0.10,
    vst_offset: float = 0.5,
    n_hvg: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a fast, reverse‑normalisation
    MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).

    beta_shrink : float, default 0.20
        Strength of the post‑processing shrinkage of tiny positive values.
        Set to 0 to disable.

    alpha : float, default 0.10
        Linear mixing weight for the diffused signal
        (0 → pure raw, 1 → pure diffused).

    vst_offset : float, default 0.5
        Pseudo‑count added *only to non‑zero* entries before the √‑VST.
        Controls the strength of the variance‑stabilisation.

    n_hvg : int, default 2000
        Number of highly‑variable genes used for building the neighbour graph.
        The diffusion operator is then applied to **all** genes.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic conversion
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Converting input …")
    # ``X`` can be sparse; we keep it sparse for the VST step.
    X_sqrt, libsize_sqrt = _vst_transform_counts(X, offset=vst_offset)

    n_cells, n_genes = X_sqrt.shape

    # ------------------------------------------------------------------
    # 1️⃣  Build a neighbour graph **on a HVG subset** (reverse‑norm)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Selecting HVG (n_hvg={})".format(n_hvg))
    hvg_idx = _select_hvg(X, n_hvg=n_hvg)

    # Subset the √‑transformed matrix to the HVG columns (dense view)
    X_hvg_sqrt = X_sqrt[:, hvg_idx]

    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building graph (knn={}, n_pca={})".format(knn, n_pca))

    graph = graphtools.Graph(
        X_hvg_sqrt,
        n_pca=n_pca if X_hvg_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # (cells × cells) row‑stochastic

    # ------------------------------------------------------------------
    # 2️⃣  Choose data to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom representation (much smaller memory footprint)
        data = graph.data_nu
    else:
        # Exact diffusion – use the full √‑matrix
        data = X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing (t={}) …".format(t))
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 4️⃣  Recover the diffused √‑matrix in gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    # Ensure dense ndarray for arithmetic
    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))   # clip to [0,1]

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Preserve the original √‑library size (row‑wise rescaling)
    # ------------------------------------------------------------------
    row_sum = blended_sqrt.sum(axis=1)          # (n_cells,)
    # Guard against rows that became exactly zero after blending
    nonzero_mask = row_sum > 0
    scale = np.zeros_like(row_sum, dtype=np.float64)
    scale[nonzero_mask] = libsize_sqrt[nonzero_mask] / row_sum[nonzero_mask]
    # broadcasting: (n_cells,1) * (n_cells,n_genes)
    blended_rescaled = blended_sqrt * scale[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST → denoised (fractional) counts
    # ------------------------------------------------------------------
    denoised = _inverse_vst(blended_rescaled, offset=vst_offset)

    # Numerical noise may introduce tiny negatives – clip them.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional shrinkage of very small positive values.
    #     Helps the Poisson‑NLL dramatically.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Shrinking tiny values (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Finished – returning denoised matrix.")
    return denoised
