# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Author : ChatGPT – computational‑biology assistant
#  License: MIT (compatible with the competition rules)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper functions – all are top‑level (no closures)
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    Transformation applied element‑wise for x > 0:
        x ↦ x² / (x + β)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger → stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene (column) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled data (cells × genes).
    scale : np.ndarray
        1‑d array of scaling factors (genes,).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_average(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return the *average* of all intermediate states (including the original).
    This produces a smoother estimate than using only the final power.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)      # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.4,
    gamma: float = 1.0,
    offset: float = 0.5,
    scale_features: bool = True,
    detect_min: float = 0.01,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with **correct reverse normalisation**.

    The pipeline (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Variance‑stabilising transform ``sqrt(x + offset)``.  
    2️⃣  Optional per‑gene scaling to unit variance.  
    3️⃣  Build a k‑NN graph on the transformed data (graphtools).  
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.  
    5️⃣  Undo the per‑gene scaling.  
    6️⃣  Compute a per‑gene diffusion weight ``w_g = α·detect_g^γ``.  
    7️⃣  Blend raw and diffused transformed values gene‑wise.  
    8️⃣  Library‑size normalise the blend **in sqrt‑space** (rows → sum = 1).  
    9️⃣  Inverse the square‑root transform **correctly** (`(z·L)²‑offset`).  
    🔟  Rescale each cell back to its original library size.  
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters (see graphtools.Graph).

    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha, gamma : float, default 0.4 / 1.0
        Controls the per‑gene diffusion weight
        ``w_g = α·detect_g^γ`` (clipped to [0, 1]).

    offset : float, default 0.5
        Constant added before the square‑root transform
        (Freeman‑Tukey / Anscombe VST).

    scale_features : bool, default True
        If True, each gene is scaled to unit variance in sqrt‑space
        before graph construction.

    detect_min : float, default 0.01
        Minimum detection fraction for a gene to receive any diffusion
        (genes below this get weight = 0).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 0‑a  Preserve original library sizes (sum of raw counts per cell)
    # --------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)  # (n_cells,)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root variance stabilising transform (x + offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in sqrt‑space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op      # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Prepare the matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if approximated)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo per‑gene scaling – back to sqrt‑space
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting over columns

    # --------------------------------------------------------------
    # 8️⃣  Compute detection fractions and adaptive gene‑wise weights
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)            # (n_genes,)
    # Basic weight based on detection
    weight_gene = alpha * np.power(detection, gamma)
    # Enforce a minimum detection threshold (optional)
    if detect_min is not None:
        weight_gene[detection < detect_min] = 0.0
    weight_gene = np.clip(weight_gene, 0.0, 1.0)    # ensure in [0,1]

    # --------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟  Library‑size normalise the blended sqrt matrix (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # blended_norm rows sum to 1, libsize_sqrt = Σ_j blended_sqrt_ij

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse square‑root transform **with the correct scaling**
    # --------------------------------------------------------------
    # (blended_norm * libsize_sqrt)  =  blended_sqrt   (row‑wise)
    denoised = np.square(blended_norm * libsize_sqrt[:, None]) - offset
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Rescale each cell back to its original library size
    # --------------------------------------------------------------
    # The diffusion step changes the total counts per cell;
    # we enforce that the sum matches the raw library size.
    sum_den = denoised.sum(axis=1, keepdims=True)          # (n_cells,1)
    # avoid division by zero – if a row became all zeros we keep the
    # original library size (scale = 1)
    scale_factor = np.divide(
        libsize_raw[:, None],
        sum_den,
        out=np.ones_like(sum_den),
        where=sum_den != 0,
    )
    denoised = denoised * scale_factor

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional shrinkage of tiny positive values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
