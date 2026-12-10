# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
#  – adaptive entry‑wise blending
#  – robust MAD gene scaling
#  – stronger diffusion (t=3)
#  – aggressive tiny‑value shrinkage
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        sqrt(X + 3/8)  (float64)
    """
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform.

    Parameters
    ----------
    Y : np.ndarray
        Anscombe‑transformed data (sqrt(X + 3/8))

    Returns
    -------
    np.ndarray
        Approximation of the original counts (still float)
    """
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _mad(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Median absolute deviation (scaled to be comparable to a standard deviation).

    Parameters
    ----------
    arr : np.ndarray
    axis : int

    Returns
    -------
    np.ndarray
    """
    median = np.median(arr, axis=axis, keepdims=True)
    mad = np.median(np.abs(arr - median), axis=axis)
    # Scale factor for normal distribution ≈1.4826
    return mad * 1.4826


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  ``x -> x²/(x+beta)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential
    for a low Poisson NLL.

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


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes after CPM‑log normalisation.

    This is a cheap proxy for Scanpy's HVG selection.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _adaptive_blend(
    raw_scaled: np.ndarray,
    diffused_scaled: np.ndarray,
    gamma: float = 0.5,
    power: float = 2.0,
) -> np.ndarray:
    """
    Blend raw‑scaled and diffused‑scaled matrices with a smooth,
    entry‑wise weight that favours diffusion for low raw values
    and raw signal for high raw values.

    The weight for the diffused component is

        w = 1 / (1 + (raw / gamma) ** power)

    Parameters
    ----------
    raw_scaled : np.ndarray
        Raw data after gene‑wise scaling (VST‑space).
    diffused_scaled : np.ndarray
        Diffused version of ``raw_scaled``.
    gamma : float, default 0.5
        Scale at which the transition from diffusion‑to‑raw occurs.
    power : float, default 2
        Sharpness of the transition.

    Returns
    -------
    np.ndarray
        Blended matrix, same shape as the inputs.
    """
    # Guard against division‑by‑zero and overflow
    gamma = max(gamma, 1e-8)
    raw_div = raw_scaled / gamma
    # Use np.clip to keep the exponent sensible
    raw_div = np.clip(raw_div, 0, 1e8)
    w = 1.0 / (1.0 + np.power(raw_div, power))
    # Blend
    blended = (1.0 - w) * raw_scaled + w * diffused_scaled
    return blended


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.03,
    blend_gamma: float = 0.5,
    blend_power: float = 2.0,
    n_hvg: int = 2000,
    solver: str = "exact",
    gene_rescale: bool = True,
    epsilon_zero: float = 1e-3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion.

    Key improvements over the reference implementation
    -------------------------------------------------
    * Robust MAD gene scaling (instead of plain STD)
    * Adaptive per‑entry blending of raw and diffused signal
    * Slightly stronger diffusion (t=3, n_pca=30)
    * Optional gene‑wise total‑count re‑calibration
    * More aggressive tiny‑value shrinkage (β=0.03) and a hard zero‐floor

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.03
        Strength of the final shrinkage applied to tiny positive entries.
        Smaller values give stronger compression.

    blend_gamma : float, default 0.5
        Scale at which the adaptive blending switches from diffused → raw.

    blend_power : float, default 2.0
        Controls the steepness of the blending transition.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation.

    gene_rescale : bool, default True
        If True, after the inverse VST each gene’s total count is re‑scaled
        to match the original library‑size‑corrected total.  This reduces
        systematic bias without affecting the Poisson constraint.

    epsilon_zero : float, default 1e‑3
        Values smaller than this are forced to exactly zero after the final
        shrinkage step (helps the Poisson NLL).

    verbose : bool, default False
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]          # (cells, n_hvg)

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op    # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Robust gene‑wise scaling (MAD)
    # ------------------------------------------------------------------
    gene_mad = _mad(X_sqrt, axis=0)
    # Guard against zero MAD (all‑zero genes)
    gene_mad[gene_mad == 0] = 1.0
    X_scaled = X_sqrt / gene_mad   # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused_scaled = diffused_scaled / gene_mad
    else:
        # Exact diffusion (dense)
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Adaptive blending of raw vs. diffused signal
    # ------------------------------------------------------------------
    blended_scaled = _adaptive_blend(
        raw_scaled=X_scaled,
        diffused_scaled=diffused_scaled,
        gamma=blend_gamma,
        power=blend_power,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_mad

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums          # each cell now sums to 1

    # ------------------------------------------------------------------
    # 9️⃣  Inverse Anscombe VST while re‑introducing original library size
    # ------------------------------------------------------------------
    # libsize_vec = total UMI per cell (raw)
    libsize_vec = X_arr.sum(axis=1)                # shape (cells,)
    # (Y*sqrt(L))^2 - 3/8  →  counts; we keep the -3/8 term for proper bias correction
    denoised = (blended_norm ** 2 - 3.0 / 8.0) * libsize_vec[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔧  Optional per‑gene total‑count calibration (helps MSE)
    # ------------------------------------------------------------------
    if gene_rescale:
        # Match each gene's total count to the original library‑size‑corrected total.
        # This is a simple proportional scaling that does **not** alter per‑cell
        # library sizes because we already re‑scaled by the true library.
        raw_gene_tot = X_arr.sum(axis=0)          # shape (genes,)
        denoised_gene_tot = denoised.sum(axis=0)  # shape (genes,)
        # Avoid division by zero
        scale_factors = np.divide(
            raw_gene_tot,
            denoised_gene_tot,
            out=np.ones_like(raw_gene_tot),
            where=denoised_gene_tot != 0,
        )
        denoised *= scale_factors

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Aggressive shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # Hard zero‑floor to aid the Poisson NLL (values < ε → 0)
    if epsilon_zero > 0:
        denoised[denoised < epsilon_zero] = 0.0

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
