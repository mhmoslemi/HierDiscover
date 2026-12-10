# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
from scipy import sparse
import scprep
import graphtools
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    Transformation applied to each x>0:
        x → x² / (x + β)
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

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


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classical z‑score scaling (centering + division by standard deviation).

    Returns the scaled matrix, per‑gene scale and per‑gene centre.
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust scaling using median‑absolute‑deviation (MAD) after centering.

    Returns the scaled matrix, per‑gene scale (≈ σ) and per‑gene centre (median).
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    scale = mad * 1.4826            # Gaussian approximation
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).

    Parameters
    ----------
    data : np.ndarray or sparse matrix
        Data matrix to be diffused (cells × features).
    diff_op : sparse.spmatrix
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused data (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Cell‑wise blending weight α based on the fraction of zero entries
    (drop‑out rate) per cell.

    Returns a vector of length n_cells.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Gene‑wise blending weight α based on the fraction of zero entries
    (drop‑out rate) per gene.

    Returns a vector of length n_genes.
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)          # (n_genes,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    gene_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,  # Anscombe constant
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with **per‑cell and per‑gene dropout‑aware blending** and the
    reverse‑normalisation trick that satisfies the Poisson‑loss constraint.

    The pipeline (mirroring the reference “reverse‑normalisation” MAGIC) is:

    1️⃣  Anscombe VST (√(x+ε))
    2️⃣  Optional robust centering & scaling (median + MAD)
    3️⃣  Build a k‑NN graph (graphtools)
    4️⃣  Diffuse for ``t`` steps
    5️⃣  Inverse scaling/centering → back to VST space
    6️⃣  **Cell‑wise + gene‑wise dropout‑aware blending**
    7️⃣  Library‑size normalisation **in VST space**
    8️⃣  Inverse VST (square) & restore original library size
    9️⃣  Adaptive shrinkage of tiny positives (β‑shrinkage)

    The function returns a dense ``float64`` matrix of the same shape as ``X``
    containing the denoised (fractional) counts.

    Parameters are identical to the original implementation except for the
    additional ``gene_alpha`` flag controlling the per‑gene blending.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (sqrt(x + ε))
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene centering + robust scaling
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # No centering, only MAD scaling around zero
            X_centered = X_vst
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            X_centered = X_vst
            std = np.std(X_centered, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the scaled data (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose the data matrix to be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Perform diffusion for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo scaling & centering → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center   # (cells × genes)

    # --------------------------------------------------------------
    # 8️⃣  Cell‑wise and optional gene‑wise dropout‑aware blending
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr, base_alpha=alpha, max_alpha=max_alpha, min_alpha=min_alpha
        )  # (n_cells,)
        if gene_alpha:
            gene_alpha_vals = _gene_dropout_alpha(
                X_arr, base_alpha=alpha, max_alpha=max_alpha, min_alpha=min_alpha
            )  # (n_genes,)
            # Outer product gives per‑cell‑per‑gene blending weight
            blend_factor = cell_alpha[:, None] * gene_alpha_vals[None, :]
            blend_factor = np.clip(blend_factor, min_alpha, max_alpha)
            blended_vst = X_vst + blend_factor * (diffused_vst - X_vst)
            if verbose:
                print("[magic_denoise] cell‑ and gene‑wise adaptive blending applied")
        else:
            blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
            if verbose:
                print("[magic_denoise] cell‑wise adaptive blending applied")
    else:
        # Global scalar blending (original MAGIC behaviour)
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(cell_alpha))

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    # scprep.normalize.library_size_normalize rescales such that each row sums to 1.0
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sums = 1 (in sqrt‑space)

    # --------------------------------------------------------------
    # 🔟  Inverse VST + restore original library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                     # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and re‑scale to original library sizes
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # Remove tiny negatives that may arise from floating‑point error
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Determine β from the 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        beta = np.quantile(pos_vals, 0.05) if pos_vals.size else 0.0
        if verbose:
            print("[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Return the dense denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
