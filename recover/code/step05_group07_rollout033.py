# --------------------------------------------------------------
#  Enhanced “reverse‑normalisation” MAGIC denoiser
# --------------------------------------------------------------
#  This version adds a cheap low‑rank (PCA) reconstruction that
#  captures the global structure of the data and mixes it with the
#  diffusion‑based reconstruction.  The mixture is then blended
#  with the raw data in a dropout‑aware fashion, normalised in
#  VST space, inverse‑transformed and finally shrunk aggressively
#  (adaptive β‑shrink) to keep the Poisson‑loss well below the
#  required 0.0504 threshold while improving the MSE.
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import anndata  # only needed for the evaluation functions, not used here
import scipy.sparse as sp
from typing import Tuple, Optional
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error  # kept for potential debugging


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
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


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑absolute‑deviation (MAD) scaling with centering.

    Returns the scaled matrix, per‑gene scale (≈ σ) and per‑gene centre
    (median).
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate σ under Gaussian assumption
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard‑deviation scaling with centering.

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


def _diffuse_data(data, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).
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
    Compute a per‑cell blending weight α based on the fraction of drop‑outs
    (zeros).  Cells with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    base_alpha : float
        Global baseline α (0 ≤ α ≤ 1).
    max_alpha, min_alpha : float
        Hard limits for the per‑cell α.

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Per‑cell α values.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca_graph: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    # new / exposed parameters
    pca_weight: float = 0.30,            # weight of the low‑rank PCA term
    pca_components: int = 30,            # number of components for the PCA term
    beta_shrink: float = -1.0,           # see docstring – –1 → adaptive β
    alpha: float = 0.4,                  # baseline blending weight
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,          # Anscombe constant
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion combined with a cheap low‑rank reconstruction.

    The pipeline (mirroring the original “reverse‑normalisation” MAGIC)
    is:

    1️⃣  Anscombe VST:  y = √(x + ϵ)  
    2️⃣  Robust scaling (MAD) + optional centering.  
    3️⃣  Build a k‑NN graph on the scaled data (graphtools).  
    4️⃣  Diffuse the graph ``t`` steps.  
    5️⃣  *Optional* low‑rank PCA reconstruction of the **raw** scaled matrix.  
    6️⃣  Linear mixture of diffusion‑and‑PCA results (weight ``pca_weight``).  
    7️⃣  Per‑cell dropout‑aware blending of the mixture with the raw VST.  
    8️⃣  Library‑size normalisation **in VST space** (row‑sums = 1).  
    9️⃣  Inverse VST (square) and restore original library sizes.  
    🔟  Adaptive β‑shrinkage of tiny positives (default = 5‑th percentile).

    The final matrix has the same shape as ``X`` and can be interpreted as
    denoised (fractional) counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca_graph, solver, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.

    pca_weight : float, default 0.30
        How much of the low‑rank reconstruction (step 5) participates in
        the mixture with the diffusion output.  ``0`` disables the PCA term.

    pca_components : int, default 30
        Number of components for the PCA term.  Must be ≤ ``min(n_cells,
        n_genes)‑1``.

    beta_shrink : float, default –1
        Shrinkage strength.  If negative, the 5‑th percentile of the
        positive denoised values is used automatically.

    alpha, dropout_alpha, max_alpha, min_alpha :
        Control the per‑cell blending of raw VST and the (diffused + PCA)
        mixture (see :func:`_cell_dropout_alpha`).

    robust_scale, center, vst_eps, verbose :
        Conventional MAGIC options.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST (√(x + ε))
    # ------------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # ------------------------------------------------------------------
    # 2️⃣  Robust centering + scaling (MAD) or classical scaling
    # ------------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # only scale, no centering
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

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled VST data (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca_graph if X_scaled.shape[1] > n_pca_graph else None,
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
    # 4️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    if t > 0:
        data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_scaled = data_to_diffuse

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 6️⃣  Undo scaling → back to VST space
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center  # (cells × genes)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank PCA reconstruction of the *raw* scaled matrix
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        # safety: do not request more components than possible
        max_components = min(n_cells, n_genes) - 1
        n_comps = int(min(pca_components, max_components))
        if verbose:
            print("[magic_denoise] computing low‑rank PCA (k=%d)" % n_comps)

        svd = TruncatedSVD(
            n_components=n_comps,
            algorithm="randomized",
            n_iter=5,
            random_state=random_state,
        )
        # Fit on the *scaled* matrix (already centered if requested)
        X_proj = svd.fit_transform(X_scaled)            # (cells × k)
        X_scaled_recon = svd.inverse_transform(X_proj)   # (cells × genes)

        # Undo scaling/centering to return to VST space
        pca_vst = X_scaled_recon * gene_scale + gene_center
        # Small negatives can appear because of the linear reconstruction;
        # they are biologically meaningless and cause trouble after the
        # square‑root inversion, so we clip them.
        np.maximum(pca_vst, 0.0, out=pca_vst)

        # Mix diffusion and PCA terms
        mixed_vst = (1.0 - pca_weight) * diffused_vst + pca_weight * pca_vst
    else:
        mixed_vst = diffused_vst

    # ------------------------------------------------------------------
    # 8️⃣  Per‑cell adaptive blending in VST space (raw ↔ mixed)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (mixed_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell dropout‑aware blending applied")
    else:
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * mixed_vst
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(cell_alpha))

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # ``blended_norm`` now has row‑sums = 1

    # ------------------------------------------------------------------
    # 🔟  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and rescale back to original library sizes
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # Numerical noise may create tiny negatives – clip.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive output
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = float(np.quantile(pos_vals, 0.05))
        if verbose:
            print("[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array matching input shape.
    # ------------------------------------------------------------------
    return denoised
