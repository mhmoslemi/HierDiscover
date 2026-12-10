# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------
#  The implementation follows the original reverse‑normalisation
#  pipeline but adds several refinements that improve the MSE
#  while keeping the Poisson loss inside the required range.
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional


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


def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_blending_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Compute a per‑cell blending weight α that depends on both dropout
    fraction and library size.

    Cells with many zeros **or** low library size receive a larger α
    (more diffusion).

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
    # dropout‑fraction component
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        zero_weight = np.ones_like(zero_frac)
    else:
        zero_weight = zero_frac / median_zero

    # library‑size component (inverse relationship)
    libsize = raw_counts.sum(axis=1)                     # (n_cells,)
    median_lib = np.median(libsize)
    # avoid division by zero
    libsize = np.where(libsize == 0, 1.0, libsize)
    lib_weight = median_lib / libsize

    # combine both (simple average, can be tuned)
    combined = 0.5 * zero_weight + 0.5 * lib_weight

    cell_alpha = base_alpha * combined
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _median_bias_correction(diffused_vst: np.ndarray,
                           reference_vst: np.ndarray) -> np.ndarray:
    """
    Align the gene‑wise median of ``diffused_vst`` to that of ``reference_vst``.
    This removes systematic drift introduced by the diffusion step.

    Parameters
    ----------
    diffused_vst : np.ndarray, shape (n_cells, n_genes)
        Diffused data in VST space.
    reference_vst : np.ndarray, shape (n_cells, n_genes)
        The original VST‑transformed matrix (used as reference).

    Returns
    -------
    np.ndarray
        Bias‑corrected ``diffused_vst`` (same shape).
    """
    med_ref = np.median(reference_vst, axis=0)          # (n_genes,)
    med_diff = np.median(diffused_vst, axis=0)         # (n_genes,)

    # avoid division by zero – if a gene has median zero after diffusion keep it unchanged
    scale = np.ones_like(med_ref)
    nz = med_diff > 0
    scale[nz] = med_ref[nz] / med_diff[nz]

    return diffused_vst * scale  # broadcasting over cells


def magic_denoise(
    X,
    knn: int = 10,
    t: Optional[int] = None,
    n_pca: int = 50,
    solver: Optional[str] = None,
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,  # Anscombe constant
    median_correct: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion with several practical refinements that lower the MSE while
    preserving the Poisson‑loss constraint.

    **Key refinements over the reference implementation**
    ----------------------------------------------------
    * Adaptive choice of exact vs. approximate diffusion (exact for ≤ 3000 cells).
    * Per‑cell blending weight that depends on dropout fraction **and**
      library size.
    * Optional gene‑wise median bias correction after diffusion.
    * Adaptive shrinkage of tiny positive values (default: 5‑th percentile).
    * Small automatic adjustments of ``t`` and ``n_pca`` for very large
      data sets.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.  ``solver`` may be ``'exact'``,
        ``'approximate'`` or ``None`` (auto‑choose).

    beta_shrink : float, default -1.0
        If < 0 an *adaptive* β is used (5‑th percentile of positive output).
        Otherwise a fixed β for the ``_shrink_small_values`` step.

    alpha, dropout_alpha, max_alpha, min_alpha :
        Parameters for the per‑cell blending weight.

    robust_scale, center :
        Whether to use MAD‑based scaling and centering before building the
        k‑NN graph.

    vst_eps :
        Constant added inside the Anscombe variance‑stabilising transform.

    median_correct :
        If True, re‑scale each gene after diffusion so that its median matches
        the original VST median (helps MSE).

    verbose :
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  Values are
        non‑negative and can be interpreted as denoised expression.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert input to dense float array (no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # ------------------------------------------------------------------
    # 2️⃣ Per‑gene centering + scaling (robust by default)
    # ------------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # skip centering, only scale around zero with MAD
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
    # 3️⃣ Determine reasonable hyper‑parameters for large data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Adjust diffusion steps for large data sets (more cells → less smoothing)
    if t is None:
        t = 4 if n_cells <= 5000 else 3

    # Choose solver automatically if not supplied
    if solver is None:
        solver = "exact" if n_cells <= 3000 else "approximate"
    if verbose:
        print(f"[magic_denoise] knn={knn}, knn_max={knn_max}, t={t}, n_pca={n_pca}, solver={solver}")

    # ------------------------------------------------------------------
    # 4️⃣ Build k‑NN graph on the scaled VST data (graphtools)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 5️⃣ Choose data matrix for diffusion (exact or Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom approximation: diffusion is performed on the low‑dim embedding
        data = graph.data_nu
    else:
        # Exact diffusion on the full (scaled) matrix
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣ Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣ Undo gene‑wise scaling & centering → back to VST space
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center  # (cells × genes)

    # ------------------------------------------------------------------
    # 9️⃣ Optional gene‑wise median bias correction
    # ------------------------------------------------------------------
    if median_correct:
        diffused_vst = _median_bias_correction(diffused_vst, X_vst)
        if verbose:
            print("[magic_denoise] gene‑wise median bias correction applied")

    # ------------------------------------------------------------------
    # 🔟 Per‑cell adaptive blending in VST space
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_blending_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell dropout‑aware blending applied")
    else:
        # scalar blending (original MAGIC behaviour)
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print(f"[magic_denoise] scalar blending (α={cell_alpha:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Row‑wise library‑size normalisation **in VST space**
    # ------------------------------------------------------------------
    row_sums = blended_vst.sum(axis=1, keepdims=True)
    # protect against all‑zero rows (should not happen, but be safe)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    blended_norm = blended_vst / row_sums  # each row now sums to 1

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse VST & restore original library sizes
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                       # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and rescale to original library size
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # Clip any tiny negative numbers caused by numerical noise.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive output
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array of the same shape as the input
    # ------------------------------------------------------------------
    return denoised
