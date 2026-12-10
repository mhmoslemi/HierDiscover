# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser for scRNA‑seq
# --------------------------------------------------------------
#  Author:  OpenAI ChatGPT  (2026‑12‑10)
#  License:  MIT
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional, Sequence


# ------------------------------------------------------------------
# Helper utilities (all top‑level, no closures)
# ------------------------------------------------------------------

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
    Classic (mean, std) scaling.

    Returns
    -------
    scaled : np.ndarray
        Scaled data.
    scale : np.ndarray
        Per‑feature scale (std, with floor eps).
    centre : np.ndarray
        Per‑feature centre (mean).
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
    Robust scaling using median and MAD (≈ σ under Gaussian assumption).

    Returns
    -------
    scaled, scale, centre   (same meaning as in ``_scale_center_features_std``)
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Convert MAD to an estimate of σ
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α based on the fraction of zero entries.
    Cells with many drop‑outs receive a larger α (more smoothing).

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
        Per‑cell α values, clipped to [min_alpha, max_alpha].
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)   # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _select_variable_genes(
    X: np.ndarray,
    n_top: Optional[int] = None,
    top_frac: Optional[float] = None,
) -> np.ndarray:
    """
    Choose the most variable genes (by variance) for graph construction.

    Exactly one of ``n_top`` or ``top_frac`` should be supplied.
    If both are ``None`` all genes are returned.

    Returns
    -------
    np.ndarray of integer indices (shape = (n_selected,)).
    """
    n_genes = X.shape[1]
    if n_top is None and top_frac is None:
        return np.arange(n_genes, dtype=int)

    if n_top is None:
        # convert fraction to absolute number
        n_top = max(1, int(np.round(top_frac * n_genes)))
    n_top = int(min(n_top, n_genes))

    # variance on the VST (or other) space is a good proxy for informativeness
    gene_var = np.var(X, axis=0)
    # ``np.argpartition`` is O(n) and returns unsorted top indices
    idx = np.argpartition(gene_var, -n_top)[-n_top:]
    # For reproducibility we sort them (optional)
    idx = np.sort(idx)
    return idx


def _diffuse_sparse_operator(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (dense).
    diff_op : sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (produced by graphtools.Graph).
    n_iter : int
        Number of diffusion steps (``t``).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused matrix.
    """
    # The operator is sparse; dot product yields a dense result.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    n_vars: Optional[int] = 2000,
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,          # <0 ⇒ adaptive (5‑th percentile)
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,          # Anscombe constant
    preserve_gene_means: bool = True,
    max_mean_corr: float = 10.0,        # cap on gene‑wise correction factors
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a collection of practical refinements that improve MSE while
    respecting the Poisson‑loss constraint.

    The main pipeline (reverse‑normalisation MAGIC) is:

    1️⃣  Anscombe VST:   y = √(x + 3⁄8)
    2️⃣  Robust (MAD) centering & scaling.
    3️⃣  Select the most variable genes → build k‑NN graph on them.
    4️⃣  Exact diffusion on the *full* gene matrix using the graph‑derived
        row‑stochastic operator.
    5️⃣  Undo scaling → back to VST space.
    6️⃣  Cell‑wise dropout‑aware blending (original VST ↔ diffused VST).
    7️⃣  Optional per‑gene mean preservation (helps log‑normalised MSE).
    8️⃣  Library‑size normalisation **in VST space** (rows → sum = 1).
    9️⃣  Inverse VST (square) and restore original library size.
    🔟  Adaptive shrinkage of very small positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : passed to
        :class:`graphtools.Graph`.
    n_vars : int or None, default 2000
        Number of most variable genes used to build the graph.
        If ``None`` all genes are used.
    beta_shrink : float, default -1 (adaptive)
        Strength of the “tiny‑value” shrinkage.  If < 0 the 5‑th percentile
        of the positive output is used automatically.
    alpha : float, default 0.4
        Baseline blending weight (ignored when ``dropout_alpha=False``).
    dropout_alpha : bool, default True
        Whether to compute a per‑cell α from the dropout fraction.
    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.
    robust_scale : bool, default True
        Use MAD‑based scaling (more robust) instead of classical
        standard‑deviation scaling.
    center : bool, default True
        Subtract per‑gene centre (median by default) before scaling.
    vst_eps : float, default 3/8
        Additive constant for the Anscombe transform.
    preserve_gene_means : bool, default True
        Rescale genes after blending so that their column‑wise mean in VST
        space matches the original mean.  This removes systematic
        diffusion‑induced bias and usually lowers the MSE.
    max_mean_corr : float, default 10.0
        Upper bound for the per‑gene correction factor when
        ``preserve_gene_means=True``.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  Values are
        non‑negative and can be interpreted as denoised counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (no copy if already OK)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Anscombe VST (variance‑stabilising √ transform)
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣  Robust centering & scaling (median + MAD) – optional
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # No centering – just scale by MAD around zero
            mad = np.median(np.abs(X_vst), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            std = np.std(X_vst, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣  Choose a subset of genes for graph construction (most variable)
    # --------------------------------------------------------------
    if n_vars is None or n_vars >= n_genes:
        var_idx = np.arange(n_genes, dtype=int)
    else:
        var_idx = _select_variable_genes(X_vst, n_top=n_vars)
    if verbose:
        print(f"[magic_denoise] using {len(var_idx)} variable genes for graph")

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the selected genes
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled[:, var_idx],
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                  # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* scaled matrix (exact diffusion)
    # --------------------------------------------------------------
    if t > 0:
        if verbose:
            print(f"[magic_denoise] diffusion for t={t} steps (exact)")
        diffused_scaled = _diffuse_sparse_operator(X_scaled, diff_op, t)
    else:
        diffused_scaled = X_scaled.copy()

    # --------------------------------------------------------------
    # 6️⃣  Undo per‑gene scaling → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center   # (cells × genes)

    # --------------------------------------------------------------
    # 7️⃣  Per‑cell adaptive blending (original VST ↔ diffused VST)
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] dropout‑aware per‑cell α blending applied")
    else:
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print(f"[magic_denoise] scalar blending with α={cell_alpha:.3f}")

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise mean preservation (helps log‑MSE)
    # --------------------------------------------------------------
    if preserve_gene_means:
        orig_means = X_vst.mean(axis=0)               # shape (n_genes,)
        blended_means = blended_vst.mean(axis=0)
        # Avoid division by zero – only correct genes with a non‑zero denominator
        corr = np.ones_like(orig_means)
        mask = blended_means > 1e-12
        corr[mask] = orig_means[mask] / blended_means[mask]
        # Clamp extreme corrections that could amplify noise
        corr = np.clip(corr, 0.0, max_mean_corr)
        blended_vst = blended_vst * corr
        if verbose:
            print("[magic_denoise] gene‑wise mean preservation applied")

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    # ``rescale=1.0`` makes each row sum to exactly 1.0.
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sums = 1

    # --------------------------------------------------------------
    # 🔟  Inverse VST (square) and restore original library size per cell
    # --------------------------------------------------------------
    orig_libsize = X_arr.sum(axis=1)                     # (n_cells,)
    safe_libsize = np.where(orig_libsize == 0, 1.0, orig_libsize)

    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # Clip any spurious negatives caused by numerical noise.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Automatic β: 5‑th percentile of the positive output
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

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array with the same shape as the input
    # --------------------------------------------------------------
    return denoised
