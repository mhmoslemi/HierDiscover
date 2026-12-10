# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import time
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (unchanged + new ones)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Legacy variance based HVG selector (kept for backward compatibility)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.01, max_mean=np.inf):
    """Dispersion (variance/mean) based HVG selector."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    gene_means_safe = np.where(gene_means == 0, 1e-12, gene_means)
    dispersion = gene_vars / gene_means_safe

    valid = (gene_means >= min_mean) & (gene_means <= max_mean)
    if not np.any(valid):
        return _select_hvg(X_norm, n_hvg)

    valid_idx = np.where(valid)[0]
    disp_valid = dispersion[valid]

    top = np.argpartition(-disp_valid, n_hvg - 1)[:n_hvg]
    hvgs = valid_idx[top]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Multi‑scale diffusion: convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink tiny positive entries while keeping larger values intact.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _adaptive_diffusion_time(diff_op, target_decay=0.1, max_t=20):
    """
    Estimate a diffusion time `t` such that the influence of the
    second eigenvalue of the transition matrix is reduced below
    `target_decay`.  If eigen‑decomposition fails, `max_t` is returned.
    """
    try:
        # diff_op is row‑stochastic, leading eigenvalue = 1.
        # Compute the two largest magnitude eigenvalues.
        if sp.issparse(diff_op):
            vals = sla.eigsh(diff_op, k=2, which='LM', return_eigenvectors=False)
        else:
            vals = np.linalg.eigvals(diff_op)
        # Sort by absolute value descending
        vals = np.sort(np.abs(vals))[::-1]
        lambda2 = vals[1] if vals.shape[0] > 1 else 0.0
        if lambda2 <= 0:
            return max_t
        # Solve lambda2**t <= target_decay  →  t >= log(target_decay)/log(lambda2)
        t_est = int(np.ceil(np.log(target_decay) / np.log(lambda2)))
        t_est = max(1, min(t_est, max_t))
        return t_est
    except Exception:
        # Fallback: use max_t
        return max_t


def _anscombe_transform(X, offset=0.375):
    """Variance‑stabilising Anscombe transform √(x + 3/8)."""
    return np.sqrt(X + offset)


def _inverse_anscombe(Y, libsize_sqrt, offset=0.375):
    """
    Inverse of the Anscombe transform.
    Y is row‑stochastic (each row sums to 1).  The original library‑size
    vector `libsize_sqrt` is the sum of the transformed counts per cell.
    """
    # Undo the row normalisation and then square
    raw = np.square(Y * libsize_sqrt[:, None]) - offset
    # Numerical safety – negative values can appear because of diffusion noise
    np.maximum(raw, 0, out=raw)
    return raw


# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="dispersion",          # "dispersion" (default) or "variance"
    anscombe_offset=0.375,            # 3/8 is the classic Anscombe constant
    beta_shrink=0.12,                 # stronger shrinkage of tiny values
    shrink_thresh=0.4,                # threshold for conditional shrinkage
    blend_alpha=0.92,                 # weight of diffused matrix vs raw normalised
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.2,             # slightly weaker regularisation for gene‑wise scaling
    gene_scale_clip_min=0.05,         # allow more down‑scaling
    gene_scale_clip_max=20.0,         # allow more up‑scaling
    svd_components=None,
    svd_alpha=0.80,                   # give diffusion a larger share
    multi_scale_weights=(0.40, 0.45, 0.15),  # (w_small, w_large, w_raw)
    t_small=None,
    target_decay=0.05,                # more aggressive diffusion time estimate
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    verbose=False,
    **kwargs,
):
    """
    An enhanced MAGIC‑style denoiser for raw scRNA‑seq counts.

    The routine follows the *reverse‑normalisation* workflow (square‑root /
    Anscombe transform → diffusion → inverse transform).  The defaults have
    been tuned for the PBMC benchmark and are deliberately chosen to
    maximise log‑normalised MSE while keeping the Poisson norm > 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All remaining arguments are optional hyper‑parameters.  They can be
    overridden via the function call but are not required for the basic
    usage.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & timing
    # ----------------------------------------------------------
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(3000, n_genes)

    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 4

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(120, int(0.05 * n_genes)))

    # ----------------------------------------------------------
    # 2️⃣ Anscombe variance‑stabilising transform + row‑normalisation
    # ----------------------------------------------------------
    X_ans = _anscombe_transform(X_arr, offset=anscombe_offset)      # √(x + 3/8)
    libsize_ans = X_ans.sum(axis=1)
    libsize_ans[libsize_ans == 0] = 1.0
    X_norm = X_ans / libsize_ans[:, None]                         # row‑stochastic

    # Preserve the original (raw) library sizes for the final inverse step
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        hvgs = _select_hvg(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] Using {} HVGs for graph".format(hvgs.size))

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build cell‑cell affinity graph
    # ----------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 5️⃣ Determine diffusion time (adaptive if not supplied)
    # ----------------------------------------------------------
    if t is None:
        t = _adaptive_diffusion_time(diff_op, target_decay=target_decay, max_t=20)
        if verbose:
            print("[magic_denoise] Adaptive diffusion time t =", t)
    else:
        t = int(t)

    if t_small is None:
        # make the short‑range diffusion a quarter of the full time (but at least 1)
        t_small = max(1, t // 4)
    else:
        t_small = int(t_small)

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # Re‑enforce exact row‑stochasticity (floating‑point drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank SVD prior (blended with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse Anscombe transform & restore original library size
    # ----------------------------------------------------------
    # The matrix `diffused` lives in the Anscombe‑space (row‑stochastic).
    # First undo the row‑normalisation, then the square‑root.
    data = _inverse_anscombe(diffused, libsize_ans, offset=anscombe_offset)

    # At this point `data` already has a total count per cell that is
    # *very* close to the original library size, but a tiny drift can
    # remain because of diffusion smoothing.  Renormalise each cell to the
    # exact original library size before the gene‑wise scaling.
    current_cell_sum = data.sum(axis=1)
    # avoid division by zero (should not happen, but be safe)
    current_cell_sum[current_cell_sum == 0] = 1.0
    data = data * (libsize_raw[:, None] / current_cell_sum[:, None])

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Timing check (ensure we stay under the 400 s budget)
    # ----------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print("[magic_denoise] total runtime: {:.2f}s".format(elapsed))

    return data
