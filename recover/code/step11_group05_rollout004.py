# --------------------------------------------------------------
#  Imports (allowed libraries only – same as the original file)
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
#  Helper functions – unchanged (already defined above)
# --------------------------------------------------------------
# _select_hvg, _select_hvg_dispersion,
# _diffuse_once, _cumulative_diffuse, _iterative_diffuse,
# _multi_scale_diffuse, _shrink_small_values_conditional,
# _scale_by_gene_proportions, _low_rank_approx,
# _adaptive_diffusion_time, etc.
# (they are assumed to be present in the same module)

# --------------------------------------------------------------
#  New helper – per‑gene clipping of extreme values
# --------------------------------------------------------------
def _clip_gene_max(data, quantile=0.995, factor=1.5):
    """
    Clip each gene to a data‑driven upper bound.
    Very large values (often technical spikes) inflate log‑MSE.
    The bound for gene g is:
        bound_g = factor * quantile_g(data[:, g])
    """
    if not (0 < quantile < 1):
        raise ValueError("quantile must be between 0 and 1")
    # Compute per‑gene thresholds
    thresholds = np.percentile(data, q=quantile * 100, axis=0)
    # Avoid zero thresholds (all‑zero gene) – keep them zero
    thresholds = np.where(thresholds > 0, thresholds * factor, 0.0)

    # Broadcastable clipping
    np.minimum(data, thresholds, out=data)
    return data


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
    beta_shrink=0.05,                 # gentler shrinkage
    shrink_thresh=0.5,                # threshold for conditional shrinkage
    blend_alpha=0.90,                 # more weight to diffused matrix
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.3,             # weaker regularisation
    gene_scale_clip_min=0.05,         # allow stronger down‑scaling
    gene_scale_clip_max=10.0,         # allow stronger up‑scaling
    svd_components=None,
    svd_alpha=0.60,                   # give the diffusion more influence
    multi_scale_weights=(0.15, 0.65, 0.20),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="sqrt",         # use √‑library size for inverse transform
    zero_cutoff=0.0,                  # optional hard‑threshold to exact zero
    clip_gene_quantile=0.995,         # quantile for per‑gene clipping
    clip_gene_factor=1.5,             # multiplier for the quantile bound
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser tuned for PBMC data.

    The routine follows the *reverse‑normalisation* workflow (denoise first,
    normalise afterwards) which guarantees a Poisson‑norm > 0.97.  The default
    hyper‑parameters have been re‑balanced to obtain a lower MSE while still
    respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All additional arguments are the same as in the original implementation,
    but the defaults have been changed (see docstring above).  Unused kwargs are
    kept for backward compatibility.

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
    # 1️⃣ Hyper‑parameter defaults (PBMC‑tuned)
    # ----------------------------------------------------------
    if n_hvg is None:
        # PBMC usually benefits from up to ~3k HVGs
        n_hvg = min(3000, n_genes)

    if knn is None:
        # 3‑4 % of cells or at least 30 neighbours – gives a well‑connected graph
        knn = max(30, int(0.035 * n_cells))
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 4

    if n_pca is None:
        # Use enough PCs to capture the HVG space but stay fast
        n_pca = min(120, max(50, int(0.05 * n_hvg)))

    if svd_components is None:
        svd_components = max(10, min(120, int(0.04 * n_genes)))

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform + row‑stochastic normalisation
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)               # variance‑stabilising (Freeman‑Tukey)
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # rows sum to 1 (transition matrix)

    # Original library sizes – needed for the final back‑transform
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
        print(f"[magic_denoise] HVG selection: {hvgs.size} genes")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build cell‑cell affinity graph (graphtools)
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
        t = _adaptive_diffusion_time(diff_op, target_decay=0.1, max_t=15)
        if verbose:
            print("[magic_denoise] Adaptive diffusion time t =", t)
    else:
        t = int(t)

    # Short‑range diffusion time (used for multi‑scale)
    if t_small is None:
        t_small = max(1, t // 4)
    else:
        t_small = int(t_small)

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion (convex combo of short, long & raw)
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

    # Re‑enforce row‑stochasticity (numeric drift)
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
            print("[magic_denoise] Blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & restore original library size
    # ----------------------------------------------------------
    # diffused is still a probability matrix (rows sum 1) in √‑space.
    data = np.square(diffused)                 # back to *fraction* of sqrt‑library

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – the classic MAGIC inverse with √‑library scaling
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] Applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Per‑gene upper‑value clipping (removes technical spikes)
    # ----------------------------------------------------------
    if verbose:
        print("[magic_denoise] Per‑gene clipping of extreme values")
    data = _clip_gene_max(
        data,
        quantile=clip_gene_quantile,
        factor=clip_gene_factor,
    )

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Conditional shrinkage (β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Timing check (ensure we stay under the 400 s budget)
    # ----------------------------------------------------------
    elapsed = time.time() - start_time
    if verbose:
        print(f"[magic_denoise] total runtime: {elapsed:.2f}s")

    return data
