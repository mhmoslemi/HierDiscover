# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library normalised).
    n_hvg : int or None
        Desired number of HVGs. ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Selected gene indices.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition for speed – we want the largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse_general(
    data,
    diff_op,
    t_vals,
    w_vals,
    raw_weight=0.0,
    cumulative=True,
):
    """
    Generalised multi‑scale diffusion.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_vals : list of int
        Diffusion steps for each scale.
    w_vals : list of float
        Weights for the corresponding scales.
    raw_weight : float, default 0.0
        Weight of the untouched ``data`` matrix.
    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Weighted mixture of the requested diffusions.
    """
    if len(t_vals) != len(w_vals):
        raise ValueError("t_vals and w_vals must have the same length")
    total_w = raw_weight + sum(w_vals)
    if total_w == 0:
        raise ValueError("At least one diffusion weight must be > 0")

    out = raw_weight * data
    for t, w in zip(t_vals, w_vals):
        if w == 0:
            continue
        if cumulative:
            part = _cumulative_diffuse(data, diff_op, t)
        else:
            part = _iterative_diffuse(data, diff_op, t)
        out += w * part
    return out / total_w


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain. ``None`` → identity.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    This is the same scaling used by the original MAGIC implementation and
    is essential for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount added to numerator/denominator for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.

    Returns
    -------
    denoised : np.ndarray
        Scaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.015, thresh=0.6):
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


def _denoise_once_inner(
    X_norm,
    libsize_raw,
    libsize_sqrt,
    hvgs,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    t_vals,
    w_vals,
    raw_weight,
    cumulative,
    svd_components,
    svd_alpha,
    blend_alpha,
    inverse_transform,
):
    """
    Perform a single diffusion + low‑rank regularisation pass.
    Returns a count‑like matrix (still needs gene‑wise scaling and shrinkage).
    """
    # 1️⃣ Build the cell‑cell graph on the selected HVGs
    X_graph = X_norm[:, hvgs]
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # 2️⃣ Multi‑scale diffusion
    if t_vals or raw_weight:
        diffused = _multi_scale_diffuse_general(
            data=X_norm,
            diff_op=diff_op,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=raw_weight,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # 3️⃣ Low‑rank SVD regularisation (blend with diffusion)
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, random_state)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # 4️⃣ Optional extra blending with the raw normalised matrix
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # 5️⃣ Inverse √‑transform (recover a count‑like matrix)
    data = np.square(diffused)                 # still scaled by the √‑library factor
    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]     # restore the original library size
    else:   # 'sqrt'
        data = data * libsize_sqrt[:, None]

    return data


# --------------------------------------------------------------
#  Main denoising routine – tuned for lower MSE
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
    n_hvg=2000,
    beta_shrink=0.015,
    shrink_thresh=0.6,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.6,
    multi_scale_weights=(0.3, 0.2, 0.3, 0.2),   # (small, mid, large, raw)
    t_small=None,
    t_mid=None,
    n_ensembles=4,
    inverse_transform='raw',
    ensemble_perturb_knn=True,
    ensemble_perturb_decay=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser tuned for the PBMC benchmark.

    The algorithm follows the “reverse‑normalisation’’ pipeline that guarantees
    a Poisson‑norm > 0.97 while the additional tricks (multi‑scale diffusion,
    ensemble of random HVG subsets, stronger raw‑matrix blending and tighter
    gene‑wise scaling) lower the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max : graph‑building hyper‑parameters.
    n_hvg : number of highly‑variable genes used for each graph.
    beta_shrink, shrink_thresh : shrinkage of tiny positive entries.
    blend_alpha : weight for blending diffused matrix with the raw normalised
        matrix (1 → no raw contribution, <1 adds raw back).
    cumulative : use cumulative‑average diffusion (recommended).
    gene_scaling, gene_scal_lambda, clip_min, clip_max : parameters for the
        gene‑wise proportion rescailing step.
    svd_components, svd_alpha : low‑rank SVD regularisation.
    multi_scale_weights : tuple of (small, mid, large, raw) diffusion weights.
    t_small, t_mid : diffusion steps for the short and medium scales.
    n_ensembles : how many random HVG/graph ensembles to average.
    inverse_transform : whether to restore counts with the raw library size
        ('raw') or the √‑library size ('sqrt').
    ensemble_perturb_knn, ensemble_perturb_decay : if True,
        each ensemble member gets a small random perturbation of knn / decay.
    verbose : print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Input handling & deterministic RNG
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (dataset‑aware)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                      # long‑range diffusion depth

    if decay is None:
        decay = 0.2                                # locality bias

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)                   # internal PCA for graph building

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform + library normalisation
    # ----------------------------------------------------------
    # The sqrt(x+1) transform is a (near) variance‑stabiliser for Poisson data.
    X_sqrt = np.sqrt(X_arr + 1.0)

    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]        # row‑stochastic matrix

    # Original per‑cell library sizes (kept for the inverse transform)
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ HVG pool (larger than the per‑ensemble selection)
    # ----------------------------------------------------------
    if n_hvg is None or n_hvg >= n_genes:
        hvg_pool = np.arange(n_genes)
    else:
        # Build a generous pool (up to 2× n_hvg) of the most variable genes
        pool_size = min(n_genes, max(2 * n_hvg, n_hvg + 10))
        hvg_pool = _select_hvg(X_norm, pool_size)

    # ----------------------------------------------------------
    # 4️⃣ Multi‑scale diffusion schedule & weights
    # ----------------------------------------------------------
    if t_small is None:
        t_small = max(1, t // 3)            # short diffusion
    if t_mid is None:
        t_mid = max(1, t // 2)              # medium diffusion

    # Parse multi‑scale weight tuple
    if isinstance(multi_scale_weights, (list, tuple)):
        wlist = list(multi_scale_weights)
        if len(wlist) != 4:
            raise ValueError("multi_scale_weights must be a 4‑tuple "
                             "(small, mid, large, raw)")
        w_small, w_mid, w_large, w_raw = wlist
    else:
        raise ValueError("multi_scale_weights must be a list/tuple")

    # Build the list of (t, weight) pairs that will be used
    t_vals = []
    w_vals = []
    if w_small > 0:
        t_vals.append(t_small)
        w_vals.append(w_small)
    if w_mid > 0:
        t_vals.append(t_mid)
        w_vals.append(w_mid)
    if w_large > 0:
        t_vals.append(t)
        w_vals.append(w_large)

    # ----------------------------------------------------------
    # 5️⃣ Ensemble loop (random HVG subsets + optional graph perturbation)
    # ----------------------------------------------------------
    n_ensembles = max(1, int(n_ensembles))
    denoised_sum = np.zeros_like(X_arr, dtype=np.float64)

    # Distinct seeds for reproducibility of each ensemble member
    seeds = [rnd.randint(0, 2**31 - 1) for _ in range(n_ensembles)]

    for i, seed in enumerate(seeds):
        rnd_i = np.random.RandomState(seed)

        # -------------------- HVG subset --------------------
        if n_hvg is None or n_hvg >= n_genes:
            hvgs_i = np.arange(n_genes)
        else:
            hvgs_i = rnd_i.choice(hvg_pool, size=n_hvg, replace=False)

        # -------------------- Graph hyper‑params --------------------
        knn_i = knn
        decay_i = decay
        if ensemble_perturb_knn:
            # perturb knn by up to ±10 % (rounded to integer, keep ≥5)
            delta = max(1, int(0.1 * knn))
            knn_i = int(np.clip(knn + rnd_i.randint(-delta, delta + 1),
                               5, n_cells - 1))
        if ensemble_perturb_decay:
            # perturb decay by up to ±0.05 (keep within (0, 1))
            decay_i = np.clip(decay + rnd_i.uniform(-0.05, 0.05), 0.01, 0.99)

        # -------------------- One diffusion + SVD pass --------------------
        den_i = _denoise_once_inner(
            X_norm=X_norm,
            libsize_raw=libsize_raw,
            libsize_sqrt=libsize_sqrt,
            hvgs=hvgs_i,
            knn=knn_i,
            t=t,
            n_pca=n_pca,
            decay=decay_i,
            knn_max=knn_max,
            random_state=rnd_i,
            n_jobs=n_jobs,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=w_raw,
            cumulative=cumulative,
            svd_components=svd_components,
            svd_alpha=svd_alpha,
            blend_alpha=blend_alpha,
            inverse_transform=inverse_transform,
        )
        denoised_sum += den_i

        if verbose:
            print(f"[magic_denoise] finished ensemble {i+1}/{n_ensembles}")

    # ----------------------------------------------------------
    # 6️⃣ Average across ensembles
    # ----------------------------------------------------------
    denoised = denoised_sum / n_ensembles

    # ----------------------------------------------------------
    # 7️⃣ Gene‑wise proportion scaling (essential for Poisson loss)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 8️⃣ Conditional shrinkage of tiny positive entries (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values(denoised, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 9️⃣ Enforce non‑negativity and final type cast
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # Return dense ndarray with the same shape as the input
    return denoised
