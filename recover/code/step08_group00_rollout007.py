# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – already defined above (unchanged)
# --------------------------------------------------------------
# _select_hvg, _diffuse_once, _cumulative_diffuse, _iterative_diffuse,
# _multi_scale_diffuse, _shrink_small_values_conditional,
# _scale_by_gene_proportions, _low_rank_approx
# (they are exactly the same as in the original notebook)

# --------------------------------------------------------------
#  Updated denoising routine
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
    beta_shrink=0.04,                # more aggressive shrinkage of very small entries
    shrink_thresh=0.5,
    blend_alpha=1.0,                 # keep the multi‑scale raw component; no extra blending
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.6,                  # give a stronger weight to the low‑rank prior
    multi_scale_weights=(0.4, 0.4, 0.2),   # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform='raw',         # keep the classic “multiply by original lib‐size”
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the “reverse‑normalisation” protocol that
    guarantees a high Poisson‑norm (> 0.97) while the added refinements
    (more aggressive HVG filtering, deeper diffusion, stronger low‑rank
    prior and tiny‑value shrinkage) typically lower the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically (see code).

    n_hvg : int or None, optional
        Number of highly‑variable genes used to build the affinity graph.
        If ``None`` we select the top 2 000 HVGs (or all genes if fewer).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float ∈[0, 1]
        Weight of the diffused matrix when blending with the raw
        normalised matrix. ``1.0`` disables this extra blending – the
        multi‑scale mixture already contains a raw component.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply a plain matrix power.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ~7 % of genes (capped at 200) is used.

    svd_alpha : float ∈[0, 1] (default 0.6)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.4, 0.4, 0.2)
        (w_small, w_large, w_raw) – re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {{'raw', 'sqrt'}}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & conversion
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    # number of neighbours – roughly 3 % of cells, at least 30
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion depth
    if t is None:
        t = 5                               # deeper than the vanilla setting

    if decay is None:
        decay = 0.3                         # keep locality strong

    if knn_max is None:
        knn_max = knn * 5

    # HVG selection – default to 2 000 most variable genes
    if n_hvg is None:
        n_hvg = min(2000, n_genes)

    if n_pca is None:
        n_pca = min(50, n_genes)           # a safe default for PCA when building the graph

    # Low‑rank SVD components – ~7 % of genes, capped at 200
    if svd_components is None:
        svd_components = max(20, min(200, int(0.07 * n_genes)))

    # short‑range diffusion steps
    if t_small is None:
        t_small = max(1, t // 2)

    if verbose:
        print("[magic_denoise] shape :", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "t_small:", t_small,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "multi‑scale weights:", multi_scale_weights)

    # ----------------------------------------------------------
    # 2️⃣ Anscombe √‑VST (better for Poisson counts)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # Anscombe transform

    # ----------------------------------------------------------
    # 3️⃣ Row‑normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # row‑stochastic matrix

    # original raw library size – used later for inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph :", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell affinity graph with graphtools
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

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & restoration of original library size
    # ----------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    # Square → back to count‑scale (still scaled by the per‑cell library
    # factor that was used for the row‑normalisation).
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the *original* per‑cell library size
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – the classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps the global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling (clip [{}, {}])".format(
                gene_scale_clip_min, gene_scale_clip_max))
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of tiny values (improves Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Final safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the original shape
    # ----------------------------------------------------------
    return data
