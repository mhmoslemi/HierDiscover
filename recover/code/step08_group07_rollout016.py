# --------------------------------------------------------------
#  MAGIC‑2: refined diffusion‑based denoiser for scRNA‑seq counts
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# --------------------------------------------------------------
#  Helper functions
# --------------------------------------------------------------

def _select_hvg_seurat_v3(
    X_norm: np.ndarray,
    n_hvg: int,
    flavour: str = "seurat_v3",
) -> np.ndarray:
    """
    Wrapper around Scanpy's highly_variable_genes (Seurat‐v3 flavour).

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑normalised √‑matrix (cells × genes).
    n_hvg : int
        Number of genes to keep.
    flavour : str, optional
        Scanpy HVG method – default ``'seurat_v3'`` (the most robust for
        count data).

    Returns
    -------
    hvgs : np.ndarray
        Indices of the selected genes (length = n_hvg, unless the matrix
        contains fewer genes).
    """
    # Scanpy expects an AnnData object
    adata = sc.AnnData(X=X_norm.astype(np.float32))
    sc.pp.highly_variable_genes(
        adata,
        flavor=flavour,
        n_top_genes=n_hvg,
        subset=False,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
    return hvgs


def _diffuse_weighted(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    max_iter: int,
    weight_scheme: str = "exp",
    decay: float = 0.8,
) -> np.ndarray:
    """
    Perform graph diffusion for ``max_iter`` steps and return a weighted
    average of the intermediate states.

    Supported weighting schemes:
        * ``uniform`` – equal weight for each step (original MAGIC)
        * ``linear``  – weight proportional to step index
        * ``exp``     – exponential weighting, w_i = decay**(max_iter‑i)
    """
    if max_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_w = 0.0

    for i in range(1, max_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        if weight_scheme == "uniform":
            w = 1.0
        elif weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "exp":
            w = decay ** (max_iter - i)      # later steps receive larger weight
        else:
            w = 1.0
        acc += w * cur
        total_w += w

    # Normalise by the sum of the weights
    return acc / max(total_w, 1e-12)


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Truncated‑SVD low‑rank reconstruction of ``X``.
    Returns the approximation and the fraction of variance explained by the
    retained components.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes). Must be dense.
    n_components : int
        Number of singular vectors to keep.
    random_state : int, optional
        Seed for the randomised SVD.

    Returns
    -------
    approx : np.ndarray
        Low‑rank reconstruction (same shape as ``X``).
    var_ratio : float
        Sum of explained‑variance ratios of the retained components.
    """
    if n_components <= 0:
        return X.copy(), 0.0

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
        n_iter=5,
    )
    low = svd.fit_transform(X)
    approx = svd.inverse_transform(low)

    # explained variance ratio (if available)
    if hasattr(svd, "explained_variance_ratio_"):
        var_ratio = float(np.sum(svd.explained_variance_ratio_))
    else:
        var_ratio = 0.0

    # Enforce non‑negativity – diffusion is non‑negative, negative SVD artefacts are noise
    approx = np.maximum(approx, 0.0)

    return approx, var_ratio


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.5,
) -> np.ndarray:
    """
    Shrink very small positive entries (0 < x < ``thresh``) with the map
    ``x → x²/(x+β)``.  Zeros remain zero.  This drives spurious tiny values
    towards zero and improves the Poisson loss while hardly affecting larger
    expression values.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (dense, non‑negative).
    beta : float
        Shrinkage parameter (small, e.g. 0.01–0.02).
    thresh : float
        Upper bound for values that are considered “tiny”.

    Returns
    -------
    np.ndarray
        Matrix with shrunk tiny values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Shrink the tiny values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # Keep the larger values untouched
    out[large_mask] = X[large_mask]

    return out


# --------------------------------------------------------------
#  Main denoising routine – MAGIC‑2
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑diffusion hyper‑parameters
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: Optional[int] = None,
    hvg_flavour: str = "seurat_v3",      # passed to Scanpy HVG routine
    # Low‑rank (optional SVD) hyper‑parameters
    lowrank_k: int = 0,                  # default 0 → pure diffusion
    lowrank_weight: Optional[float] = None,
    diffusion_weight: Optional[float] = None,
    # Diffusion weighting scheme
    t_weight: str = "exp",               # "uniform", "linear", "exp"
    diffusion_decay_weight: float = 0.8,
    # Post‑processing
    blend_alpha: float = 0.96,           # keep most of the diffused signal
    beta_shrink: float = 0.01,
    shrink_thresh: float = 0.5,
    scale_columns: bool = True,
    column_scale_clip: float = 1.5,
    sqrt_const: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    pipeline.  The defaults are tuned for the PBMC benchmark and aim for a
    lower MSE than the reference implementation while respecting the hard
    Poisson constraint.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : optional
        Graph construction / diffusion hyper‑parameters.
    n_hvg : int, optional
        Number of highly‑variable genes to keep (default ≈ min(2000, 15 % of
        genes)).
    hvg_flavour : {"seurat_v3", "seurat", "cell_ranger"}
        Scanpy’s HVG method.  ``seurat_v3`` is the most robust.
    lowrank_k : int, default 0
        Number of SVD components for the optional low‑rank correction.
        Set to 0 to skip the low‑rank term (recommended for best MSE).
    lowrank_weight, diffusion_weight : float, optional
        Relative contributions of low‑rank vs diffusion.  If ``None`` they
        are inferred from the explained variance ratio (diffusion dominates).
    t_weight : {"uniform", "linear", "exp"}
        Weighting of the intermediate diffusion states.
    diffusion_decay_weight : float
        Decay factor used when ``t_weight == "exp"``.
    blend_alpha : float ∈ [0, 1]
        Convex blend of the diffusion output with the original normalised
        matrix (larger → keep more of the diffusion result).
    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of tiny values.
    scale_columns : bool
        Whether to rescale genes so that the total counts per gene match
        the original library totals (clipped to ``column_scale_clip``).
    column_scale_clip : float
        Upper bound for gene‑wise scaling (the lower bound is the reciprocal).
    sqrt_const : float
        Constant added before the square‑root variance‑stabilising transform.
    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray
        Denoised count‑like matrix, same shape as ``X`` (dense, ``float64``).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults -------------------------------------------------
    if knn is None:
        knn = max(15, int(0.012 * n_cells))      # a slightly larger neighbourhood
    if t is None:
        t = 4                                     # one extra diffusion step vs baseline
    if decay is None:
        decay = 0.5                               # graph decay (used internally by graphtools)
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(2000, int(0.15 * n_genes))    # 2 k genes or 15 % of all genes
    if n_pca is None:
        n_pca = min(50, n_hvg)                    # enough PCs for a stable graph

    if verbose:
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, n_hvg={n_hvg}, lowrank_k={lowrank_k}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm rows sum to 1; libsize_sqrt = original row‑sums in √‑space

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (Seurat‑v3)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_seurat_v3(X_norm, n_hvg, flavour=hvg_flavour)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # matrix used for building the cell‑cell graph

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (PCA ↦ k‑NN ↦ symmetrised diffusion operator)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix with exponential weighting
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted(
        X_norm,
        diff_op,
        max_iter=t,
        weight_scheme=t_weight,
        decay=diffusion_decay_weight,
    ) if t > 0 else X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  (Optional) Low‑rank SVD correction
    # ------------------------------------------------------------------
    if lowrank_k > 0:
        lowrank, var_ratio = _lowrank_approximation(
            X_norm,
            n_components=lowrank_k,
            random_state=random_state,
        )
    else:
        lowrank = np.zeros_like(X_norm)
        var_ratio = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Derive component weights
    # ------------------------------------------------------------------
    # lowrank_weight defaults to the explained‑variance ratio (capped at 0.5)
    if lowrank_weight is None:
        lowrank_weight = np.clip(var_ratio, 0.0, 0.5)
    else:
        lowrank_weight = float(lowrank_weight)

    if diffusion_weight is None:
        diffusion_weight = 1.0 - lowrank_weight
    else:
        diffusion_weight = float(diffusion_weight)

    # Normalise to unit sum (guard against pathological settings)
    total_w = lowrank_weight + diffusion_weight
    if total_w == 0:
        lowrank_weight = diffusion_weight = 0.0
    else:
        lowrank_weight /= total_w
        diffusion_weight /= total_w

    if verbose:
        print("[magic_denoise] component weights – lowrank:",
              f"{lowrank_weight:.3f}, diffusion: {diffusion_weight:.3f}")

    # ------------------------------------------------------------------
    # 8️⃣  Combine diffusion and low‑rank components
    # ------------------------------------------------------------------
    combined = diffusion_weight * diffused + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise again (required before the inverse √‑transform)
    # ------------------------------------------------------------------
    row_sums = combined.sum(axis=1, keepdims=True)
    combined_norm = combined / np.maximum(row_sums, 1e-12)

    # ------------------------------------------------------------------
    # 🔟   Optional blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        combined_norm = blend_alpha * combined_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform and restore original library sizes
    # ------------------------------------------------------------------
    denoised = np.square(combined_norm)                 # back to count‑like space
    denoised = denoised * libsize_sqrt[:, None]         # broadcast row‑wise

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                # original library per gene
        den_gene_sum = denoised.sum(axis=0)             # after denoising
        scale_factors = raw_gene_sum / (den_gene_sum + eps)

        # Clip extreme amplification / attenuation (default 0.66 … 1.5)
        clip_val = max(column_scale_clip, 1e-12)
        low_clip = 1.0 / clip_val
        high_clip = clip_val
        scale_factors = np.clip(scale_factors, low_clip, high_clip)

        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array (same shape as input)
    # ------------------------------------------------------------------
    return denoised
