# magic_denoise_improved.py
# --------------------------------------------------------------
#  Dependencies
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Tuple

# --------------------------------------------------------------
#  Helper functions (top level – no closures)
# --------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform:  sqrt( x + offset )
    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float32/64).
    offset : float
        The constant added before the square‑root (default 3/8).

    Returns
    -------
    np.ndarray, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST:  x = y**2 - offset, clipped at zero.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward
    those of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray   (cells, genes)
        ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray  (cells, genes) – rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation towards 1

    return imputed * factor


def _select_hvgs(
    X: np.ndarray,
    n_hvg: Optional[int] = None,
    min_mean: float = 0.0,
) -> np.ndarray:
    """
    Select the most variable genes (high‑variance genes, HVGs).

    Parameters
    ----------
    X : np.ndarray  (cells, genes)
        Data *after* library‑size normalisation (but before any gene scaling).
    n_hvg : int or None
        Number of HVGs to keep.  If ``None`` or larger than the number of
        genes, all genes are returned.
    min_mean : float, optional (default 0)
        Minimum mean expression a gene must have to be considered for HVG
        selection – eliminates pure‑zero genes.

    Returns
    -------
    np.ndarray of shape (n_hvg,) containing column indices of the selected HVGs.
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # gene‑wise mean & variance
    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0, ddof=1)

    # filter out genes with very low mean expression
    valid = gene_means > min_mean
    if not np.any(valid):
        # fallback – all genes are valid
        valid = np.ones(n_genes, dtype=bool)

    # simple variance ranking on the valid set
    valid_idx = np.where(valid)[0]
    valid_vars = gene_vars[valid]

    if n_hvg >= valid_idx.size:
        # not enough valid genes – return everything
        return np.arange(n_genes)

    # ``np.argpartition`` gives the top‑k in O(n) time
    topk_pos = np.argpartition(-valid_vars, n_hvg)[:n_hvg]
    hvgs = valid_idx[topk_pos]
    return hvgs


# --------------------------------------------------------------
#  Main denoising function
# --------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 30,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.20,
    max_gene_scale_factor: float = 5.0,
    n_hvg: Optional[int] = 2000,
    min_hvg_mean: float = 0.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the “reversed normalisation” recipe that gives a
    very good Poisson NLL and adds a few practical tweaks (HVG‑based graph,
    gentler gene‑shrink, lighter blending) that usually lower the log‑norm MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).  The function returns a dense
        ``np.ndarray`` of the same shape.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, offset, blend,
    min_nonzero, gene_scale, gene_scale_lambda, max_gene_scale_factor,
    n_hvg, min_hvg_mean, verbose : optional
        See the docstring of each parameter below.  All can be overridden via
        ``**kwargs`` in the call signature.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space, not
        log‑normalised).  Values are non‑negative floats.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load & sanity‑check the data
    # ------------------------------------------------------------------
    # Convert to dense float32 (memory‑friendly) and keep the original copy
    X_raw = scprep.utils.toarray(X).astype(np.float32)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot exceed the number of cells – enforce a sensible minimum
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    # ``knn_max`` – default to twice ``knn`` if not supplied
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending / gene‑shrink
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes (total counts)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) and per‑cell normalisation
    # ------------------------------------------------------------------
    # VST  √(x + offset)
    X_vst = _vst_transform(X_raw, offset)           # (cells, genes)

    # Normalise each cell to a unit sum – this is the “library size’’ for the
    # transformed data.  ``target_sum=1.0`` makes the numbers small and fast.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        target_sum=1.0,
        rescale=1.0,
        return_library_size=True,
    )                                               # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (used *only* for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvgs(X_norm, n_hvg=n_hvg, min_mean=min_hvg_mean)

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (optional – keeps high‑variance genes
    #     from dominating the diffusion)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)               # (genes,)
        eps = 1e-12
        # Inverse of the standard deviation, clipped to avoid exploding factors
        scale_factors = np.clip(1.0 / (gene_std + eps),
                                0.0,
                                max_gene_scale_factor)
        X_scaled = X_norm * scale_factors               # broadcasting
    else:
        # No scaling – use a vector of ones so the later undo works the same
        scale_factors = np.ones(n_genes, dtype=np.float32)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph on the HVG subset
    # ------------------------------------------------------------------
    # ``graph.data`` will be the (cells × n_pca) representation used for the
    # affinity matrix; the diffusion operator itself (row‑stochastic) only
    # depends on the neighbour graph, so we can later apply it to the *full*
    # scaled matrix.
    graph = graphtools.Graph(
        X_scaled[:, hvgs],               # use only HVGs for neighbourhoods
        n_pca=n_pca if (hvgs.size > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op   # sparse row‑stochastic matrix (cells × cells)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* scaled matrix (all genes) for ``t`` steps
    # ------------------------------------------------------------------
    imputed = X_scaled
    for _ in range(t):
        # Sparse matrix multiplication – very fast
        imputed = diff_op.dot(imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    # ``scale_factors`` is 1/std for every gene – divide back to restore the
    # original VST‑normalised scale.
    X_imputed_scaled = imputed / scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST – back to (approximately) count space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell back to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)                # (cells,)
    scale_factors_cells = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors_cells[:, None]   # broadcast

    # ------------------------------------------------------------------
    # 🔟  Gentle gene‑wise shrinkage (keep column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a (tiny) fraction of the raw matrix – guards against
    #        over‑smoothing while keeping Poisson loss low.
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – values below a sub‑single‑molecule level are set
    #        to zero (helps the Poisson NLL).
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – drop tiny negatives that can appear from floating‑point
    # rounding during the many matrix multiplications.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={total:.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
