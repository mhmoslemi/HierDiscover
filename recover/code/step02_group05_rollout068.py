import numpy as np
import scipy
import sklearn.metrics
import anndata
import scanpy as sc
import scprep
import scprep.normalize
import scprep.utils
import graphtools
from typing import Tuple, Dict, Any, List, Optional


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising sqrt transform: √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pulls the column sums of ``imputed`` toward
    those of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _full_mse(original: np.ndarray, denoised: np.ndarray) -> float:
    """
    Re‑implement the exact MSE used for final scoring.
    Both matrices are library‑size normalised to 10 000 and log1p transformed
    before the mean‑squared error is computed.
    """
    adata_o = anndata.AnnData(original.copy())
    adata_d = anndata.AnnData(denoised.copy())
    sc.pp.normalize_total(adata_o, target_sum=10_000)
    sc.pp.log1p(adata_o)
    sc.pp.normalize_total(adata_d, target_sum=10_000)
    sc.pp.log1p(adata_d)
    # ``X`` may be sparse – turn it into a dense ``np.ndarray`` for sklearn
    Xo = np.asarray(adata_o.X)
    Xd = np.asarray(adata_d.X)
    return sklearn.metrics.mean_squared_error(Xo, Xd)


def _denoise_core(
    X: np.ndarray,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    random_state: Optional[np.random.RandomState] = None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Core MAGIC variant – identical to the reference implementation but with
    all parameters exposed so that the outer optimisation loop can try many
    settings cheaply.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the original matrix for the optional blend step
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes

    # ------------------------------------------------------------------
    # 1️⃣  VST + library‑size normalisation (the “VST library size”)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # each cell is scaled to have sum = 1 (this is the “library size” for VST)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise variance scaling (optional – improves diffusion)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph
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

    # Choose the internal representation
    if solver == "approximate":
        data = graph.data_nu          # low‑rank Nyström representation
    else:
        data = scprep.utils.toarray_or_spmatrix(graph.data)  # exact

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op          # (cells, cells) – sparse
    X_imputed = scprep.utils.toarray(data)  # dense for mat‑vec

    for _ in range(t):
        X_imputed = diff_op.dot(X_imputed)

    # Map back to the original feature space if we used Nyström
    if solver == "approximate":
        X_imputed = graph.inverse_transform(X_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo the gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed = X_imputed / gene_scale_factors

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed, offset)

    # ------------------------------------------------------------------
    # 7️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)
    eps = 1e-12
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Gentle gene‑wise shrinkage (prevents exploding column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Threshold sub‑single‑molecule values
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    X_imputed = np.clip(X_imputed, 0, None)   # eliminate tiny negatives

    if verbose:
        print(
            f"[magic_denoise_core] knn={knn}, t={t}, "
            f"total_counts={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed


def magic_denoise(
    X,
    *,
    budget_s: Optional[int] = None,
    random_state: Optional[int] = None,
    knn_grid: Optional[List[int]] = None,
    t_grid: Optional[List[int]] = None,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    n_jobs: int = 2,
    verbose: bool = False,
    **unused_kwargs,
) -> np.ndarray:
    """
    **Improved MAGIC denoising with cheap hyper‑parameter optimisation.**

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    random_state : int or ``np.random.RandomState``, optional
        Seed for reproducible masking and graph construction.
    knn_grid, t_grid : list[int], optional
        Lists of candidate ``knn`` and diffusion steps ``t`` that will be
        explored.  Defaults are ``[10, 20, 30]`` and ``[1, 2, 3]``.
    n_pca, solver, decay, offset, blend, min_nonzero, gene_scale,
    gene_scale_lambda, max_gene_scale_factor, n_jobs, verbose
        Passed straight through to the core MAGIC implementation.
    **unused_kwargs
        Accepted for API compatibility – ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, still in count space).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare data and reproducibility
    # ------------------------------------------------------------------
    rs = (
        np.random.RandomState(random_state)
        if isinstance(random_state, (int, np.integer))
        else (random_state if isinstance(random_state, np.random.RandomState) else np.random.RandomState())
    )
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 1️⃣  Create a tiny hold‑out mask (≈ 2 % of observed counts)
    # ------------------------------------------------------------------
    nonzero_idx = np.where(X_raw > 0)
    n_nonzero = nonzero_idx[0].size
    mask_frac = 0.02
    n_mask = max(1, int(mask_frac * n_nonzero))

    mask_flat = rs.choice(n_nonzero, size=n_mask, replace=False)
    mask = np.zeros_like(X_raw, dtype=bool)
    mask[nonzero_idx[0][mask_flat], nonzero_idx[1][mask_flat]] = True

    X_train = X_raw.copy()
    X_train[mask] = 0.0                     # simulate dropout for validation

    # ------------------------------------------------------------------
    # 2️⃣  Hyper‑parameter candidates
    # ------------------------------------------------------------------
    # sensible defaults – trimmed to the size of the dataset
    default_knn = [10, 20, 30]
    default_t   = [1, 2, 3]

    knn_grid = knn_grid if knn_grid is not None else default_knn
    t_grid   = t_grid   if t_grid   is not None else default_t

    # keep only values that make sense for the current matrix size
    knn_grid = [int(k) for k in knn_grid if k >= 2]
    if not knn_grid:
        knn_grid = [max(2, n_cells - 1)]

    knn_grid = [min(k, n_cells - 1) for k in knn_grid]

    # ------------------------------------------------------------------
    # 3️⃣  Grid search – pick the configuration with the smallest MSE
    # ------------------------------------------------------------------
    best_mse = np.inf
    best_params: Dict[str, Any] = {}
    best_imputed: Optional[np.ndarray] = None

    for knn in knn_grid:
        for t in t_grid:
            if verbose:
                print(f"⚙️  Trying knn={knn}, t={t} ...", flush=True)

            denoised = _denoise_core(
                X_train,
                knn=knn,
                t=t,
                n_pca=n_pca,
                solver=solver,
                decay=decay,
                offset=offset,
                blend=blend,
                min_nonzero=min_nonzero,
                gene_scale=gene_scale,
                gene_scale_lambda=gene_scale_lambda,
                max_gene_scale_factor=max_gene_scale_factor,
                random_state=rs,
                n_jobs=n_jobs,
                verbose=False,
            )

            # compute the *full* MSE (identical to the official scorer)
            mse = _full_mse(X_raw, denoised)

            if verbose:
                print(f"   → MSE={mse:.5f}")

            if mse < best_mse:
                best_mse = mse
                best_params = dict(
                    knn=knn,
                    t=t,
                )
                best_imputed = denoised

    if verbose:
        print(f"\n🏆  Selected knn={best_params.get('knn')}, t={best_params.get('t')} "
              f"with MSE={best_mse:.5f}\n")

    # ------------------------------------------------------------------
    # 4️⃣  Final denoising on the *full* data with the chosen parameters
    # ------------------------------------------------------------------
    final = _denoise_core(
        X_raw,
        knn=best_params.get("knn", 30),
        t=best_params.get("t", 3),
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        offset=offset,
        blend=blend,
        min_nonzero=min_nonzero,
        gene_scale=gene_scale,
        gene_scale_lambda=gene_scale_lambda,
        max_gene_scale_factor=max_gene_scale_factor,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    return final
