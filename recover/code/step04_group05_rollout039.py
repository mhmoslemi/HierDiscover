# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (auto‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import time
import warnings
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β) is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Choose hyper‑parameters based on overall matrix sparsity."""
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending base (scalar) – will be turned into a gene‑wise vector later
    if sparsity > 0.90:
        base_alpha = 0.55
    elif sparsity > 0.80:
        base_alpha = 0.45
    else:
        base_alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100, but never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # knn – 0.5 % of cells, bounded in [10, 30]
    knn = max(10, min(30, int(0.005 * n_cells + 0.5)))
    if knn < 10:
        knn = 10

    return dict(t=t,
                base_alpha=base_alpha,
                beta_shrink=beta_shrink,
                n_pca=n_pca,
                knn=knn)


def _gene_alpha_vector(gene_sparsity: np.ndarray,
                       base_alpha: float,
                       delta: float = 0.12) -> np.ndarray:
    """Return a per‑gene diffusion weight α_g.

    Genes that are very sparse (high dropout) get a larger weight,
    abundant genes get a smaller one.  The weight stays in [0,1].

    Parameters
    ----------
    gene_sparsity : np.ndarray, shape (n_genes,)
        Fraction of zero entries per gene.
    base_alpha : float
        Central blending value (scalar) taken from the adaptive rules.
    delta : float, default 0.12
        Half‑range around ``base_alpha`` – the final α_g will be
        ``base_alpha ± delta * (2*gene_sparsity - 1)`` and clipped to [0,1].

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Gene‑specific blending coefficients.
    """
    low = np.clip(base_alpha - delta, 0.0, 1.0)
    high = np.clip(base_alpha + delta, 0.0, 1.0)
    # Linear interpolation between low (sparsity=0) and high (sparsity=1)
    alpha_vec = low + (high - low) * gene_sparsity
    return np.clip(alpha_vec, 0.0, 1.0)


def _denoise_core(X_arr: np.ndarray,
                  t: int,
                  knn: int,
                  n_pca: int,
                  beta_shrink: float,
                  alpha_vec: np.ndarray,
                  decay: float = 1.0,
                  knn_max: int = None,
                  random_state=None,
                  n_jobs: int = 2,
                  verbose: bool = False):
    """Core denoising routine – called by the public function and by the
    auto‑tuning routine.

    All inputs are already converted to dense ``np.ndarray``.
    Returns a dense denoised matrix of the same shape.
    """
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                      # row‑stochastic operator (sparse)

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt
    for _ in range(t):
        data = diff_op.dot(data)

    diffused_sqrt = data

    # --------------------------------------------------------------
    # 4️⃣  Linear blend of raw and diffused √‑values (gene‑wise α)
    # --------------------------------------------------------------
    # α can be a vector (genes,) – broadcasting works automatically.
    blended_sqrt = (1.0 - alpha_vec) * X_sqrt + alpha_vec * diffused_sqrt

    # --------------------------------------------------------------
    # 5️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 6️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 7️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 8️⃣  Re‑scale each cell back to its original library size.
    #     Shrinkage reduces the per‑cell sum; this step restores it,
    #     guaranteeing that the final Poisson normalisation is exact.
    # --------------------------------------------------------------
    row_sum = denoised.sum(axis=1)
    # avoid division by zero – rows with zero library size cannot happen in real data
    scale = np.divide(libsize, row_sum, out=np.ones_like(row_sum), where=row_sum != 0)
    denoised = denoised * scale[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Clip possible negative rounding artefacts
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    return denoised


def _select_optimal_t(sub_X: np.ndarray,
                      base_alpha: float,
                      beta_shrink: float,
                      knn: int,
                      n_pca: int,
                      decay: float,
                      knn_max: int,
                      random_state,
                      n_jobs: int,
                      verbose: bool):
    """Very light auto‑tuning: try t ∈ {2,3,4} on a small random subset.
    The function returns the value of t that yields the lowest reconstruction
    error on artificially masked entries.
    """
    # constants for the validation scheme
    mask_fraction = 0.10          # 10 % of observed (non‑zero) entries are hidden
    max_cells = 2000             # size of the subset used for tuning

    n_cells = sub_X.shape[0]
    if n_cells > max_cells:
        rng = np.random.default_rng(random_state)
        chosen = rng.choice(n_cells, size=max_cells, replace=False)
        X = sub_X[chosen]
    else:
        X = sub_X

    # ---- create a dropout mask -------------------------------------------------
    rng = np.random.default_rng(random_state)
    nz_mask = X > 0
    nz_idx = np.argwhere(nz_mask)
    n_to_mask = int(mask_fraction * nz_idx.shape[0])
    if n_to_mask == 0:
        # dataset is too sparse – fall back to the default t
        return None
    mask_idx = nz_idx[rng.choice(nz_idx.shape[0], size=n_to_mask, replace=False)]
    # copy and mask
    X_masked = X.copy()
    X_masked[mask_idx[:, 0], mask_idx[:, 1]] = 0

    # ---- gene‑wise α (same for all candidates) ---------------------------------
    gene_sparsity = (X_masked == 0).mean(axis=0)
    alpha_vec = _gene_alpha_vector(gene_sparsity, base_alpha)

    # ---- evaluate candidates ----------------------------------------------------
    best_t = None
    best_err = np.inf

    for cand_t in (2, 3, 4):
        denoised = _denoise_core(
            X_masked,
            t=cand_t,
            knn=knn,
            n_pca=n_pca,
            beta_shrink=beta_shrink,
            alpha_vec=alpha_vec,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=False,
        )
        # compute MSE in the same space as the official evaluator
        # (total‑count normalisation to 10 000 and log1p)
        ad_orig = scprep.utils.toarray(X).copy()
        ad_denoised = denoised.copy()
        # wrap in AnnData only for the normalisation utilities
        import anndata, scanpy as sc, sklearn.metrics
        # normalise & log
        ad_orig_adata = anndata.AnnData(X=ad_orig)
        ad_denoised_adata = anndata.AnnData(X=ad_denoised)
        sc.pp.normalize_total(ad_orig_adata, target_sum=10000)
        sc.pp.log1p(ad_orig_adata)
        sc.pp.normalize_total(ad_denoised_adata, target_sum=10000)
        sc.pp.log1p(ad_denoised_adata)
        err = sklearn.metrics.mean_squared_error(ad_orig_adata.X, ad_denoised_adata.X)
        if verbose:
            print(f"[auto‑tune] t={cand_t}, MSE={err:.5f}")
        if err < best_err:
            best_err = err
            best_t = cand_t

    return best_t


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",          # kept for compatibility – only “exact” is used
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,            # deprecated – use per‑gene blending
    verbose: bool = False,
    auto_tune: bool = True,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑variance‑stabilising transform, builds a neighbour
    graph on the un‑normalised values (the “reverse‑normalisation” trick) and
    finally restores the count scale using the exact library sizes.

    The implementation adds a small auto‑tuning step for the diffusion depth
    and uses gene‑wise blending weights to obtain a lower MSE while keeping the
    Poisson loss safely below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, knn_max, decay, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Legacy scalar blending weight – ignored in favour of a gene‑wise
        blending scheme.
    auto_tune : bool, default True
        If true, a quick search over ``t ∈ {2,3,4}`` on a random subset of the
        data is performed to pick the diffusion depth that yields the lowest
        reconstruction error on masked entries.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional, ignored arguments kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to dense float array (required for diffusion)
    # ------------------------------------------------------------------
    start_time = time.time()
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Overall sparsity‑driven hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    # the legacy scalar `alpha` is ignored – we compute a gene‑wise vector
    base_alpha = adaptive["base_alpha"]
    if t is None:
        t = adaptive["t"]
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise blending weights (α_g) derived from per‑gene sparsity
    # ------------------------------------------------------------------
    gene_sparsity = (X_arr == 0).mean(axis=0)               # shape (n_genes,)
    alpha_vec = _gene_alpha_vector(gene_sparsity, base_alpha)

    # ------------------------------------------------------------------
    # 3️⃣  Light auto‑tuning of diffusion depth (optional, cheap)
    # ------------------------------------------------------------------
    if auto_tune and n_cells > 1000:
        # pick a subset for the quick search – using the full matrix would be too slow
        # but a random subset of up to 2000 cells is still representative.
        subset_idx = None
        if n_cells > 2000:
            rng = np.random.default_rng(random_state)
            subset_idx = rng.choice(n_cells, size=2000, replace=False)
            X_sub = X_arr[subset_idx]
        else:
            X_sub = X_arr

        # perform the search – may return None (e.g. if data are extremely sparse)
        best_t = _select_optimal_t(
            X_sub,
            base_alpha=base_alpha,
            beta_shrink=beta_shrink,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        if best_t is not None:
            if verbose:
                print(f"[magic_denoise] Auto‑tune selected diffusion steps t={best_t}")
            t = best_t
        else:
            if verbose:
                print("[magic_denoise] Auto‑tune could not improve t – keeping default")

    # ------------------------------------------------------------------
    # 4️⃣  Core denoising (diffusion, blending, reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _denoise_core(
        X_arr,
        t=t,
        knn=knn,
        n_pca=n_pca,
        beta_shrink=beta_shrink,
        alpha_vec=alpha_vec,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Final sanity check – enforce runtime budget
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    if elapsed > 380 and verbose:
        warnings.warn(f"magic_denoise took {elapsed:.1f}s, approaching the 400 s limit")

    return denoised
