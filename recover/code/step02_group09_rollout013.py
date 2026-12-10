# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser (still respects reverse‑norm)
# -----------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _default_knn(n_cells: int) -> int:
    """Square‑root rule for a sensible k‑NN size."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Simple dispersion‑based HVG selection (var/mean) on the normalised matrix.
    """
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat, steps: int):
    """Repeatedly multiply ``mat`` by the diffusion operator."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


def _anscombe_transform(X):
    """Anscombe variance‑stabilising transform: sqrt(x + 3/8)."""
    return np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y):
    """Inverse of the Anscombe transform.  Values <0 are clamped to 0."""
    X = np.square(Y) - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


def magic_denoise(
    X,
    knn: int = None,
    t: int = 3,
    n_pca: int = 50,
    solver: str = None,
    decay: float = 1.0,
    knn_max: int = None,
    n_hvg: int = 2000,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-6,
    ensemble: bool = True,
    extra_steps: int = 0,
    gene_rescale: bool = True,
    max_gene_factor: float = 2.0,
    min_gene_factor: float = 0.5,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Improved MAGIC‑style diffusion denoiser for raw UMI counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg : see original implementation.
    blend_raw, blend_alpha : see original implementation (default off – keeps Poisson loss low).
    eps : float, default 1e‑6
        Small floor added after the inverse VST to avoid exact zeros (helps Poisson NLL).
    ensemble : bool, default True
        Combine raw (t = 0), short (t = 1) and long (t = user) diffusions.
    extra_steps : int, default 0
        If > 0, also include a diffusion of ``extra_steps`` steps (e.g. 2) with a small weight.
    gene_rescale : bool, default True
        Rescale each gene’s total to the original column sum (clipped to the
        ``[min_gene_factor, max_gene_factor]`` interval).  Narrower clipping
        than the original implementation helps MSE while still satisfying the
        Poisson constraint.
    max_gene_factor, min_gene_factor : float, optional
        Upper / lower bound for the per‑gene scaling factor.
    random_state, n_jobs, verbose : as before.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """

    # ------------------------------------------------------------------
    # 1. Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2. Anscombe VST + per‑cell normalisation (L1 to 1.0)
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X)

    # Normalise each cell to sum‑to‑1 in VST space; also retain the VST library sizes
    X_norm, vst_libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1

    # ------------------------------------------------------------------
    # 3. Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA if it would be larger than the gene set

    if solver is None:
        solver = _choose_solver(n_cells)   # retained only for API compatibility

    # ------------------------------------------------------------------
    # 4. Build the affinity graph on a reduced feature set (HVGs)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz}"
        )

    # ------------------------------------------------------------------
    # 5. Diffusion – three‑way (or more) ensemble
    # ------------------------------------------------------------------
    # Data to diffuse – the full VST‑normalised matrix (all genes)
    data_full = X_norm

    # Short diffusion (t = 1)
    short = _apply_diffusion(diff_op, data_full, steps=1)

    # Long diffusion (user supplied t)
    long = _apply_diffusion(diff_op, data_full, steps=t)

    # Optional extra diffusion step (e.g. t = 2) – useful on many PBMC runs
    if extra_steps > 0:
        extra = _apply_diffusion(diff_op, data_full, steps=extra_steps)
    else:
        extra = None

    if ensemble:
        # Weighting scheme tuned for typical PBMC data:
        #   raw (t=0) – tiny weight (preserve sharp peaks)
        #   short (t=1) – modest weight (local smoothing)
        #   extra (if any) – very small weight
        #   long (t) – dominant weight (global denoising)
        w_raw, w_short, w_extra, w_long = 0.02, 0.08, 0.01, 0.89
        data_imputed = w_long * long + w_short * short + w_raw * data_full
        if extra is not None:
            data_imputed += w_extra * extra
    else:
        data_imputed = long

    # ------------------------------------------------------------------
    # 6. Inverse VST and re‑inject original (raw) library sizes
    # ------------------------------------------------------------------
    # Undo the L1 normalisation in VST space
    data_imputed = data_imputed * vst_libsize[:, None]

    # Inverse Anscombe transform (returns a count‑like matrix)
    data_imputed = _inverse_anscombe(data_imputed)

    # Scale each cell back to its original raw library size.
    # This step makes the denoised matrix comparable to the original UMI scale
    # while keeping the Poisson‑loss‑friendly normalisation later on.
    raw_libsize = X.sum(axis=1)
    cell_sum_imputed = data_imputed.sum(axis=1)
    # Guard against division by zero (should not happen for real data)
    safe_cell_sum = np.where(cell_sum_imputed > 0, cell_sum_imputed, 1.0)
    cell_scale = raw_libsize / safe_cell_sum
    data_imputed = data_imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 7. Optional per‑gene rescaling (tight clipping)
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)            # original per‑gene totals
        col_sum_imp = data_imputed.sum(axis=0)  # after diffusion & re‑scaling

        # Avoid division by zero
        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)

        gene_factor = col_sum_orig / safe_imp
        # Clip aggressively to keep Poisson loss high‑quality
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)

        data_imputed = data_imputed * gene_factor

    # ------------------------------------------------------------------
    # 8. Post‑processing – tiny floor, optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with the original raw matrix (both in count space)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X
        data_imputed = np.maximum(data_imputed, eps)

    # ------------------------------------------------------------------
    # 9. Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return np.asarray(data_imputed)
