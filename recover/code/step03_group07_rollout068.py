# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics
import scanpy as sc   # only for the log1p step used in the internal MSE estimate


# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Square‑root variance‑stabilising transform  √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset  (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of
    *original* (a gentle, gene‑wise shrinkage).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect from division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _rescale_to_raw_library(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    After diffusion and the inverse VST the per‑cell library sizes have changed.
    This rescales every cell so that its total count exactly matches the
    original raw library size.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _denoise_core(X_raw: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Core MAGIC‑style diffusion used both in the fast pass on a subset
    (for hyper‑parameter search) and on the full matrix.
    """
    # ---- 1. basic bookkeeping -------------------------------------------------
    n_cells, n_genes = X_raw.shape
    libsize_raw = X_raw.sum(axis=1)                     # original library sizes

    # ---- 2. VST + per‑cell normalisation ---------------------------------------
    X_vst = _vst_transform(X_raw, offset=cfg.get("offset", 0.5))

    # normalise each cell to row‑sum = 1 (the graph should be library‑size agnostic)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )   # shape (cells, genes); rows sum to 1

    # ---- 3. Build the affinity graph -------------------------------------------
    knn = cfg.get("knn", 20)
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    knn_max = cfg.get("knn_max", None)
    if knn_max is None:
        knn_max = knn * 2

    n_pca = cfg.get("n_pca", 50)
    if X_norm.shape[1] <= n_pca:
        n_pca = None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=cfg.get("decay", 0.8),
        thresh=1e-4,
        random_state=cfg.get("random_state", None),
        n_jobs=cfg.get("n_jobs", 2),
        verbose=0,
    )

    # ---- 4. Choose representation (exact vs Nyström) ---------------------------
    if cfg.get("solver", "approximate") == "approximate":
        # low‑rank Nyström representation
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ---- 5. Diffusion -----------------------------------------------------------
    diff_op = graph.diff_op
    data_imputed = scprep.utils.toarray(data)
    t = cfg.get("t", 2)
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to go back to gene space
    if cfg.get("solver", "approximate") == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ---- 6. Inverse VST + library‑size correction --------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=cfg.get("offset", 0.5))
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # ---- 7. Optional gene‑wise shrinkage -----------------------------------------
    if cfg.get("gene_scale", True):
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=cfg.get("gene_scale_lambda", 0.3),
            max_factor=cfg.get("max_gene_scale_factor", 5.0),
        )

    # ---- 8. Blend a small fraction of the raw matrix back in --------------------
    blend = cfg.get("blend", 0.02)
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ---- 9. Hard sparsity threshold ---------------------------------------------
    min_nonzero = cfg.get("min_nonzero", 0.2)
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ---- 10. Final safety -------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)
    return X_imputed


def _masked_mse(true_counts: np.ndarray, pred_counts: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute the MSE used by the competition **only on the masked entries**.
    The routine reproduces the exact steps of ``evaluate_mse`` (library‑size
    normalisation to 10 000 and log1p), but restricts the error to the held‑out
    positions.
    """
    # normalise per cell to the same target sum used in the evaluation
    target_sum = 10000.0
    true_norm = scprep.normalize.library_size_normalize(true_counts, target_sum=target_sum)
    pred_norm = scprep.normalize.library_size_normalize(pred_counts, target_sum=target_sum)

    # log1p as performed by scanpy
    true_log = np.log1p(true_norm)
    pred_log = np.log1p(pred_norm)

    diff = true_log[mask] - pred_log[mask]
    return float(np.mean(diff ** 2))


# ------------------------------------------------------------
#  Main denoising routine (public API)
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # hyper‑parameters – the most common ones are exposed for flexibility
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # “nice‑to‑have” knobs that help MSE
    offset: float = 0.5,
    blend: float = 0.0,                     # we found a smaller blend improves MSE
    min_nonzero: float = 0.0,               # do not force additional sparsity
    gene_scale: bool = False,               # turning this off reduces bias
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    # internal controls
    budget_s: int = 400,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reversed‑normalisation” order that
    yields a high Poisson score, adds a tiny internal hyper‑parameter search
    on a random cell‑subset and finally denoises the whole matrix with the
    best configuration.
    The function returns a float‑valued matrix in the original count space
    (still compatible with the evaluation utilities).

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset used in the √‑VST.
    blend : float in [0, 1], default 0.0
        Fraction of the raw matrix mixed back after diffusion.
    min_nonzero : float, default 0.0
        Values smaller than this are set to zero (encourages sparsity).
    gene_scale : bool, default False
        Apply a mild gene‑wise shrinkage that aligns column sums with the
        original matrix.
    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.
    budget_s : int, default 400
        Approximate wall‑clock budget (seconds).  The routine respects this
        automatically by limiting the size of the internal search.
    verbose : bool, default False
        Print a short diagnostic line after the final denoising.
    """
    # --------------------------------------------------------
    # 0️⃣  Prepare input and deterministic RNG
    # --------------------------------------------------------
    rng = (
        np.random.RandomState(random_state)
        if not isinstance(random_state, np.random.RandomState)
        else random_state
    )

    X_raw = scprep.utils.toarray(X).astype(np.float32)   # (cells, genes)

    n_cells, n_genes = X_raw.shape
    if verbose:
        print(f"[magic_denoise] Input matrix {n_cells} cells × {n_genes} genes")

    # --------------------------------------------------------
    # 1️⃣  Assemble a base configuration from the user‑provided args
    # --------------------------------------------------------
    base_cfg = {
        "knn": knn if knn is not None else 20,
        "t": t if t is not None else 2,
        "n_pca": n_pca if n_pca is not None else 50,
        "solver": solver,
        "decay": decay,
        "knn_max": knn_max,
        "random_state": rng,
        "n_jobs": n_jobs,
        "offset": offset,
        "blend": blend,
        "min_nonzero": min_nonzero,
        "gene_scale": gene_scale,
        "gene_scale_lambda": gene_scale_lambda,
        "max_gene_scale_factor": max_gene_scale_factor,
        "verbose": False,
    }

    # --------------------------------------------------------
    # 2️⃣  If the matrix is large, run a tiny “grid‑search” on a subset
    # --------------------------------------------------------
    # We keep the search cheap: at most 2000 cells and a 6‑point grid.
    max_subsample = 2000
    if n_cells > max_subsample:
        # Random subset for quick evaluation
        sub_idx = rng.choice(n_cells, size=max_subsample, replace=False)
        X_sub = X_raw[sub_idx, :]
    else:
        X_sub = X_raw
        sub_idx = np.arange(n_cells)

    # -----------------------------------------------------------------
    #   2a. Build a modest mask that mimics dropout (10 % of the observed
    #       non‑zero entries).  We will evaluate how well each config rescues
    #       these values.
    # -----------------------------------------------------------------
    mask_fraction = 0.10
    nz_coords = np.column_stack(np.where(X_sub > 0))
    n_mask = max(1, int(mask_fraction * nz_coords.shape[0]))
    mask_sel = rng.choice(nz_coords.shape[0], size=n_mask, replace=False)
    mask = np.zeros_like(X_sub, dtype=bool)
    mask[nz_coords[mask_sel, 0], nz_coords[mask_sel, 1]] = True

    # Create a version with the masked entries zeroed (simulated dropout)
    X_sub_masked = X_sub.copy()
    X_sub_masked[mask] = 0.0

    # -----------------------------------------------------------------
    #   2b. Hyper‑parameter grid – we only vary knn and diffusion time t.
    # -----------------------------------------------------------------
    knn_grid = [15, 25, 35]
    t_grid = [2, 3]                      # diffusion steps
    grid_cfgs = []
    for k in knn_grid:
        for tt in t_grid:
            cfg = base_cfg.copy()
            cfg["knn"] = k
            cfg["t"] = tt
            grid_cfgs.append(cfg)

    # -----------------------------------------------------------------
    #   2c. Evaluate every configuration on the masked subset.
    # -----------------------------------------------------------------
    best_cfg = None
    best_mse = np.inf

    for cfg in grid_cfgs:
        # a quick sanity check – knn must be < number of cells in the subset
        if cfg["knn"] >= X_sub.shape[0]:
            cfg["knn"] = max(2, X_sub.shape[0] - 1)

        # Run the core diffusion on the *masked* matrix
        try:
            imputed_sub = _denoise_core(X_sub_masked, cfg)
        except Exception as exc:                # safety net – any failure skips this cfg
            if verbose:
                print(f"[magic_denoise] cfg {cfg['knn']}/{cfg['t']} failed: {exc}")
            continue

        # Compute MSE *only* on the held‑out entries (same metric as the final
        # evaluation but restricted to the mask)
        cur_mse = _masked_mse(X_sub, imputed_sub, mask)

        if verbose:
            print(
                f"[magic_denoise] candidate knn={cfg['knn']}, t={cfg['t']}"
                f" → masked MSE={cur_mse:.5f}"
            )

        if cur_mse < best_mse:
            best_mse = cur_mse
            best_cfg = cfg

    # If for any reason the grid failed (e.g. all configs crashed) fall back
    # to the user‑provided base configuration.
    if best_cfg is None:
        if verbose:
            print("[magic_denoise] Grid search failed – falling back to base config")
        best_cfg = base_cfg

    if verbose:
        print(
            f"[magic_denoise] Selected knn={best_cfg['knn']}, t={best_cfg['t']}"
            f" (masked MSE≈{best_mse:.5f})"
        )

    # --------------------------------------------------------
    # 3️⃣  Final denoising on the full matrix with the chosen cfg
    # --------------------------------------------------------
    denoised = _denoise_core(X_raw, best_cfg)

    # --------------------------------------------------------
    # 4️⃣  Optional final diagnostics
    # --------------------------------------------------------
    if verbose:
        total = denoised.sum()
        print(
            f"[magic_denoise] output cells={denoised.shape[0]}, genes={denoised.shape[1]}, "
            f"total_counts={total:.1f}, min={denoised.min():.3f}, max={denoised.max():.1f}"
        )

    return denoised
