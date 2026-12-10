import numpy as np
import scprep
import graphtools
import scipy.sparse


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """Gentle column‑wise scaling that nudges gene sums of *imputed* toward those of *original*."""
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    blend : float in [0, 1]
        Fraction of the raw matrix that is mixed back after imputation.
    min_nonzero : float
        Values smaller than this are forced to zero (helps the Poisson metric).
    gene_scale : bool
        Whether to perform a mild gene‑wise shrinkage after imputation.
    gene_scale_lambda, max_gene_scale_factor : float
        Controls the strength of the gene‑wise scaling.
    verbose : bool
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)                     # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Normalise to fractions → CPM → log1p (variance stabilisation)
    # ------------------------------------------------------------------
    # Normalise each cell to sum = 1 (fraction of total transcripts)
    X_frac, _ = scprep.normalize.library_size_normalize(
        X_raw, rescale=1.0, return_library_size=True
    )   # rows now sum to 1

    # Convert to CPM (counts per 10 000) – the usual scale for log‑CPM
    target_cpm = 1e4
    X_cpm = X_frac * target_cpm

    # Log‑transform (log1p) – the space in which we build the diffusion graph
    # Adding a tiny epsilon prevents log1p(0) from becoming exactly 0,
    # which can be numerically beneficial but is not required.
    eps = 1e-12
    X_log = np.log1p(X_cpm + eps)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation – Nyström (`approximate`) is fast; `exact` is also available.
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse log1p + bring back to original library sizes
    # ------------------------------------------------------------------
    # Undo the log1p:  CPM_est = expm1(log1p(CPM)) = CPM
    # Then divide by target_cpm to retrieve fractions, finally multiply by the
    # original library size of each cell.
    X_est_frac = np.expm1(data_imputed) / target_cpm
    X_imputed = X_est_frac * libsize_raw[:, None]   # back to raw‑count scale

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in (helps Poisson)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – remove any tiny negatives that may arise.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
