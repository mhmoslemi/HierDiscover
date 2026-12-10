import numpy as np
import scprep
import graphtools
import scipy.sparse as sp


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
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
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` toward those
    of ``original``. ``shrink`` controls the interpolation strength and
    ``max_factor`` caps extreme corrections.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Prevent division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    # algorithmic knobs – most have sensible defaults that are tuned automatically
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    decay: float = 0.5,
    offset: float = 0.375,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.35,
    max_gene_scale_factor: float = 3.0,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
    **_unused,
):
    """
    Denoise raw scRNA‑seq count matrix ``X`` (cells × genes) using an
    improved MAGIC pipeline.  The function returns a **count‑space** matrix
    that can be fed directly to the evaluation utilities.

    Parameters are intentionally high‑level – the defaults are data‑driven
    and work well for the PBMC benchmark without any manual tuning.
    """
    # --------------------------------------------------------------
    # 1️⃣  Convert & sanity‑check input
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input matrix X must be 2‑dimensional (cells × genes)")
    n_cells, n_genes = X_raw.shape

    # --------------------------------------------------------------
    # 2️⃣  Choose sensible defaults based on data size
    # --------------------------------------------------------------
    # neighbourhood size – a small percentage of the cells, but never too tiny
    if knn is None:
        knn = max(10, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time – a few steps for larger data, just 1 for tiny sets
    if t is None:
        if n_cells < 500:
            t = 1
        else:
            # log2 scaling: the more cells we have, the a little longer diffusion
            t = min(3, int(np.log2(n_cells / 500)) + 1)
    t = max(0, t)

    # number of PCs – cap at 50, use a fraction of sqrt(genes) when many genes
    if n_pca is None:
        n_pca = min(50, int(0.5 * np.sqrt(n_genes)))
    if n_pca >= n_genes:
        n_pca = None   # let graphtools decide automatically

    # --------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform + per‑cell library normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                     # √(x + offset)

    # Normalise each cell to sum = 1  (keep library sizes for later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                          # shape (cells, genes)

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph …")
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn * 2,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )

    # -----------------------------------------------------------------
    # 5️⃣  Diffusion
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) – sparse
    # The data that will be diffused (graph projection of the normalised VST)
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)

    # Dense representation is required for the matrix‑vector multiplication step.
    # We keep it as a (cells × genes) dense array – works fine for typical PBMC sizes.
    data_imputed = scprep.utils.toarray(data)

    if t == 0:
        # No diffusion – keep the projected data unchanged
        data_imputed = data_imputed
    elif t == 1:
        data_imputed = diff_op.dot(data_imputed)
    else:
        # Repeated multiplication – cheap because diff_op is sparse
        tmp = data_imputed
        for _ in range(t):
            tmp = diff_op.dot(tmp)
        data_imputed = tmp

    # If we used the Nyström approximation we must map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Inverse VST & restore original library sizes
    # -----------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)       # back to count‑scale (still normalised)
    # Rescale each cell by its original library size (undo the per‑cell normalisation)
    X_imputed = X_imputed * libsize[:, None]

    # -----------------------------------------------------------------
    # 7️⃣  Gene‑wise shrinkage (optional, but keeps column‑wise totals realistic)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 8️⃣  Global rescaling – enforce the exact total count budget of the input
    # -----------------------------------------------------------------
    total_original = X_raw.sum()
    total_imputed = X_imputed.sum()
    if total_imputed > 0:
        global_factor = total_original / total_imputed
        X_imputed = X_imputed * global_factor

    # -----------------------------------------------------------------
    # 9️⃣  Blend a tiny fraction of the raw counts (pre‑denoise) – keeps rare genes alive
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # -----------------------------------------------------------------
    # 🔟  Hard threshold – push sub‑single‑molecule values to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure numerical cleanliness
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        mse_dummy = "—"   # Not computed here – evaluation is external
        print(
            f"[magic_denoise] finished – shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
