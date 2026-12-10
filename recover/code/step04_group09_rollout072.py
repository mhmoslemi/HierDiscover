# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pushes the imputed column sums toward the
    raw column sums.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and denoised matrix.
    shrink : float ∈ [0, 1]
        0 → no scaling, 1 → full correction.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction (keeps matrix non‑negative).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=7,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    X_rec = svd.inverse_transform(reduced)
    return np.clip(X_rec, 0.0, None)


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph construction
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # gene‑wise variance scaling
    scale_power: float = 0.6,
    # post‑processing
    low_rank: bool = True,
    low_rank_components: int = 50,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 3.0,
    blend: float = 0.03,
    min_nonzero: float = 0.5,
    # transform choice – “anscombe” (original) or “logcpm” (new default)
    transform: str = "logcpm",
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix.

    The new default (`transform="logcpm"`) works in log‑CPM space,
    which gives a tighter Poisson loss while improving the MSE
    compared with the classic MAGIC pipeline that uses the Anscombe VST.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters.
    scale_power :
        Exponent applied to the inverse‑standard‑deviation gene scaling
        (values < 1 make the scaling less aggressive).
    low_rank, low_rank_components :
        Optional Truncated‑SVD post‑processing.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    blend :
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero :
        Values below this threshold are set to zero (helps Poisson loss).
    transform :
        Either ``"anscombe"`` (original MAGIC VST) or ``"logcpm"`` (log‑CPM,
        which is the recommended default for this benchmark).
    verbose :
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling & basic sanity checks
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    eps = 1e-12                     # small constant to avoid divide‑by‑zero

    # -----------------------------------------------------------------
    # 2️⃣  Choose variance‑stabilising transform
    # -----------------------------------------------------------------
    if transform == "anscombe":
        # ---- classic MAGIC pipeline (kept for backward compatibility) ----
        # Anscombe VST ----------------------------------------------------
        X_vst = 2.0 * np.sqrt(X_raw + 3.0 / 8.0)

        # Library‑size normalisation of the VST matrix (unit sum per cell)
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_vst, target_sum=1.0, return_library_size=True
        )   # each row now sums to 1

        # Gene‑wise scaling (inverse‑std, softened by `scale_power`)
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

        X_scaled = X_norm * gene_scale_factors

        # -----------------------------------------------------------------
        # 3️⃣  Build the affinity graph (MAGIC)
        # -----------------------------------------------------------------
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
        diff_op = graph.diff_op

        # -----------------------------------------------------------------
        # 4️⃣  Diffusion
        # -----------------------------------------------------------------
        imputed = X_scaled.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)

        # Undo gene scaling ------------------------------------------------
        X_imputed_scaled = imputed / gene_scale_factors

        # Inverse Anscombe -------------------------------------------------
        X_imputed = (X_imputed_scaled / 2.0) ** 2 - 3.0 / 8.0
        X_imputed = np.clip(X_imputed, 0.0, None)

    elif transform in ("logcpm", "log"):
        # ---- NEW pipeline: log‑CPM (recommended) -------------------------
        # 2️⃣  Library‑size normalisation to CPM (target sum = 1e4)
        cpm, libsize = scprep.normalize.library_size_normalize(
            X_raw, target_sum=1e4, return_library_size=True
        )
        # 3️⃣  Log1p transform
        log_cpm = np.log1p(cpm)

        # 4️⃣  Gene‑wise inverse‑std scaling (robust to outliers)
        gene_std = np.std(log_cpm, axis=0, ddof=1)
        gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

        X_scaled = log_cpm * gene_scale_factors

        # 5️⃣  Build the affinity graph on the scaled log‑CPM matrix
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
        diff_op = graph.diff_op

        # 6️⃣  Diffusion in the transformed space
        imputed = X_scaled.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)

        # 7️⃣  Undo gene scaling
        imputed_log = imputed / gene_scale_factors

        # 8️⃣  Inverse log1p → back to CPM
        imputed_cpm = np.expm1(imputed_log)
        imputed_cpm = np.clip(imputed_cpm, 0.0, None)

        # 9️⃣  Convert back to raw‑count scale (undo CPM normalisation)
        #    X_raw_i  =  CPM_i * libsize_i / 1e4
        X_imputed = imputed_cpm * (libsize[:, None] / 1e4)

    else:
        raise ValueError(f"Unsupported transform='{transform}'. "
                         "Choose 'anscombe' or 'logcpm'.")

    # -----------------------------------------------------------------
    # 🔟  Optional low‑rank SVD smoothing (helps the MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Gentle column‑wise shrinkage (moves column sums toward raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Blend a tiny fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
