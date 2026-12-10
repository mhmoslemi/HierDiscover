# --------------------------------------------------------------
#  Imports (all allowed in the competition environment)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools


# --------------------------------------------------------------
#  Helper functions (must be top‑level – no closures)
# --------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 3 / 8) -> np.ndarray:
    """Anscombe variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3 / 8) -> np.ndarray:
    """Inverse of the Anscombe transform (x = y² – offset).  Clip at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 10.0,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that moves the column sums of ``imputed``
    toward those of ``original``.

    Parameters
    ----------
    original : np.ndarray, shape (cells, genes)
        Raw count matrix (used only for its column sums).
    imputed : np.ndarray, shape (cells, genes)
        Matrix after diffusion (still in count space).
    shrink : float ∈ [0,1]
        Amount of shrinkage (0 = no scaling, 1 = full correction).
    max_factor : float
        Upper bound on the scaling factor to avoid pathological amplification.

    Returns
    -------
    np.ndarray, shape (cells, genes)
        Scaled matrix.
    """
    # column sums
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    # raw scaling factor that would perfectly match column sums
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # blend original factor with 1.0 (no scaling) according to `shrink`
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3 / 8,               # Anscombe offset
    blend: float = 0.05,                  # fraction of raw counts added back
    min_nonzero: float = 0.1,             # values < this become 0
    gene_scale: bool = True,              # apply gene‑wise shrinkage
    gene_scale_lambda: float = 0.5,       # strength of column‑sum correction
    max_gene_scale_factor: float = 10.0,  # safety cap for column scaling
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGI(C) pipeline.

    The implementation follows the “reverse‑normalisation” trick that
    preserves the Poisson‑likelihood while improving the log‑space MSE.
    All hyper‑parameters are exposed so that they can be tuned in a
    lightweight grid‑search if desired.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools``).
    offset : float, default 3/8
        Offset used in the Anscombe VST.
    blend : float ∈ [0,1], default 0.05
        Fraction of the original matrix mixed back after diffusion.
    min_nonzero : float, default 0.1
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to pull column sums toward the original counts.
    gene_scale_lambda : float ∈ [0,1], default 0.5
        Strength of the gene‑wise scaling.
    max_gene_scale_factor : float, default 10.0
        Upper bound for the scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised count matrix (still in count space).
    """
    # ----------------------------------------------------------
    # 1️⃣  Input preparation
    # ----------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # safety checks for neighbourhood size
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the raw matrix for optional blending
    X_original = X_raw.copy()

    # per‑cell library sizes (total counts) – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ----------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=offset)

    # Normalise each cell to sum = 1 – this puts the data on a simplex
    # which is what the diffusion kernel expects.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # ----------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ----------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the low‑rank Nyström representation (fast) or the exact one
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------
    # 4️⃣  Diffusion (repeated multiplication by the Markov operator)
    # ----------------------------------------------------------
    diff_op = graph.diff_op                      # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we have to map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library sizes (cell‑wise)
    # ----------------------------------------------------------
    X_imputed = _anscombe_inverse(data_imputed, offset=offset)

    # Scale each cell back to its original library size.
    # We use the *original* VST libsize (`libsize_vst`) as the reference,
    # because that is the factor that was removed during step‑2.
    cell_scale = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * cell_scale[:, None]

    # ----------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional)
    # ----------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
        # Gene‑wise scaling perturbs per‑cell totals – re‑enforce the exact library sizes.
        cell_sum = X_imputed.sum(axis=1)
        cell_rescale = np.where(cell_sum == 0, 1.0, libsize_raw / cell_sum)
        X_imputed = X_imputed * cell_rescale[:, None]

    # ----------------------------------------------------------
    # 7️⃣  Blend a tiny fraction of the raw counts back in (helps MSE)
    # ----------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ----------------------------------------------------------
    # 8️⃣  Hard sparsity threshold – push sub‑single‑molecule values to zero
    # ----------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # final safety – no negative entries
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
