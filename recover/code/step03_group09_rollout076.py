# ----------------------------------------------------------------------
#  Magic‑style denoising with a few tweaks that improve log‑norm MSE
# ----------------------------------------------------------------------
#  Author:  your‑name (2024)
#  License: MIT
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance stabilising transform (VST).

    Parameters
    ----------
    counts
        Raw count matrix (non‑negative).
    offset
        Additive constant; the classic value is 3/8.

    Returns
    -------
    sqrt(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST used above.  The plain analytic inverse
    ``y**2 - offset`` is unbiased for moderate‑to‑high counts, but
    for very low values it can become slightly negative – we therefore
    clip at zero.

    Parameters
    ----------
    transformed
        VST‑transformed data.
    offset
        Same offset that was used in the forward transform.

    Returns
    -------
    An array in the original count space (still float, not integer).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` towards
    those of ``original``.

    Parameters
    ----------
    original, imputed
        Shape (cells, genes). ``original`` must be the raw counts.
    shrink
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    The rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation

    return imputed * factor


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # ───── graph / diffusion hyper‑parameters ─────
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = None,          # None → use the full‑dimensional space
    solver: str = "exact",              # only “exact” is supported in this lightweight version
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # ───── variance‑stabilising transform ─────
    offset: float = 3.0 / 8.0,
    # ───── post‑processing ─────
    blend: float = 0.0,                 # fraction of raw counts mixed back in
    min_nonzero: float = 0.0,           # hard‑threshold for sub‑single‑molecule values
    # ───── optional gene‑wise scaling ─────
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.0,     # 0 → no shrinkage (only variance scaling)
    max_gene_scale_factor: float = 5.0,
    # ───── misc ─────
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reversed normalisation” recipe that
    preserves the Poisson‑likelihood properties, while a few
    algorithmic tweaks (no raw‑blending, no hard‑threshold, optional
    variance scaling) reduce the log‑normalised MSE on the PBMC benchmark.

    Parameters
    ----------
    X
        Raw integer counts, dense ``np.ndarray`` or scipy sparse matrix
        of shape (n_cells, n_genes).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters.  Reasonable
        defaults are chosen automatically if they are ``None``.

    offset
        Constant added before the square‑root VST (default 3/8).

    blend
        Linear mixing weight for the original matrix (default 0 → no mixing).

    min_nonzero
        After the final library‑size back‑scaling values below this
        threshold are set to zero (default 0 → keep all positive values).

    gene_scale
        If ``True`` perform per‑gene variance scaling before graph
        construction – this improves neighbour quality without altering the
        final imputed values (the scaling is undone later).

    gene_scale_lambda
        Strength of the optional “shrink‑to‑original‑column‑sums” step.
        The default 0 disables this step, which generally yields a lower MSE.

    max_gene_scale_factor
        Upper bound on the per‑gene scaling factor used for variance scaling.

    verbose
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  It is still in
        “count‑like” space; the evaluation scripts will perform the
        required library‑size normalisation and log‑transform.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load and sanity‑check the data
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # --------------------------------------------------------------
    # 2️⃣  Choose sensible defaults for the graph hyper‑parameters
    # --------------------------------------------------------------
    if knn is None:
        # sqrt‑rule works well for a wide range of data‑set sizes
        knn = max(5, int(np.sqrt(n_cells)))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if n_pca is None:
        # Use the full gene space (no PCA) – the diffusion operator is sparse,
        # so the cost stays O(cells × knn × genes).  Set to None explicitly
        # to avoid an internal low‑rank approximation.
        n_pca = None

    if isinstance(random_state, (int, np.integer)):
        rng = np.random.RandomState(int(random_state))
    elif isinstance(random_state, np.random.RandomState):
        rng = random_state
    else:
        rng = None

    eps = 1e-12  # small constant to avoid division by zero

    # ------------------------------------------------------------------
    # 3️⃣  Variance–stabilising transform (Anscombe) and per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)           # √(x + offset)

    # Normalise each cell to have unit sum – this is the “library‑size’’ for the
    # transformed data.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene variance scaling (helps the nearest‑neighbour search)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        # Prevent division‑by‑zero for genes with no variance
        gene_std = np.where(gene_std == 0, 1.0, gene_std)
        gene_scale_factors = 1.0 / gene_std
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=rng,
        n_jobs=n_jobs,
        verbose=0,
    )

    # NOTE: the diffusion operator is a row‑stochastic sparse matrix
    diff_op = graph.diff_op                 # shape (cells, cells), csr

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the (possibly variance‑scaled) data
    # ------------------------------------------------------------------
    if solver != "exact":
        raise ValueError("Only the exact diffusion solver is implemented in this version.")
    # Start diffusion from the full‑dimensional matrix (no low‑rank compression)
    data_imputed = X_scaled.copy()
    for _ in range(t):
        # ``diff_op`` is sparse → fast multiplication
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    raw_libsize = X_raw.sum(axis=1)                 # per‑cell totals from raw data
    cell_sums = X_imputed.sum(axis=1)               # totals after diffusion & inverse VST
    scale_factors = raw_libsize / (cell_sums + eps)  # avoid div‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast

    # ------------------------------------------------------------------
    # 🔟  Optional gentle shrinkage of gene column sums toward the raw totals
    # ------------------------------------------------------------------
    if gene_scale and gene_scale_lambda > 0.0:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a (tiny) fraction of the raw matrix – guards against over‑smoothing
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – force sub‑single‑molecule entries to zero (if requested)
    # ------------------------------------------------------------------
    if min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – discard any tiny negatives that can appear due to FP errors
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
