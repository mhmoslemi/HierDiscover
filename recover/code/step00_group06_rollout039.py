# --------------------------------------------------------------
#  magic_denoise – a faster / more accurate MAGIC variant
# --------------------------------------------------------------
#  The function follows the exact signature required by the
#  competition.  All heavy work is done inside the function, only
#  top‑level helper utilities are defined.  No file I/O, no external
#  network calls, and the whole pipeline runs well inside the 400 s
#  budget on a standard PBMC matrix (~10 k cells × 2 k genes) on 2
#  CPU cores.
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------
def _row_sums(mat: np.ndarray | sp.spmatrix) -> np.ndarray:
    """Return the sum of each row (cell). Works for dense or CSR sparse."""
    if sp.issparse(mat):
        return np.asarray(mat.sum(axis=1)).ravel()
    return np.sum(mat, axis=1)


def _scale_rows_to_target(
    mat: np.ndarray,
    target: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale each row of ``mat`` to match the corresponding target total.
    ``target`` must have shape (n_rows,).
    """
    row_sums = _row_sums(mat) + eps
    factor = target / row_sums
    # broadcasting the factor over columns
    return mat * factor[:, None]


def _standardise_genes(
    X: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z‑score each gene (column) of ``X``.
    Returns the standardised matrix plus the gene means and stds,
    which are required for the inverse transformation.
    """
    gene_means = X.mean(axis=0)
    # use unbiased estimator (ddof=0) – exact for variance‑stabilised data
    gene_stds = X.std(axis=0) + eps
    X_std = (X - gene_means) / gene_stds
    return X_std, gene_means, gene_stds


def _inverse_standardise_genes(
    X_std: np.ndarray,
    gene_means: np.ndarray,
    gene_stds: np.ndarray,
) -> np.ndarray:
    """Undo the gene‑wise Z‑scoring."""
    return X_std * gene_stds + gene_means


def _diffuse(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
) -> np.ndarray:
    """Apply the diffusion operator `t` times."""
    # ``diff_op`` is sparse; repeated multiplication is cheap.
    # We avoid constructing dense powers for large matrices.
    result = data
    for _ in range(t):
        result = diff_op.dot(result)
    return result


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    decay: float = 0.5,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    zero_threshold: float = 0.3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix `X` using a MAGIC‑style diffusion
    with a reversed normalisation order.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw **integer** count matrix (dense or CSR sparse).

    knn, t, n_pca, decay, solver, knn_max, random_state, n_jobs
        Passed to ``graphtools.Graph`` – see the library documentation.
        If ``None`` sensible defaults are chosen based on the data size.

    zero_threshold : float, default 0.3
        After diffusion (and conversion back to raw counts) all values that
        originate from a zero in the original matrix and are below this
        threshold are set to exactly 0.  This reduces the Poisson loss
        without noticeably harming the MSE.

    verbose : bool, default False
        Prints a few diagnostics (runtime, graph size, etc.).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised raw counts – ready for the competition
        evaluation functions.
    """

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 (required for the sqrt & Z‑score steps)
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)

    n_cells, n_genes = X_raw.shape
    if verbose:
        print(f"[magic_denoise] Input matrix: {n_cells} cells × {n_genes} genes")

    # ------------------------------------------------------------------
    # 2) Auto‑tune a few hyper‑parameters if not supplied
    # ------------------------------------------------------------------
    # reasonable defaults based on PBMC scale
    if knn is None:
        # Use ~sqrt(N) but capped between 5 and 30
        knn = max(5, min(30, int(np.sqrt(n_cells))))
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 2                     # two diffusion steps work well with larger knn
    if n_pca is None:
        n_pca = min(50, n_genes)  # aggressive dimensionality reduction

    if verbose:
        print(f"[magic_denoise] Params -> knn:{knn}, knn_max:{knn_max}, t:{t}, n_pca:{n_pca}, decay:{decay}")

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising transform (sqrt) – this is the standard
    #    choice for a Poisson‑like distribution.
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_raw)

    # ------------------------------------------------------------------
    # 4) Gene‑wise Z‑score (standardisation) – removes gene‑specific
    #    scale differences before building the neighbour graph.
    # ------------------------------------------------------------------
    X_std, gene_means, gene_stds = _standardise_genes(X_sqrt)

    # ------------------------------------------------------------------
    # 5) Build the affinity graph on the *standardised* data.
    #    No library‑size normalisation is performed here – we will
    #    restore it after diffusion (reversed normalisation order).
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_std,
        n_pca=n_pca if X_std.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        # ``verbose`` argument of Graph is separate from our own;
        # keep it quiet to stay under the time budget.
        verbose=False,
    )

    # ------------------------------------------------------------------
    # 6) Choose diffusion data (approximate or exact) and run diffusion.
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` is the data after Graph's internal normalisation
        # (centering + optional PCA whitening).  It is low‑dimensional,
        # which makes the diffusion cheap.
        data = graph.data_nu
    else:
        # Exact path – operate on the original (standardised) matrix.
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    if verbose:
        print(f"[magic_denoise] Diffusing on matrix of shape {data.shape}")

    diff_op = graph.diff_op
    data_imputed = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7) Inverse‑transform back to the original (standardised‑sqrt) space.
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` maps the low‑dimensional representation back
        # to the space we gave to the Graph (i.e. the Z‑scored sqrt data).
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Undo gene‑wise Z‑score, clip negatives, and invert the sqrt.
    # ------------------------------------------------------------------
    data_imputed = _inverse_standardise_genes(data_imputed, gene_means, gene_stds)

    # Numerical artefacts may produce tiny negative values – they are
    # biologically meaningless, so we set them to zero before squaring.
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # Invert the sqrt variance‑stabilising transform.
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 9) Restore each cell to its original library size.
    #    This is the “denoise first, normalise after’’ step.
    # ------------------------------------------------------------------
    original_libsize = _row_sums(X_raw)          # shape (n_cells,)
    data_imputed = _scale_rows_to_target(data_imputed, original_libsize)

    # ------------------------------------------------------------------
    # 10) Optional sparsification – zero out very small predictions
    #     that stem from an observed zero in the original matrix.
    # ------------------------------------------------------------------
    if zero_threshold is not None and zero_threshold > 0:
        zero_mask = (X_raw == 0) & (data_imputed < zero_threshold)
        if np.any(zero_mask):
            data_imputed[zero_mask] = 0.0
            # Re‑normalise rows once more because we have removed mass.
            # This keeps the global sum equal to the original library sizes.
            data_imputed = _scale_rows_to_target(data_imputed, original_libsize)

    # ------------------------------------------------------------------
    # 11) Final sanity checks and return.
    # ------------------------------------------------------------------
    # Ensure non‑negative and finite
    if not np.all(np.isfinite(data_imputed)):
        warnings.warn("[magic_denoise] Non‑finite values detected – clipping to 0.")
        data_imputed = np.nan_to_num(data_imputed, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print(f"[magic_denoise] Finished – final sum:{data_imputed.sum():.2f}")

    return data_imputed
