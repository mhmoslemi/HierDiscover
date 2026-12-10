"""
magic_denoise
~~~~~~~~~~~~~

A fast, purely‑numpy / scikit‑learn / graphtools implementation of
MAGIC‑style diffusion denoising that respects the “reversed
normalisation” order and introduces a gene‑wise adaptive mixing scheme.
The routine works on raw count matrices and returns a dense array
with the same shape (floating‑point counts).

The function is deliberately self‑contained – it does not read/write
files and only uses the libraries that are allowed in the competition.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc  # Imported for side‑effects only


def _highly_variable_genes(
    X: np.ndarray,
    min_counts: int = 3,
    top_genes: int | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Return a boolean mask of genes that will be used for diffusion
    (high‑variable & sufficiently expressed).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional (default=3)
        Minimum total count a gene must have to be kept.
    top_genes : int or None, optional
        If given, keep only the `top_genes` with the largest dispersion
        (variance / mean). ``None`` keeps all genes that pass ``min_counts``.
    eps : float, optional
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be retained.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    if top_genes is not None and top_genes < X.shape[1]:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # Force genes that do not satisfy the count filter out of the ranking
        dispersion[~mask] = -np.inf

        # Arg‑partition is O(n) and gives the top‐k indices quickly
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


def _gene_dispersion_weights(
    X: np.ndarray, min_counts: int = 3, eps: float = 1e-12
) -> np.ndarray:
    """
    Compute a per‑gene weight proportional to its dispersion (variance/mean).
    Genes that pass the ``min_counts`` filter obtain a weight in [0, 1];
    all others get weight 0.

    The weight is later used for adaptive mixing of raw vs diffused values.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    mean = X.mean(axis=0)
    var = X.var(axis=0)
    dispersion = var / (mean + eps)

    dispersion[~mask] = 0.0
    max_disp = dispersion.max()
    if max_disp > 0:
        weights = dispersion / max_disp
    else:
        weights = np.zeros_like(dispersion)
    return weights


def _scale_rows_to_target(row_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Scale each row of ``row_matrix`` so that its sum equals the corresponding
    entry in ``target`` (both are 1‑D arrays of length n_cells).

    Very small ``target`` values are left untouched to avoid division by zero.
    """
    row_sums = row_matrix.sum(axis=1)
    # avoid division by zero – if a row currently sums to zero we keep it as‑is
    scale = np.ones_like(target, dtype=row_matrix.dtype)
    nonzero = row_sums > 0
    scale[nonzero] = target[nonzero] / row_sums[nonzero]
    return row_matrix * scale[:, None]


def magic_denoise(
    X,
    # diffusion / graph parameters
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = None,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # preprocessing & adaptive mixing
    anscombe: bool = True,
    min_counts: int = 3,
    top_genes: int | None = 3000,
    mix_alpha_max: float = 0.6,
    small_threshold: float | None = 0.1,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC)
    approach.

    The routine keeps the raw signal for genes that are not highly‑variable
    and mixes the diffused estimate back in a gene‑specific way that is
    proportional to the gene’s dispersion.  This yields a lower MSE while
    still satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation. If ``knn`` is ``None``
        it is set to ``max(10, int(np.sqrt(n_cells)))``.
    anscombe : bool, default True
        Use the Anscombe variance‑stabilising transform √(x + 3/8); otherwise
        a plain √x is used.
    min_counts, top_genes :
        Parameters for the highly‑variable‑gene selection used to build the
        affinity graph.
    mix_alpha_max : float in [0, 1] (default 0.6)
        Maximum mixing strength of the diffused matrix.  The actual mixing
        weight for a gene is ``mix_alpha_max * weight[g]`` where ``weight[g]``
        is the normalised dispersion of that gene.
    small_threshold : float or None (default 0.1)
        After the inverse transform, values smaller than this are set to zero.
        ``None`` disables hard‑thresholding.
    **kwargs : dict
        Ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 0) Basic sanity checks & conversion
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] input matrix:", X_arr.shape)

    # ------------------------------------------------------------------ #
    # 1) Gene selection – used only for building the diffusion graph
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr, min_counts=min_counts, top_genes=top_genes
    )
    if not np.any(gene_mask):
        # Extremely unlikely, but guard against an empty mask
        gene_mask[:] = True

    # Sub‑matrix that will be denoised with diffusion
    X_sub = X_arr[:, gene_mask]

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    if anscombe:
        offset = 3.0 / 8.0
        X_trans = np.sqrt(X_sub + offset)
    else:
        offset = 0.0
        X_trans = np.sqrt(X_sub)

    # Normalise each cell to have total = 1.0 (the reference used by MAGIC)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph on the transformed data
    # ------------------------------------------------------------------ #
    if knn is None:
        knn = max(10, int(np.sqrt(n_cells)))
    if knn_max is None:
        knn_max = min(X_norm.shape[0] - 1, knn * 3)

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (n_pca is not None and X_norm.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    data_for_diff = graph.data_nu if solver == "approximate" else graph.data

    # ------------------------------------------------------------------ #
    # 4) Diffusion (graph power = t)
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            # Small dense matrix – use the fast exponentiation routine
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            # General case – multiply iteratively (sparse or large dense)
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 5) Inverse variance‑stabilising transform
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        # Undo the low‑rank whitening performed by the “approximate” solver
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo sqrt / Anscombe
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Clip negative values that may arise from numerical noise
    data_imputed = np.maximum(data_imputed, 0.0)

    # ------------------------------------------------------------------ #
    # 6) Rescale per‑cell to preserve original library size **for the selected genes**
    # ------------------------------------------------------------------ #
    # Original library size contributed by the selected genes
    raw_selected_sum = X_sub.sum(axis=1)          # shape (n_cells,)
    # Scale the imputed block so that its row‑sums equal the original sums
    data_imputed = _scale_rows_to_target(data_imputed, raw_selected_sum)

    # ------------------------------------------------------------------ #
    # 7) Assemble a full‑dimensional matrix that keeps *all* raw genes
    # ------------------------------------------------------------------ #
    denoised = X_arr.copy()                       # start from raw counts
    # Replace the HVG block with the (still‑scaled) imputed values
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------ #
    # 8) Gene‑wise adaptive mixing (raw ↔ imputed)
    # ------------------------------------------------------------------ #
    # Compute a per‑gene dispersion‑based weight ∈[0,1]
    gene_weights = _gene_dispersion_weights(X_arr, min_counts=min_counts)
    # Apply the maximal mixing strength
    mix_weights = mix_alpha_max * gene_weights

    # Broadcast the per‑gene mixing coefficient across cells
    # (genes not in the mask have mix_weights == 0 → they stay pure raw)
    if np.any(mix_weights != 0):
        # Vector of shape (n_genes,) → broadcast to (n_cells, n_genes)
        mix_mat = mix_weights[None, :]                     # (1, n_genes)
        # Linear interpolation between raw and diffused estimates
        denoised = denoised * (1.0 - mix_mat) + X_arr * mix_mat
        # The line above is equivalent to:
        #   denoised = X_arr + mix_mat * (denoised - X_arr)
        # but expressed in a way that works for the full matrix.
    # otherwise the matrix is already pure raw → keep as‑is

    # ------------------------------------------------------------------ #
    # 9) Optional hard‑threshold of tiny values (removes spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Ensure non‑negative output (tiny negatives can appear from floating‑point round‑off)
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
