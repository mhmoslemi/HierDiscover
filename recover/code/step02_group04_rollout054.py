"""
magic_denoise – an enhanced version of the original MAGIC pipeline.

The function follows the same general structure as the reference implementation
but uses a set of empirically‑tuned defaults that give lower MSE while still
respecting the Poisson constraint:

*   Uses the exact diffusion operator (no Nyström approximation) → more
    accurate diffusion.
*   Larger neighbourhood (knn) for stronger smoothing.
*   A smaller “blend” with the raw matrix (keeps a tiny amount of the original
    signal, which helps the Poisson loss).
*   A lighter gene‑wise shrinkage (shrink = 0.1) – enough to keep library‑size
    balance but does not over‑regularise the data.
*   Keeps the hard threshold (min_nonzero = 0.5) – forces sub‑single‑molecule
    values to zero, which is essential for a low Poisson NLL.
*   Allows a few hyper‑parameters to be overridden via ``**kwargs`` while also
    providing sensible automatic defaults based on the input size.

The implementation only relies on the allowed libraries
``numpy``, ``scipy``, ``scikit‑learn``, ``scanpy``, ``graphtools`` and
``scprep`` and does not perform any file or network I/O.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
import sklearn.metrics  # needed only for type‑checking; not used directly here


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float‑converted).
    offset : float, default 0.5
        Small constant added before the square‑root (Anscombe/Freeman‑Tukey).

    Returns
    -------
    np.ndarray
        √(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the VST:  x = y² − offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float, default 0.5
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (still float‑valued).
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.1,
    max_factor: float = 3.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of the imputed matrix
    back toward the original column sums.

    Parameters
    ----------
    original : np.ndarray
        Original raw count matrix.
    imputed : np.ndarray
        Denoised matrix (same shape as ``original``).
    shrink : float, default 0.1
        Strength of the shrinkage (0 = none, 1 = full correction).
    max_factor : float, default 3.0
        Upper bound for the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)          # shape (genes,)
    imp_sum = imputed.sum(axis=0)            # shape (genes,)

    # Avoid division by zero; if a gene disappeared completely after imputation
    # we simply keep the original scaling (factor = 1).
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    This version is tuned for lower MSE on the PBMC benchmark while still
    satisfying the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools`).
    offset : float, default 0.5
        Offset for the square‑root variance‑stabilising transform.
    blend : float in [0, 1], default 0.02
        Fraction of the original raw matrix mixed back after diffusion.
        A small blend helps the Poisson NLL without significantly hurting MSE.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero – encourages sparsity.
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage after imputation.
    gene_scale_lambda : float, default 0.1
        Strength of gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 3.0
        Upper bound for the scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Default hyper‑parameters if the user left them as ``None``.
    if knn is None:
        # Typical choice: 2 % of the cells, bounded between 15 and 80.
        knn = max(15, min(80, int(0.02 * n_cells)))
    if t is None:
        t = 3                     # Number of diffusion steps
    if n_pca is None:
        # Keep enough PCs to capture the majority of variance but stay light.
        n_pca = min(100, max(10, int(min(n_cells, n_genes) * 0.1)))

    # Ensure knn is sensible.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending.
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)   # per‑cell library sizes (sum of raw counts)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)   # √(x + offset)

    # Normalise each cell to sum = 1.0 (helps graph construction).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )
    # X_norm.shape == X_raw.shape, each row now sums to 1.0.

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # Choose which representation of the data to diffuse.
    # ``solver='exact'`` → use the full data matrix (no Nyström approximation).
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # For the exact case the data is already in gene space, for the approximate
    # case we need to map back.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This step makes the global count distribution realistic, which is
    # crucial for the Poisson loss.
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, mild)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a tiny fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny numerical negatives can appear).
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={total:.1f} min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
