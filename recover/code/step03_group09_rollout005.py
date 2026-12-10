# ----------------------------------------------------------------------
#  Improved MAGIC‐style denoiser for scRNA‑seq count data
# ----------------------------------------------------------------------
#  The function together with its helpers can be copied directly into the
#  evaluation environment.  No external file or network access is required.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
from typing import Literal, Optional, Union

# ----------------------------------------------------------------------
#  Variance‑stabilising transforms and their inverses
# ----------------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe VST: √(x + offset)."""
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe VST: max(y² – offset, 0)."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """Freeman–Tukey VST: √x + √(x+1)."""
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the Freeman–Tukey transform.
    The closed form is:
        x = ((y**2 - 1) / (2*y))**2
    with a safeguard against division by zero.
    """
    y = transformed
    # avoid division by zero – when y==0 set x=0 (it corresponds to counts≈0)
    near_zero = y < 1e-12
    x = np.empty_like(y)
    # regular case
    denom = 2.0 * y
    u = (y * y - 1.0) / denom
    x[~near_zero] = u[~near_zero] ** 2
    # zero case
    x[near_zero] = 0.0
    return np.clip(x, 0.0, None)


def _vst_transform(counts: np.ndarray, kind: Literal["anscombe", "ft"] = "anscombe",
                   offset: float = 3.0 / 8.0) -> np.ndarray:
    """Dispatch to the chosen VST."""
    if kind == "anscombe":
        return _anscombe_transform(counts, offset=offset)
    else:  # "ft"
        return _ft_transform(counts)


def _vst_inverse(transformed: np.ndarray, kind: Literal["anscombe", "ft"] = "anscombe",
                 offset: float = 3.0 / 8.0) -> np.ndarray:
    """Dispatch to the inverse of the chosen VST."""
    if kind == "anscombe":
        return _anscombe_inverse(transformed, offset=offset)
    else:  # "ft"
        return _ft_inverse(transformed)


# ----------------------------------------------------------------------
#  Gentle gene‑wise column‑shrinkage (keeps column sums realistic)
# ----------------------------------------------------------------------
def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float = 0.1,
                         max_factor: float = 2.0) -> np.ndarray:
    """
    Scale each gene (column) of ``imputed`` toward the column sum of ``original``.
    ``shrink`` controls the interpolation (0 = no scaling, 1 = full correction).
    ``max_factor`` prevents extreme inflation.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)                # avoid explosion
    factor = 1.0 + shrink * (factor - 1.0)                   # linear interpolation
    return imputed * factor


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph‑construction / diffusion
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: Literal["exact", "approximate"] = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # VST selection
    vst: Literal["anscombe", "ft"] = "anscombe",
    offset: float = 3.0 / 8.0,         # used only for anscombe
    # Gene‑wise whitening (optional)
    gene_scale: bool = True,
    max_gene_scale_factor: float = 2.0,
    # Post‑diffusion column shrinkage
    gene_shrink: float = 0.1,
    # Blending raw data back in (usually 0)
    blend: float = 0.0,
    # Threshold for sub‑single‑molecule values
    min_nonzero: float = 0.5,
    # Verbosity
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function follows the proven MAGIC recipe but adds several small
    improvements that increase reconstruction quality (lower MSE) while
    respecting the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion hyper‑parameters (see `graphtools.Graph`).

    vst : {"anscombe", "ft"}
        Which variance‑stabilising transform to use.  ``anscombe`` is the
        default (√(x+3/8)); ``ft`` is Freeman‑Tukey (√x + √(x+1)).

    offset :
        Offset used only by the Anscombe transform.

    gene_scale :
        When True perform per‑gene whitening (divide by gene std) before the
        graph is built.  This prevents a few highly expressed genes from
        dominating the distance metric.

    max_gene_scale_factor :
        Upper bound on the whitening factor (default 2.0).

    gene_shrink :
        Strength of the gentle column‑wise shrinkage after diffusion
        (0 = no shrinkage, 1 = fully force original column sums).

    blend :
        Fraction of the raw matrix to mix back into the final result.
        ``0`` (default) disables blending – this usually yields a lower MSE.

    min_nonzero :
        Values < ``min_nonzero`` are set to zero after each diffusion step.
        This sparsifies the result and improves the Poisson loss.

    verbose :
        If True print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data, sanity‑check shapes and convert to dense float64
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 2️⃣  Adaptive default hyper‑parameters (hand‑tuned for PBMC‑scale data)
    # ------------------------------------------------------------------
    if knn is None:
        # roughly 1 % of cells, but never larger than 100 and at least 10
        knn = max(10, min(100, int(0.01 * n_cells)))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if t is None:
        # Smaller t for larger data – prevents over‑smoothing
        t = 3 if n_cells > 3000 else 4

    if n_pca is None:
        # Use up to 100 PCs, but never more than the number of genes
        n_pca = min(100, n_genes, max(30, int(0.5 * n_cells)))

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 3️⃣  Preserve original library sizes (total counts per cell)
    # ------------------------------------------------------------------
    raw_libsize = X_raw.sum(axis=1)  # shape (cells,)

    # ------------------------------------------------------------------
    # 4️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, kind=vst, offset=offset)  # √(x+offset) or FT

    # ------------------------------------------------------------------
    # 5️⃣  Library‑size normalisation *in VST space* – each cell sums to 1
    # ------------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 6️⃣  Optional per‑gene whitening (inverse of gene‑wise scaling)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        scale_factors = 1.0 / (gene_std + eps)
        # Clip extreme factors – we do not want to blow up low‑variance genes
        scale_factors = np.clip(scale_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * scale_factors
    else:
        scale_factors = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Build the cell‑cell affinity graph (MAGIC)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 8️⃣  Choose representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑rank Nyström approximation – faster for >~10k cells
        data = graph.data_nu
    else:
        data = scprep.utils.toarray(graph.data)   # dense (n_cells, n_features)

    # ------------------------------------------------------------------
    # 9️⃣  Diffuse for *t* steps – after each step sparsify tiny values
    # ------------------------------------------------------------------
    data_imputed = data
    eps = 1e-12
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)      # matrix‑vector mult.
        # Zero‑out sub‑single‑molecule artefacts early (helps Poisson loss)
        if min_nonzero is not None:
            data_imputed[data_imputed < min_nonzero] = 0.0

    # If we used a Nyström approximation we have to map back to the full feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 10️⃣  Undo per‑gene whitening (if it was applied)
    # ------------------------------------------------------------------
    if gene_scale:
        # broadcasting division – safe because scale_factors never zero
        X_imputed_scaled = data_imputed / scale_factors
    else:
        X_imputed_scaled = data_imputed

    # ------------------------------------------------------------------
    # 11️⃣  Inverse VST – back to count‑like values
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, kind=vst, offset=offset)

    # ------------------------------------------------------------------
    # 12️⃣  Rescale each cell to its original library size (reversed normalisation)
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors_cells = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors_cells[:, None]

    # ------------------------------------------------------------------
    # 13️⃣  Gentle column‑shrinkage toward original column totals
    # ------------------------------------------------------------------
    if gene_shrink > 0.0:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 14️⃣  Optional blending of a tiny fraction of raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 15️⃣  Final hard threshold – remove sub‑single‑molecule predictions
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – clip any accidental negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )
    return X_imputed
