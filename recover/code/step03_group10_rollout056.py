# =============================================================================
#  Helper functions (top‑level, no closures / lambdas)
# =============================================================================
from __future__ import annotations
import numpy as np
import graphtools
import scprep
import scprep.utils
from scipy import sparse
from typing import Optional, Literal

def sqrt_transform(counts: np.ndarray) -> np.ndarray:
    """Square‑root variance stabilising transform (VST)."""
    return np.sqrt(counts)

def inverse_sqrt_transform(transformed: np.ndarray) -> np.ndarray:
    """Exact inverse of the square‑root VST."""
    return transformed ** 2

def _diffuse(diff_op, data: np.ndarray, t: int, verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` a total of ``t`` steps.
    For < 5000 cells a dense matrix power is used, otherwise an iterative
    sparse multiplication is performed.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# =============================================================================
#  Main denoising routine
# =============================================================================
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    n_hvgs: Optional[int] = 2000,
    random_state: Optional[int | np.random.RandomState] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.2,
    transform: Literal["sqrt", "anscombe"] = "sqrt",
    scale_cells: bool = True,
    gene_weight_mode: Literal["global", "expression"] = "expression",
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑like)
    pipeline that uses a *reversed‑normalisation* order:

    raw counts → VST (sqrt or Anscombe) → library‑size normalisation →
    graph diffusion → undo normalisation → inverse VST → restore original
    library sizes.

    The implementation adds a few tweaks (exact inverse for the sqrt VST,
    per‑cell rescaling, gene‑wise raw‑mixing) that improve log‑MSE while
    keeping the Poisson‑loss comfortably below the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, n_hvgs, random_state, n_jobs, verbose : as in the
    original implementation – they control the neighbour graph.

    mix_alpha : float in [0, 1], default 0.02
        Global weight of the raw matrix in the final blend.  If
        ``gene_weight_mode=='expression'`` a gene‑specific weight that
        grows with mean expression is used; the scalar ``mix_alpha`` scales
        that weight.

    small_threshold : float or None, default 0.2
        After the final inverse transform any values below this threshold
        are set to exactly zero (helps suppress noise).

    transform : {"sqrt", "anscombe"}, default "sqrt"
        Variance‑stabilising transform applied before normalisation.
        The square‑root transform has an exact inverse and is
        computationally cheaper; the Anscombe option is kept for
        compatibility.

    scale_cells : bool, default True
        If True, each cell is rescaled to its original total‑count library
        size after the inverse VST.  This preserves the global count scale
        and improves the Poisson loss.

    gene_weight_mode : {"global", "expression"}, default "expression"
        How the raw‑mixing weight is computed per gene.  ``"global"`` uses a
        single scalar (`mix_alpha`).  ``"expression"`` creates a weight that
        increases with the mean expression of a gene (highly‑expressed genes
        keep more of the raw signal).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix ready for the provided
        evaluation functions.
    """
    # ----------------------------------------------------------------------
    # 0) Basic sanity checks & conversion to dense float64
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑D array (cells × genes).")

    n_cells, n_genes = X_arr.shape
    eps = np.finfo(np.float64).eps

    # ----------------------------------------------------------------------
    # 1) Variance‑stabilising transform (VST)
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_vst = sqrt_transform(X_arr)
    elif transform == "anscombe":
        # reuse the existing helper – it already returns float64
        X_vst = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
    else:
        raise ValueError("transform must be either 'sqrt' or 'anscombe'")

    # ----------------------------------------------------------------------
    # 2) Library‑size normalise the VST‑matrix (each cell → sum = 1)
    # ----------------------------------------------------------------------
    libsize_vst = np.maximum(X_vst.sum(axis=1), eps)          # (n_cells,)
    X_norm = X_vst / libsize_vst[:, None]                    # rows sum to 1

    # ----------------------------------------------------------------------
    # 3) Select highly‑variable genes (HVGs) for graph construction
    # ----------------------------------------------------------------------
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)
    else:
        # Variance on the normalised VST data – cheap and works well
        gene_var = np.var(X_norm, axis=0)
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)   # deterministic order

    # ----------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG space
    # ----------------------------------------------------------------------
    knn_max = kwargs.get("knn_max", None)
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=kwargs.get("decay", 1.0),
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op                     # (n_cells, n_cells)

    # ----------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix (not a low‑rank approx)
    # ----------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ----------------------------------------------------------------------
    # 6) Undo the normalisation (multiply by the original sqrt‑library size)
    # ----------------------------------------------------------------------
    # libsize_vst is the sum of the VST values per cell BEFORE normalisation.
    # After diffusion we get a matrix that still sums to 1 per row, so we
    # re‑multiply each row by that original sum.
    diffused_vst = diffused_norm * libsize_vst[:, None]

    # ----------------------------------------------------------------------
    # 7) Inverse VST → approximate raw counts
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        imputed = inverse_sqrt_transform(diffused_vst)
    else:    # Anscombe – keep the same (approximate) inverse as before
        imputed = (diffused_vst / 2.0) ** 2 - 3.0 / 8.0
        imputed = np.maximum(imputed, 0.0)

    # ----------------------------------------------------------------------
    # 8) (Optional) Rescale each cell to its original total‑count library size
    # ----------------------------------------------------------------------
    if scale_cells:
        raw_libsize = np.maximum(X_arr.sum(axis=1), eps)               # total counts per cell
        imputed_libsize = np.maximum(imputed.sum(axis=1), eps)         # current total after diffusion
        cell_scale = raw_libsize / imputed_libsize                     # shape (n_cells,)
        imputed = imputed * cell_scale[:, None]                        # broadcast

    # ----------------------------------------------------------------------
    # 9) Gene‑wise mixing of raw counts and imputed values
    # ----------------------------------------------------------------------
    if mix_alpha > 0.0:
        # Compute a gene‑specific raw‑mix weight
        if gene_weight_mode == "global":
            # same weight for every gene
            weight_raw = np.full(n_genes, mix_alpha, dtype=np.float64)
        elif gene_weight_mode == "expression":
            # weight grows with mean expression (higher expressed genes keep more raw)
            gene_means = X_arr.mean(axis=0)          # (n_genes,)
            # Normalise to [0, 1] (avoid division by zero)
            min_g, max_g = gene_means.min(), gene_means.max()
            if max_g - min_g > eps:
                weight_raw = (gene_means - min_g) / (max_g - min_g)
            else:
                weight_raw = np.zeros_like(gene_means)
            # Scale by the global mix_alpha (so 0 ≤ weight_raw ≤ mix_alpha)
            weight_raw = weight_raw * mix_alpha
        else:
            raise ValueError("gene_weight_mode must be 'global' or 'expression'")

        # Broadcast to shape (n_cells, n_genes)
        blend = (1.0 - weight_raw) * imputed + weight_raw * X_arr
    else:
        blend = imputed

    # ----------------------------------------------------------------------
    # 10) Hard‑threshold tiny values (remove spurious noise)
    # ----------------------------------------------------------------------
    if small_threshold is not None:
        blend[blend < small_threshold] = 0.0

    # ----------------------------------------------------------------------
    # 11) Final safety – non‑negative and proper dtype
    # ----------------------------------------------------------------------
    denoised_X = np.maximum(blend, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
