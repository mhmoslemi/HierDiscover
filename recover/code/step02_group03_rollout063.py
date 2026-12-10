import numpy as np
import scipy.sparse as sp
from scipy import sparse
import graphtools
import scprep
import scprep.normalize
import scprep.utils
import sklearn.metrics
from typing import Optional, Union

# ----------------------------------------------------------------------
# 1.  Variance‑stabilising transforms (Anscombe) – dense and sparse aware
# ----------------------------------------------------------------------
def anscombe_transform(X: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.spmatrix]:
    """Anscombe VST:  y = 2 * sqrt(x + 3/8). Works with dense or CSR/CSC sparse."""
    if sp.issparse(X):
        X = X.astype(np.float64, copy=True)
        X.data = 2.0 * np.sqrt(X.data + 3.0 / 8.0)
        return X
    else:
        X = np.asarray(X, dtype=np.float64)
        return 2.0 * np.sqrt(X + 3.0 / 8.0)


def inverse_anscombe_transform(Y: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.spmatrix]:
    """Analytic inverse of the Anscombe transform (clipped at 0). Works with dense or sparse."""
    if sp.issparse(Y):
        Y = Y.astype(np.float64, copy=True)
        inv = (Y.data / 2.0) ** 2 - 3.0 / 8.0
        Y.data = np.maximum(inv, 0.0)
        return Y
    else:
        Y = np.asarray(Y, dtype=np.float64)
        inv = (Y / 2.0) ** 2 - 3.0 / 8.0
        return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
# 2.  Simple diffusion helper – works for both dense and sparse operators
# ----------------------------------------------------------------------
def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator `diff_op` exactly `t` times."""
    if t <= 0:
        return data
    # For modest cell numbers a dense matrix power is cheap
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    # Otherwise iterate – the operator is typically sparse
    if verbose:
        print("[magic_denoise] iterative diffusion (t=%d)" % t)
    out = data
    for _ in range(t):
        out = diff_op @ out
    return out


# ----------------------------------------------------------------------
# 3.  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    n_hvg: int = 2000,
    decay: float = 0.5,
    mix_alpha: float = 0.05,
    small_threshold: Optional[float] = 0.1,
    solver: str = "approximate",
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data with a MAGIC‑style diffusion pipeline.

    Key improvements over the baseline implementation:
      * Select highly‑variable genes (HVG) before building the affinity graph.
      * Diffuse *raw* variance‑stabilised counts (no library‑size normalisation
        before diffusion – i.e. reversed normalisation).
      * Slightly stronger smoothing (t=3, decay=0.5) and a small amount of
        mixing with the original raw matrix (mix_alpha≈0.05).
      * Optional hard‑thresholding of very small values to improve Poisson NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, solver, random_state, n_jobs, verbose
        Passed to ``graphtools.Graph`` / diffusion routine.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to build the graph.
        If the dataset has fewer genes, all genes are used.
    mix_alpha : float in [0,1], default 0.05
        Weight of the original raw counts in the final blend (gene‑wise only).
    small_threshold : float or None, default 0.1
        After scaling back to the original library size, values < threshold
        are set to exactly zero (None disables hard‑thresholding).
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0.  Basic sanity / conversion
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X)          # dense float64, safe for the following steps
    X_dense = X_dense.astype(np.float64, copy=False)
    n_cells, n_genes = X_dense.shape

    if verbose:
        print("[magic_denoise] input matrix: %d cells × %d genes" % (n_cells, n_genes))

    # ------------------------------------------------------------------
    # 1.  Compute per‑cell library sizes (original scale) – will be used later
    # ------------------------------------------------------------------
    libsize = X_dense.sum(axis=1)
    # protect against empty cells
    libsize_safe = libsize.copy()
    libsize_safe[libsize_safe == 0] = 1.0

    # ------------------------------------------------------------------
    # 2.  Identify highly‑variable genes (HVG)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        # library‑size normalise *once* for dispersion calculation (simple CPM)
        X_cpm = X_dense / libsize_safe[:, None]                     # proportions (sum==1 per cell)
        gene_means = X_cpm.mean(axis=0)
        gene_vars = X_cpm.var(axis=0)
        # avoid division by zero – genes with zero mean get dispersion 0
        disp = np.where(gene_means > 0,
                        gene_vars / (gene_means + 1e-12),
                        0.0)
        # keep only genes that are expressed in at least one cell
        expressed = np.where(gene_means > 0)[0]
        if expressed.size <= n_hvg:
            hvg_idx = expressed
        else:
            # rank expressed genes by dispersion
            rank = np.argsort(disp[expressed])[::-1]
            hvg_idx = expressed[rank[:n_hvg]]
        if verbose:
            print("[magic_denoise] selected %d HVG (out of %d genes)" % (len(hvg_idx), n_genes))
    else:
        hvg_idx = np.arange(n_genes)   # use all genes
        if verbose:
            print("[magic_denoise] using all genes for diffusion")

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (Anscombe) on the raw counts
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_dense)                     # dense float64

    # Sub‑set to HVG for graph construction
    X_vst_hvg = X_vst[:, hvg_idx]

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph on HVG matrix
    # ------------------------------------------------------------------
    knn_max = kwargs.get("knn_max", knn * 3)
    graph = graphtools.Graph(
        X_vst_hvg,
        n_pca=n_pca if X_vst_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5.  Choose data to diffuse (approximate solver works on the
    #     internally whitened matrix `graph.data_nu`)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6.  Diffuse
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7.  Undo the internal whitening (only required for approximate mode)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 8.  Inverse Anscombe – back to (approx.) count scale, still only HVG
    # ------------------------------------------------------------------
    imputed_hvg = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 9.  Optional mixing with raw HVG counts (small shrinkage toward raw)
    # ------------------------------------------------------------------
    if mix_alpha and (0.0 < mix_alpha < 1.0):
        raw_hvg = X_dense[:, hvg_idx]
        imputed_hvg = (1.0 - mix_alpha) * imputed_hvg + mix_alpha * raw_hvg

    # ------------------------------------------------------------------
    # 10.  Assemble full‑gene matrix and restore original library sizes
    # ------------------------------------------------------------------
    denoised = X_dense.copy()                    # start from raw counts (float)
    denoised[:, hvg_idx] = imputed_hvg

    # Scale each cell back to its original total count
    row_sums = denoised.sum(axis=1)
    # protect against division by zero (unlikely unless a cell was completely empty)
    safe_row_sums = row_sums.copy()
    safe_row_sums[safe_row_sums == 0] = 1.0
    scale_factors = libsize / safe_row_sums
    denoised = denoised * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 11.  Hard‑threshold tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12.  Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – final matrix sum:", denoised.sum())
    return denoised
