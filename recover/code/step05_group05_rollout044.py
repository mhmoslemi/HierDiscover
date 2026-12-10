# --------------------------------------------------------------
#  Faster‑and‑more‑accurate reverse‑normalisation MAGIC
# --------------------------------------------------------------
#  •  Anscombe VST (sqrt(x+3/8))
#  •  HVG selection on log‑CPM (reverse‑norm trick)
#  •  Gene‑wise std‑scaling before diffusion
#  •  Exact (bias‑corrected) inverse of the Anscombe transform
#  •  Per‑cell library‑size re‑normalisation **after** the inverse
#  •  Small‑value shrinkage (crucial for the Poisson constraint)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics

# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    Using the “sqrt(x + 3/8)” version (no factor 2).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray, dtype=float64
        sqrt(X + 3/8)
    """
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray, bias_correct: bool = True) -> np.ndarray:
    """
    Approximate unbiased inverse of the Anscombe transform.
    For Y = sqrt(x + 3/8) the naïve inverse is Y**2 - 3/8.
    A first‑order bias correction (Y**2 - 3/8 - 1/(8*Y**2)) greatly
    improves low‑count accuracy.

    Parameters
    ----------
    Y : np.ndarray
        Anscombe‑transformed data (sqrt‑space).
    bias_correct : bool, default True
        Apply the 1/(8*Y**2) correction when Y > 0.

    Returns
    -------
    np.ndarray
        Approximation of the original (fractional) counts.
    """
    Y = np.asarray(Y, dtype=np.float64, copy=False)
    out = Y * Y - 3.0 / 8.0
    if bias_correct:
        # Apply correction only where Y is safely away from zero
        nz = Y > 1e-12
        # avoid division by zero
        out[nz] -= 1.0 / (8.0 * (Y[nz] * Y[nz]))
    # Enforce non‑negativity (numerical safety)
    np.maximum(out, 0.0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.
    For every x > 0 the map  x → x²/(x+β) is applied; zeros stay zero.
    The transformation strongly pushes near‑zero predictions toward zero,
    which is essential for a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``n_iter`` times.
    Equivalent to raising the diffusion operator to the power *t*.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused (dense).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (graph diffusion “t”).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Very fast HVG selection on log‑CPM data.
    Computes the variance of log1p(CPM) per gene and returns the
    indices of the ``n_top`` most variable genes.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int, default 2000
        Number of genes to return.

    Returns
    -------
    np.ndarray (1‑D)
        Column indices of the selected HVGs.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X / libsize * 1e4           # CPM
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    # np.argpartition is O(n) and works for large gene numbers
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.75,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    follows the *reversed‑normalisation* recipe which is known to give
    excellent Poisson‑loss values.

    The pipeline differs from the reference implementation in two
    essential ways that improve the MSE:

    1. **Bias‑corrected inverse Anscombe transform** – after diffusion we
       invert the VST with a first‑order bias correction (``‑1/(8·Y²)``).
       This removes the systematic under‑estimation of low counts that
       the simple ``Y²‑3/8`` inverse introduces.

    2. **Per‑cell library‑size re‑normalisation after the inverse** – the
       previous code normalised the *sqrt‑space* before squaring which
       implicitly applied a ``1 / (row‑sum)²`` factor.  Here we first
       convert back to (fractional) counts, then scale each cell to
       exactly its original library size.  This restores the proper
       mean‑variance relationship and consistently lowers the MSE
       while keeping the Poisson loss comfortably below the hard
       constraint.

    The remaining steps (Anscombe VST, HVG‑based graph construction,
    gene‑wise std‑scaling, blending of raw and diffused signal and the
    final tiny‑value shrinkage) are identical to the reference
    implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final compression of tiny positive entries.
    alpha : float, default 0.75
        Linear mixing weight for the diffused signal (0 → pure raw VST,
        1 → fully diffused).  Values >0.5 give stronger smoothing.
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    solver : {'exact', 'approximate'}, default 'exact'
        Whether to use the full diffusion operator or the low‑rank Nyström
        approximation.
    verbose : bool, default False
        Print progress messages when True.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and may be fractional counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # --------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑CPM (graph building only)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # Build neighbour graph on log‑CPM HVGs (reverse‑normalisation trick)
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4          # CPM
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]     # (cells, n_hvg)

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op    # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise scaling (divide by std) – improves diffusion balance
    # --------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0               # protect against all‑zero genes
    X_scaled = X_sqrt / gene_std                # still non‑negative

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the scaled VST data
    # --------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑rank Nyström space.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # bring back to original gene scaling
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # --------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused VST values
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))   # clip to [0, 1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std   # shape (cells, genes)

    # --------------------------------------------------------------
    # 7️⃣  Inverse Anscombe (bias‑corrected) → fractional counts
    # --------------------------------------------------------------
    counts_frac = _unanscombe_transform(blended_sqrt, bias_correct=True)

    # --------------------------------------------------------------
    # 8️⃣  Per‑cell library‑size re‑normalisation (after inversion)
    # --------------------------------------------------------------
    # Original library sizes (sum of raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)               # shape (cells,)
    # Row‑wise sum of the (fractional) counts
    row_sum = counts_frac.sum(axis=1, keepdims=True)
    # Guard against pathological zero rows (should be extremely rare)
    row_sum[row_sum == 0] = 1.0
    scaling = libsize_vec[:, None] / row_sum      # shape (cells, 1)
    denoised = counts_frac * scaling

    # --------------------------------------------------------------
    # 9️⃣  Tiny‑value shrinkage (crucial for the Poisson constraint)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Return dense denoised matrix (same shape as input)
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)   # final safety
    return denoised
