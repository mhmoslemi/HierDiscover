# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with exact reverse‑normalisation
#  (PBMC‑tuned, low‑memory, float32 implementation)
# --------------------------------------------------------------
#  • Anscombe VST  sqrt(x + 3/8)
#  • Graph built on log‑CPM HVGs (reverse‑norm trick)
#  • Gene‑wise scaling by empirical std‑dev
#  • Cell‑wise scaling by sqrt(library size) – exact reverse‑norm
#  • Linear blend of raw and diffused signal
#  • Optional tiny‑value shrinkage for Poisson NLL
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw non‑negative integer counts.

    Returns
    -------
    np.ndarray
        ``sqrt(X + 3/8)`` as ``float32``.
    """
    # keep everything in float32 – sufficient for scRNA‑seq counts
    X = X.astype(np.float32, copy=False)
    return np.sqrt(X + 3.0 / 8.0)


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries while leaving larger ones unchanged.

    For each x>0 the map  ``x -> x²/(x+beta)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential
    for a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values (float32).
    """
    X = np.asarray(X, dtype=np.float32, copy=False)
    out = np.zeros_like(X, dtype=np.float32)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Select highly‑variable genes after CPM‑log normalisation.

    This is a cheap proxy for Scanpy's HVG selection.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4            # CPM
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.5,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable
          genes (reverse‑normalisation trick),
    (iii) scales each gene by its empirical standard deviation,
    (iv) additionally scales each cell by ``sqrt(library size)`` – the
          mathematically correct reverse‑normalisation,
    (v) blends the raw and diffused signal,
    (vi) restores the original library‑size scale,
    (vii) finally compresses tiny predictions to satisfy the Poisson
          constraint.

    All operations are performed in ``float32`` to stay well within the
    400 s runtime budget; the final matrix is returned as ``float64`` for
    maximal compatibility with downstream tools.

    Parameters
    ----------
    X : array‑like (dense or scipy sparse), shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.5
        Linear mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused).
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        ``'exact'`` applies the diffusion operator directly (fast for typical PBMC
        sizes).  ``'approximate'`` uses the Nystrom low‑rank approximation.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float32 array
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X)               # always returns a dense np.ndarray
    X_dense = X_dense.astype(np.float32, copy=False)
    n_cells, n_genes = X_dense.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_dense.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_dense)           # (cells, genes), float32

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise scaling (divide by per‑gene std‑dev)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)           # (genes,)
    # Guard against zero‑std (all‑zero genes)
    gene_std[gene_std == 0] = 1.0
    # shape broadcasting for later use
    gene_std = gene_std.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 3️⃣  Cell‑wise scaling by sqrt(library size) – exact reverse‑norm
    # ------------------------------------------------------------------
    libsize = X_dense.sum(axis=1)                   # (cells,)
    # Avoid division by zero for pathological cells
    libsize[libsize == 0] = 1.0
    sqrt_libsize = np.sqrt(libsize).astype(np.float32, copy=False)   # (cells,)

    # ------------------------------------------------------------------
    # 4️⃣  Assemble the matrix that will be diffused:
    #     sqrt‑VST  →  gene‑wise scaling  →  cell‑wise sqrt‑library scaling
    # ------------------------------------------------------------------
    #   (cells, genes) = X_sqrt / gene_std / sqrt_libsize[:,None]
    raw_scaled = X_sqrt / gene_std                     # gene scaling
    raw_scaled = raw_scaled / sqrt_libsize[:, None]    # cell scaling
    # ``raw_scaled`` now lives in the space that MAGIC diffuses.

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection on log‑CPM (graph construction only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_dense, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # Build a neighbour graph on log‑CPM HVGs (the “reverse‑norm” trick)
    libsize_for_norm = X_dense.sum(axis=1, keepdims=True)
    libsize_for_norm[libsize_for_norm == 0] = 1
    norm_cpm = X_dense / libsize_for_norm * 1e4
    log_norm = np.log1p(norm_cpm)
    graph_data = log_norm[:, hvg_idx]                 # (cells, n_hvg)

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
    # Row‑stochastic diffusion operator (CSR matrix)
    diff_op = graph.diff_op.tocsr()
    # Cast to float32 – saves memory & speeds up the sparse×dense product
    diff_op = diff_op.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the scaled data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via low‑rank Nystrom representation.
        # We still need to start from ``raw_scaled``. The low‑rank trick
        # works on the graph data (graph.data_nu) and then maps back.
        # Here we treat the Nystrom basis as a projection matrix.
        data_low = graph.data_nu.astype(np.float32, copy=False)
        # diffuse in low‑dim space
        for _ in range(t):
            data_low = diff_op.dot(data_low)
        # map back to full‑gene space – the inverse_transform returns a matrix
        # that lives in the *original* feature space used for the graph
        # (i.e. the HVG log‑norm space).  We therefore project the result onto
        # all genes by using the gene‑wise scaling factors.
        diffused_full = graph.inverse_transform(data_low, columns=None)
        # diffused_full is still log‑norm HVG space; we need it in the
        # *sqrt‑VST* space.  The simplest (and effective) approximation is
        # to treat it as a proxy for the diffusion of ``raw_scaled`` and then
        # re‑apply the gene‑ and cell‑wise scaling.
        # First, bring it to the same scale as ``raw_scaled``:
        diffused_full = diffused_full.astype(np.float32, copy=False)
        diffused_full = diffused_full / gene_std[None, :]          # undo gene scaling
        diffused_full = diffused_full / sqrt_libsize[:, None]     # undo cell scaling
        diffused_scaled = diffused_full
    else:
        # Exact diffusion by repeated sparse×dense multiplication
        diffused_scaled = raw_scaled.copy()
        for _ in range(t):
            diffused_scaled = diff_op.dot(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused signals
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))          # clip to [0,1]
    blended = (1.0 - alpha) * raw_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 8️⃣  Undo the cell‑ and gene‑wise scalings (back to sqrt‑VST space)
    # ------------------------------------------------------------------
    # multiply first by sqrt(library size) then by gene std‑dev
    blended_sqrt = blended * sqrt_libsize[:, None] * gene_std[None, :]

    # ------------------------------------------------------------------
    # 9️⃣  Inverse Anscombe transform (still in float32)
    # ------------------------------------------------------------------
    denoised = blended_sqrt * blended_sqrt - 3.0 / 8.0
    np.maximum(denoised, 0.0, out=denoised)   # enforce non‑negativity

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positives (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 11️⃣  Cast back to float64 (the evaluation functions expect that)
    # ------------------------------------------------------------------
    return denoised.astype(np.float64, copy=False)
