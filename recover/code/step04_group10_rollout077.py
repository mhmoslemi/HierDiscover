# -------------------------------------------------------------
# Imports (stay within the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and row‑normalise to a unit‑sum distribution.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation).  It is later used to invert the transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)          # Anscombe transform
    else:
        X_trans = np.sqrt(X)                           # simple square‑root VST

    # Row‑normalise to a unit‑sum distribution (rows sum to 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (X/2)^2 – 3/8  (ensuring non‑negative)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # restore per‑cell library size
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """√cells·0.6 (minimum 15) – a slightly larger neighbourhood than classic MAGIC."""
    knn = int(np.sqrt(n_cells) * 0.6)
    return max(15, knn)


def _maybe_cast_to_float32(arr):
    """Use float32 when the array is not larger than ~400 MiB."""
    if arr.size <= 5e7:               # 5·10⁷  →  ≈400 MiB @ 8 bytes
        return arr.astype(np.float32, copy=False)
    return arr                         # keep float64 for very large matrices


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Construct a `graphtools.Graph` from a row‑normalised matrix.
    The graph is built in (optionally) PCA space for speed.
    """
    if knn_max is None:
        knn_max = knn * 3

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
    return graph


def _diffuse_expression_direct(diff_op, X, t):
    """Repeated multiplication implements `t` diffusion steps."""
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_hvg_indices(X_norm, n_hvg):
    """Select `n_hvg` genes with highest variance (after VST+row‑norm)."""
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


def _gene_blending_weights(gene_var, global_blend, delta=0.1):
    """
    Produce a per‑gene blending weight.

    Genes with variance above the median receive a slightly smaller weight
    (less diffusion) so that highly‑variable signals are preserved.
    The weight is clipped to the interval [0,1].
    """
    median = np.median(gene_var)
    lower = np.clip(global_blend + delta, 0.0, 1.0)   # low‑variance genes → more smoothing
    higher = np.clip(global_blend - delta, 0.0, 1.0)  # high‑variance genes → less smoothing
    blend_vec = np.where(gene_var > median, higher, lower)
    return blend_vec.astype(np.float32)


def _lowrank_approximation(X, rank=30, random_state=None):
    """
    Return a low‑rank reconstruction of `X` using randomized truncated SVD.
    The function works for dense arrays; `rank` is capped at the
    smallest dimension.
    """
    n_cells, n_genes = X.shape
    rank = int(min(rank, n_cells, n_genes))
    if rank <= 0:
        return X

    rng = check_random_state(random_state)
    svd = TruncatedSVD(
        n_components=rank,
        algorithm="randomized",
        random_state=rng,
        n_iter=5,
        tol=0.0,
    )
    low = svd.fit_transform(X)
    X_low = low @ svd.components_
    return X_low


def _standardize_genes(X):
    """
    Zero‑centre and scale each gene (column) to unit variance.
    Returns the standardized matrix together with the mean and std which
    are *not* needed later (they are only used for graph construction).
    """
    gene_mean = np.mean(X, axis=0)
    gene_std = np.std(X, axis=0, ddof=0)
    # Guard against zero‑variance genes
    gene_std_adj = np.where(gene_std < 1e-12, 1.0, gene_std)
    X_std = (X - gene_mean) / gene_std_adj
    return X_std, gene_mean, gene_std_adj


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Enhanced MAGIC‑style denoising for raw scRNA‑seq count matrices.

    Parameters (all optional, passed via ``kwargs``)
    -------------------------------------------------
    knn          : int or None               – Number of neighbours for the graph.
    t            : int (default 3)          – Diffusion steps.
    n_pca        : int (default 50)         – Number of PCs for graph construction.
    decay        : float (default 1.0)      – Kernel decay for graphtools.
    knn_max      : int or None               – Upper bound for neighbour candidates.
    random_state : int or RandomState        – Seed for stochastic parts.
    n_jobs       : int (default 2)          – Number of CPU threads.
    blend        : float in [0,1] (default 0.7) – Global convex weight for diffusion.
    use_anscombe : bool (default False)     – Use the Anscombe VST instead of √.
    n_hvg        : int or None               – Number of highly‑variable genes used for the graph.
    solver       : {"exact","approximate"} (default "exact") – Diffusion mode.
    lowrank      : bool (default True)      – Apply low‑rank post‑processing.
    lowrank_rank : int (default 30)         – Rank for truncated SVD.
    lowrank_weight: float in [0,1] (default 0.5) – Blend weight for low‑rank term.
    blend_delta  : float (default 0.1)      – Amplitude of per‑gene blend adaptation.
    gene_scaling : bool (default True)      – Standardise genes before graph building.
    verbose      : bool (default False)     – Print diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The downstream evaluator
        will perform its own normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Parse kwargs and basic sanity checks
    # -----------------------------------------------------------------
    knn = kwargs.get('knn', None)
    t = kwargs.get('t', 3)
    n_pca = kwargs.get('n_pca', 50)
    decay = kwargs.get('decay', 1.0)
    knn_max = kwargs.get('knn_max', None)
    random_state = kwargs.get('random_state', None)
    n_jobs = kwargs.get('n_jobs', 2)
    blend = kwargs.get('blend', 0.7)
    use_anscombe = kwargs.get('use_anscombe', False)
    n_hvg = kwargs.get('n_hvg', None)
    solver = kwargs.get('solver', 'exact')
    lowrank = kwargs.get('lowrank', True)
    lowrank_rank = kwargs.get('lowrank_rank', 30)
    lowrank_weight = kwargs.get('lowrank_weight', 0.5)
    blend_delta = kwargs.get('blend_delta', 0.1)
    gene_scaling = kwargs.get('gene_scaling', True)
    verbose = kwargs.get('verbose', False)

    # Ensure a dense NumPy array (float64) for the core pipeline
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X.shape
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + row‑normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  Gene‑wise standardisation for graph construction (optional)
    # -----------------------------------------------------------------
    if gene_scaling:
        X_std, _gene_means, _gene_stds = _standardize_genes(X_norm)
    else:
        X_std = X_norm

    # -----------------------------------------------------------------
    # 3️⃣  HVG selection (used only for the graph, not for diffusion)
    # -----------------------------------------------------------------
    if n_hvg is None:
        # sensible default: up‑to 2000 HVGs, but never more than 20 % of genes
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))

    if n_hvg < n_genes:
        hvg_idx = _select_hvg_indices(X_norm, n_hvg)
        X_graph_input = X_std[:, hvg_idx]
    else:
        X_graph_input = X_std
        hvg_idx = None  # not needed later

    # Cast the matrix used for building the graph to float32 when feasible
    X_graph_input = _maybe_cast_to_float32(X_graph_input)

    # -----------------------------------------------------------------
    # 4️⃣  k‑NN heuristic and graph construction
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells)

    graph = _build_diffusion_graph(
        X_graph_input,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse expression (exact or approximate)
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion via the low‑dim representation stored in
        # `graph.data_nu` (or `graph.data` if the attribute is missing).
        low_rep = getattr(graph, "data_nu", graph.data)
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        # Project back to the full gene space
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Per‑gene adaptive blending
    # -----------------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)
    blend_vec = _gene_blending_weights(gene_var, blend, delta=blend_delta)
    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Optional low‑rank post‑processing
    # -----------------------------------------------------------------
    if lowrank:
        X_low = _lowrank_approximation(
            X_blended,
            rank=lowrank_rank,
            random_state=random_state,
        )
        X_blended = lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended

    # -----------------------------------------------------------------
    # 8️⃣  Invert the VST and restore the original library‑size scale
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 9️⃣  Per‑cell library‑size restoration (matches original total counts)
    # -----------------------------------------------------------------
    # Original raw library sizes (sum of raw counts per cell)
    orig_cell_sums = X.sum(axis=1)
    denoised_cell_sums = denoised.sum(axis=1)
    # Avoid division by zero – cells that became all‑zero stay zero
    scale_factors = np.where(
        denoised_cell_sums > 0,
        orig_cell_sums / denoised_cell_sums,
        0.0,
    )
    denoised = denoised * scale_factors[:, np.newaxis]

    # -----------------------------------------------------------------
    # 🔟  Final post‑processing: clip tiny artefacts
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0  # promote genuine zeros

    # -----------------------------------------------------------------
    # 📊  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        cell_means = denoised.mean(axis=1)
        mean_per_cell = float(cell_means.mean())
        std_per_cell = float(cell_means.std())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts    :", total_raw)
        print("[magic_denoise] total denoised     :", total_denoised)
        print("[magic_denoise] per‑cell mean/std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "blend_delta:", blend_delta, "lowrank:", lowrank,
              "rank:", lowrank_rank, "solver:", solver,
              "n_hvg:", n_hvg, "gene_scaling:", gene_scaling)

    # Ensure a plain float64 ndarray (what the evaluator expects)
    return np.asarray(denoised, dtype=np.float64)
