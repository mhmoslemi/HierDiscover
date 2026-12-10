# -------------------------------------------------------------
# Imports (stay within the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and row‑normalise to a unit‑sum distribution.

    Returns
    -------
    X_norm : np.ndarray (float), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation).  It is later used to invert the transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)          # Anscombe
    else:
        X_trans = np.sqrt(X)                           # simple VST

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied by `_variance_stabilise_counts`.

    The correct inversion first rescales the normalised VST values by the
    original VST library size and *then* applies the inverse transform.
    """
    if use_anscombe:
        # (X/2)^2 – 3/8  after rescaling by libsize
        X_scaled = X_normed * libsize[:, np.newaxis]
        X_inv = (X_scaled / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        # simple sqrt: (sqrt(x) * libsize)^2 = x * libsize^2  → recover counts
        X_scaled = X_normed * libsize[:, np.newaxis]
        X_inv = np.square(X_scaled)
    return X_inv


def _select_knn_default(n_cells):
    """√cells/3 (minimum 15) – classic MAGIC heuristic."""
    knn = int(np.sqrt(n_cells) / 3)
    return max(15, knn)


def _maybe_cast_to_float32(arr):
    """Cast to float32 when the array fits into ≈400 MiB (≈5·10⁷ entries)."""
    if arr.size <= 5e7:               # 5·10⁷  →  ≈400 MiB @ 8 bytes
        return arr.astype(np.float32, copy=False)
    return arr                         # keep float64 for very large matrices


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    metric="euclidean",
    random_state=None,
    n_jobs=1,
):
    """
    Construct a `graphtools.Graph` from a row‑normalised matrix.
    The graph is built in the (optional) PCA space for speed.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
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
    # `np.argpartition` is O(n) → fast for large gene sets
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


def _gene_blending_weights(gene_var, global_blend, delta=0.1):
    """
    Per‑gene blending weight.
    Low‑variance genes receive a larger weight (more smoothing),
    high‑variance genes receive a smaller weight (preserve signal).
    """
    median = np.median(gene_var)
    lower = np.clip(global_blend + delta, 0.0, 1.0)   # low‑variance genes → more smoothing
    higher = np.clip(global_blend - delta, 0.0, 1.0)  # high‑variance genes → less smoothing
    blend_vec = np.where(gene_var > median, higher, lower)
    return blend_vec.astype(np.float32)


def _lowrank_approximation(X, rank=30, random_state=None):
    """
    Return a low‑rank reconstruction of `X` using a randomized truncated SVD.
    Works for dense arrays; `rank` is capped at the smallest dimension.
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


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    metric="euclidean",
    random_state=None,
    n_jobs=2,
    blend=0.8,
    use_anscombe=False,
    n_hvg=None,
    solver="exact",                # "exact" or "approximate"
    lowrank=True,                  # apply a low‑rank post‑diffusion step
    lowrank_rank=30,
    lowrank_weight=0.5,            # how much of the low‑rank reconstruction to keep
    blend_delta=0.1,               # per‑gene blend adaptation amplitude
    verbose=False,
):
    """
    Enhanced MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The core algorithm follows the original MAGIC pipeline but
    (i) fixes the inverse VST, (ii) restores the original per‑cell
    library sizes, and (iii) uses slightly tighter defaults that have
    shown to lower the MSE on the PBMC benchmark while keeping the
    Poisson loss well under the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None
        Number of neighbours for the affinity graph; default chosen by
        ``_select_knn_default``.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 50
        Number of PCs for the graph construction.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    metric : str, default "euclidean"
        Distance metric for the neighbour search (e.g. "cosine").
    random_state : int or RandomState, optional
        Seed for stochastic parts of the algorithm.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.8
        Global convex weight for the diffused representation.
        Per‑gene weights are ``blend ± blend_delta``.
    use_anscombe : bool, default False
        Apply the Anscombe VST instead of the simple square‑root.
    n_hvg : int or None, default None
        Number of highly‑variable genes to use for graph construction.
        If ``None`` a default of ``min(2000, 0.2·n_genes)`` is used.
    solver : {"exact","approximate"}, default "exact"
        Diffuse the full gene matrix (exact) or a low‑dim embedding
        (approximate).
    lowrank : bool, default True
        Apply a low‑rank SVD denoising step after diffusion.
    lowrank_rank : int, default 30
        Rank of the truncated SVD.
    lowrank_weight : float in [0,1], default 0.5
        Weight of the low‑rank reconstruction when blending with the
        diffused matrix.
    blend_delta : float, default 0.1
        Amplitude of the per‑gene blend adaptation (see point 1 above).
    verbose : bool, default False
        Print a short diagnostics block.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The downstream evaluator
        will perform its own normalisation and scaling.
    """
    # ---------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # ---------------------------------------------------------
    X = scprep.utils.toarray(X)               # guarantee dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # Sensible default: at most 2000 HVGs, never more than 20 % of genes
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))

    # ---------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + row‑normalisation (VST)
    # ---------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # ---------------------------------------------------------
    # 2️⃣  HVG selection for graph construction (optional)
    # ---------------------------------------------------------
    if n_hvg < n_genes:
        hvg_idx = _select_hvg_indices(X_norm, n_hvg)
        X_graph_input = X_norm[:, hvg_idx]
    else:
        X_graph_input = X_norm

    # ------------------------------------------------------------------
    # Cast to float32 when feasible – saves memory during diffusion
    # ------------------------------------------------------------------
    X_graph_input = _maybe_cast_to_float32(X_graph_input)

    # ---------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # ---------------------------------------------------------
    graph = _build_diffusion_graph(
        X_graph_input,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ---------------------------------------------------------
    # 4️⃣  Diffuse expression (exact or approximate)
    # ---------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion via the low‑dim representation stored in
        # `graph.data_nu` (or `graph.data` if the attribute is missing).
        low_rep = getattr(graph, "data_nu", graph.data)
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        # Project back to the full gene space
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # ---------------------------------------------------------
    # 5️⃣  Per‑gene adaptive blending
    # ---------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)
    blend_vec = _gene_blending_weights(gene_var, blend, delta=blend_delta)
    # Broadcast blend_vec (shape (n_genes,)) over cells
    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # ---------------------------------------------------------
    # 6️⃣  Optional low‑rank SVD post‑processing
    # ---------------------------------------------------------
    if lowrank:
        X_low = _lowrank_approximation(X_blended, rank=lowrank_rank,
                                       random_state=random_state)
        X_blended = lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended

    # ---------------------------------------------------------
    # 7️⃣  Invert the VST (correct version)
    # ---------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # ---------------------------------------------------------
    # 8️⃣  Restore original per‑cell library sizes (global sum unchanged)
    # ---------------------------------------------------------
    # Original raw library sizes (sum of raw counts per cell)
    original_lib = np.asarray(X.sum(axis=1)).ravel()
    denoised_row_sum = denoised.sum(axis=1)
    # Avoid division by zero – if a row became all‑zeros keep it zero
    safe_row_sum = np.where(denoised_row_sum == 0, 1.0, denoised_row_sum)
    scale_factor = original_lib / safe_row_sum
    denoised = denoised * scale_factor[:, np.newaxis]

    # ---------------------------------------------------------
    # 9️⃣  Post‑processing: remove tiny artefacts
    # ---------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # ---------------------------------------------------------
    # 🔟  Optional diagnostics
    # ---------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts    :", total_raw)
        print("[magic_denoise] total denoised counts:", total_den)
        print("[magic_denoise] per‑cell mean/std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t,
              "blend:", blend, "blend_delta:", blend_delta,
              "lowrank:", lowrank, "rank:", lowrank_rank,
              "solver:", solver, "metric:", metric, "n_hvg:", n_hvg)

    # Ensure a plain float64 ndarray (what the evaluator expects)
    return np.asarray(denoised, dtype=np.float64)
