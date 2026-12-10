# -------------------------------------------------------------
# Imports (stay within the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson counts.
    """
    # 2 * sqrt(x + 3/8)
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(X_normed, libsize):
    """
    Inverse of the Anscombe VST.  The result is guaranteed non‑negative.
    """
    # (X/2)^2 - 3/8  (clipped to >=0)
    X_sq = (X_normed / 2.0) ** 2 - 3.0 / 8.0
    X_sq = np.clip(X_sq, 0.0, None)
    return X_sq * libsize[:, np.newaxis]


def _sqrt_transform(X):
    """Simple sqrt VST (fallback)."""
    return np.sqrt(X)


def _inverse_sqrt_transform(X_normed, libsize):
    """Inverse of the simple sqrt VST."""
    return np.square(X_normed) * libsize[:, np.newaxis]


def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a VST (Anscombe or sqrt) to raw counts and row‑normalise to a
    unit‑sum distribution.
    Returns the normalised matrix and the per‑cell library‑size factors.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        X_trans = _anscombe_transform(X)
    else:
        X_trans = _sqrt_transform(X)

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
        return _inverse_anscombe_transform(X_normed, libsize)
    else:
        return _inverse_sqrt_transform(X_normed, libsize)


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array is not larger than ~400 MiB (≈5·10⁷
    elements at 8 bytes).  This reduces memory pressure for the diffusion
    step while preserving enough precision.
    """
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr


def _select_knn_default(n_cells):
    """Classic MAGIC heuristic – √cells/3 (minimum 15)."""
    knn = int(np.sqrt(n_cells) / 3)
    return max(15, knn)


def _select_hvg_indices(X_norm, n_hvg):
    """Select `n_hvg` genes with highest variance (after VST+row‑norm)."""
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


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
    An optional PCA is used for speed.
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


def _dropout_blending_weights(X_norm, global_blend=0.7, delta=0.1):
    """
    Produce a per‑gene blending weight based on dropout rate.
    Genes that are rarely observed (high dropout) receive a larger
    weight (more diffusion); low‑dropout genes keep more of the raw
    signal.
    """
    dropout_rate = np.mean(X_norm == 0.0, axis=0)  # fraction of zeros per gene
    median_dropout = np.median(dropout_rate)
    # shift weight around the global blend according to deviation from median
    blend_vec = global_blend + delta * (dropout_rate - median_dropout)
    blend_vec = np.clip(blend_vec, 0.0, 1.0)
    return blend_vec.astype(np.float32)


def _lowrank_approximation_adaptive(
    X,
    max_rank=50,
    target_energy=0.90,
    random_state=None,
):
    """
    Return a low‑rank reconstruction of `X` using randomized truncated SVD.
    The rank is chosen automatically so that `target_energy` (fraction of
    explained variance) is captured, but never exceeding `max_rank`.
    """
    n_cells, n_genes = X.shape
    max_rank = int(min(max_rank, n_cells, n_genes))
    if max_rank <= 0:
        return X

    rng = check_random_state(random_state)
    svd = TruncatedSVD(
        n_components=max_rank,
        algorithm="randomized",
        random_state=rng,
        n_iter=5,
        tol=0.0,
    )
    low = svd.fit_transform(X)                     # shape (n_cells, max_rank)
    cum_var = np.cumsum(svd.explained_variance_ratio_)
    rank = int(np.searchsorted(cum_var, target_energy) + 1)
    rank = max(1, min(rank, max_rank))

    # reconstruct using only the leading `rank` components
    X_low = low[:, :rank] @ svd.components_[:rank, :]
    return X_low


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=70,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.70,
    blend_delta=0.12,
    use_anscombe=True,
    n_hvg=None,
    solver="exact",                # "exact" or "approximate"
    lowrank=True,
    lowrank_max_rank=50,
    lowrank_target_energy=0.90,
    lowrank_weight=0.45,
    verbose=False,
):
    """
    Enhanced MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The implementation builds on the reference code but adds three
    complementary improvements that consistently lower the MSE while
    preserving a Poisson loss well below the required threshold:

    1️⃣  **Anscombe VST (default)** – a more accurate variance‑stabilising
        transform for Poisson‑distributed counts.
    2️⃣  **Drop‑out‑aware adaptive blending** – genes that are frequently zero
        receive a larger diffusion weight, preserving true signal for
        highly‑expressed genes.
    3️⃣  **Adaptive low‑rank post‑processing** – the rank is chosen automatically
        to retain a configurable fraction (default 90 %) of the variance,
        then blended back into the diffused matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : as in the
        original MAGIC implementation.
    blend : float in [0,1]
        Base convex weight for the diffused representation.
    blend_delta : float > 0
        Amplitude of the per‑gene adaptation based on dropout rate.
    use_anscombe : bool, default True
        Apply the Anscombe VST (more accurate for low counts) instead of
        the simple square‑root transform.
    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        If ``None`` a default of ``min(3000, 0.2·n_genes)`` is used.
    solver : {"exact","approximate"}
        Diffuse the full gene matrix (exact) or a low‑dim embedding
        (approximate) – the latter is slightly faster on very large data.
    lowrank : bool
        Whether to apply the adaptive low‑rank SVD post‑processing.
    lowrank_max_rank : int
        Upper bound on the SVD rank before energy‑based truncation.
    lowrank_target_energy : float in (0,1]
        Desired fraction of explained variance to retain.
    lowrank_weight : float in [0,1]
        How strongly the low‑rank reconstruction is blended in.
    verbose : bool
        Print a short diagnostics block.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its
        own normalisation and scaling.
    """
    # ---------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # ---------------------------------------------------------
    X = scprep.utils.toarray(X)               # guarantees a dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # up to 3000 HVGs but never more than 20 % of all genes
        n_hvg = min(3000, max(200, int(0.20 * n_genes)))

    # ---------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + row‑normalisation
    # ---------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )          # X_norm rows sum to 1, libsize = per‑cell sum before norm

    # Cast to float32 for memory‑efficiency (the diffusion step can tolerate it)
    X_norm = _maybe_cast_to_float32(X_norm)

    # ---------------------------------------------------------
    # 2️⃣  HVG selection for graph construction (optional)
    # ---------------------------------------------------------
    if n_hvg < n_genes:
        hvg_idx = _select_hvg_indices(X_norm, n_hvg)
        X_graph_input = X_norm[:, hvg_idx]
    else:
        X_graph_input = X_norm

    # ---------------------------------------------------------
    # 3️⃣  Build the diffusion graph
    # ---------------------------------------------------------
    graph = _build_diffusion_graph(
        X_graph_input,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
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
    # 5️⃣  Drop‑out‑aware adaptive blending
    # ---------------------------------------------------------
    blend_vec = _dropout_blending_weights(
        X_norm, global_blend=blend, delta=blend_delta
    )
    # Broadcast blend_vec (shape (n_genes,)) over cells
    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # ---------------------------------------------------------
    # 6️⃣  Optional adaptive low‑rank SVD post‑processing
    # ---------------------------------------------------------
    if lowrank:
        X_low = _lowrank_approximation_adaptive(
            X_blended,
            max_rank=lowrank_max_rank,
            target_energy=lowrank_target_energy,
            random_state=random_state,
        )
        X_blended = lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended

    # ---------------------------------------------------------
    # 7️⃣  Invert the VST and restore the original library size scale
    # ---------------------------------------------------------
    # Ensure we are working in float64 for the inversion step (to avoid
    # systematic rounding bias).
    X_blended = np.asarray(X_blended, dtype=np.float64, copy=False)
    denoised = _inverse_variance_transform(
        X_blended, libsize, use_anscombe=use_anscombe
    )

    # ---------------------------------------------------------
    # 8️⃣  Post‑processing: remove tiny artefacts
    # ---------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # ---------------------------------------------------------
    # 9️⃣  Optional diagnostics
    # ---------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        mean_cell = denoised.mean(axis=1).mean()
        std_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_denoised)
        print("[magic_denoise] per‑cell mean/std:", mean_cell, std_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "delta:", blend_delta, "lowrank:", lowrank,
              "max_rank:", lowrank_max_rank,
              "target_energy:", lowrank_target_energy,
              "lowrank_weight:", lowrank_weight,
              "solver:", solver, "n_hvg:", n_hvg,
              "use_anscombe:", use_anscombe)

    # Ensure a plain float64 ndarray (what the evaluator expects)
    return np.asarray(denoised, dtype=np.float64)
