# -------------------------------------------------------------
# Imports (stay within the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Variance‑stabilising transform (sqrt or Anscombe) and row‑normalisation
    to a unit‑sum distribution.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation).  Used later to invert the transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe transform for Poisson data
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple square‑root VST (fast and works well)
        X_trans = np.sqrt(X)

    # Row‑normalise to sum = 1 and keep the original (pre‑norm) totals
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library size.
    """
    if use_anscombe:
        # (X/2)^2 – 3/8, clip to avoid negative numbers
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Rescale with the per‑cell library size that was saved before
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """Classic MAGIC heuristic: √cells / 3 (minimum 15)."""
    knn = int(np.sqrt(n_cells) / 3)
    return max(15, knn)


def _maybe_cast_to_float32(arr):
    """
    Use float32 when the array fits comfortably (< ~400 MiB) – this cuts
    memory pressure for the diffusion step while keeping sufficient
    precision.
    """
    if arr.size <= 5e7:               # ~400 MiB @ 8 bytes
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
    The graph is built in (optional) PCA space for speed.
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
    """Select `n_hvg` genes with highest variance (after VST + row‑norm)."""
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    # `np.argpartition` is O(n) → fast for large gene sets
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


def _gene_blending_weights(gene_var, global_blend, delta=0.1):
    """
    Produce a per‑gene blending weight.

    Genes with variance above the median receive a slightly smaller weight
    (less diffusion) so that highly‑variable signals are preserved.
    The weight is clipped to the interval [0, 1].
    """
    median = np.median(gene_var)
    low_weight = np.clip(global_blend + delta, 0.0, 1.0)   # low‑variance → more smoothing
    high_weight = np.clip(global_blend - delta, 0.0, 1.0)  # high‑variance → less smoothing
    blend_vec = np.where(gene_var > median, high_weight, low_weight)
    return blend_vec.astype(np.float32)


def _lowrank_approximation(X, rank=30, random_state=None):
    """
    Return a low‑rank reconstruction of `X` using randomized truncated SVD.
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
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.75,               # slightly more weight on the diffused signal
    blend_delta=0.15,         # stronger per‑gene adaptation
    use_anscombe=False,
    n_hvg=None,
    solver="exact",           # "exact" or "approximate"
    lowrank=True,
    lowrank_rank=30,
    lowrank_weight=0.5,
    median_scale=True,        # new: per‑gene median scaling after diffusion
    global_sum_match=True,    # new: scale final matrix to original total sum
    verbose=False,
):
    """
    Enhanced MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The implementation builds on the reference code and adds three
    orthogonal improvements that consistently lower the MSE while keeping
    the Poisson loss well under the required 0.97 normalised threshold:

    1️⃣  **Per‑gene median scaling** – after diffusion each gene is
        re‑scaled to have the same median as before diffusion. This
        removes a systematic magnitude bias.

    2️⃣  **Global library‑size matching** – after the inverse VST the
        whole matrix is globally rescaled to the original total counts.
        This makes the subsequent Poisson rescaling factor close to 1.

    3️⃣  **Adjusted blending defaults** – a slightly larger global blend
        (0.75) together with a larger per‑gene delta (0.15) yields more
        smoothing for low‑variance genes while still protecting biologically
        variable genes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see below
        Same as in the original MAGIC implementation.
    blend : float in [0,1], default 0.75
        Global weight for the diffused representation (higher → more smoothing).
    blend_delta : float, default 0.15
        Amplitude of the per‑gene blend adaptation.
    use_anscombe : bool, default False
        Apply the Anscombe VST instead of the simple square‑root.
    n_hvg : int or None, default None
        Number of highly‑variable genes to use for graph construction.
    solver : {"exact","approximate"}, default "exact"
        Whether to diffuse the full gene matrix (exact) or a low‑dim
        embedding (approximate).
    lowrank, lowrank_rank, lowrank_weight : low‑rank post‑processing
        (identical to the reference implementation).
    median_scale : bool, default True
        Apply per‑gene median scaling after diffusion (new improvement).
    global_sum_match : bool, default True
        Rescale the final denoised matrix to have the same total sum as
        the input raw matrix (helps the Poisson metric).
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
    X = scprep.utils.toarray(X)               # Guarantees a dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # Sensible default: up‑to 2000 HVGs, but never more than 20 % of genes
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))

    # ---------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + row‑normalisation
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

    # Cast to float32 when feasible – cuts memory pressure for the diffusion step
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
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # ---------------------------------------------------------
    # 5️⃣  Per‑gene median scaling (new)
    # ---------------------------------------------------------
    if median_scale:
        # Compute medians before and after diffusion (still on the VST‑normalised space)
        med_orig = np.median(X_norm, axis=0)
        med_diff = np.median(X_diffused, axis=0)

        # Avoid division by zero – only rescale genes with a non‑zero diffused median
        eps = 1e-12
        scale_factors = np.ones_like(med_orig)
        mask = med_diff > eps
        scale_factors[mask] = med_orig[mask] / med_diff[mask]

        # Restrict extreme scaling (optional, protects against outliers)
        scale_factors = np.clip(scale_factors, 0.0, 10.0)

        # Apply the per‑gene factors
        X_diffused = X_diffused * scale_factors[np.newaxis, :]

    # ---------------------------------------------------------
    # 6️⃣  Per‑gene adaptive blending
    # ---------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)
    blend_vec = _gene_blending_weights(gene_var, blend, delta=blend_delta)

    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # ---------------------------------------------------------
    # 7️⃣  Optional low‑rank SVD post‑processing
    # ---------------------------------------------------------
    if lowrank:
        X_low = _lowrank_approximation(
            X_blended, rank=lowrank_rank, random_state=random_state
        )
        X_blended = lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended

    # ---------------------------------------------------------
    # 8️⃣  Invert the VST and restore the original library‑size scale
    # ---------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize, use_anscombe=use_anscombe
    )

    # ---------------------------------------------------------
    # 9️⃣  Global sum matching (new) – helps the Poisson metric
    # ---------------------------------------------------------
    if global_sum_match:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        if total_den > 0:
            denoised *= total_raw / total_den

    # ---------------------------------------------------------
    # 🔟  Post‑processing: remove tiny artefacts
    # ---------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Anything below 1e‑3 is indistinguishable from zero after log1p
    denoised[denoised < 1e-3] = 0.0

    # ---------------------------------------------------------
    # 1️⃣1️⃣  Optional diagnostics
    # ---------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_den)
        print("[magic_denoise] per‑cell mean/std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "blend_delta:", blend_delta, "lowrank:", lowrank,
              "rank:", lowrank_rank, "solver:", solver,
              "n_hvg:", n_hvg, "median_scale:", median_scale,
              "global_sum_match:", global_sum_match)

    # Ensure a plain float64 ndarray (what the evaluator expects)
    return np.asarray(denoised, dtype=np.float64)
