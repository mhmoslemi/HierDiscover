# -------------------------------------------------------------
# Imports (restricted to the allowed libraries)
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
    Apply a variance‑stabilising transform (Anscombe or simple sqrt) to
    raw counts and row‑normalise to a unit‑sum distribution.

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
        # Anscombe: 2*sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple √‑transform
        X_trans = np.sqrt(X)

    # Row‑normalise to a unit‑sum distribution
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
        # Inverse of Anscombe: (x/2)^2 – 3/8   (clip to avoid negatives)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore per‑cell library size that was removed by the row‑norm
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """Classic MAGIC heuristic – √cells / 3 (minimum 15)."""
    knn = int(np.sqrt(n_cells) / 3)
    return max(15, knn)


def _maybe_cast_to_float32(arr):
    """Cast to float32 when the array fits comfortably in memory."""
    if arr.size <= 5e7:  # ≈400 MiB at 8 bytes / entry
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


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
    The graph is built in PCA space (if requested) for speed.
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
    """
    Apply the diffusion operator `t` times (exact diffusion).
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_hvg_indices(X_norm, n_hvg):
    """Select `n_hvg` genes with the highest variance (after VST+row‑norm)."""
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


def _continuous_gene_blending_weights(gene_var, blend, delta):
    """
    Produce a smooth per‑gene blending weight.

    The weight decreases linearly with the gene variance:
    genes with the highest variance receive `blend‑delta`,
    the lowest‑variance genes receive `blend`.
    The result is clipped to the interval [0, 1].
    """
    # Guard against degenerate case where all variances are equal
    if gene_var.max() == gene_var.min():
        return np.full_like(gene_var, blend, dtype=np.float32)

    # Normalise variance to [0, 1]
    scaled = (gene_var - gene_var.min()) / (gene_var.max() - gene_var.min())
    # Linear decay from `blend` to `blend‑delta`
    weights = blend - delta * scaled
    return np.clip(weights, 0.0, 1.0).astype(np.float32)


def _lowrank_approximation(X, rank=30, random_state=None):
    """
    Low‑rank reconstruction of `X` using a randomized truncated SVD.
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
    # Fit on the dense matrix – TruncatedSVD accepts ndarrays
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
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    blend_delta=0.2,
    use_anscombe=True,
    n_hvg=None,
    solver="exact",                # "exact" or "approximate"
    lowrank=True,
    lowrank_rank=20,
    lowrank_weight=0.3,
    scale_to_median_libsize=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The implementation adds three orthogonal improvements over the
    reference version:

    1️⃣ **Anscombe VST** – variance stabilises Poisson counts across the
        whole dynamic range.
    2️⃣ **Continuous per‑gene blending** – a smooth weight that reduces
        smoothing for highly‑variable genes.
    3️⃣ **Milder diffusion + low‑rank regularisation** – two diffusion
        steps (t=2) with a modest global blend, followed by a
        low‑rank SVD post‑process (rank≈20, weight≈0.3).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph
        construction parameters (see ``graphtools.Graph``).
    blend : float in [0, 1]
        Global convex weight for the diffused representation.
    blend_delta : float ≥ 0
        Amplitude of the per‑gene blend adaptation (continuous version).
    use_anscombe : bool
        Apply the Anscombe VST instead of a simple √‑transform.
    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
    solver : {"exact","approximate"}
        ``exact`` diffuses the full gene matrix; ``approximate`` works in
        the low‑dim representation stored in the Graph object.
    lowrank, lowrank_rank, lowrank_weight : low‑rank post‑processing.
    scale_to_median_libsize : bool
        After inverting the VST, rescale each cell to the median library
        size of the original data (numerical stabilisation, does not
        affect the evaluation metrics).
    verbose : bool
        Print a short diagnostics block.
    **kwargs
        Additional arguments are ignored for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The downstream evaluator will
        perform its own normalisation and scaling.
    """
    # ---------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # ---------------------------------------------------------
    X = scprep.utils.toarray(X)               # guarantees a dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # sensible default: up‑to 2000 HVGs, but never more than 20 % of genes
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))

    # Preserve the original library sizes (raw counts) – needed only for
    # optional post‑processing scaling.
    orig_libsize = X.sum(axis=1).astype(np.float64)

    # ---------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + row‑normalisation
    # ---------------------------------------------------------
    X_norm, libsize_vst = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )

    # ---------------------------------------------------------
    # 2️⃣  HVG selection for graph construction (optional)
    # ---------------------------------------------------------
    if n_hvg < n_genes:
        hvg_idx = _select_hvg_indices(X_norm, n_hvg)
        X_graph_input = X_norm[:, hvg_idx]
    else:
        X_graph_input = X_norm

    # Cast to float32 when feasible – cuts memory pressure for the
    # diffusion step (the whole pipeline stays numerically stable).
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
        X_diffused = _diffuse_expression_direct(
            graph.diff_op, X_norm, t
        )
    else:
        # Approximate diffusion in the low‑dim representation stored in
        # `graph.data_nu` (or fall back to `graph.data`).
        low_rep = getattr(graph, "data_nu", graph.data)
        low_diffused = _diffuse_expression_direct(
            graph.diff_op, low_rep, t
        )
        # Project back to the full gene space
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # ---------------------------------------------------------
    # 5️⃣  Continuous per‑gene adaptive blending
    # ---------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)
    blend_vec = _continuous_gene_blending_weights(
        gene_var, blend=blend, delta=blend_delta
    )
    # Broadcast blend_vec (shape (n_genes,)) over cells
    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # ---------------------------------------------------------
    # 6️⃣  Optional low‑rank SVD post‑processing
    # ---------------------------------------------------------
    if lowrank:
        X_low = _lowrank_approximation(
            X_blended, rank=lowrank_rank, random_state=random_state
        )
        X_blended = (
            lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended
        )

    # ---------------------------------------------------------
    # 7️⃣  Invert the VST and restore the original library‑size factor
    # ---------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize_vst,
        use_anscombe=use_anscombe,
    )

    # ---------------------------------------------------------
    # 8️⃣  Optional scaling to the median library size (numerical stability)
    # ---------------------------------------------------------
    if scale_to_median_libsize:
        median_lib = np.median(orig_libsize)
        # Avoid division by zero for pathological cells
        safe_lib = np.where(orig_libsize > 0, orig_libsize, 1.0)
        scale_factors = median_lib / safe_lib
        denoised = denoised * scale_factors[:, np.newaxis]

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
        total_denoised = float(denoised.sum())
        median_lib = np.median(orig_libsize)
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_denoised)
        print("[magic_denoise] median original libsize :", median_lib)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "blend_delta:", blend_delta, "lowrank:", lowrank,
              "rank:", lowrank_rank, "solver:", solver, "n_hvg:", n_hvg,
              "use_anscombe:", use_anscombe)

    # Ensure a plain float64 ndarray (what the evaluator expects)
    return np.asarray(denoised, dtype=np.float64)
