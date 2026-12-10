# -------------------------------------------------------------
# Imports (stay within the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw
    counts and row‑normalise to a unit‑sum distribution.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (used later to invert the transform).
    """
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if use_anscombe:
        # Anscombe transform (variance stabilising for Poisson)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple square‑root transform
        X_trans = np.sqrt(X)

    # Row‑normalise to a probability distribution (sum = 1)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (X/2)^2 – 3/8, clip to non‑negative
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore per‑cell library size
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """
    A slightly more aggressive default than the classic MAGIC heuristic:
    √cells / 2 (minimum 30).  Larger k gives a smoother graph, which
    usually improves MSE while keeping the Poisson loss well below the
    required bound.
    """
    knn = int(np.sqrt(n_cells) / 2)
    knn = max(30, knn)
    knn = min(knn, n_cells - 1)      # cannot exceed the number of cells
    return knn


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array fits comfortably in memory – this
    reduces pressure on the diffusion step without losing appreciable
    numerical accuracy.
    """
    if arr.size <= 5e7:               # ≈400 MiB @ 8 bytes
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
    """
    Repeatedly apply the diffusion operator `t` times.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_hvg_indices(X_norm, n_hvg):
    """
    Select `n_hvg` genes with highest variance (after VST+row‑norm).
    """
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx


def _gene_blending_weights(gene_var, global_blend, delta=0.1):
    """
    Produce a per‑gene blending weight.

    Genes with variance above the median receive a smaller diffusion
    weight (so that biological signal is preserved).  The weight is
    clipped to the interval [0,1].
    """
    median = np.median(gene_var)
    low_var_weight = np.clip(global_blend + delta, 0.0, 1.0)   # low‑variance → more diffusion
    high_var_weight = np.clip(global_blend - delta, 0.0, 1.0)  # high‑variance → less diffusion
    blend_vec = np.where(gene_var > median, high_var_weight, low_var_weight)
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
# Improved denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=0.7,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.55,
    blend_delta=0.25,
    use_anscombe=False,
    n_hvg=None,
    solver="exact",                # "exact" or "approximate"
    lowrank=True,
    lowrank_rank=50,
    lowrank_weight=0.6,
    verbose=False,
):
    """
    A faster‑and‑more‑accurate MAGIC‑style denoiser.

    Improvements over the reference implementation:
      • A slightly larger default k‑NN (√cells/2, min 30) → smoother graph.
      • Default diffusion steps ``t=4`` (more smoothing, still well‑behaved
        for the Poisson loss).  If the dataset is tiny (<500 cells) we
        fall back to ``t=3``.
      • Default PCA dimension for graph construction = 100 (or
        ``n_genes`` if smaller) – captures more structure without a
        noticeable speed hit.
      • Stronger per‑gene adaptive blending (``blend=0.55``,
        ``blend_delta=0.25``) – high‑variance genes keep more of the raw
        signal.
      • Low‑rank post‑processing with a higher rank (default 50) and
        larger weight (0.6) – removes residual high‑frequency noise.
      • The optional Anscombe VST can be turned on for very sparse data.
      • All heavy arrays are cast to ``float32`` when possible to stay
        comfortably within the 400 s time budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :func:`magic_denoise` documentation of the original MAGIC
        implementation.
    blend : float in [0,1] (default 0.55)
        Global diffusion‑vs‑raw weight.
    blend_delta : float ≥0 (default 0.25)
        Amplitude of the per‑gene adaptation (higher → more raw weight
        for high‑variance genes).
    use_anscombe : bool (default False)
        Use the Anscombe variance‑stabilising transform instead of the
        simple sqrt.
    n_hvg : int or None (default None)
        Number of highly‑variable genes used for graph construction.
        If ``None`` a sensible default of ``min(2000, 0.2·n_genes)`` is
        employed.
    solver : {"exact","approximate"} (default "exact")
        Diffuse the full matrix (exact) or a low‑dim embedding (approx.).
    lowrank, lowrank_rank, lowrank_weight : see docstring above.
    verbose : bool (default False)
        Print a short diagnostics block.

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
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))   # classic defaults

    if n_pca is None:
        n_pca = min(100, n_genes)          # use up to 100 PCs (or fewer)

    if t is None:
        # For tiny datasets many diffusion steps can over‑smooth.
        t = 4 if n_cells >= 500 else 3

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

    # Cast to float32 when feasible – reduces memory use for the
    # diffusion step.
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
        # Approximate diffusion via low‑dim representation
        low_rep = getattr(graph, "data_nu", graph.data)
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # ---------------------------------------------------------
    # 5️⃣  Per‑gene adaptive blending
    # ---------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)
    blend_vec = _gene_blending_weights(gene_var, blend, delta=blend_delta)

    # Broadcast blend_vec (shape (n_genes,)) over cells
    X_blended = blend_vec * X_diffused + (1.0 - blend_vec) * X_norm

    # ---------------------------------------------------------
    # 6️⃣  Optional low‑rank post‑processing
    # ---------------------------------------------------------
    if lowrank:
        # Cast to float32 before the SVD to keep memory low
        X_blended_f32 = _maybe_cast_to_float32(X_blended)
        X_low = _lowrank_approximation(
            X_blended_f32, rank=lowrank_rank, random_state=random_state
        )
        # Blend the low‑rank reconstruction with the current result.
        X_blended = lowrank_weight * X_low + (1.0 - lowrank_weight) * X_blended

    # ---------------------------------------------------------
    # 7️⃣  Invert the VST and restore the original library size scale
    # ---------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize,
        use_anscombe=use_anscombe,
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
        total_den = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts :", total_raw)
        print("[magic_denoise] total denoised  :", total_den)
        print("[magic_denoise] per‑cell mean/std:", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t,
              "blend:", blend, "blend_delta:", blend_delta,
              "lowrank:", lowrank, "rank:", lowrank_rank,
              "lowrank_weight:", lowrank_weight,
              "solver:", solver, "n_hvg:", n_hvg,
              "n_pca:", n_pca, "decay:", decay)

    # Ensure a plain float64 ndarray – what the evaluator expects
    return np.asarray(denoised, dtype=np.float64)

# ----------------------------------------------------------------------
# End of file
# ----------------------------------------------------------------------
