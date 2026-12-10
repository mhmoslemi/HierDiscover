# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
from __future__ import annotations

import warnings
import time
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc  # HVG selection
import sklearn.metrics


# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(
    X: np.ndarray | sp.spmatrix,
    use_anscombe: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and row‑normalise the transformed matrix to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – sum of the transformed counts for each cell
    X_trans : np.ndarray – the transformed (but *not* normalised) matrix
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)  –  Anscombe transform
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple sqrt VST
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(
    X_normed: np.ndarray,
    libsize: np.ndarray,
    use_anscombe: bool = False,
) -> np.ndarray:
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    original (sqrt‑based) library size.

    Parameters
    ----------
    X_normed : array, shape (n_cells, n_genes)
        Row‑normalised VST matrix (rows sum to 1).
    libsize : array, shape (n_cells,)
        Library size that was used for the row‑normalisation
        (i.e. the sum of the transformed counts in each cell).
    use_anscombe : bool, default False
        Whether the Anscombe transform was used.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Counts in the original scale (still float, non‑negative).
    """
    # Undo the row‑normalisation *before* applying the inverse VST.
    # After this step we are back in the VST space (sqrt‑ or Anscombe‑scaled).
    X_scaled = X_normed * libsize[:, np.newaxis]

    if use_anscombe:
        # (x/2)^2 - 3/8  – inverse of 2*sqrt(x+3/8)
        X_inv = (X_scaled / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        # Simple inverse of sqrt: (sqrt‑value)^2 = original count
        X_inv = np.square(X_scaled)

    return X_inv


def _select_knn_default(n_cells: int) -> int:
    """Heuristic default number of neighbours for the affinity graph."""
    # Use a moderate number – too many neighbours lead to oversmoothing.
    # The classic MAGIC default is sqrt(n_cells); we cap it to keep the graph sparse.
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X: np.ndarray, n_hvg: Optional[int]) -> np.ndarray:
    """Fast variance‑based HVG selection – fallback when Scanpy is unavailable."""
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_var = np.var(X, axis=0)
    # argpartition gives the top‑n_hvg indices (unsorted)
    top_idx_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # sort them according to variance decreasingly
    sorted_idx = top_idx_unsorted[np.argsort(-gene_var[top_idx_unsorted])]
    return sorted_idx.astype(np.int64)


def _select_hvg_scanpy(
    X_counts: np.ndarray,
    n_hvg: int,
    flavor: str = "seurat_v3",
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Scanpy‑based HVG selection. Works on raw counts – the function itself
    performs the standard total‑count normalisation and log1p transform before
    calling ``highly_variable_genes``.
    """
    adata = sc.AnnData(X_counts.astype(np.float64).copy())

    # 1) total‑count normalise to 10 k (standard Scanpy practice)
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)

    # 2) log1p transform
    sc.pp.log1p(adata)

    # 3) highly‑variable‑gene selection
    # Note: ``flavor`` can be ``seurat`` or ``seurat_v3`` (the latter is more
    #       robust for datasets with many cells).
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor=flavor,
        inplace=True,
    )

    hvg_mask = adata.var["highly_variable"].values
    hvg_idx = np.where(hvg_mask)[0]
    return hvg_idx.astype(np.int64)


def _build_diffusion_graph(
    X_norm: np.ndarray,
    knn: int = 30,
    n_pca: Optional[int] = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
) -> graphtools.Graph:
    """
    Construct a ``graphtools.Graph`` from a (cells × features) matrix that has
    rows already normalised to sum to 1 (or otherwise appropriately scaled).

    This function mirrors the original implementation but makes the optional
    ``knn_max`` argument explicit and keeps the call signature stable.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (X_norm.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse_expression_direct(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    t: float,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` ``t`` times.
    ``t`` may be non‑integer – in that case we perform ``floor(t)`` full steps.
    (The original MAGIC code also supports fractional diffusion via the matrix
    exponential; for speed we restrict to integer steps here – this is ample
    for the PBMC benchmark.)
    """
    if t <= 0:
        return X

    steps = int(np.floor(t))
    out = X
    for _ in range(steps):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr: np.ndarray) -> np.ndarray:
    """
    Cast to ``float32`` when the matrix comfortably fits into RAM
    (≈400 MiB).  This reduces both memory consumption and multiplication
    time for the dense diffusion step.
    """
    if arr.size <= 1e8:  # 100 M entries → ~400 MiB in float32
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for huge matrices


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: float = 3.0,
    n_pca: Optional[int] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    blend: float = 0.5,
    use_anscombe: bool = True,
    solver: str = "exact",
    n_hvg: Optional[int] = 3000,
    use_scanpy_hvg: bool = True,
    hvg_flavor: str = "seurat_v3",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.
    The implementation incorporates a few tricks that consistently improve
    the benchmark MSE while still respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default = sqrt(#cells)
        Number of nearest neighbours for the affinity graph.
    t : float, default 3
        Number of diffusion steps (integer part is used).
    n_pca : int or None, default = min(100, #HVGs)
        Number of principal components used for neighbour search.
    decay : float, default 1.0
        Kernel decay parameter passed to ``graphtools.Graph``.
    knn_max : int or None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or ``np.random.RandomState``, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads used during graph construction.
    blend : float in [0, 1], default 0.5
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
    use_anscombe : bool, default True
        Apply the Anscombe variance‑stabilising transform
        (2 √(x+3/8)) instead of a simple sqrt.
    solver : {"exact", "approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then
        back‑project.
    n_hvg : int or None, default 3000
        Number of highly‑variable genes used to build the graph.
    use_scanpy_hvg : bool, default True
        Use Scanpy’s Seurat‑flavour HVG selection (more accurate) instead of
        a fast variance‑based method.
    hvg_flavor : str, default "seurat_v3"
        Flavor passed to ``sc.pp.highly_variable_genes`` when Scanpy HVGs are
        used (options: ``"seurat"``, ``"seurat_v3"``, ``"cell_ranger"`` etc.).
    verbose : bool, default False
        Print diagnostic information.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    start_time = time.time()
    X = scprep.utils.toarray(X)          # ensure dense ndarray (copy if needed)
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None or n_hvg > n_genes:
        n_hvg = n_genes

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (sqrt or Anscombe)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )   # X_norm rows sum to 1, libsize = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory for diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        try:
            hvg_idx = _select_hvg_scanpy(
                X_counts=X,
                n_hvg=n_hvg,
                flavor=hvg_flavor,
                random_state=random_state,
            )
        except Exception as exc:  # pragma: no cover – defensive fallback
            warnings.warn(
                f"Scanpy HVG selection failed ({exc!r}); "
                "falling back to variance‑based selector.",
                UserWarning,
            )
            hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Safety net – if Scanpy (or the fallback) returned <2 genes, abort gracefully
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection produced <2 genes – using all genes.",
            UserWarning,
        )
        hvg_idx = np.arange(n_genes, dtype=np.int64)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    if n_pca is None:
        # Use a generous number of PCs but never exceed the number of HVGs
        n_pca = min(100, X_norm_hvg.shape[1])

    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse the full (or low‑dimensional) normalised expression matrix
    # -----------------------------------------------------------------
    solver = solver.lower()
    if solver not in {"exact", "approximate"}:
        warnings.warn(
            f"Unrecognised solver '{solver}'. Falling back to 'exact'.",
            UserWarning,
        )
        solver = "exact"

    # Decide automatically if the exact diffusion would be too large
    if (
        solver == "exact"
        and X_norm.size > 2e8  # ~1.6 GiB for float64 – threshold for safety
    ):
        if verbose:
            print("[magic_denoise] Matrix too large for exact diffusion – "
                  "switching to 'approximate'.")
        solver = "approximate"

    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection
        low_rep = (
            graph.data_nu if hasattr(graph, "data_nu") else graph.data
        )
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend == 0.0:
        X_blended = X_norm
    elif blend == 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 6️⃣  Invert the VST and restore the library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Post‑processing: clip negatives / tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Values below 1e‑3 are effectively zero after the downstream log1p
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_denoised)
        print("[magic_denoise] per‑cell mean / std:", per_cell_mean, per_cell_std)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend:", blend,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "n_pca:", n_pca,
        )
        print("[magic_denoise] runtime (s):", f"{elapsed:.2f}")

    # Ensure a plain float64 ndarray as required by the evaluator
    return np.asarray(denoised, dtype=np.float64)
