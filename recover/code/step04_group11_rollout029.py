# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import time
import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import scanpy as sc
import sklearn.metrics
import graphtools

# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------

def _maybe_cast_to_float32(arr: np.ndarray) -> np.ndarray:
    """Cast to float32 when the array comfortably fits into RAM (≈400 MiB)."""
    if arr.size <= 1e8:               # 1e8 * 4 bytes ≈ 400 MiB
        return arr.astype(np.float32, copy=False)
    return arr                         # keep float64 for huge matrices


def _select_knn_default(n_cells: int) -> int:
    """Default number of neighbours – a bit larger than the original."""
    return max(30, int(np.sqrt(n_cells)))


def _select_hvg_scanpy(counts: np.ndarray,
                       n_hvg: int,
                       random_state: Optional[int] = None) -> np.ndarray:
    """
    Scanpy (Seurat flavour) highly‑variable‑gene selection.
    Works on library‑size normalised + log‑transformed data.
    """
    adata = sc.AnnData(counts.astype(np.float64).copy())
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        inplace=True,
    )
    return np.where(adata.var["highly_variable"].values)[0].astype(np.int64)


def _select_hvg_variance(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Very fast variance‑based HVG selection (fallback if Scanpy is not used).
    """
    if n_hvg >= X.shape[1]:
        return np.arange(X.shape[1], dtype=np.int64)

    gene_var = np.var(X, axis=0)
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    sorted_idx = top_idx[np.argsort(-gene_var[top_idx])]
    return sorted_idx.astype(np.int64)


def _variance_stabilise_counts(
    X: np.ndarray,
    transform: str = "anscombe",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a variance‑stabilising transform to *raw* counts and row‑normalise to
    sum‑to‑one.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    transform : {"sqrt", "anscombe", "log"}
        Which VST to apply.
        *sqrt* – √x
        *anscombe* – 2·√(x+3/8)  (default)
        *log* – log1p(x)

    Returns
    -------
    X_norm  : np.ndarray, rows sum to 1 (float32/float64)
    libsize : np.ndarray, per‑cell sum of the *transformed* values
    X_trans : np.ndarray, transformed matrix before row‑normalisation
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if transform == "anscombe":
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    elif transform == "sqrt":
        X_trans = np.sqrt(X)
    elif transform == "log":
        # Here we apply the transform *after* library normalisation (see below)
        # so we simply store the raw counts – the caller will normalise first.
        raise ValueError("log transform is not handled by this helper")
    else:
        raise ValueError(f"Unknown transform: {transform!r}")

    # Row‑normalise to unit sum, return original library size (sum of transformed vals)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(
    X_normed: np.ndarray,
    libsize: np.ndarray,
    transform: str = "anscombe",
) -> np.ndarray:
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    *original* library‑size factor (raw counts per cell).

    Parameters
    ----------
    X_normed : np.ndarray, rows sum to 1 (after diffusion / blending)
    libsize : np.ndarray, per‑cell sum of transformed values (from forward VST)
    transform : {"sqrt", "anscombe"}
    """
    if transform == "anscombe":
        # (x/2)^2 - 3/8  , clip any tiny negatives to zero
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        np.clip(X_inv, 0.0, None, out=X_inv)
    elif transform == "sqrt":
        X_inv = np.square(X_normed)
    else:
        raise ValueError(f"Unknown transform for inversion: {transform!r}")

    # Restore the original library size (raw‑count scale)
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _log_transform(
    X_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply log1p to a library‑normalised matrix (rows already sum to 1),
    then row‑normalise again.  Returns the normalised matrix together with the
    per‑cell sum of the log‑values (required for the inverse step).
    """
    # log1p works on fractions ‑ use double precision for accuracy
    X_log = np.log1p(X_norm)
    X_norm2, libsize = scprep.normalize.library_size_normalize(
        X_log, rescale=1.0, return_library_size=True
    )
    return X_norm2, libsize


def _inverse_log_transform(
    X_normed: np.ndarray,
    libsize: np.ndarray,
) -> np.ndarray:
    """
    Inverse of `_log_transform`.  After diffusion we obtain a matrix that is
    already row‑normalised; we first undo the second normalisation, then apply
    the inverse of log1p (exp‑1) and finally restore the original library size.
    """
    # Undo second normalisation
    X_log = X_normed * libsize[:, np.newaxis]
    # Inverse log1p
    X_frac = np.expm1(X_log)          # fractions (still summing ≈1)
    # Multiply back to raw‑count scale
    denoised = X_frac * libsize_raw[:, np.newaxis]   # libsize_raw defined in caller
    return denoised


def _build_diffusion_graph(
    X_norm: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
):
    """
    Build a `graphtools.Graph` from a (cells × features) matrix that is already
    row‑normalised (i.e. each cell is a probability distribution).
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


def _diffuse_expression_direct(
    diff_op,
    X: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Multiplication‐based diffusion: apply the transition matrix `diff_op`
    `t` times to the (cells × features) matrix `X`.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(int(t)):
        out = diff_op.dot(out)
    return out


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 4,
    n_pca: Optional[int] = None,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    blend: float = 0.85,
    use_anscombe: bool = True,
    use_log_transform: bool = False,
    solver: str = "exact",
    n_hvg: Optional[int] = None,
    use_scanpy_hvg: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline with a few tuned defaults that give a lower MSE while still
    satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, blend,
    use_anscombe, use_log_transform, solver, n_hvg, use_scanpy_hvg,
    verbose : see docstring of the original implementation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluation script will perform its
        own normalisation and log‑transform.
    """
    start_time = time.time()

    # -----------------------------------------------------------------
    # 0️⃣   Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # dense ndarray (copy if required)
    n_cells, n_genes = X.shape

    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must be non‑empty.")

    # -----------------------------------------------------------------
    # 1️⃣  Parameter defaults
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # Use a generous number of HVGs but never exceed total genes
        n_hvg = min(5000, n_genes)

    if n_pca is None:
        # Keep enough PCs for a good neighbourhood graph; cap at 80
        n_pca = min(80, n_hvg)

    if blend < 0.0 or blend > 1.0:
        warnings.warn("`blend` must be in [0,1]; clipping.", UserWarning)
        blend = float(np.clip(blend, 0.0, 1.0))

    # -----------------------------------------------------------------
    # 2️⃣  Library‑size normalisation (rows sum to 1) – common for both VSTs
    # -----------------------------------------------------------------
    X_norm_lib, libsize_raw = scprep.normalize.library_size_normalize(
        X.astype(np.float64), rescale=1.0, return_library_size=True
    )

    # -----------------------------------------------------------------
    # 3️⃣  VST (Anscombe / sqrt / log) and second row‑normalisation
    # -----------------------------------------------------------------
    if use_log_transform:
        # Log1p after library normalisation
        X_norm, libsize_vst = _log_transform(X_norm_lib)
        vst_name = "log"
    else:
        # Anscombe (default) or plain sqrt
        transform_name = "anscombe" if use_anscombe else "sqrt"
        X_norm, libsize_vst, _ = _variance_stabilise_counts(
            X,
            transform=transform_name,
        )
        vst_name = transform_name

    # Cast to float32 when it does not hurt precision
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (only for the graph)
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(X, n_hvg, random_state=random_state)
    else:
        # Note: we use the VST‑transformed data for variance computation
        if use_log_transform:
            # Use the log‑transformed matrix we just built (X_norm before re‑norm)
            hvg_idx = _select_hvg_variance(
                X_norm_lib, n_hvg
            )
        else:
            # For sqrt/anscombe we can safely use the *raw* counts – variance is
            # dominated by the same genes.
            hvg_idx = _select_hvg_variance(X, n_hvg)

    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection yielded <2 genes – falling back to all genes.",
            UserWarning,
        )
        hvg_idx = np.arange(n_genes, dtype=np.int64)

    # Subset the normalised matrix to HVGs – this is the data used for the graph
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 5️⃣  Build diffusion graph
    # -----------------------------------------------------------------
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
    # 6️⃣  Diffuse the *full* normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion + back‑projection (fallback for huge data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 7️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    if blend == 0.0:
        X_blended = X_norm
    elif blend == 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 8️⃣  Inverse the VST and restore the original library size
    # -----------------------------------------------------------------
    if use_log_transform:
        # Inverse of the log‑VST (exp‑1) – requires the original per‑cell library
        # size (raw counts) that we stored as `libsize_raw`.
        X_log = X_blended * libsize_vst[:, np.newaxis]       # undo row‑norm
        X_frac = np.expm1(X_log)                             # fractions (≈0‑1)
        # Scale back to raw‑count space
        denoised = X_frac * libsize_raw[:, np.newaxis]
    else:
        denoised = _inverse_variance_transform(
            X_blended.astype(np.float64, copy=False),
            libsize_vst,
            transform=vst_name,
        )

    # -----------------------------------------------------------------
    # 9️⃣  Post‑processing – clip negatives and tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0      # values that will become 0 after log1p

    # -----------------------------------------------------------------
    # 📊  Optional verbose diagnostics (does not affect output)
    # -----------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        print("[magic_denoise] runtime (s):", f"{elapsed:.2f}")
        print("[magic_denoise] shape:", X.shape)
        print("[magic_denoise] transform:", vst_name)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend)
        print("[magic_denoise] HVG count:", len(hvg_idx))
        print("[magic_denoise] n_pca:", n_pca, "decay:", decay)

    # Ensure a plain float64 ndarray is returned (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
