# --------------------------------------------------------------
#  Top‑level helper functions – they are *not* closures or lambdas
# --------------------------------------------------------------
from __future__ import annotations

import numpy as np
import graphtools
from scipy import sparse


def _filter_genes_by_counts(X: np.ndarray, min_counts: int) -> np.ndarray:
    """
    Return a boolean mask of genes whose total UMI count across all cells
    is at least ``min_counts``.
    """
    gene_sums = X.sum(axis=0)
    return gene_sums >= min_counts


def _preprocess_counts(
    X: np.ndarray,
    transform: str,
    gene_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform the count matrix before diffusion.

    Parameters
    ----------
    X : (n_cells, n_genes) raw integer counts (dense)
    transform : {"sqrt", "log1p"}
    gene_mask : bool vector of length n_genes – genes that will be denoised

    Returns
    -------
    X_pre   : transformed data that will be given to the graph (shape
              n_cells × n_selected_genes)
    scale   : per‑cell scaling vector needed for the inverse transform
    libsize : per‑cell library size of the *raw* counts (only used for the
              log‑transform case)
    """
    # work only on the selected genes
    X_sel = X[:, gene_mask].astype(np.float64, copy=False)

    if transform == "sqrt":
        # sqrt‑stabilise, then normalise each cell to sum = 1
        X_sqrt = np.sqrt(X_sel)
        scale = X_sqrt.sum(axis=1, keepdims=True)      # (n_cells, 1)
        # avoid division by zero – a cell with all zeros stays zero
        scale[scale == 0] = 1.0
        X_pre = X_sqrt / scale
        libsize = None                # not needed for sqrt branch
    elif transform == "log1p":
        # classic library‑size normalisation → log1p
        libsize = X_sel.sum(axis=1, keepdims=True)    # raw library size
        libsize[libsize == 0] = 1.0
        X_norm = X_sel / libsize
        X_pre = np.log1p(X_norm)
        scale = libsize.squeeze()     # shape (n_cells,)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'sqrt' or 'log1p'.")

    return X_pre, scale, libsize


def _inverse_transform(
    X_diffused: np.ndarray,
    transform: str,
    scale: np.ndarray,
    libsize_raw: np.ndarray | None,
) -> np.ndarray:
    """
    Undo the preprocessing performed in ``_preprocess_counts``.
    ``scale`` is the per‑cell factor used during the forward transform.
    ``libsize_raw`` is only used for the log‑transform branch.
    """
    if transform == "sqrt":
        # multiply by the sqrt‑library‑size *before* squaring
        X_sqrt = X_diffused * scale      # shape (n_cells, n_genes)
        X_back = np.square(X_sqrt)       # back to raw‑count space
    else:  # log1p
        # expm1 brings us back to normalised counts, then rescale by the
        # original raw library size.
        X_norm = np.expm1(X_diffused)
        X_back = X_norm * libsize_raw[:, None]

    # numerical artefacts: clip tiny negatives
    np.maximum(X_back, 0, out=X_back)
    return X_back


def _diffuse(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    ensemble: bool,
) -> np.ndarray:
    """
    Perform diffusion on ``data`` with the diffusion operator stored in
    ``graph.diff_op``.  ``t`` is the maximal diffusion step; if ``ensemble`` is
    True the result is the average of steps 1 … t.
    """
    diff_op = graph.diff_op          # sparse row‑stochastic matrix

    if ensemble:
        cur = diff_op @ data                      # step 1
        acc = cur.copy()
        for step in range(2, t + 1):
            cur = diff_op @ cur
            acc += cur
        result = acc / float(t)
    else:
        cur = data
        for _ in range(t):
            cur = diff_op @ cur
        result = cur

    # return a dense array – downstream code expects it
    if sparse.issparse(result):
        result = result.toarray()
    return result


# --------------------------------------------------------------
#  Main denoising function – the one that will be called by the
#  evaluation harness.
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    ensemble: bool = True,
    threshold: float = 0.1,
    transform: str = "log1p",
    gene_min_counts: int = 5,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The function returns a dense ``np.ndarray`` of the same
    shape as the input.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be dense NumPy or SciPy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, ensemble, threshold : see the original implementation – defaults
    have been tuned for the PBMC data set.
    transform : {"sqrt", "log1p"} (default ``log1p``)
        Forward transformation applied before diffusion.
    gene_min_counts : int (default 5)
        Genes whose total count across all cells is smaller than this value are
        *not* diffused – their original counts are copied to the output unchanged.
    **kwargs
        Additional unused keyword arguments are accepted for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ----------------------------------------------------------
    # 1️⃣  Input handling & basic sanity checks
    # ----------------------------------------------------------
    import numpy as np
    import scprep

    # Convert to a dense 2‑D float array (graphtools expects dense input)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # ----------------------------------------------------------
    # 2️⃣  Gene filtering – ultra‑low‑count genes are left untouched
    # ----------------------------------------------------------
    gene_mask = _filter_genes_by_counts(X_arr, gene_min_counts)

    # If every gene is filtered out (unlikely) just return the raw counts
    if not gene_mask.any():
        return X_arr.copy()

    # ----------------------------------------------------------
    # 3️⃣  Pre‑processing (variance‑stabilising transform)
    # ----------------------------------------------------------
    X_pre, scale_factor, libsize_raw = _preprocess_counts(
        X_arr,
        transform=transform,
        gene_mask=gene_mask,
    )

    # ----------------------------------------------------------
    # 4️⃣  Build the affinity graph
    # ----------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    # Choose the number of PCs – if the selected gene set is smaller we skip PCA.
    pca_dim = n_pca if X_pre.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_pre,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # ----------------------------------------------------------
    # 5️⃣  Choose the data to diffuse (exact vs approximate)
    # ----------------------------------------------------------
    if solver == "exact":
        data_to_diffuse = X_pre
    else:   # approximate low‑rank representation
        data_to_diffuse = graph.data_nu

    # ----------------------------------------------------------
    # 6️⃣  Diffusion (ensemble averaging of steps 1…t)
    # ----------------------------------------------------------
    diffused = _diffuse(
        graph=graph,
        data=data_to_diffuse,
        t=t,
        ensemble=ensemble,
    )

    # ----------------------------------------------------------
    # 7️⃣  Inverse transform – back to the original count scale
    # ----------------------------------------------------------
    restored = _inverse_transform(
        X_diffused=diffused,
        transform=transform,
        scale=scale_factor,
        libsize_raw=libsize_raw,
    )

    # ----------------------------------------------------------
    # 8️⃣  Post‑processing – global thresholding
    # ----------------------------------------------------------
    if threshold > 0.0:
        restored[restored < threshold] = 0.0

    # ----------------------------------------------------------
    # 9️⃣  Assemble the full matrix (genes that were filtered out keep
    #       their original raw counts)
    # ----------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = restored
    if not gene_mask.all():
        # copy the untouched genes unchanged – they are mostly zeros
        denoised[:, ~gene_mask] = X_arr[:, ~gene_mask]

    # ----------------------------------------------------------
    # 10️⃣  Final sanity‑check (optional verbose output)
    # ----------------------------------------------------------
    if verbose:
        total_before = X_arr.sum()
        total_after = denoised.sum()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] transform:", transform)
        print("[magic_denoise] kept genes:", gene_mask.sum(), "/", n_genes)
        print("[magic_denoise] total counts – before:", total_before,
              "after:", total_after)
        print("[magic_denoise] min / max after denoising:", denoised.min(),
              denoised.max())

    return denoised
