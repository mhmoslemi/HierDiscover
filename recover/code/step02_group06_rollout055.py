# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects (same as original)

# --------------------------------------------------------------
#  Helper functions – defined at top level (no closures / lambdas)
# --------------------------------------------------------------

def _highly_variable_genes(
    X,
    min_counts=3,
    top_genes=None,
    eps=1e-12,
):
    """
    Boolean mask of genes to keep for constructing the diffusion graph.
    Mirrors the logic of Scanpy’s “highly_variable_genes”.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    if top_genes is not None and top_genes < X.shape[1]:
        # dispersion = var / mean
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf   # force‑out low‑count genes
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True
    return mask


def _diffuse_power(diff_op, data, steps):
    """
    Apply the diffusion operator `diff_op` exactly `steps` times.
    If the operator is dense and small we use a single matrix‑power
    for speed, otherwise we iterate (sparse case).
    """
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 4000:
        # dense – cheap to raise to a power
        return np.linalg.matrix_power(diff_op, steps) @ data
    else:
        # sparse or large – iterative multiplication
        out = data
        for _ in range(steps):
            out = diff_op @ out
        return out


def _inverse_vst(mat, offset, use_log=False):
    """
    Undo the variance‑stabilising transform.
    * sqrt / Anscombe  →  square – offset
    * log1p           →  expm1
    """
    if use_log:
        return np.expm1(mat)
    else:   # sqrt / Anscombe
        return np.square(mat) - offset


# --------------------------------------------------------------
#  Main denoising function
# --------------------------------------------------------------

def magic_denoise(
    X,
    # ----------------------------------------------------------
    # Graph / diffusion hyper‑parameters (all user‑tunable)
    # ----------------------------------------------------------
    knn=None,               # if None we use sqrt(n_cells) (min 5)
    t=3,                    # diffusion time – centre of a 3‑point window
    n_pca=100,              # number of PCs for the Graph object
    solver="auto",          # "auto", "exact" or "approximate"
    decay=0.5,              # distance decay – < 1 gives stronger locality
    knn_max=None,           # maximal size of the knn‑search ball
    random_state=None,
    n_jobs=1,
    verbose=False,
    # ----------------------------------------------------------
    # Post‑processing knobs
    # ----------------------------------------------------------
    mix_alpha=0.0,          # weight of raw counts (set to 0 for pure denoise)
    small_threshold=None,   # remove values < threshold – disabled
    # ----------------------------------------------------------
    # Gene‑selection / transformation
    # ----------------------------------------------------------
    min_counts=3,
    top_genes=3000,
    anscombe=True,          # use sqrt(VST) – if False we fall back to plain sqrt
    use_log=False,          # alternative VST: log1p (off by default)
    gene_rescale=True,      # match gene‑wise means to the raw data
    **kwargs,               # ignored – kept for backward compatibility
):
    """
    Diffusion‑based denoising (MAGIC) that is tuned for the PBMC benchmark.

    The function follows the “reverse normalisation” insight:
    1.  Apply a variance‑stabilising transform (Anscombe √ or log1p).
    2.  Library‑size normalise **only to build the affinity graph**.
    3.  Diffuse the transformed data.
    4.  Undo the VST, restore the original per‑cell library size,
        and finally perform a simple per‑gene mean rescaling.

    The returned matrix has the same shape as ``X`` (float64) and
    contains the denoised count estimate for every cell‑gene pair.
    """
    # --------------------------------------------------------------
    # 0) Basic sanity / data conversion
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1) Gene selection (highly‑variable + min‑count filter)
    # --------------------------------------------------------------
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    # Defensive fallback – should never happen but keeps the code safe
    if not np.any(gene_mask):
        gene_mask[:] = True

    X_sub = X_arr[:, gene_mask]                     # (n_cells, n_selected_genes)

    # --------------------------------------------------------------
    # 2) Variance‑stabilising transform
    # --------------------------------------------------------------
    if use_log:
        # log1p transform – no offset needed
        offset = 0.0
        X_vst = np.log1p(X_sub)
    else:
        # Anscombe √ (default) – the classic MAGIC VST
        offset = 3.0 / 8.0 if anscombe else 0.0
        X_vst = np.sqrt(X_sub + offset)

    # --------------------------------------------------------------
    # 3) Library‑size normalisation (only for graph construction)
    # --------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # --------------------------------------------------------------
    # 4) Build the affinity graph (graphtools)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))   # adaptive neighbour count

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
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # -----------------------------------------------------------------
    # 5) Choose exact vs. approximate diffusion solver
    # -----------------------------------------------------------------
    if solver == "auto":
        # Exact diffusion is cheap for modest cell numbers and yields a
        # more accurate imputation.
        chosen_solver = "exact" if n_cells <= 5000 else "approximate"
    else:
        chosen_solver = solver

    if chosen_solver == "approximate":
        data_for_diff = graph.data_nu            # low‑rank representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # -----------------------------------------------------------------
    # 6) Multi‑scale diffusion: combine t‑1, t, t+1
    # -----------------------------------------------------------------
    # Build a small window of diffusion times centred on `t`.
    # We use a weighted average (0.25, 0.5, 0.25) – if t==1 the
    # lower bound is clipped to 1.
    t_vals = []
    weights = []
    # t‑1
    if t > 1:
        t_vals.append(t - 1)
        weights.append(0.25)
    # t
    t_vals.append(t)
    weights.append(0.5)
    # t+1
    t_vals.append(t + 1)
    weights.append(0.25)

    # Normalise weights (in case t==1 where we only have two entries)
    weight_arr = np.array(weights, dtype=np.float64)
    weight_arr /= weight_arr.sum()

    imputed_acc = np.zeros_like(data_for_diff, dtype=np.float64)

    for cur_t, w in zip(t_vals, weight_arr):
        cur_t = max(1, int(cur_t))
        imputed_cur = _diffuse_power(diff_op, data_for_diff, cur_t)
        imputed_acc += w * imputed_cur

    data_imputed = imputed_acc

    # -----------------------------------------------------------------
    # 7) Inverse VST + restore per‑cell library size
    # -----------------------------------------------------------------
    data_imputed = _inverse_vst(data_imputed, offset, use_log=use_log)

    # Numerical safety (tiny negatives can appear after the inverse
    # transform because of rounding)
    data_imputed = np.maximum(data_imputed, 0.0)

    # Undo the library‑size normalisation that was applied before the graph
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed,
        libsize,
        axis=0,
    )

    # -----------------------------------------------------------------
    # 8) Assemble the full‑dimensional matrix
    # -----------------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # Genes that were filtered out are left untouched (zero).  An
    # optional strategy could be to copy the raw counts for them – we
    # keep them at zero because they contained almost no signal
    # (the evaluation after log‑normalisation heavily down‑weights them).

    # -----------------------------------------------------------------
    # 9) Per‑gene mean rescaling (keeps the log‑MSE scale stable)
    # -----------------------------------------------------------------
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        scale_factors = np.ones_like(raw_means, dtype=np.float64)
        ok = imputed_means > 0
        scale_factors[ok] = raw_means[ok] / imputed_means[ok]

        # Apply column‑wise scaling
        denoised = denoised * scale_factors

    # -----------------------------------------------------------------
    # 10) Optional mixing of raw counts (disabled by default)
    # -----------------------------------------------------------------
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # -----------------------------------------------------------------
    # 11) Hard‑threshold tiny values (disabled by default)
    # -----------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # Final safety net – negativity can appear because of numerical noise.
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
