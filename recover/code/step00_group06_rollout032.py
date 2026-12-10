import numpy as np
import graphtools
import scprep
import scipy.sparse as sp


def _build_graph(data_norm, knn, knn_max, n_pca, decay, random_state, n_jobs):
    """
    Construct a Graphtools Graph object on the (library‑size‑normalised, sqrt‑transformed) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        data_norm,
        n_pca=n_pca if data_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(data, diff_op, n_iter):
    """
    Apply the diffusion operator `diff_op` to `data` `n_iter` times.
    Works with both sparse and dense operators.
    """
    if n_iter <= 0:
        return data

    # Sparse diff_op·dense data multiplication is fast; we just loop.
    result = data
    for _ in range(n_iter):
        result = diff_op.dot(result)
    return result


def magic_denoise(
    X,
    knn=20,
    t=3,
    n_pca=30,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    mix_weight=0.05,
    min_count=0.25,
    rescale_total=True,
    verbose=False,
):
    """
    Denoise a raw count matrix using a MAGIC‑style diffusion on sqrt‑transformed data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (the training matrix).  Zeros represent dropout.
    knn : int, default 20
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 30
        Number of principal components retained when the graph is built.
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` works in the low‑dimensional PCA space (fast, memory‑efficient).
    decay : float, default 1
        Controls the exponential decay of the kernel (as in the original MAGIC code).
    knn_max : int or None, default None
        Upper bound on the number of neighbours searched; if ``None`` set to ``3*knn``.
    random_state : int or None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of CPU cores used by Graphtools.
    mix_weight : float in [0, 1], default 0.05
        Weight of the imputed (diffused) matrix in a convex combination with the raw counts:
        ``output = (1‑mix_weight) * raw + mix_weight * imputed``.
        Small values keep most of the diffusion benefit while pulling back a bit of the
        original signal to improve log‑space MSE.
    min_count : float ≥ 0, default 0.25
        After all transformations, any entry < ``min_count`` is set to zero.
        This aggressively penalises false‑positive counts for truly zero entries,
        improving the Poisson loss.
    rescale_total : bool, default True
        If true, the final matrix is multiplied by a scalar so that its total sum
        exactly matches the sum of the input matrix (helps the Poisson scaling step).
    verbose : bool, default False
        Print a few diagnostics – useful when tuning hyper‑parameters.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) counts.  The shape matches the input.
    """
    # --------------------------------------------------------------------- #
    # 1.  Cast to dense float array – scprep utilities accept sparse as well   #
    # --------------------------------------------------------------------- #
    X = scprep.utils.toarray(X).astype(np.float64)

    # keep the original global sum for later rescaling
    total_sum_input = X.sum()

    if verbose:
        print(f"[magic_denoise] Input matrix: {X.shape}, total sum={total_sum_input:.2f}")

    # --------------------------------------------------------------------- #
    # 2.  Variance‑stabilising sqrt transform                               #
    # --------------------------------------------------------------------- #
    X_sqrt = np.sqrt(X)

    # --------------------------------------------------------------------- #
    # 3.  Library‑size normalisation (each cell sums to 1)                 #
    # --------------------------------------------------------------------- #
    # `library_size_normalize` returns the normalised data and the per‑cell
    # scaling factors (the original sqrt‑library sizes).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] sqrt‑transform + libsize‑norm done")
        print(f"  -> mean libsize (sqrt) = {np.mean(libsize):.3f}")

    # --------------------------------------------------------------------- #
    # 4.  Build the diffusion graph                                        #
    # --------------------------------------------------------------------- #
    graph = _build_graph(
        X_norm,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # sparse (cells × cells) diffusion operator

    # --------------------------------------------------------------------- #
    # 5.  Choose the data representation used for diffusion               #
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        # data_nu lives in the low‑dimensional PCA space (fast diffusion)
        data = graph.data_nu
    else:
        # exact mode – use the full‑dimensional, already normalised data
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Ensure we are working with a dense array for the diffusion loop
    data_imputed = scprep.utils.toarray(data)

    # --------------------------------------------------------------------- #
    # 6.  Diffusion (t steps)                                               #
    # --------------------------------------------------------------------- #
    if t > 0:
        data_imputed = _diffuse(data_imputed, diff_op, t)
        if verbose:
            print(f"[magic_denoise] diffusion with t={t} performed")
    else:
        if verbose:
            print("[magic_denoise] diffusion skipped (t=0)")

    # --------------------------------------------------------------------- #
    # 7.  Inverse transform from the low‑dimensional representation (if any) #
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------------- #
    # 8.  Undo the sqrt transform and re‑apply the original library sizes  #
    # --------------------------------------------------------------------- #
    data_imputed = np.square(data_imputed)  # (sqrt) → linear scale (still divided by libsize)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )  # multiply back the per‑cell sqrt‑library size

    # --------------------------------------------------------------------- #
    # 9.  Shrink towards original raw counts                                 #
    # --------------------------------------------------------------------- #
    if mix_weight > 0:
        # Small convex combination helps low‑expressed genes retain signal
        data_imputed = (1.0 - mix_weight) * X + mix_weight * data_imputed
        if verbose:
            print(f"[magic_denoise] mixed with raw counts (mix_weight={mix_weight:.3f})")

    # --------------------------------------------------------------------- #
    # 10. Threshold tiny values (helps Poisson loss)                       #
    # --------------------------------------------------------------------- #
    if min_count > 0:
        # Zero‑out predictions that are unlikely to be real expression
        low_mask = data_imputed < min_count
        n_low = np.count_nonzero(low_mask)
        data_imputed[low_mask] = 0.0
        if verbose:
            print(
                f"[magic_denoise] set {n_low} entries (<{min_count}) to zero "
                f"({n_low / data_imputed.size:.2%})"
            )

    # --------------------------------------------------------------------- #
    # 11. Clip negative values (numerical safety)                           #
    # --------------------------------------------------------------------- #
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # --------------------------------------------------------------------- #
    # 12. Global‑sum rescaling (keeps Poisson scaling factor ≈ 1)           #
    # --------------------------------------------------------------------- #
    if rescale_total:
        current_sum = data_imputed.sum()
        if current_sum > 0:
            scale_factor = total_sum_input / current_sum
            data_imputed *= scale_factor
            if verbose:
                print(
                    f"[magic_denoise] global rescaling applied, "
                    f"scale_factor={scale_factor:.5f}"
                )
        else:
            if verbose:
                print("[magic_denoise] WARNING: denoised matrix sum is zero – skipping rescale")

    if verbose:
        mse_test = "N/A (test set not available here)"
        print(f"[magic_denoise] Finished – shape {data_imputed.shape}")

    return data_imputed
