# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    """Construct a ±1 matrix of size n (for n=29) with a large determinant.
    The algorithm combines a quadratic‑residue starter, stochastic local
    search with Sherman‑Morrison updates, and a final greedy refinement."""
    # ---- Exact integer determinant (Bareiss) ---------------------------------
    def det_bareiss(A):
        """Exact integer determinant via the Bareiss algorithm."""
        size = len(A)
        M = [row[:] for row in A]          # deep copy
        sign = 1
        for k in range(size - 1):
            if M[k][k] == 0:
                swap = None
                for i in range(k + 1, size):
                    if M[i][k] != 0:
                        swap = i
                        break
                if swap is None:
                    return 0
                M[k], M[swap] = M[swap], M[k]
                sign = -sign
            pivot = M[k][k]
            prev = M[k - 1][k - 1] if k > 0 else 1
            for i in range(k + 1, size):
                for j in range(k + 1, size):
                    M[i][j] = (M[i][j] * pivot - M[i][k] * M[k][j]) // prev
                M[i][k] = 0
        return sign * M[-1][-1]

    # ---- Quadratic‑residue starter (good for prime orders) -------------------
    def quadratic_residue_matrix(size):
        residues = {(i * i) % size for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        res_list = list(residues)
        for i in range(size):
            diff = (i - np.arange(size)) % size
            mat[i, :] = np.where(np.isin(diff, res_list), 1, -1)
        return mat

    size = n

    # ----- Build a pool of initial matrices ----------------------------------
    starters = []

    # Deterministic quadratic‑residue construction
    try:
        qrm = quadratic_residue_matrix(size)
        if det_bareiss(qrm.tolist()) != 0:
            starters.append(qrm)
    except Exception:
        pass

    # Random starters (seeded for reproducibility)
    rng_int = np.random.default_rng(seed=12345)
    for _ in range(20):
        rnd = rng_int.choice([-1, 1], size=(size, size))
        if det_bareiss(rnd.tolist()) != 0:
            starters.append(rnd)

    # Fallback in the unlikely case no starter survived
    if not starters:
        fallback = np.full((size, size), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        starters.append(fallback)

    # ----- Search parameters -------------------------------------------------
    TIME_LIMIT = 460.0                     # seconds (leaves margin for final steps)
    start_time = time.time()
    best_global_log = -float('inf')
    best_global_mat = None

    RECOMPUTE_EVERY = 3000                 # recompute det & inverse periodically

    # ----- Main loop over starters -------------------------------------------
    for start_idx, start_int in enumerate(starters):
        # Abort if we have exhausted the time budget
        if time.time() - start_time > TIME_LIMIT:
            break

        # Float copy for fast arithmetic
        M = start_int.astype(float)
        sign_det, log_abs_det = np.linalg.slogdet(M)
        if sign_det == 0 or np.isnan(log_abs_det):
            continue

        # Inverse needed for rank‑1 updates
        try:
            inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            continue

        M_int = start_int.copy()

        best_local_log = log_abs_det
        best_local_M = M.copy()

        rng = np.random.default_rng(seed=9999 + start_idx)
        step = 0

        # ----- Simulated‑annealing style stochastic search --------------------
        while True:
            if time.time() - start_time > TIME_LIMIT:
                break
            step += 1

            # Periodically refresh determinant/inverse to avoid numerical drift
            if step % RECOMPUTE_EVERY == 0:
                sign_det, log_abs_det = np.linalg.slogdet(M)
                if sign_det == 0 or np.isnan(log_abs_det):
                    break
                try:
                    inv = np.linalg.inv(M)
                except np.linalg.LinAlgError:
                    break
                if log_abs_det > best_local_log:
                    best_local_log = log_abs_det
                    best_local_M = M.copy()

            # Propose flipping a random entry
            i = rng.integers(0, size)
            j = rng.integers(0, size)
            old_val = M_int[i, j]
            dv = -2 * old_val                      # change needed to flip sign

            factor = 1.0 + dv * inv[j, i]
            if abs(factor) < 1e-12:                # would cause singularity / instability
                continue

            log_factor = math.log(abs(factor))
            new_log_abs_det = log_abs_det + log_factor

            # Linear cooling schedule
            elapsed = time.time() - start_time
            remaining = TIME_LIMIT - elapsed
            T0, Tf = 0.5, 0.001
            T = Tf + (T0 - Tf) * (remaining / TIME_LIMIT)

            if new_log_abs_det > log_abs_det:
                accept = True
            else:
                prob = math.exp((new_log_abs_det - log_abs_det) / T)
                accept = rng.random() < prob

            if accept:
                # Apply the flip
                M_int[i, j] = -old_val
                M[i, j] = -old_val
                log_abs_det = new_log_abs_det
                if factor < 0:
                    sign_det = -sign_det

                # Sherman‑Morrison update of the inverse
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv -= (dv / factor) * np.outer(col_i, row_j)

                # Record local best
                if log_abs_det > best_local_log:
                    best_local_log = log_abs_det
                    best_local_M = M.copy()

        # ----- Greedy hill‑climbing refinement on the best local matrix -------
        M_ref = best_local_M.copy()
        M_ref_int = np.rint(M_ref).astype(int)
        M_ref_int[M_ref_int >= 0] = 1
        M_ref_int[M_ref_int < 0] = -1
        s_det, log_det = np.linalg.slogdet(M_ref)
        if s_det != 0 and not np.isnan(log_det):
            inv_ref = np.linalg.inv(M_ref)
            improved = True
            while improved:
                improved = False
                for i in range(size):
                    for j in range(size):
                        old = M_ref_int[i, j]
                        dv = -2 * old
                        factor = 1.0 + dv * inv_ref[j, i]
                        if abs(factor) < 1e-12:
                            continue
                        log_factor = math.log(abs(factor))
                        if log_factor > 1e-12:                 # improvement in magnitude
                            # Apply flip
                            M_ref_int[i, j] = -old
                            M_ref[i, j] = -old
                            log_det += log_factor
                            if factor < 0:
                                s_det = -s_det
                            # Update inverse
                            col_i = inv_ref[:, i].copy()
                            row_j = inv_ref[j, :].copy()
                            inv_ref -= (dv / factor) * np.outer(col_i, row_j)
                            improved = True
                            break
                    if improved:
                        break

        # Compute exact determinant for ranking
        cand_int = M_ref_int
        exact_det = det_bareiss(cand_int.tolist())
        if exact_det != 0:
            cand_log = math.log(abs(exact_det))
            if cand_log > best_global_log:
                best_global_log = cand_log
                best_global_mat = cand_int.copy()

    # ----- Fallback -----------------------------------------------------------
    if best_global_mat is None:
        best_global_mat = starters[0]

    return best_global_mat.astype(int)
# EVOLVE-BLOCK-END


# Fixed API for evaluator
def run_code():
    """
    Run the Hadamard matrix constructor for n=29.
    
    Returns:
        Tuple of (matrix,) where matrix is an (29, 29) array with entries ±1
    """
    matrix = construct_hadamard_matrix(n=29)
    return (matrix,)


if __name__ == "__main__":
    matrix = run_code()[0]
    print(f"Constructed Hadamard matrix of size {matrix.shape[0]}x{matrix.shape[1]}")
    # Calculate determinant for verification
    det_val = np.linalg.det(matrix.astype(float))
    print(f"Determinant: {abs(det_val):.2e}")
