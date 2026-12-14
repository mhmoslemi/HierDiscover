# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large determinant.
    Uses a combination of deterministic greedy improvement and simulated annealing,
    with multiple restarts and periodic exact recomputation of the inverse.
    """

    # ---- Exact integer determinant via Bareiss algorithm ----
    def det_bareiss(A):
        """Bareiss algorithm for exact integer determinant."""
        size = len(A)
        M = [row[:] for row in A]          # deep copy
        sign = 1
        for k in range(size - 1):
            # Pivot if diagonal element is zero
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

    # ---- Quadratic‑residue starter (good for prime order) ----
    def quadratic_residue_matrix(size):
        """Construct the ±1 quadratic‑residue matrix for a prime size."""
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            diff = (i - np.arange(size)) % size
            mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
        return mat

    # ---- Parameters & timing ----
    TIME_LIMIT = 470.0          # seconds, leave margin for I/O
    global_start = time.time()

    # ---- Prepare a collection of initial (nonsingular) matrices ----
    starters = []

    # Structured starter based on quadratic residues
    try:
        qrm = quadratic_residue_matrix(n)
        if det_bareiss(qrm.tolist()) != 0:
            starters.append(qrm)
    except Exception:
        pass

    # A handful of random starters
    rng_global = np.random.default_rng(seed=12345)
    for _ in range(6):
        rnd = rng_global.choice([-1, 1], size=(n, n))
        if det_bareiss(rnd.tolist()) != 0:
            starters.append(rnd)

    # Fallback guaranteed nonsingular matrix (odd order)
    if not starters:
        fallback = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        starters.append(fallback)

    # ---- Global tracking of the best matrix found ----
    best_log_global = -float('inf')
    best_mat_global = None

    restart_idx = 0
    # Main loop over restarts (time‑bounded)
    while time.time() - global_start < TIME_LIMIT:
        # Choose a starter cyclically
        start_int = starters[restart_idx % len(starters)].copy()

        # ---- Initialise floating version and inverse ----
        M_float = start_int.astype(float)
        try:
            det_float = float(np.linalg.det(M_float))
        except Exception:
            restart_idx += 1
            continue
        if abs(det_float) < 1e-12:
            restart_idx += 1
            continue
        inv = np.linalg.inv(M_float)
        log_abs_det = math.log(abs(det_float))

        # Local best for this restart
        best_log_local = log_abs_det
        best_M_local = M_float.copy()
        M_int = start_int.copy()

        # Random generator (deterministic per restart)
        rng = np.random.default_rng(seed=restart_idx + 987654)

        step = 0
        RECOMPUTE_EVERY = 2500
        MAX_STEPS = 50000

        while step < MAX_STEPS and time.time() - global_start < TIME_LIMIT:
            step += 1

            # Periodically recompute inverse from scratch to curb drift
            if step % RECOMPUTE_EVERY == 0:
                M_float = M_int.astype(float)
                try:
                    det_float = float(np.linalg.det(M_float))
                except Exception:
                    break
                if abs(det_float) < 1e-12:
                    break
                inv = np.linalg.inv(M_float)
                log_abs_det = math.log(abs(det_float))
                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M_float.copy()

            # ---- Greedy improvement: find the best single‑entry flip ----
            inv_T = inv.T                              # inv[j,i] = inv_T[i,j]
            factor_mat = 1.0 - 2.0 * M_int * inv_T      # factor = 1 + dv*inv[j,i]
            factor_abs = np.abs(factor_mat)
            improvement_mask = factor_abs > 1.000000001

            if np.any(improvement_mask):
                # Choose the flip that yields the largest |factor|
                masked_vals = factor_abs * improvement_mask
                idx_flat = np.argmax(masked_vals)
                i, j = divmod(idx_flat, n)

                old_val = M_int[i, j]
                dv = -2 * old_val
                f = factor_mat[i, j]                     # exact factor for this flip
                if abs(f) < 1e-12:                       # numerically singular update – skip
                    # fall back to random move
                    pass
                else:
                    # Apply the flip
                    M_int[i, j] = -old_val
                    M_float[i, j] = -old_val
                    log_abs_det += math.log(abs(f))

                    # Sherman‑Morrison update of the inverse
                    col_i = inv[:, i].copy()
                    row_j = inv[j, :].copy()
                    inv -= (dv / f) * np.outer(col_i, row_j)

                    # Record local best if improved
                    if log_abs_det > best_log_local:
                        best_log_local = log_abs_det
                        best_M_local = M_float.copy()
                    continue   # go to next iteration after greedy move

            # ---- No greedy move available: perform simulated‑annealing step ----
            i = rng.integers(0, n)
            j = rng.integers(0, n)
            old_val = M_int[i, j]
            dv = -2 * old_val
            f = 1.0 + dv * inv[j, i]                 # same as factor_mat[i,j] but recomputed directly
            if abs(f) < 1e-12:
                continue
            new_log = log_abs_det + math.log(abs(f))

            # Temperature schedule (slowly cooling)
            T = max(0.001, 1.0 / (1.0 + step * 0.0005))

            if new_log > log_abs_det:
                accept = True
            else:
                prob = math.exp((new_log - log_abs_det) / T)
                accept = rng.random() < prob

            if accept:
                # Apply the accepted flip
                M_int[i, j] = -old_val
                M_float[i, j] = -old_val
                log_abs_det = new_log

                # Update inverse via Sherman‑Morrison
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv -= (dv / f) * np.outer(col_i, row_j)

                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M_float.copy()

        # ---- End of this restart: evaluate the best matrix found ----
        cand_int = np.rint(best_M_local).astype(int)
        cand_int = np.where(cand_int >= 0, 1, -1)

        exact_det = det_bareiss(cand_int.tolist())
        if exact_det != 0:
            cand_log = math.log(abs(exact_det))
            if cand_log > best_log_global:
                best_log_global = cand_log
                best_mat_global = cand_int.copy()

        restart_idx += 1

    # Fallback sanity check
    if best_mat_global is None:
        best_mat_global = starters[0]

    return best_mat_global.astype(int)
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
