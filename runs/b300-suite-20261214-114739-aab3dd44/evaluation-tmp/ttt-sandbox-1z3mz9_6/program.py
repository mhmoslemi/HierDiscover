# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    # ---------- Exact integer determinant (Bareiss) ----------
    def det_bareiss(A):
        """Bareiss algorithm – exact integer determinant for a list‑of‑list matrix."""
        size = len(A)
        M = [row[:] for row in A]          # deep copy
        sign = 1
        for k in range(size - 1):
            # Pivot if zero on the diagonal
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

    # ---------- Quadratic‑residue starter ----------
    def quadratic_residue_matrix(size):
        """Quadratic‑residue construction (works well for prime size)."""
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            diff = (i - np.arange(size)) % size
            mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
        return mat

    # ---------- Legendre‑symbol starter ----------
    def legendre_matrix(p):
        """Construct matrix with entries from Legendre symbol (p must be prime)."""
        # Pre‑compute Legendre symbols for 0..p‑1
        leg = np.empty(p, dtype=int)
        leg[0] = 0
        for a in range(1, p):
            leg[a] = 1 if pow(a, (p - 1) // 2, p) == 1 else -1
        mat = np.empty((p, p), dtype=int)
        for i in range(p):
            diff = (np.arange(p) - i) % p
            row = leg[diff]
            row[i] = 1                 # force +1 on the diagonal
            mat[i, :] = row
        return mat

    # ---------- Build a collection of initial matrices ----------
    start_mats = []

    # (1) Quadratic‑residue starter (prime order)
    try:
        start_mats.append(quadratic_residue_matrix(n))
    except Exception:
        pass

    # (2) Legendre‑symbol starter (prime order)
    try:
        start_mats.append(legendre_matrix(n))
    except Exception:
        pass

    # (3) A handful of random starters for diversity
    rng_master = np.random.default_rng(seed=12345)
    for _ in range(12):
        start_mats.append(rng_master.choice([-1, 1], size=(n, n)).astype(int))

    # Keep only starters that are numerically nonsingular (fast check)
    good_starters = []
    for mat in start_mats:
        sign, _ = np.linalg.slogdet(mat.astype(float))
        if sign != 0:
            good_starters.append(mat)

    # (Fallback) Simple +1 on diagonal, –1 elsewhere
    if not good_starters:
        fallback = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        good_starters = [fallback]

    # ---------- Search parameters ----------
    TIME_LIMIT = 480.0                # seconds total
    RECOMPUTE_EVERY = 5000            # recompute inverse & logdet periodically
    T0 = 0.5                          # initial temperature for SA
    COOLING = 1e-4                    # temperature decay factor

    start_time = time.time()
    global_best_log = -float('inf')
    global_best_mat = None

    # ---------- Greedy hill‑climb using current inverse ----------
    def hill_climb_optimize(M_int):
        """Iteratively flip the entry with the largest log‑determinant gain."""
        M = M_int.astype(float)
        sign, logdet = np.linalg.slogdet(M)
        if sign == 0:
            return M_int, -float('inf')
        inv = np.linalg.inv(M)
        log_abs = logdet
        improved = True
        while improved:
            improved = False
            best_gain = 0.0
            best_i = None
            best_j = None
            best_factor = None
            # Scan all entries for the best improving flip
            for i in range(n):
                col_i = inv[:, i]
                for j in range(n):
                    old_val = M_int[i, j]
                    dv = -2 * old_val
                    factor = 1.0 + dv * inv[j, i]
                    if factor == 0.0:
                        continue
                    gain = math.log(abs(factor))
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_i, best_j = i, j
                        best_factor = factor
            if best_gain > 1e-12:
                i, j = best_i, best_j
                old_val = M_int[i, j]
                dv = -2 * old_val
                M_int[i, j] = -old_val
                M[i, j] = -old_val
                log_abs += best_gain
                # Sherman‑Morrison update of the inverse
                col_i = inv[:, i]
                row_j = inv[j, :]
                inv = inv - (dv / best_factor) * np.outer(col_i, row_j)
                improved = True
        return M_int, log_abs

    # ---------- Main multi‑restart simulated annealing ----------
    for start_idx, start_int in enumerate(good_starters):
        if time.time() - start_time > TIME_LIMIT:
            break

        # Local copies for this restart
        M_int = start_int.copy()
        M = M_int.astype(float)
        sign, logdet = np.linalg.slogdet(M)
        if sign == 0:
            continue
        inv = np.linalg.inv(M)
        log_abs_det = logdet

        # Track the best matrix found in this run
        local_best_int = M_int.copy()
        local_best_log = log_abs_det

        rng = np.random.default_rng(seed=987654 + start_idx)
        step = 0

        while True:
            if time.time() - start_time > TIME_LIMIT:
                break
            step += 1

            # ---- Propose a random ±1 flip ----
            i = rng.integers(0, n)
            j = rng.integers(0, n)
            old_val = M_int[i, j]
            dv = -2 * old_val
            factor = 1.0 + dv * inv[j, i]
            if factor == 0.0:
                continue
            new_log = log_abs_det + math.log(abs(factor))

            # ---- Acceptance (Metropolis) ----
            T = T0 / (1.0 + step * COOLING)
            if new_log > log_abs_det or math.exp((new_log - log_abs_det) / T) > rng.random():
                # Accept the flip
                M_int[i, j] = -old_val
                M[i, j] = -old_val
                log_abs_det = new_log

                # Update the inverse (Sherman‑Morrison)
                col_i = inv[:, i]
                row_j = inv[j, :]
                inv = inv - (dv / factor) * np.outer(col_i, row_j)

                # Record local best if improved
                if log_abs_det > local_best_log:
                    local_best_log = log_abs_det
                    local_best_int = M_int.copy()

            # ---- Periodic full recomputation to curb numerical drift ----
            if step % RECOMPUTE_EVERY == 0:
                M = M_int.astype(float)
                sign, logdet = np.linalg.slogdet(M)
                if sign == 0:
                    # Recover from a singular state by reverting to the best known local matrix
                    M_int = local_best_int.copy()
                    M = M_int.astype(float)
                    sign, logdet = np.linalg.slogdet(M)
                    if sign == 0:
                        break
                inv = np.linalg.inv(M)
                log_abs_det = logdet
                if log_abs_det > local_best_log:
                    local_best_log = log_abs_det
                    local_best_int = M_int.copy()

        # ------ End of SA for this starter ------

        # Try a deterministic hill‑climb from the best matrix found in this run
        refined_int, refined_log = hill_climb_optimize(local_best_int.copy())

        # Exact integer determinant for final ranking
        exact_det = det_bareiss(refined_int.tolist())
        if exact_det != 0:
            exact_log = math.log(abs(exact_det))
            if exact_log > global_best_log:
                global_best_log = exact_log
                global_best_mat = refined_int.copy()

    # If nothing succeeded (highly unlikely), fall back to first good starter
    if global_best_mat is None:
        global_best_mat = good_starters[0].copy()

    return global_best_mat.astype(int)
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
