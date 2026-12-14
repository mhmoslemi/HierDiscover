# EVOLVE-BLOCK-START
import numpy as np
import math
import time
import itertools

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (specifically tuned for n=29) with a large determinant.
    Uses multiple random restarts, simulated‑annealing with Sherman‑Morrison updates,
    occasional row/column permutations (determinant‑preserving), and a final greedy
    local improvement. Exact determinant is evaluated with Bareiss algorithm for the
    final ranking of candidates.
    """
    # ---------- Exact integer determinant (Bareiss) ----------
    def det_bareiss(A):
        """Bareiss algorithm – exact integer determinant for a list‑of‑list matrix."""
        size = len(A)
        M = [row[:] for row in A]          # deep copy
        sign = 1
        for k in range(size - 1):
            # Pivot if zero on diagonal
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
                    # integer division is exact by construction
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

    size = n
    global_start = time.time()
    TIME_LIMIT = 470.0                     # seconds, margin for I/O and final steps

    # ---------- Build a pool of initial matrices ----------
    start_int_mats = []

    # 1. Structured quadratic‑residue starter (if nonsingular)
    try:
        qrm = quadratic_residue_matrix(size)
        # Quick float check for singularity
        if abs(np.linalg.det(qrm.astype(float))) > 1e-8:
            start_int_mats.append(qrm)
    except Exception:
        pass

    # 2. Generate a number of random starters (up to max_random)
    rng_global = np.random.default_rng(seed=123456)
    max_random = 20
    attempts = 0
    while len(start_int_mats) < max_random and attempts < max_random * 3:
        attempts += 1
        rnd = rng_global.choice([-1, 1], size=(size, size))
        # cheap singularity test
        if abs(np.linalg.det(rnd.astype(float))) > 1e-8:
            start_int_mats.append(rnd)

    # 3. Fallback (always safe)
    if not start_int_mats:
        fallback = np.full((size, size), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        start_int_mats.append(fallback)

    # ---------- Global search ----------
    best_log_abs_det = -float('inf')
    best_mat_int = None

    # Parameters for annealing
    RECOMPUTE_EVERY = 5000          # recompute inverse from scratch periodically
    SWAP_INTERVAL = 1000            # how often to perform a determinant‑preserving row/col swap
    T_INITIAL = 1.0
    T_DECAY = 1e-4                  # temperature decay factor

    # Loop over each starter matrix (stop when time runs out)
    for start_idx, start_int in enumerate(start_int_mats):
        if time.time() - global_start > TIME_LIMIT:
            break

        # Float copies for fast linear algebra
        M = start_int.astype(float)
        try:
            sign, log_abs_det = np.linalg.slogdet(M)
        except Exception:
            continue
        if sign == 0 or log_abs_det == -float('inf'):
            continue  # singular

        # Compute inverse
        try:
            inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            continue

        # Integer matrix that mirrors the float version
        M_int = start_int.copy()

        # Local best tracking
        best_log_local = log_abs_det
        best_M_local = M.copy()
        best_int_local = M_int.copy()

        # Random generator for this starter
        rng = np.random.default_rng(seed=98765 + start_idx)

        step = 0
        while True:
            # Global time check
            if time.time() - global_start > TIME_LIMIT:
                break
            step += 1

            # Periodically recompute inverse & log determinant to curb drift
            if step % RECOMPUTE_EVERY == 0:
                try:
                    sign, log_abs_det = np.linalg.slogdet(M)
                except Exception:
                    break
                if sign == 0:
                    break
                try:
                    inv = np.linalg.inv(M)
                except np.linalg.LinAlgError:
                    break
                # Update local best if needed
                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M.copy()
                    best_int_local = M_int.copy()

            # Occasionally perform a determinant‑preserving row/column swap
            if step % SWAP_INTERVAL == 0:
                i, j = rng.integers(0, size, size=2)
                if i != j:
                    # swap rows i,j and columns i,j in M, M_int and inv
                    M[[i, j], :] = M[[j, i], :]
                    M[:, [i, j]] = M[:, [j, i]]
                    M_int[[i, j], :] = M_int[[j, i], :]
                    M_int[:, [i, j]] = M_int[:, [j, i]]
                    inv[[i, j], :] = inv[[j, i], :]
                    inv[:, [i, j]] = inv[:, [j, i]]
                # No change to determinant magnitude or log_abs_det

            # Random entry to consider flipping
            i = rng.integers(0, size)
            j = rng.integers(0, size)
            old_val = M_int[i, j]
            dv = -2 * old_val                 # change needed to flip sign

            # Determinant update factor via matrix determinant lemma
            factor = 1.0 + dv * inv[j, i]
            if factor == 0.0:
                continue  # would make determinant zero; reject

            new_log_abs_det = log_abs_det + math.log(abs(factor))

            # Temperature schedule (simple linear cooling)
            T = T_INITIAL / (1.0 + step * T_DECAY)

            # Acceptance rule (Metropolis)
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

                # Sherman‑Morrison update of the inverse
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv -= (dv / factor) * np.outer(col_i, row_j)

                # Record best if improved
                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M.copy()
                    best_int_local = M_int.copy()

        # ----- End of annealing for this starter -----
        # After annealing, perform a greedy local improvement that only accepts
        # determinant‑increasing flips.
        # (Skip if out of time)
        while time.time() - global_start < TIME_LIMIT:
            improved = False
            # Random order of positions helps avoid cycling
            all_pos = list(itertools.product(range(size), repeat=2))
            rng.shuffle(all_pos)
            for (i, j) in all_pos:
                old_val = M_int[i, j]
                dv = -2 * old_val
                factor = 1.0 + dv * inv[j, i]
                if factor == 0.0:
                    continue
                if abs(factor) > 1.0 + 1e-12:   # strict improvement in magnitude
                    # Apply flip
                    M_int[i, j] = -old_val
                    M[i, j] = -old_val
                    log_abs_det += math.log(abs(factor))
                    # Update inverse
                    col_i = inv[:, i].copy()
                    row_j = inv[j, :].copy()
                    inv -= (dv / factor) * np.outer(col_i, row_j)
                    improved = True
                    # Update best trackers immediately
                    if log_abs_det > best_log_local:
                        best_log_local = log_abs_det
                        best_M_local = M.copy()
                        best_int_local = M_int.copy()
                    # Break to restart scanning after a successful improvement
                    break
            if not improved:
                break  # local optimum reached

        # Choose the best integer matrix found for this starter
        cand_int = best_int_local
        # Ensure strict ±1 entries (numerical noise may introduce tiny deviations)
        cand_int = np.where(cand_int > 0, 1, -1)

        # Exact determinant for final ranking
        exact_det = det_bareiss(cand_int.tolist())
        if exact_det == 0:
            cand_log = -float('inf')
        else:
            cand_log = math.log(abs(exact_det))

        if cand_log > best_log_abs_det:
            best_log_abs_det = cand_log
            best_mat_int = cand_int.copy()

        # Early exit if time almost exhausted
        if time.time() - global_start > TIME_LIMIT - 5.0:
            break

    # Fallback if nothing succeeded (should not happen)
    if best_mat_int is None:
        best_mat_int = start_int_mats[0].copy()

    return best_mat_int.astype(int)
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
