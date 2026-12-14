# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (default 29) aiming at a large determinant.
    The method combines a quadratic‑residue starter, several random balanced starts,
    greedy hill‑climbing (using the matrix‑determinant lemma) and occasional
    simulated‑annealing steps.  The final matrix is returned as an integer ndarray.
    """

    # ------------------------------------------------------------------ #
    # Exact integer determinant (Bareiss) – used only for final ranking #
    # ------------------------------------------------------------------ #
    def det_bareiss(A):
        """Bareiss algorithm – exact integer determinant for a list‑of‑list matrix."""
        size = len(A)
        M = [row[:] for row in A]      # deep copy of integer rows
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
                    # The division is exact because of Bareiss properties
                    M[i][j] = (M[i][j] * pivot - M[i][k] * M[k][j]) // prev
                M[i][k] = 0
        return sign * M[-1][-1]

    # ------------------------------------------------------------------ #
    # Quadratic‑residue starter (works well for prime order 29)        #
    # ------------------------------------------------------------------ #
    def quadratic_residue_matrix(p):
        """Construct matrix using Legendre symbols (Paley type) for prime p."""
        residues = { (i * i) % p for i in range(1, p) }
        mat = np.empty((p, p), dtype=int)
        for i in range(p):
            diff = (i - np.arange(p)) % p
            mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
        return mat

    # ------------------------------------------------------------------ #
    # Helper to create a random matrix with (almost) balanced rows      #
    # ------------------------------------------------------------------ #
    def random_balanced_matrix(rng):
        """Each row contains exactly (n+1)//2 ones and the rest -1."""
        plus = (n + 1) // 2          # 15 for n=29
        minus = n - plus             # 14 for n=29
        base = np.array([1] * plus + [-1] * minus, dtype=int)
        mat = np.empty((n, n), dtype=int)
        for i in range(n):
            mat[i] = rng.permutation(base)
        return mat

    # ------------------------------------------------------------------ #
    # Build a collection of initial matrices (non‑singular)             #
    # ------------------------------------------------------------------ #
    starters = []

    # 1) Quadratic‑residue starter
    try:
        qrm = quadratic_residue_matrix(n)
        if det_bareiss(qrm.tolist()) != 0:
            starters.append(qrm)
    except Exception:
        pass

    # Global RNG for generating random starters
    rng_global = np.random.default_rng(seed=987654321)

    # 2) Several random balanced starters
    for _ in range(4):
        cand = random_balanced_matrix(rng_global)
        if det_bareiss(cand.tolist()) != 0:
            starters.append(cand)

    # 3) Fallback – simple sign‑matrix with diagonal +1
    if not starters:
        fallback = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        starters.append(fallback)

    # ------------------------------------------------------------------ #
    # Search parameters                                                 #
    # ------------------------------------------------------------------ #
    global_start = time.time()
    TOTAL_TIME = 470.0                     # keep a safety margin for I/O
    RECOMPUTE_EVERY = 4000                 # refresh inverse periodically
    EPS_IMPROVE = 1e-12                    # tiny tolerance for improvement

    best_log = -float('inf')
    best_int = None

    # ------------------------------------------------------------------ #
    # Main loop over starter matrices                                    #
    # ------------------------------------------------------------------ #
    for start_idx, start_int in enumerate(starters):
        if time.time() - global_start > TOTAL_TIME:
            break

        # Work with a copy that will be mutated
        M_int = start_int.astype(int).copy()
        M = M_int.astype(float)

        # Initial inverse and log‑determinant
        try:
            inv = np.linalg.inv(M)
            det_f = float(np.linalg.det(M))
        except np.linalg.LinAlgError:
            continue
        if abs(det_f) < 1e-12:
            continue
        log_abs_det = math.log(abs(det_f))

        # Local best for this starter
        best_local_log = log_abs_det
        best_local_int = M_int.copy()

        # RNG specific to this restart
        rng = np.random.default_rng(seed=12345 + start_idx)

        steps_since_recomp = 0

        # ------------------------------------------------------------------
        # Iterative improvement: greedy hill‑climbing + occasional anneal
        # ------------------------------------------------------------------
        while time.time() - global_start < TOTAL_TIME:
            # --------------------------------------------------------------
            # (A) Greedy hill‑climbing: keep flipping improving entries
            # --------------------------------------------------------------
            improved = True
            while improved and (time.time() - global_start < TOTAL_TIME):
                improved = False
                order = rng.permutation(n * n)
                for idx in order:
                    i = idx // n
                    j = idx % n
                    old = M_int[i, j]
                    dv = -2 * old                      # change needed to flip sign
                    factor = 1.0 + dv * inv[j, i]

                    # Skip singular updates
                    if factor == 0.0:
                        continue

                    # Accept only if determinant magnitude grows
                    if abs(factor) > 1.0 + EPS_IMPROVE:
                        # Apply the flip
                        M_int[i, j] = -old
                        M[i, j] = -old
                        log_abs_det += math.log(abs(factor))

                        # Sherman–Morrison rank‑1 inverse update
                        col_i = inv[:, i].copy()
                        row_j = inv[j, :].copy()
                        inv -= (dv / factor) * np.outer(col_i, row_j)

                        improved = True
                        # Record best seen locally
                        if log_abs_det > best_local_log:
                            best_local_log = log_abs_det
                            best_local_int = M_int.copy()

                steps_since_recomp += 1
                if steps_since_recomp >= RECOMPUTE_EVERY:
                    # Periodic re‑computation to curb numerical drift
                    try:
                        M = M_int.astype(float)
                        inv = np.linalg.inv(M)
                        det_f = float(np.linalg.det(M))
                        if abs(det_f) < 1e-12:
                            break
                        log_abs_det = math.log(abs(det_f))
                    except np.linalg.LinAlgError:
                        break
                    steps_since_recomp = 0

            # --------------------------------------------------------------
            # (B) Short simulated‑annealing burst to escape local minima
            # --------------------------------------------------------------
            # Decide how many random trials to spend in this burst
            anneal_steps = 800
            for _ in range(anneal_steps):
                if time.time() - global_start >= TOTAL_TIME:
                    break

                i = rng.integers(0, n)
                j = rng.integers(0, n)
                old = M_int[i, j]
                dv = -2 * old
                factor = 1.0 + dv * inv[j, i]
                if factor == 0.0:
                    continue
                new_log = log_abs_det + math.log(abs(factor))

                # Linear cooling schedule – temperature drops to near‑zero at the end
                elapsed = time.time() - global_start
                T = max(0.001, 1.0 - elapsed / TOTAL_TIME)

                # Metropolis acceptance
                accept = False
                if new_log > log_abs_det:
                    accept = True
                else:
                    accept = rng.random() < math.exp((new_log - log_abs_det) / T)

                if accept:
                    # Apply the flip
                    M_int[i, j] = -old
                    M[i, j] = -old
                    log_abs_det = new_log
                    col_i = inv[:, i].copy()
                    row_j = inv[j, :].copy()
                    inv -= (dv / factor) * np.outer(col_i, row_j)

                    if log_abs_det > best_local_log:
                        best_local_log = log_abs_det
                        best_local_int = M_int.copy()

                steps_since_recomp += 1
                if steps_since_recomp >= RECOMPUTE_EVERY:
                    # Refresh inverse & log‑det
                    try:
                        M = M_int.astype(float)
                        inv = np.linalg.inv(M)
                        det_f = float(np.linalg.det(M))
                        if abs(det_f) < 1e-12:
                            break
                        log_abs_det = math.log(abs(det_f))
                    except np.linalg.LinAlgError:
                        break
                    steps_since_recomp = 0

        # ------------------------------------------------------------------
        # End of search for this starter – evaluate exact determinant
        # ------------------------------------------------------------------
        exact_det = det_bareiss(best_local_int.tolist())
        if exact_det != 0:
            exact_log = math.log(abs(exact_det))
            if exact_log > best_log:
                best_log = exact_log
                best_int = best_local_int.copy()

    # ----------------------------------------------------------------------
    # Fallback – should never happen but guarantees a return value
    # ----------------------------------------------------------------------
    if best_int is None:
        best_int = starters[0].astype(int)

    return best_int.astype(int)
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
