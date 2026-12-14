# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming to maximize its determinant.
    Uses multiple random restarts with simulated‑annealing and fast determinant
    updates via the Sherman‑Morrison formula. The final matrix is returned as
    an integer ndarray.
    """
    # ---------- Exact integer determinant (Bareiss) ----------
    def det_bareiss(A):
        """Exact integer determinant using the Bareiss algorithm (fraction‑free)."""
        size = len(A)
        M = [row[:] for row in A]  # deep copy to avoid mutation
        sign = 1
        for k in range(size - 1):
            # pivot if zero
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
            prev = M[k-1][k-1] if k > 0 else 1
            for i in range(k + 1, size):
                for j in range(k + 1, size):
                    # integer division guaranteed by Bareiss property
                    M[i][j] = (M[i][j] * pivot - M[i][k] * M[k][j]) // prev
                M[i][k] = 0
        return sign * M[-1][-1]

    # ---------- Quadratic‑residue starter ----------
    def quadratic_residue_matrix(size):
        """Construct the Legendre‑symbol matrix for a prime size."""
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            diff = (i - np.arange(size)) % size
            mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
        return mat

    size = n
    rng_global = np.random.default_rng(seed=2023)

    # ---------- Generate a pool of starter matrices ----------
    start_int_mats = []

    # 1. Quadratic‑residue matrix (both diagonal settings)
    try:
        qrm = quadratic_residue_matrix(size)
        qrm1 = qrm.copy()
        np.fill_diagonal(qrm1, 1)
        qrm2 = qrm.copy()
        np.fill_diagonal(qrm2, -1)
        for starter in (qrm1, qrm2):
            if det_bareiss(starter.tolist()) != 0:
                start_int_mats.append(starter)
    except Exception:
        pass

    # 2. A handful of random seeds
    for _ in range(5):
        rnd = rng_global.choice([-1, 1], size=(size, size))
        if det_bareiss(rnd.tolist()) != 0:
            start_int_mats.append(rnd)

    # 3. Simple signed identity (fallback)
    if not start_int_mats:
        fallback = np.full((size, size), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        start_int_mats.append(fallback)

    # ---------- Search parameters ----------
    TIME_LIMIT = 495.0                     # seconds total (margin)
    start_time = time.time()
    best_log_abs_det = -float('inf')
    best_mat_int = None

    # Iterate over each starter, each gets its own random seed
    for start_idx, start_int in enumerate(start_int_mats):
        if time.time() - start_time > TIME_LIMIT:
            break

        # Float version for fast linear‑algebra
        M = start_int.astype(float)
        try:
            det_float = float(np.linalg.det(M))
        except Exception:
            continue
        if abs(det_float) < 1e-12:
            continue  # singular

        inv = np.linalg.inv(M)
        log_abs_det = math.log(abs(det_float))
        sign_det = 1 if det_float >= 0 else -1

        # Local best for this starter
        best_log_local = log_abs_det
        best_M_local = M.copy()
        M_int = start_int.copy()

        rng = np.random.default_rng(seed=12345 + start_idx * 10007)
        step = 0
        RECOMPUTE_EVERY = 3000            # recompute inverse to curb drift
        T0 = 1.0
        decay = 1e-5                       # slower cooling

        while True:
            if time.time() - start_time > TIME_LIMIT:
                break
            step += 1

            # Periodic recompute of determinant and inverse for stability
            if step % RECOMPUTE_EVERY == 0:
                try:
                    det_float = float(np.linalg.det(M))
                except Exception:
                    break
                if abs(det_float) < 1e-12:
                    break
                log_abs_det = math.log(abs(det_float))
                inv = np.linalg.inv(M)

                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M.copy()

            # Propose a random single entry flip
            i = rng.integers(0, size)
            j = rng.integers(0, size)
            old_val = M_int[i, j]
            dv = -2 * old_val               # change needed to flip sign

            # Determinant update factor using matrix determinant lemma
            factor = 1.0 + dv * inv[j, i]
            if factor == 0.0:
                continue  # would annihilate determinant

            new_log_abs_det = log_abs_det + math.log(abs(factor))

            # Temperature schedule (slow cooling)
            T = T0 / (1.0 + step * decay)

            # Acceptance rule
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

                # Update local best if improved
                if log_abs_det > best_log_local:
                    best_log_local = log_abs_det
                    best_M_local = M.copy()

        # ----- End of search for this starter -----
        # Round the best float matrix back to ±1 integers
        cand_int = np.rint(best_M_local).astype(int)
        cand_int[cand_int >= 0] = 1
        cand_int[cand_int < 0] = -1

        # Exact determinant for ranking
        exact_det = det_bareiss(cand_int.tolist())
        if exact_det != 0:
            cand_log = math.log(abs(exact_det))
            if cand_log > best_log_abs_det:
                best_log_abs_det = cand_log
                best_mat_int = cand_int

    # Fallback if nothing succeeded (extremely unlikely)
    if best_mat_int is None:
        best_mat_int = start_int_mats[0]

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
