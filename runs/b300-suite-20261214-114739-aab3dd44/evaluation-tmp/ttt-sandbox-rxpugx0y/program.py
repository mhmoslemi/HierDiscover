# EVOLVE-BLOCK-START
import numpy as np
import math
import time

def det_bareiss(A):
    """Exact integer determinant via the Bareiss algorithm."""
    size = len(A)
    M = [row[:] for row in A]          # deep copy of the matrix
    sign = 1
    for k in range(size - 1):
        # Pivot if needed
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

def quadratic_residue_matrix(size):
    """Quadratic‑residue construction for a prime size (works well for 29)."""
    residues = { (i * i) % size for i in range(1, size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        diff = (i - np.arange(size)) % size
        mat[i, :] = np.where(np.isin(diff, list(residues)), 1, -1)
    return mat

def legendre_product_matrix(size):
    """Matrix based on the Legendre symbol of i·j (prime size)."""
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == 0 or j == 0:
                mat[i, j] = 1
            else:
                val = (i * j) % size
                if val == 0:
                    leg = 0
                else:
                    leg = pow(val, (size - 1) // 2, size)
                mat[i, j] = 1 if leg == 1 else -1
    return mat

def circulant_residue_matrix(size):
    """Circulant matrix whose first row follows the quadratic‑residue pattern."""
    residues = { (i * i) % size for i in range(1, size) }
    first = np.array([1 if (j % size) in residues else -1 for j in range(size)], dtype=int)
    first[0] = 1
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        mat[i] = np.roll(first, i)
    return mat

def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of size n with a large determinant.
    Uses simulated annealing with fast Sherman‑Morrison updates.
    """
    size = n
    starters = []

    # 1) Quadratic‑residue starter
    try:
        qrm = quadratic_residue_matrix(size)
        if np.linalg.slogdet(qrm.astype(float))[0] != 0:
            starters.append(qrm)
    except Exception:
        pass

    # 2) Circulant residue starter
    try:
        circ = circulant_residue_matrix(size)
        if np.linalg.slogdet(circ.astype(float))[0] != 0:
            starters.append(circ)
    except Exception:
        pass

    # 3) Legendre product starter
    try:
        lpm = legendre_product_matrix(size)
        if np.linalg.slogdet(lpm.astype(float))[0] != 0:
            starters.append(lpm)
    except Exception:
        pass

    # 4) A handful of random nonsingular matrices
    rng_global = np.random.default_rng(seed=1234)
    for _ in range(5):
        rnd = rng_global.choice([-1, 1], size=(size, size))
        if np.linalg.slogdet(rnd.astype(float))[0] != 0:
            starters.append(rnd)

    # Fallback if everything failed
    if not starters:
        fallback = np.full((size, size), -1, dtype=int)
        np.fill_diagonal(fallback, 1)
        starters.append(fallback)

    # ----------------- Search parameters -----------------
    start_time = time.time()
    TIME_LIMIT = 470.0                  # seconds (leave overhead for I/O)
    best_log_abs_det = -float('inf')
    best_mat_int = None
    global_seed = 20230701

    for idx, start_int in enumerate(starters):
        if time.time() - start_time > TIME_LIMIT:
            break

        # Float matrix for fast updates
        M = start_int.astype(float)
        sign_det, log_det = np.linalg.slogdet(M)
        if sign_det == 0:
            continue
        log_abs_det = log_det

        # Inverse needed for Sherman‑Morrison updates
        inv = np.linalg.inv(M)

        # Best candidate for this starter
        best_local_log = log_abs_det
        best_local_M = M.copy()

        # Integer copy for actual flips
        M_int = start_int.copy()

        # Random generator specific to this starter
        rng = np.random.default_rng(seed=global_seed + idx)

        step = 0
        RECOMPUTE_EVERY = 4000
        T0 = 1.0
        cooling_rate = 5e-5   # slower cooling than the reference

        while True:
            if time.time() - start_time > TIME_LIMIT:
                break
            step += 1

            # Periodic full recomputation to curb drift
            if step % RECOMPUTE_EVERY == 0:
                M = M_int.astype(float)
                sign_det, log_det = np.linalg.slogdet(M)
                if sign_det == 0:
                    break
                log_abs_det = log_det
                inv = np.linalg.inv(M)
                if log_abs_det > best_local_log:
                    best_local_log = log_abs_det
                    best_local_M = M.copy()

            # Random entry to flip
            i = rng.integers(0, size)
            j = rng.integers(0, size)
            old_val = M_int[i, j]
            dv = -2 * old_val                    # change needed to flip sign

            factor = 1.0 + dv * inv[j, i]        # determinant‑lemma factor
            if factor == 0.0:
                continue

            new_log_abs_det = log_abs_det + math.log(abs(factor))

            # Simple annealing schedule
            T = max(1e-6, T0 / (1.0 + step * cooling_rate))

            # Acceptance: always take improvement; otherwise Metropolis
            accept = False
            if new_log_abs_det > log_abs_det:
                accept = True
            else:
                prob = math.exp((new_log_abs_det - log_abs_det) / T)
                if rng.random() < prob:
                    accept = True

            if accept:
                # Apply the flip
                M_int[i, j] = -old_val
                M[i, j] = -old_val
                log_abs_det = new_log_abs_det

                # Sherman‑Morrison update of the inverse
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv -= (dv / factor) * np.outer(col_i, row_j)

                # Record best local solution
                if log_abs_det > best_local_log:
                    best_local_log = log_abs_det
                    best_local_M = M.copy()

        # ----------------------------------------------------
        # Evaluate the best matrix found from this starter
        cand_int = np.where(np.rint(best_local_M) >= 0, 1, -1).astype(int)

        # Exact integer determinant for ranking
        exact_det = det_bareiss(cand_int.tolist())
        if exact_det != 0:
            cand_log = math.log(abs(exact_det))
        else:
            cand_log = -float('inf')

        if cand_log > best_log_abs_det:
            best_log_abs_det = cand_log
            best_mat_int = cand_int

    # If nothing succeeded, fall back to the first starter
    if best_mat_int is None:
        best_mat_int = starters[0]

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
