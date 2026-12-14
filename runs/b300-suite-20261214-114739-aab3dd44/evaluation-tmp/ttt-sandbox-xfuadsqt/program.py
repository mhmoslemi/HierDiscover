# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a (heuristically) large
    determinant. Starts from the quadratic‑residue construction and then
    performs a greedy search using the matrix inverse to evaluate the effect of
    a sign flip in O(1). When no improving single‑flip exists the algorithm
    applies a small random perturbation and occasionally restarts from a random
    matrix.
    """
    size = n

    # ---------- Initial matrix: Legendre (quadratic‑residue) construction ----------
    residues = {pow(i, 2, size) for i in range(1, size)}
    residues.discard(0)
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Helper: log absolute determinant (stable)
    def logabs_det(m):
        sign, val = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else val

    # Initialise current and best matrices
    cur_mat = mat.copy()
    cur_log = logabs_det(cur_mat)
    best_mat = cur_mat.copy()
    best_log = cur_log

    # Time budget (slightly below the hard limit)
    start_time = time.time()
    TIME_BUDGET = 470.0  # seconds

    # Parameters controlling random perturbations and restarts
    MAX_PERTURB = 5          # maximum number of random flips in a perturb step
    PERTURB_INTERVAL = 0.5   # seconds between successive perturb attempts
    RESTART_AFTER = 30       # number of failed perturb attempts before a full restart

    last_perturb = start_time
    failed_perturb = 0

    while time.time() - start_time < TIME_BUDGET:
        # Compute inverse of the current matrix (float)
        try:
            inv = np.linalg.inv(cur_mat.astype(float))
        except np.linalg.LinAlgError:
            # Singular matrix – fall back to the best known matrix
            cur_mat = best_mat.copy()
            cur_log = best_log
            continue

        # Factor = determinant ratio when flipping entry (i,j)
        # New determinant = det * (1 - 2 * a_ij * inv[j,i])
        factor = 1.0 - 2.0 * cur_mat * inv.T
        with np.errstate(divide='ignore', invalid='ignore'):
            log_factor = np.log(np.abs(factor))

        # Identify the best improving flip
        max_log = np.max(log_factor)
        if max_log > 0:
            i, j = np.unravel_index(np.argmax(log_factor), log_factor.shape)
            cur_mat[i, j] = -cur_mat[i, j]
            cur_log += max_log
            if cur_log > best_log:
                best_log = cur_log
                best_mat = cur_mat.copy()
            failed_perturb = 0
            continue

        # No single‑flip improvement found → try a random perturbation
        now = time.time()
        if now - last_perturb < PERTURB_INTERVAL:
            time.sleep(0.001)
            continue

        # Perform a small random perturbation (flip 1..MAX_PERTURB entries)
        k = random.randint(1, MAX_PERTURB)
        saved_mat = cur_mat.copy()
        for _ in range(k):
            ii = random.randrange(size)
            jj = random.randrange(size)
            cur_mat[ii, jj] = -cur_mat[ii, jj]

        new_log = logabs_det(cur_mat)
        if new_log > cur_log:
            cur_log = new_log
            if cur_log > best_log:
                best_log = cur_log
                best_mat = cur_mat.copy()
            failed_perturb = 0
        else:
            cur_mat = saved_mat
            failed_perturb += 1

        last_perturb = now

        # If we have failed many perturbations in a row, restart from a fresh random matrix
        if failed_perturb >= RESTART_AFTER:
            while True:
                cur_mat = np.random.choice([-1, 1], size=(size, size)).astype(int)
                cur_log = logabs_det(cur_mat)
                if cur_log != -float('inf'):
                    break
            failed_perturb = 0

    # Return the best matrix discovered (entries are ±1 as ints)
    return best_mat.astype(int)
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
